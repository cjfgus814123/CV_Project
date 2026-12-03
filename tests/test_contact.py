import numpy as np
import pytest

from conftest import IMG_H, IMG_W, car_mask_poly, slot_rows
from shapely.geometry import box

from parking.contact import contact_map, contact_point_img
from parking.detect import mask_to_polys
from parking.occupancy import nearest_slot

SIZE = (IMG_W, IMG_H)


def rect_mask(notch=False, split=False):
    """차 마스크 흉내: x 100~300, y 100~200. notch: 아래 가운데를 가로등이 파고듦, split: 완전히 둘로 가름."""
    m = np.zeros((IMG_H, IMG_W), bool)
    m[100:200, 100:300] = True
    if notch:
        m[140:200, 190:210] = False
    if split:
        m[100:200, 190:210] = False
    return mask_to_polys(m)


@pytest.mark.parametrize("kw", [{}, {"notch": True}, {"split": True}])
def test_mask_bottom_center_ignores_occluder(kw):
    pt, trunc = contact_point_img(rect_mask(**kw), [100, 100, 300, 200], "mask_bottom_center", SIZE, 2)
    assert pt == pytest.approx([199.5, 199], abs=1.0)  # 홈 위(140)로 튀지 않음
    assert not trunc


def test_bbox_modes_and_fallback():
    bb = [100, 100, 300, 200]
    assert contact_point_img(None, bb, "bbox_center", SIZE, 2)[0] == pytest.approx([200, 150])
    assert contact_point_img(None, bb, "bbox_bottom_center", SIZE, 2)[0] == pytest.approx([200, 200])
    assert contact_point_img([], bb, "mask_bottom_center", SIZE, 2)[0] == pytest.approx([200, 200])
    with pytest.raises(ValueError):
        contact_point_img(None, bb, "roof", SIZE, 2)


@pytest.mark.parametrize("bb,expected", [
    ([0, 100, 50, 200], True),               # 왼쪽 경계
    ([1800, 100, IMG_W - 1, 200], True),     # 오른쪽 경계
    ([100, 900, 300, IMG_H - 1], True),      # 아래 경계 (접점이 잘림)
    ([100, 0, 300, 200], False),             # 위쪽만 닿음 -> 접점과 무관
])
def test_truncated(bb, expected):
    assert contact_point_img(None, bb, "bbox_bottom_center", SIZE, 2)[1] is expected


def car_contacts(cam, center, size):
    """합성 차 -> 방식별 맵 접점 {mode: (x, y)}"""
    polys, bb = car_mask_poly(cam, center, size)
    pts = {m: contact_point_img(polys, bb, m, SIZE, 2)[0] for m in ("mask_bottom_center", "bbox_center")}
    return {
        "bbox_center": contact_map(pts["bbox_center"], cam["H"], 0.0),
        "mask_bottom": contact_map(pts["mask_bottom_center"], cam["H"], 0.0),
        "mask_bottom+0.9": contact_map(pts["mask_bottom_center"], cam["H"], 0.9),
    }


def test_sideways_car_bbox_center_lands_in_wrong_slot(cam):
    """옆면이 카메라를 향한 차(칸 깊이 2.5m): 높이 때문에 박스 중심은 뒤 칸으로 밀려나고,
    지면 접점은 맞는 칸에 찍힌다. (논문 ② 베이스라인이 틀리는 경우)"""
    slots = {"F": box(0, 12.5, 5, 15), "S": box(0, 15, 5, 17.5), "R": box(0, 17.5, 5, 20)}  # 앞/본/뒤 칸
    c = car_contacts(cam, (2.5, 16.25), (4.7, 1.8))
    assert nearest_slot(c["bbox_center"], slots, 0.3) == "R"
    assert nearest_slot(c["mask_bottom"], slots, 0.3) == "S"
    assert nearest_slot(c["mask_bottom+0.9"], slots, 0.3) == "S"
    assert c["mask_bottom+0.9"][1] == pytest.approx(16.25, abs=0.1)  # 차 중심에 거의 일치


@pytest.mark.parametrize("y", [12.5, 17.5])
def test_facing_car_offset_moves_contact_off_slot_edge(cam, y):
    """정면이 카메라를 향한 차: 마스크 아래 점은 칸 앞 경계에서 0.15m 안쪽에 붙는다 (H 오차에 취약).
    0.9m 오프셋은 경계에서 1m 이상 떨어뜨린다."""
    slots = slot_rows()
    c = car_contacts(cam, (1.25, y), (1.8, 4.7))
    front = y - 2.5
    assert c["mask_bottom"][1] - front == pytest.approx(0.15, abs=0.05)
    assert c["mask_bottom+0.9"][1] - front > 1.0
    assert nearest_slot(c["mask_bottom+0.9"], slots, 0.3) == nearest_slot(np.array([1.25, y]), slots, 0)


def test_lowest_points_per_column():
    # 아래변이 기운 사다리꼴: 열마다 가장 아래 픽셀이 아래변 위에 있어야 함
    from parking.contact import lowest_points_img
    pts = lowest_points_img([[[0, 0], [10, 0], [10, 20], [0, 10]]])
    assert len(pts) == 11
    assert np.allclose(pts[:, 1], 10 + pts[:, 0], atol=1)


def test_true_direction_and_roof_frac_point_inside_car():
    """합성 카메라 (맵 (0,-8,11)에서 +y를 35도 내려다봄): 진짜 시선 방향 = 카메라 -> 접점,
    지붕 원점 판정 점은 차 바닥 안 (옆면·정면 모두)."""
    from shapely.geometry import Point
    from parking.box3d import bottom_polygon, box_corners, camera_xy, plane_point, project
    from parking.contact import away_dir_map, roof_frac_map
    K = np.array([[936.0, 0, 960], [0, 936, 540], [0, 0, 1]])
    a = np.radians(35)
    R = np.array([[1, 0, 0], [0, -np.sin(a), -np.cos(a)], [0, np.cos(a), -np.sin(a)]])
    P = K @ np.column_stack([R, -R @ np.array([0, -8, 11.0])])
    H = np.linalg.inv(P[:, [0, 1, 3]])
    assert np.allclose(camera_xy(P), [0, -8], atol=1e-6)
    assert np.allclose(plane_point(P, project(P, np.array([[3.0, 12, 1.5]]))[0], 1.5), [3, 12], atol=1e-6)
    uv = project(P, np.array([[4.0, 12.0, 0]]))[0]
    d = away_dir_map(uv, H, camera_xy(P))
    assert np.allclose(d, np.array([4, 20]) / np.hypot(4, 20), atol=1e-5)
    for th in (np.radians(90), np.radians(0)):  # 정면(길이 = 시선) / 옆면이 카메라를 향한 차
        xy = np.array([3.0, 14.0])
        hull = project(P, box_corners(xy[None], np.array([th]), (1.8, 4.7, 1.5)))[0]
        p = roof_frac_map([hull.tolist()], H, P, 1.5, 0.75)
        assert bottom_polygon(xy, th, (1.8, 4.7, 1.5)).contains(Point(*p))
    # 키 큰 차 (박스 트럭, 높이 3m): 1.5m 가정이면 원점이 멀리 날아감 -> 깊이 상한 4.7m로 차 바닥 안
    xy, th, size = np.array([3.0, 14.0]), np.radians(90), (2.2, 6.5, 3.0)
    hull = project(P, box_corners(xy[None], np.array([th]), size))[0]
    assert not bottom_polygon(xy, th, size).contains(Point(*roof_frac_map([hull.tolist()], H, P, 1.5, 0.75)))
    assert bottom_polygon(xy, th, size).contains(Point(*roof_frac_map([hull.tolist()], H, P, 1.5, 0.75, 4.7)))
