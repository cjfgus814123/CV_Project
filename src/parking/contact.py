"""지면 접점 추출 (CLAUDE.md 5.4).

H는 바닥 평면 위의 점만 정확히 옮긴다. 그래서 차의 높이가 있는 점(박스 중심, 지붕)이 아니라
마스크가 바닥에 닿는 아래 경계에서 점 하나를 고른다.
"""
from __future__ import annotations

import cv2
import numpy as np

from parking.homography import transform_points

MODES = ("mask_bottom_center", "bbox_bottom_center", "bbox_center", "mask_lowest_mean")


def hull_xc_top_bottom(mask_polys_img: list, frac: float = 0.5, cx: float | None = None) -> tuple[float, float, float]:
    """마스크 볼록 껍질의 세로선 x와, 그 세로선이 껍질과 만나는 위·아래 y (영상 픽셀).
    x = 가로 중앙. frac != 0.5면 영상 가운데(cx)에 가까운 끝 + frac·(먼 끝 - 가까운 끝) (2026-12-03 시험)."""
    pts = np.concatenate([np.asarray(p, np.float32).reshape(-1, 2) for p in mask_polys_img])
    hull = cv2.convexHull(pts).reshape(-1, 2).astype(np.float64)
    lo_x, hi_x = hull[:, 0].min(), hull[:, 0].max()
    xc = (lo_x + hi_x) / 2
    if frac != 0.5 and cx is not None:
        inner, outer = (lo_x, hi_x) if abs(lo_x - cx) < abs(hi_x - cx) else (hi_x, lo_x)
        xc = inner + frac * (outer - inner)
    ys = []
    for p, q in zip(hull, np.roll(hull, -1, axis=0)):
        lo, hi = sorted((p[0], q[0]))
        if lo <= xc <= hi:
            ys.append(p[1] if hi == lo else p[1] + (q[1] - p[1]) * (xc - p[0]) / (q[0] - p[0]))
    return float(xc), float(min(ys)), float(max(ys))


def hull_bottom_center(mask_polys_img: list) -> np.ndarray:
    """마스크(다각형 목록)의 볼록 껍질에서, 가로 중앙 x의 가장 아래 y.

    볼록 껍질을 쓰는 이유: 가로등·나무가 마스크 아래쪽을 파고들거나 둘로 갈라도
    껍질이 그 홈을 메워, 접점이 홈 위로 튀어 뒤 칸에 찍히지 않는다.
    """
    xc, _, yb = hull_xc_top_bottom(mask_polys_img)
    return np.array([xc, yb], np.float32)


def roof_frac_map(mask_polys_img: list, H: np.ndarray, P: np.ndarray, roof_h: float, frac: float,
                  max_depth: float = float("inf"), lateral_frac: float = 0.5, cx: float | None = None) -> np.ndarray:
    """판정 점 (맵, 2026-12-03): 볼록 껍질과 세로선 x_c의 아래 교점(바닥 근점, 높이 0)과
    위 교점(먼 쪽 지붕 끝, 높이 roof_h)을 맵으로 옮겨 근점 + frac·(원점 - 근점).
    고정 거리(0.9m)·근사 방향 대신 차마다 보이는 차체 깊이와 카메라 시선 방향을 쓴다.
    깊이(|원점 - 근점|)는 max_depth로 자른다: 지붕이 roof_h보다 높은 차(박스 트럭)는 원점이 멀리 날아감.
    """
    from parking.box3d import plane_point
    xc, yt, yb = hull_xc_top_bottom(mask_polys_img, lateral_frac, cx)
    near = transform_points(np.float32([[xc, yb]]), H)[0]
    far = plane_point(P, (xc, yt), roof_h)
    d = far - near
    n = np.linalg.norm(d)
    if n > max_depth:
        d *= max_depth / n
    return (near + frac * d).astype(np.float32)


def lowest_points_img(mask_polys_img: list) -> np.ndarray:
    """마스크의 세로줄(열)마다 가장 아래 픽셀 (영상, (K,2) float32). Laptiev 외 (2026) 식 (14)."""
    pts = [np.asarray(p, np.float32).reshape(-1, 2) for p in mask_polys_img if len(p) > 2]
    x0, y0 = np.floor(np.concatenate(pts).min(0)).astype(int)
    x1, y1 = np.ceil(np.concatenate(pts).max(0)).astype(int)
    canvas = np.zeros((y1 - y0 + 1, x1 - x0 + 1), np.uint8)
    cv2.fillPoly(canvas, [np.round(p - [x0, y0]).astype(np.int32) for p in pts], 1)
    cols = np.flatnonzero(canvas.any(0))
    rows = canvas.shape[0] - 1 - np.argmax(canvas[::-1, cols], axis=0)
    return np.stack([cols + x0, rows + y0], 1).astype(np.float32)


def lowest_mean_map(mask_polys_img: list, H: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Laptiev 외 (2026) 식 (14)~(18): 열마다 가장 아래 픽셀을 모두 맵으로 옮겨 평균.
    반환 (평균점 (2,), 옮긴 점들 (K,2)), 맵 좌표."""
    pts_map = transform_points(lowest_points_img(mask_polys_img), H)
    return pts_map.mean(0).astype(np.float32), pts_map


def is_truncated(bbox_img, image_size: tuple[int, int], edge_margin_px: float) -> bool:
    """박스가 왼쪽·오른쪽·아래 경계에 닿으면 잘린 검출. 위쪽은 바닥 접점과 무관해서 제외."""
    x1, _, x2, y2 = bbox_img
    w, h = image_size
    return x1 <= edge_margin_px or x2 >= w - 1 - edge_margin_px or y2 >= h - 1 - edge_margin_px


def contact_point_img(mask_polys_img: list | None, bbox_img, mode: str,
                      image_size: tuple[int, int], edge_margin_px: float) -> tuple[np.ndarray, bool]:
    """검출 1개의 지면 접점(영상 픽셀, (2,) float32)과 truncated 여부.

    mode: mask_bottom_center | bbox_bottom_center | bbox_center | mask_lowest_mean.
    마스크가 없으면 마스크 모드 대신 bbox_bottom_center를 쓴다.
    mask_lowest_mean은 맵에서 평균을 내야 해서 여기서는 표시용 점(가장 아래 픽셀들의 영상 평균)만 준다
    (맵 좌표는 lowest_mean_map).
    """
    if mode not in MODES:
        raise ValueError(f"알 수 없는 contact mode: {mode}")
    x1, y1, x2, y2 = bbox_img
    if mode == "mask_bottom_center" and mask_polys_img:
        pt = hull_bottom_center(mask_polys_img)
    elif mode == "mask_lowest_mean" and mask_polys_img:
        pt = lowest_points_img(mask_polys_img).mean(0)
    elif mode == "bbox_center":
        pt = np.array([(x1 + x2) / 2, (y1 + y2) / 2], np.float32)
    else:
        pt = np.array([(x1 + x2) / 2, y2], np.float32)
    return pt, is_truncated(bbox_img, image_size, edge_margin_px)


def contact_map(pt_img: np.ndarray, H: np.ndarray, depth_offset_m: float = 0.0,
                cam_xy: np.ndarray | None = None) -> np.ndarray:
    """영상 접점 -> 맵 좌표 ((2,) float32), 맵에서 카메라 반대쪽으로 depth_offset_m만큼 민다 (depth: offset).

    마스크 아래 경계는 차 바닥 영역의 "카메라 쪽 끝"이라 칸 앞 경계에 붙는다.
    cam_xy(카메라 위치, H+K로 복원)가 있으면 방향 = 카메라 -> 접점 (진짜 시선), 없으면 영상 세로 5px 위 점으로 근사.
    """
    a = transform_points(np.asarray(pt_img, np.float32).reshape(1, 2), H)[0]
    return a if depth_offset_m == 0 else (a + away_dir_map(pt_img, H, cam_xy) * depth_offset_m).astype(np.float32)


def away_dir_map(pt_img: np.ndarray, H: np.ndarray, cam_xy: np.ndarray | None = None) -> np.ndarray:
    """영상 점 위치에서 카메라 반대 방향 (맵 좌표, 단위 벡터).

    cam_xy가 있으면 카메라 발밑 -> 그 점 (진짜 시선 방향, 2026-12-03 기본). 없으면 근사: 같은 세로줄 5px 위 점을
    함께 옮긴 방향 (영상 위 = 카메라에서 먼 쪽, 폰 기울기만큼 몇 도 어긋남).
    """
    p = np.asarray(pt_img, np.float32).reshape(2)
    if cam_xy is not None:
        v = transform_points(p.reshape(1, 2), H)[0] - np.asarray(cam_xy)
        return (v / np.linalg.norm(v)).astype(np.float32)
    a, b = transform_points(np.stack([p, p - [0, 5]]).astype(np.float32), H)
    return (b - a) / np.linalg.norm(b - a)
