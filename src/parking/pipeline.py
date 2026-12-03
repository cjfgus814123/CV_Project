"""clip 단위 전체 실행 (CLAUDE.md 5.2).

    python -m parking.pipeline --clip data/clips/lotA_cam3_mid
    python -m parking.pipeline --clip data/clips/lotA_cam3_mid --no-video     # CSV만 (빠름)

입력: detections.jsonl (없으면 먼저 검출), data/cams/<cam>/H.json, data/lots/<lot>/map.json
출력: outputs/<clip>/occupancy.csv (frame_idx,time_sec,slot_id,state — 시간 보정 후),
      outputs/<clip>/occupancy_raw.csv (시간 보정 전), outputs/<clip>/split_view.mp4
"""
from __future__ import annotations

import argparse
import csv
import json
import shutil
import subprocess
import time
from pathlib import Path

import cv2
import numpy as np
import shapely
from shapely.geometry import Point, Polygon

from parking.autoh import lot_polygon
from parking.contact import away_dir_map, contact_map, contact_point_img, lowest_mean_map, lowest_points_img, roof_frac_map
from parking.detect import cache_name, dedup, load_cache, run_detection
from parking.box3d import bottom_polygon, box_corners, camera_matrix, camera_xy, fit_box, project
from parking.slot_volume import visible_regions, volume_states
from parking.footprint import bottom_chain_img, footprint_from_det, footprint_states, slot_axes, slot_overlaps
from parking.homography import image_rect, map_polyline_to_img, map_to_bev_matrix, transform_points, visible_region_map
from parking.illegal import StopDetector
from parking.io import load_cam, load_clip_meta, load_config, load_map
from parking.occupancy import (ENCROACH, OCCUPIED, UNKNOWN, FREE, apply_visibility, nearest_slot, slot_visibility,
                               slots_from_map, temporal_smooth)
from parking.render import draw_frame_view, draw_legend, draw_map_view, split_view
from parking.track import Tracker


def process_frame(dets: list[dict], H: np.ndarray, slots: dict, cfg: dict,
                  image_size: tuple[int, int], P: np.ndarray | None = None,
                  regions: dict | None = None, area: Polygon | None = None) -> tuple[list[dict], dict[str, int]]:
    """검출 1프레임 -> (접점·배정 칸이 붙은 검출 목록, 칸 상태 {id: 0/1/2}). 가시성·시간 보정 전.

    footprint.enabled면 차 바닥 영역 겹침으로 판정 (2차), 아니면 접점이 든 칸 (1차).
    footprint.method: rect (보이는 바닥 경계 + 칸 방향 사각형) | box3d (3D 박스 맞추기, P = 투영 행렬 필요)
      | rect_and_box3d (점유는 rect, 침범은 rect와 box3d가 둘 다 침범인 칸만).
    area가 있으면 접점(맵)이 그 밖인 검출은 버린다 (주차장 뒤 도로·다른 주차장의 차).
    regions가 있으면 (slot_volume.enabled, 비교용) 칸 상태는 칸 3D 상자의 안 가려진 부분이 마스크로 덮인 비율로 정한다.
    """
    c, o, fcfg = cfg["contact"], cfg["occupancy"], cfg["footprint"]
    q = cfg.get("quality", {"enabled": False})
    out, states, overlaps, overlaps_b, poor, sids, nears = [], dict.fromkeys(slots, FREE), [], [], set(), [], []
    cxy = camera_xy(P) if P is not None else None  # 진짜 시선 방향용 카메라 위치 (없으면 근사 방향)
    roof = c.get("depth", "offset") == "roof_frac" and P is not None
    for d in dedup(dets, cfg["model"]["dedup_ios"]):
        pt_img, trunc = contact_point_img(d["mask_polys_img"], d["bbox_img"], c["mode"], image_size, c["edge_margin_px"])
        if c["mode"] == "mask_lowest_mean" and d["mask_polys_img"]:  # Laptiev 외 (2026)
            pt_map, pts_map = lowest_mean_map(d["mask_polys_img"], H)
            pt_map = (pt_map + away_dir_map(pt_img, H, cxy) * c["depth_offset_m"]).astype(np.float32)
        elif roof and c["mode"] == "mask_bottom_center" and d["mask_polys_img"]:  # 근점~지붕 원점의 depth_frac 지점
            pt_map, pts_map = roof_frac_map(d["mask_polys_img"], H, P, {int(k): v for k, v in (c.get("class_roof_height_m") or {}).items()}.get(d["cls"], c["roof_height_m"]), c["depth_frac"], c["max_depth_m"],
                                         c.get("lateral_frac", 0.5), image_size[0] / 2), None
            pa = c.get("push_axis", "sight")  # 2026-12-03 시험: 시선 방향 밀기의 폭(u) 성분이 옆 칸으로 넘기는 문제
            if pa != "sight":
                near = transform_points(np.float32([pt_img]), H)[0]
                orient = slots[nearest_slot(pt_map, slots, float("inf"))]
                u, v = slot_axes(orient)
                if pa == "length":  # 칸 길이(v) 방향 성분만 밀기, 폭 위치는 근점 그대로
                    pt_map = (near + float((pt_map - near) @ v) * v).astype(np.float32)
                elif pa in ("corner", "corner_guard"):  # 출발점 = 아래 사슬 중 카메라에 가장 가까운 점, 밀기는 같은 벡터
                    chain = transform_points(bottom_chain_img(d["mask_polys_img"]).astype(np.float32), H).astype(float)
                    a = pt_map - near
                    a = a / max(float(np.linalg.norm(a)), 1e-9)
                    start = chain[np.argmin(chain @ a)]
                    if pa == "corner_guard" and abs(float(a @ u)) < 0.25:  # 정면 시점: 폭 위치는 가로 중앙 유지 (흰 박스와 같은 규칙)
                        start = near + float((start - near) @ v) * v
                    pt_map = (start + (pt_map - near)).astype(np.float32)
                elif pa == "box_u":  # 폭 위치 = 흰 박스 중심 (안 가려진 카메라 쪽 모서리 기준), 길이 위치 = 판정 점
                    cb = np.asarray(footprint_from_det(d["mask_polys_img"], H, away_dir_map(pt_img, H, cxy), orient,
                                                       cfg["geometry"]["car_size_m"]).centroid.coords[0])
                    pt_map = (pt_map + float((cb - pt_map) @ u) * u).astype(np.float32)
        else:
            pt_map, pts_map = contact_map(pt_img, H, c["depth_offset_m"], cxy), None
        if area is not None and not area.contains(Point(*np.asarray(pt_map, float).ravel()[:2])):
            continue
        sid = nearest_slot(pt_map, slots, o["boundary_tol_m"])
        det = {**d, "contact_img": pt_img, "contact_map": pt_map, "slot": sid, "truncated": trunc}
        if q["enabled"] and sid is not None and pts_map is not None:  # 식 (21): 칸 안 접점 비율 < r_min = 잘못 주차
            r = np.mean([slots[sid].covers(Point(*p)) for p in pts_map.astype(float)])
            if r < q["r_min"]:
                poor.add(sid)
        if fcfg["enabled"] and d["mask_polys_img"]:
            orient = slots[nearest_slot(pt_map, slots, float("inf"))]  # 차 방향 = 가장 가까운 칸 방향
            fp = footprint_from_det(d["mask_polys_img"], H, away_dir_map(pt_img, H, cxy), orient, cfg["geometry"]["car_size_m"],
                                    None if sid else (fcfg["crosswise_min_m"], fcfg["crosswise_ratio"]),
                                    (P, c["roof_height_m"], c["max_depth_m"], fcfg["anchor"])
                                    if fcfg.get("anchor", "bottom") != "bottom" and P is not None else None)
            fp_rect = fp
            if fcfg.get("method", "rect") in ("box3d", "rect_and_box3d"):  # 사각형 중심에서 시작해 3D 박스를 맞춘다
                b = cfg["box3d"]
                v = slot_axes(orient)[1]
                xy, th, det["box_iou"] = fit_box(d["mask_polys_img"], P, np.asarray(fp.centroid.coords[0]),
                                                 float(np.arctan2(v[1], v[0])), tuple(b["size_m"]),
                                                 [x for x in b["angles_deg"] if sid is None or abs(x) <= 45],  # 가로 = 통로 차만
                                                 b["rotate_gain"])
                if det["box_iou"] >= b["min_iou"]:  # 잘 안 맞으면 (먼 차, 가려진 차) 사각형 그대로
                    fp = bottom_polygon(xy, th, tuple(b["size_m"]))
                    det["box3d_img"] = project(P, box_corners(np.asarray(xy, float)[None], np.array([th]),
                                                              tuple(b["size_m"]))[0])  # (8,2) 그리기용
                    det["box3d_map"] = np.float32(fp.exterior.coords[:4])
            if fcfg.get("method") == "rect_and_box3d":  # 점유 = 사각형, 침범 = 사각형·3D 박스 둘 다
                overlaps_b.append(slot_overlaps(fp, slots))
                fp = fp_rect
            det["footprint_map"] = np.float32(fp.exterior.coords[:-1])
            if fcfg.get("method") == "lowest":  # 칸 겹침 = 마스크 하단 라인(열마다 가장 아래 픽셀) 중 칸 안 비율 (2026-12-03 시험)
                lp = transform_points(lowest_points_img(d["mask_polys_img"]), H).astype(float)
                overlaps.append({k: r for k, pg in slots.items()
                                 if (r := float(shapely.contains_xy(pg, lp[:, 0], lp[:, 1]).mean())) > 0})
            else:
                overlaps.append(slot_overlaps(fp, slots))
            sids.append(sid)
            ns = fcfg.get("near_slot")
            if ns == "end_point":  # 흰 박스 대신 점 하나: 아래 경계 카메라 쪽 끝 + 차 폭 절반 (폭 방향만, 깊이는 판정 점) (2026-12-03 시험)
                u = slot_axes(orient)[0]
                p2 = pt_map + float((np.asarray(fp_rect.centroid.coords[0]) - pt_map) @ u) * u
                nears.append(nearest_slot(np.float32(p2), slots, o["boundary_tol_m"]))
            else:
                nears.append(nearest_slot(transform_points(np.float32([pt_img]), H)[0], slots, o["boundary_tol_m"])
                             if ns else None)  # 마스크 최하단(밀지 않은 바닥 접점)의 칸
        elif sid is not None:
            overlaps.append({sid: 1.0})
        out.append(det)
    if regions is not None:
        return out, volume_states([d["mask_polys_img"] for d in out], regions, cfg["slot_volume"]["tau"])[0]
    if fcfg["enabled"]:
        mode = fcfg.get("occupy_mode", "box")
        if mode == "contact_adjacent":  # 사각형이 겹친 칸은 접점 칸과 같은 줄 바로 옆 칸만 인정
            overlaps = [{k: r for k, r in ov.items() if s is None or k == s or adjacent(k, s, slots)}
                        for ov, s in zip(overlaps, sids)]
        st = footprint_states(overlaps, slots, fcfg["tau_occupy"], fcfg["tau_straddle"])
        if fcfg.get("method") == "rect_and_box3d":
            sb = footprint_states(overlaps_b, slots, fcfg["tau_occupy"], fcfg["tau_straddle"])
            st = {k: OCCUPIED if v == ENCROACH and sb[k] != ENCROACH else v for k, v in st.items()}
        if mode in ("contact", "contact_adjacent"):  # 접점이 든 칸은 사각형이 밀려도 항상 점유
            for s in sids:
                if s is not None and st[s] == FREE:
                    st[s] = OCCUPIED
            for s, n in zip(sids, nears):  # footprint.near_slot: 바닥 접점 칸도 점유 (판정 점 칸과 같은 줄 맞닿은 칸만)
                if s is not None and n is not None and adjacent(n, s, slots) and st[n] == FREE:
                    st[n] = OCCUPIED
        if not fcfg.get("report_encroach", True):  # 침범(2)은 출력하지 않고 점유(1)로 (2026-12-03 사용자 결정)
            st = {k: OCCUPIED if v == ENCROACH else v for k, v in st.items()}
        return out, st
    for ov in overlaps:
        states.update(dict.fromkeys(ov, OCCUPIED))
    states.update(dict.fromkeys(poor, ENCROACH))
    return out, states


def bottom_on_occluder(mask_polys_img: list, occ_mask: np.ndarray, px: int) -> float:
    """마스크 아래 경계(볼록 껍질 아래 사슬)를 따라 찍은 점 중 고정 물체 마스크에서 px 안에 있는 비율.
    높으면 아래 경계가 바닥이 아니라 나무 등에 가려 잘린 선 (지붕 조각)."""
    ch = bottom_chain_img(mask_polys_img)
    pts = np.vstack([np.linspace(a, b, max(2, int(np.hypot(*(b - a)) // 2))) for a, b in zip(ch[:-1], ch[1:])]) if len(ch) > 1 else ch
    near = cv2.dilate(occ_mask, np.ones((2 * px + 1, 2 * px + 1), np.uint8)) > 0
    x = np.clip(pts[:, 0].astype(int), 0, occ_mask.shape[1] - 1); y = np.clip(pts[:, 1].astype(int), 0, occ_mask.shape[0] - 1)
    return float(near[y, x].mean())


def illegal_zone(d: dict, zones: dict[str, Polygon], slots: dict, P: np.ndarray | None, cfg: dict,
                 occ_mask: np.ndarray | None = None) -> str | None:
    """불법주차 판정용 구역 (2026-12-03). 차 바닥 사각형이 구역과 zone_overlap 이상 겹치고,
    표준 3D 상자가 마스크와 full_car_iou 이상 맞을 때(= 차 일부 조각이 아니라 차 전체가 보임)만 그 구역.
    사각형이 없으면 (footprint.enabled: false) 예전처럼 접점이 든 구역.
    """
    ic = cfg["illegal"]
    if "footprint_map" not in d or P is None:
        pt = Point(*np.asarray(d["contact_map"], float).ravel()[:2])
        return next((k for k, z in zones.items() if z.contains(pt)), None)
    fp = Polygon(d["footprint_map"])
    ov = {k: fp.intersection(z).area / fp.area for k, z in zones.items()}
    k = max(ov, key=ov.get)
    if ov[k] < ic["zone_overlap"]:
        return None
    if ic.get("full_car_check", "box3d") == "occluder":  # 2026-12-04 시험: 3D 상자 대신 아래 경계가 나무 등에 닿았는지
        return k if occ_mask is None or bottom_on_occluder(d["mask_polys_img"], occ_mask, ic["occluder_px"]) < ic["occluder_frac"] else None
    b = cfg["box3d"]
    v = slot_axes(slots[nearest_slot(d["contact_map"], slots, float("inf"))])[1]
    _, _, d["car_iou"] = fit_box(d["mask_polys_img"], P, np.asarray(fp.centroid.coords[0]), float(np.arctan2(v[1], v[0])),
                                 tuple(b["size_m"]), [x for x in b["angles_deg"] if d["slot"] is None or abs(x) <= 45],
                                 b["rotate_gain"])
    return k if d["car_iou"] >= ic["full_car_iou"] else None


def adjacent(a: str, b: str, slots: dict) -> bool:
    """같은 줄(칸 id 첫 글자)에서 맞닿은 칸. ponytail: id 첫 글자 = 줄 가정 (lotA), 다른 lot은 map의 row로 바꿀 것."""
    return a[0] == b[0] and slots[a].distance(slots[b]) < 0.05


def slot_occlusion(slots: dict, H, occ_mask: np.ndarray) -> dict[str, float]:
    """칸 바닥(영상)이 고정 물체 마스크(나무·기둥 등, 분할 모델로 만든 occluder.png)에 덮인 비율.
    바닥 픽셀에 보이는 물체는 반드시 카메라와 바닥 사이에 있으므로 뒤쪽 배경 나무는 세지 않는다."""
    Hi = np.linalg.inv(np.asarray(H, float))
    out = {}
    for k, pg in slots.items():
        poly = transform_points(np.float32(pg.exterior.coords[:-1]), Hi).astype(np.int32)
        m = np.zeros_like(occ_mask)
        cv2.fillPoly(m, [poly], 255)
        n = int((m > 0).sum())
        out[k] = float(((m > 0) & (occ_mask > 0)).sum() / n) if n else 0.0
    return out


def run(clip: Path, cfg: dict, out_root: Path, data: Path, video: bool, out_dir: Path | None = None,
        verbose: bool = True) -> Path:
    """out_dir: 결과 위치 (기본 outputs/<clip>). 검출 캐시는 outputs/<clip>/detections[_<fps>fps].jsonl (sampling.fps)."""
    meta = load_clip_meta(clip)
    fps_s = cfg["sampling"]["fps"]
    cache = out_root / clip.name / cache_name(fps_s)
    out_dir = Path(out_dir) if out_dir else out_root / clip.name
    out_dir.mkdir(parents=True, exist_ok=True)
    if not cache.exists():
        run_detection(clip / "video.mp4", cfg, cache, meta.get("valid_sec"))
    recs = load_cache(cache)
    # 캐시 검출 중 기준 미만은 버림: 클래스별 model.class_conf가 있으면 그것, 없으면 model.conf (캐시 기준보다 높일 때만 효과)
    cc = {int(k): v for k, v in (cfg["model"].get("class_conf") or {}).items()}
    recs = [{**r, "dets": [d for d in r["dets"] if d["conf"] >= cc.get(d["cls"], cfg["model"]["conf"])]} for r in recs]
    cam, m = load_cam(data / "cams" / meta["cam"]), load_map(data / "lots" / meta["lot"])
    H, image_size = cam["H"], tuple(cam["image_size"])
    slots = slots_from_map(m)
    la = cfg.get("lot_area", {"enabled": False})
    area = lot_polygon(m, la["buffer_m"]) if la["enabled"] else None
    P = regions = None
    sv = cfg.get("slot_volume", {"enabled": False})
    if Path(cfg["box3d"]["intrinsics"]).exists():  # 카메라 P = H + 렌즈 K: 시선 방향, 판정 점(지붕 원점), 3D 상자
        K = np.array(json.load(open(cfg["box3d"]["intrinsics"]))["K"])
        P = camera_matrix(H, K)
    if sv["enabled"]:
        regions = visible_regions(slots, P, sv["height_m"])
    o = cfg["occupancy"]
    smooth_n = max(1, round(o["smooth_sec"] * fps_s))

    # 가시 영역 (cam마다 고정): ROI가 있으면 ROI, 없으면 영상 네 모서리
    region = np.float64(cam["ground_roi_img"]) if cam.get("ground_roi_img") else image_rect(image_size)
    xs = np.array([p for s in m["slots"] for p in s["polygon"]])
    vis = slot_visibility(slots, visible_region_map(H, region, (*(xs.min(0) - 50), *(xs.max(0) + 50))))
    oc = cfg.get("occlusion", {"enabled": False})
    occ_ratio, occ_mask = {}, None
    if (data / "cams" / meta["cam"] / oc.get("mask", "occluder.png")).exists():
        occ_mask = cv2.imread(str(data / "cams" / meta["cam"] / oc.get("mask", "occluder.png")), cv2.IMREAD_GRAYSCALE)
    if oc["enabled"] and occ_mask is not None:
        occ_ratio = slot_occlusion(slots, H, occ_mask)
    hidden = {k for k, r in occ_ratio.items() if r >= oc.get("tau", 1.0)}
    uncertain = {k for k, v in vis.items() if o["vis_unknown"] <= v < o["vis_judge"]} | hidden
    n_unknown = sum(v < o["vis_unknown"] for v in vis.values())
    if verbose:
        print(f"칸 {len(slots)}개: 판정 {len(slots) - n_unknown - len(uncertain)}, 불확실 {len(uncertain)}, "
              f"판단불가 {n_unknown} (커버리지 {1 - n_unknown / len(slots):.0%})")

    zones = {z["id"]: Polygon(z["polygon"]) for z in m.get("aisles", []) + m.get("no_parking", [])}
    ic = cfg["illegal"]
    tracker = Tracker(cfg, image_size, fps_s) if ic["enabled"] and zones else None
    stops = StopDetector(zones, ic["v_stop_mps"], ic["t_stop_sec"], ic["window_sec"]) if tracker else None

    writer = None
    if video:
        bev = cv2.imread(str(data / "lots" / meta["lot"] / m["bev_image"]))
        M = map_to_bev_matrix(m["bev_px_per_m"], m["bev_origin_m"])
        Hinv = np.linalg.inv(np.asarray(H, float))
        occ_contours = [cv2.approxPolyDP(c, 2, True) for c in cv2.findContours(occ_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)[0]
                        if cv2.contourArea(c) > 500] if occ_mask is not None else []
        ref = (image_size[0] / 2, image_size[1] - 1)
        slots_img = {s["id"]: map_polyline_to_img(s["polygon"], H, ref, closed=True) for s in m["slots"]}
        slots_bev = {s["id"]: [transform_points(np.float32(s["polygon"]), M)] for s in m["slots"]}
        zones_bev = [transform_points(np.float32(z.exterior.coords[:-1]), M) for z in zones.values()]
        cap, i_read = cv2.VideoCapture(str(clip / "video.mp4")), -1
        src_fps = cap.get(cv2.CAP_PROP_FPS)
        full_fps = cfg["render"].get("full_fps", False)
        step = max(1, round(src_fps / fps_s))

    history, n_cars, t0 = [], [], time.time()
    with open(out_dir / "occupancy.csv", "w", newline="") as f, open(out_dir / "occupancy_raw.csv", "w", newline="") as fr:
        w, wr = csv.writer(f), csv.writer(fr)
        w.writerow(["frame_idx", "time_sec", "slot_id", "state"])
        wr.writerow(["frame_idx", "time_sec", "slot_id", "state"])
        for n, rec in enumerate(recs):
            dets, raw = process_frame(rec["dets"], H, slots, cfg, image_size, P, regions, area)
            raw = apply_visibility(raw, vis, o["vis_unknown"])
            raw = {k: UNKNOWN if k in hidden and v == FREE else v for k, v in raw.items()}  # 고정 물체에 가린 칸: 차가 안 보여도 빈칸이라 하지 않음
            if tracker:  # 3차: 추적 + 구역 안 정지 시간
                for d, tid in zip(dets, tracker.update(dets)):
                    d["track_id"] = tid
                now = stops.update(rec["time_sec"], [(d["track_id"], d["contact_map"], illegal_zone(d, zones, slots, P, cfg, occ_mask))
                                                     for d in dets if d["track_id"] is not None])
                for d in dets:
                    d["illegal"] = d["track_id"] in now
            history.append(raw)
            states = temporal_smooth(history, smooth_n)
            n_cars.append(len(dets))
            cars = int(np.median(n_cars[-smooth_n:]))  # 화면 표시용 (검출이 잡혔다 놓쳤다 하는 깜빡임 제거)
            for sid in slots:
                w.writerow([rec["frame_idx"], rec["time_sec"], sid, states[sid]])
                wr.writerow([rec["frame_idx"], rec["time_sec"], sid, raw[sid]])
            if not video:
                continue
            # full_fps: 다음 검출 프레임 전까지 원본 프레임마다 이 결과를 덧그린다 (오른쪽 지도는 한 번만 그림)
            last = recs[n + 1]["frame_idx"] if full_fps and n + 1 < len(recs) else rec["frame_idx"] + (step if full_fps else 1)
            judged = [s for s in slots if states[s] != UNKNOWN]
            n_free = sum(states[s] == FREE for s in judged)
            contacts_bev = transform_points(np.float32([d["contact_map"] for d in dets]).reshape(-1, 2), M) if dets else []
            fps_bev = [transform_points(d["footprint_map"], M) for d in dets if "footprint_map" in d]
            boxes_bev = [transform_points(d["box3d_map"], M) for d in dets if "box3d_map" in d]
            for d in dets:  # 판정 점(맵)을 H^-1로 영상 바닥에 되돌림
                d["decision_img"] = transform_points(np.float32([np.asarray(d["contact_map"], float).ravel()[:2]]), Hinv)[0]
            right = draw_map_view(bev, slots_bev, states, contacts_bev, uncertain, fps_bev, zones_bev,
                                  [bool(d.get("illegal")) for d in dets], [d.get("track_id") for d in dets], boxes_bev)
            for i in range(rec["frame_idx"], last):
                while i_read < i:  # 순서대로 세며 읽기 (seek 금지)
                    ok = cap.grab()
                    i_read += 1
                ok, frame = cap.retrieve()
                if not ok:
                    break
                header = (f"{clip.name}  t={i / src_fps:6.1f}s  free {n_free} / {len(judged)}  "
                          f"(unknown {len(slots) - len(judged)})  cars {cars}"
                          + (f"  illegal {sum(d.get('illegal', False) for d in dets)}" if tracker else ""))
                img = split_view(draw_legend(draw_frame_view(frame, dets, slots_img, states, uncertain, occ_contours)), right, header,
                                 cfg["render"]["height"])
                if writer is None:
                    writer = cv2.VideoWriter(str(out_dir / "split_view.mp4"), cv2.VideoWriter_fourcc(*"mp4v"),
                                             src_fps if full_fps else cfg["render"]["video_fps"], (img.shape[1], img.shape[0]))
                writer.write(img)
            if n % 200 == 0:
                print(f"  {n}/{len(recs)} ({time.time() - t0:.0f}s)")
    if writer is not None:
        writer.release()
        if shutil.which("ffmpeg"):  # mp4v -> H.264 (약 1/5~1/10 크기, 어디서나 재생)
            src = out_dir / "split_view.mp4"
            tmp = out_dir / "split_view_h264.mp4"
            r = subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-i", str(src), "-c:v", "libx264", "-crf", "23",
                                "-preset", "fast", "-pix_fmt", "yuv420p", str(tmp)])
            if r.returncode == 0:
                tmp.replace(src)
    if stops:
        events = stops.finish()
        with open(out_dir / "events.csv", "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["event_id", "clip_id", "type", "zone_id", "start_sec", "end_sec", "detect_sec", "track_id"])
            for e in events:
                w.writerow([e["event_id"], clip.name, "aisle_parking", e["zone_id"], e["start_sec"], e["end_sec"],
                            e["detect_sec"], e["track_id"]])
        if verbose:
            print(f"불법주차 이벤트 {len(events)}개 -> {out_dir}/events.csv")
    if verbose:
        print(f"완료 {len(recs)}프레임, {time.time() - t0:.0f}s -> {out_dir}/occupancy.csv"
              + (", split_view.mp4" if video else ""))
    return out_dir


def main() -> None:
    ap = argparse.ArgumentParser(description="clip 1개 전체 실행 -> 칸 상태 CSV + Split-View 영상")
    ap.add_argument("--clip", required=True, help="data/clips/<clip_id>")
    ap.add_argument("--config", default="configs/default.yaml")
    ap.add_argument("--out", default="outputs")
    ap.add_argument("--data", default="data")
    ap.add_argument("--no-video", action="store_true", help="CSV만 만든다")
    ap.add_argument("--fps", type=float, default=None, help="검출 fps (기본 configs의 sampling.fps). 2·10·30 권장")
    a = ap.parse_args()
    cfg = load_config(a.config)
    if a.fps:
        cfg["sampling"]["fps"] = a.fps
    run(Path(a.clip), cfg, Path(a.out), Path(a.data), not a.no_video)


if __name__ == "__main__":
    main()
