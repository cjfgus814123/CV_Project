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
import math
import shutil
import subprocess
import time
from pathlib import Path

import cv2
import numpy as np
from shapely.geometry import Point, Polygon

from parking.autoh import lot_polygon
from parking.contact import away_dir_map, contact_map, contact_point_img, lowest_mean_map, roof_frac_map
from parking.detect import cache_name, dedup, load_cache, run_detection
from parking.box3d import bottom_polygon, box_corners, camera_matrix, camera_xy, fit_box, project
from parking.slot_volume import visible_regions, volume_states
from parking.footprint import footprint_from_det, footprint_states, slot_axes, slot_overlaps
from parking.homography import image_rect, map_polyline_to_img, map_to_bev_matrix, transform_points, visible_region_map
from parking.illegal import StopDetector
from parking.io import load_cam, load_clip_meta, load_config, load_map
from parking.occupancy import (ENCROACH, OCCUPIED, UNKNOWN, FREE, apply_visibility, nearest_slot, slot_visibility,
                               slots_from_map, temporal_smooth)
from parking.render import draw_frame_view, draw_legend, draw_map_view, split_view
from parking.track import Tracker


def process_frame(dets: list[dict], H: np.ndarray, slots: dict, cfg: dict,
                  image_size: tuple[int, int], P: np.ndarray | None = None,
                  regions: dict | None = None, area: Polygon | None = None,
                  rows: dict[str, str] | None = None) -> tuple[list[dict], dict[str, int]]:
    """검출 1프레임 -> (판정 점·배정 칸이 붙은 검출 목록, 칸 상태 {id: 0/1/2}). 가시성·시간 보정 전.

    판정 점: contact.depth roof_frac (기본, P 필요) = 바닥 근점 + depth_frac·(지붕 원점 - 근점) | offset = 시선 방향 depth_offset_m.
    footprint.enabled (기본)면 판정 점 칸 + 차 바닥 사각형이 tau_occupy 이상 겹친 같은 줄 옆 칸을 점유 (2차),
    아니면 판정 점이 든 칸만 (1차만, 비교용). footprint.method: rect (기본) | box3d (비교용, 3D 박스 밑면, P 필요).
    area가 있으면 판정 점(맵)이 그 밖인 검출은 버린다 (주차장 뒤 도로·다른 주차장의 차).
    비교용: contact.mode mask_lowest_mean + quality (Laptiev 외), regions (slot_volume, Masmoudi 외).
    """
    c, o, fcfg = cfg["contact"], cfg["occupancy"], cfg["footprint"]
    q = cfg.get("quality", {"enabled": False})
    out, states, overlaps, poor, sids = [], dict.fromkeys(slots, FREE), [], set(), []
    cxy = camera_xy(P) if P is not None else None  # 진짜 시선 방향용 카메라 위치 (없으면 근사 방향)
    roof = c.get("depth", "offset") == "roof_frac" and P is not None
    roof_h = {int(k): v for k, v in (c.get("class_roof_height_m") or {}).items()}
    for d in dedup(dets, cfg["model"]["dedup_ios"]):
        pt_img, trunc = contact_point_img(d["mask_polys_img"], d["bbox_img"], c["mode"], image_size, c["edge_margin_px"])
        pts_map = None
        if c["mode"] == "mask_lowest_mean" and d["mask_polys_img"]:  # Laptiev 외 (2026)
            pt_map, pts_map = lowest_mean_map(d["mask_polys_img"], H)
            pt_map = (pt_map + away_dir_map(pt_img, H, cxy) * c["depth_offset_m"]).astype(np.float32)
        elif roof and c["mode"] == "mask_bottom_center" and d["mask_polys_img"]:  # 근점~지붕 원점의 depth_frac 지점
            pt_map = roof_frac_map(d["mask_polys_img"], H, P, roof_h.get(d["cls"], c["roof_height_m"]),
                                   c["depth_frac"], c["max_depth_m"])
        else:
            pt_map = contact_map(pt_img, H, c["depth_offset_m"], cxy)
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
                                    None if sid else (fcfg["crosswise_min_m"], fcfg["crosswise_ratio"]))
            if fcfg.get("method", "rect") == "box3d":  # 비교용: 사각형 중심에서 시작해 3D 박스를 맞춘다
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
            det["footprint_map"] = np.float32(fp.exterior.coords[:-1])
            overlaps.append(slot_overlaps(fp, slots))
            sids.append(sid)
        else:
            overlaps.append({sid: 1.0} if sid is not None else {})
            sids.append(sid)
        out.append(det)
    if regions is not None:
        return out, volume_states([d["mask_polys_img"] for d in out], regions, cfg["slot_volume"]["tau"])[0]
    if fcfg["enabled"]:
        # 사각형이 겹친 칸은 판정 점 칸과 같은 줄 바로 옆 칸만 인정 (앞차에 가려 사각형이 밀려도 엉뚱한 칸을 막지 않게)
        overlaps = [{k: r for k, r in ov.items() if s is None or k == s or adjacent(k, s, slots, rows)}
                    for ov, s in zip(overlaps, sids)]
        for d, ov in zip(out, overlaps):  # 판정 근거 보기용 (live 웹 화면). 판정에는 안 씀
            d["overlap"] = ov
        st = footprint_states(overlaps, slots, fcfg["tau_occupy"], fcfg["tau_straddle"])
        for s in sids:  # 판정 점이 든 칸은 사각형이 밀려도 항상 점유
            if s is not None and st[s] == FREE:
                st[s] = OCCUPIED
        if not fcfg.get("report_encroach", True):  # 침범(2)은 출력하지 않고 점유(1)로 (2026-12-03 사용자 결정)
            st = {k: OCCUPIED if v == ENCROACH else v for k, v in st.items()}
        return out, st
    for ov in overlaps:
        states.update(dict.fromkeys(ov, OCCUPIED))
    states.update(dict.fromkeys(poor, ENCROACH))
    return out, states


def illegal_zone(d: dict, zones: dict[str, Polygon], slots: dict, P: np.ndarray | None, cfg: dict) -> str | None:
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
    b = cfg["box3d"]
    v = slot_axes(slots[nearest_slot(d["contact_map"], slots, float("inf"))])[1]
    _, _, d["car_iou"] = fit_box(d["mask_polys_img"], P, np.asarray(fp.centroid.coords[0]), float(np.arctan2(v[1], v[0])),
                                 tuple(b["size_m"]), [x for x in b["angles_deg"] if d["slot"] is None or abs(x) <= 45],
                                 b["rotate_gain"])
    return k if d["car_iou"] >= ic["full_car_iou"] else None


def adjacent(a: str, b: str, slots: dict, rows: dict[str, str] | None = None) -> bool:
    """같은 줄에서 맞닿은 칸. 예전 지도에 row가 없으면 칸 ID 첫 글자를 사용한다."""
    rows = rows or {}
    return rows.get(a, a[:1]) == rows.get(b, b[:1]) and slots[a].distance(slots[b]) < 0.05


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


def load_projection(cfg: dict, H: np.ndarray) -> np.ndarray | None:
    path = Path(cfg["box3d"]["intrinsics"])
    if path.is_file():
        with path.open() as f:
            return camera_matrix(H, np.array(json.load(f)["K"]))
    if cfg.get("slot_volume", {}).get("enabled") or (
        cfg["footprint"]["enabled"] and cfg["footprint"].get("method") == "box3d"
    ):
        raise ValueError(f"3D 판정에 필요한 카메라 보정 파일이 없음: {path}")
    return None


def run(clip: Path, cfg: dict, out_root: Path, data: Path, video: bool, out_dir: Path | None = None,
        verbose: bool = True) -> Path:
    """out_dir: 결과 위치 (기본 outputs/<clip>). 검출 캐시는 outputs/<clip>/detections[_<fps>fps].jsonl (sampling.fps)."""
    meta = load_clip_meta(clip)
    fps_s = cfg["sampling"]["fps"]
    if not math.isfinite(fps_s) or fps_s <= 0:
        raise ValueError("sampling.fps는 양수여야 함")
    cache = out_root / clip.name / cache_name(fps_s)
    out_dir = Path(out_dir) if out_dir else out_root / clip.name
    cam, m = load_cam(data / "cams" / meta["cam"]), load_map(data / "lots" / meta["lot"])
    H, image_size = cam["H"], tuple(cam["image_size"])
    slots = slots_from_map(m)
    if not slots:
        raise ValueError(f"지도에 주차 칸이 없음: {meta['lot']}")
    P = load_projection(cfg, H)
    out_dir.mkdir(parents=True, exist_ok=True)
    if not cache.exists():
        run_detection(clip / "video.mp4", cfg, cache, meta.get("valid_sec"))
    recs = load_cache(cache)
    if not recs:
        raise ValueError(f"검출 캐시에 프레임이 없음: {cache}")
    # 캐시 검출 중 기준 미만은 버림: 클래스별 model.class_conf가 있으면 그것, 없으면 model.conf (캐시 기준보다 높일 때만 효과)
    cc = {int(k): v for k, v in (cfg["model"].get("class_conf") or {}).items()}
    recs = [{**r, "dets": [d for d in r["dets"] if d["conf"] >= cc.get(d["cls"], cfg["model"]["conf"])]} for r in recs]
    rows = {s["id"]: s["row"] for s in m["slots"] if s.get("row")}
    la = cfg.get("lot_area", {"enabled": False})
    area = lot_polygon(m, la["buffer_m"]) if la["enabled"] else None
    regions = None
    sv = cfg.get("slot_volume", {"enabled": False})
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
    uncertain = {k for k, v in vis.items() if v >= o["vis_unknown"] and (v < o["vis_judge"] or k in hidden)}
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
        if bev is None:
            raise ValueError(f"탑뷰 이미지를 열 수 없음: {m['bev_image']}")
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
        if not cap.isOpened() or not math.isfinite(src_fps) or src_fps <= 0:
            cap.release()
            raise ValueError(f"출력용 원본 영상 또는 FPS를 읽을 수 없음: {clip / 'video.mp4'}")
        full_fps = cfg["render"].get("full_fps", False)
        step = max(1, round(src_fps / fps_s))

    history, n_cars, t0 = [], [], time.time()
    with open(out_dir / "occupancy.csv", "w", newline="") as f, open(out_dir / "occupancy_raw.csv", "w", newline="") as fr:
        w, wr = csv.writer(f), csv.writer(fr)
        w.writerow(["frame_idx", "time_sec", "slot_id", "state"])
        wr.writerow(["frame_idx", "time_sec", "slot_id", "state"])
        for n, rec in enumerate(recs):
            dets, raw = process_frame(rec["dets"], H, slots, cfg, image_size, P, regions, area, rows)
            raw = apply_visibility(raw, vis, o["vis_unknown"])
            raw = {k: UNKNOWN if k in hidden and v == FREE else v for k, v in raw.items()}  # 고정 물체에 가린 칸: 차가 안 보여도 빈칸이라 하지 않음
            if tracker:  # 3차: 추적 + 구역 안 정지 시간
                for d, tid in zip(dets, tracker.update(dets)):
                    d["track_id"] = tid
                now = stops.update(rec["time_sec"], [(d["track_id"], d["contact_map"], illegal_zone(d, zones, slots, P, cfg))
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
                    if not writer.isOpened():
                        raise ValueError(f"결과 영상을 열 수 없음: {out_dir / 'split_view.mp4'}")
                writer.write(img)
            if n % 200 == 0:
                print(f"  {n}/{len(recs)} ({time.time() - t0:.0f}s)")
    if video:
        cap.release()
        if writer is None:
            raise ValueError(f"검출 캐시의 프레임을 원본 영상에서 읽을 수 없음: {cache}")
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
    if a.fps is not None:
        cfg["sampling"]["fps"] = a.fps
    run(Path(a.clip), cfg, Path(a.out), Path(a.data), not a.no_video)


if __name__ == "__main__":
    main()
