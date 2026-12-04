"""실시간 Split-View: 폰(IP Webcam) 스트림 또는 영상 파일 -> 검출·판정 -> 화면 (판정 로직은 pipeline.process_frame 그대로).

    python tools/live.py --cam lotA_cam9 --source http://폰IP:8080/video          # IP Webcam (안드로이드)
    python tools/live.py --cam lotA_cam1 --source data/clips/lotA_cam1_full/video.mp4   # 파일을 실제 속도로 (시연·검증용)

스레드 3개: 받기(항상 최신 프레임 1장만 보관, 밀린 프레임은 버림) / 판정(--fps 간격으로 YOLO + 판정) / 화면(매 프레임 직전 판정 결과를 덧그림).
시간 보정은 최근 occupancy.smooth_sec 초 다수결 (지난 프레임만 씀). 키: q 종료.
전제: 삼각대 고정, 스트림 해상도 = H.json image_size, 렌즈 왜곡 없음 (undistort: false, 앱을 바꾸면 체커보드로 다시 확인).
"""
from __future__ import annotations

import argparse
import json
import threading
import time
from pathlib import Path

import cv2
import numpy as np
from shapely.geometry import Polygon

from parking.autoh import lot_polygon
from parking.box3d import camera_matrix
from parking.detect import detect_frame, load_model
from parking.homography import image_rect, map_polyline_to_img, map_to_bev_matrix, transform_points, visible_region_map
from parking.illegal import StopDetector
from parking.io import load_cam, load_config, load_map
from parking.occupancy import FREE, UNKNOWN, apply_visibility, slot_visibility, slots_from_map, temporal_smooth
from parking.pipeline import illegal_zone, process_frame, slot_occlusion
from parking.render import draw_frame_view, draw_legend, draw_map_view, split_view
from parking.track import Tracker


class Grabber(threading.Thread):
    """최신 프레임 1장만 보관. 파일이면 원래 fps 속도로 읽어 실시간 스트림처럼 흉내."""

    def __init__(self, source: str):
        super().__init__(daemon=True)
        self.cap = cv2.VideoCapture(int(source) if source.isdigit() else source)
        if not self.cap.isOpened():
            raise SystemExit(f"열 수 없음: {source}")
        self.is_file = Path(source).exists()
        self.dt = 1 / (self.cap.get(cv2.CAP_PROP_FPS) or 30) if self.is_file else 0
        self.frame, self.t, self.alive = None, 0.0, True

    def run(self) -> None:
        t0 = time.time()
        n = 0
        while self.alive:
            ok, f = self.cap.read()
            if not ok:
                self.alive = False
                break
            n += 1
            self.frame, self.t = f, time.time()
            if self.is_file:
                time.sleep(max(0.0, t0 + n * self.dt - time.time()))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--cam", required=True, help="data/cams/<cam> (H.json 필요, occluder.png 있으면 나무 가림 적용)")
    ap.add_argument("--source", required=True, help="스트림 URL (http://IP:8080/video, rtsp://...), 영상 파일, 웹캠 번호")
    ap.add_argument("--config", default="configs/default.yaml")
    ap.add_argument("--data", default="data")
    ap.add_argument("--fps", type=float, default=5, help="판정(검출) 횟수/초 상한. 2fps와 10fps 판정이 같았음 (tune)")
    ap.add_argument("--save", default=None, help="화면을 mp4로 저장할 경로 (선택)")
    a = ap.parse_args()

    cfg, data = load_config(a.config), Path(a.data)
    cam = load_cam(data / "cams" / a.cam)
    m = load_map(data / "lots" / cam["lot_id"])
    H, image_size = np.asarray(cam["H"], float), tuple(cam["image_size"])
    slots = slots_from_map(m)
    o, oc, ic = cfg["occupancy"], cfg.get("occlusion", {"enabled": False}), cfg["illegal"]
    area = lot_polygon(m, cfg["lot_area"]["buffer_m"]) if cfg.get("lot_area", {}).get("enabled") else None
    K = np.array(json.load(open(cfg["box3d"]["intrinsics"]))["K"]) if Path(cfg["box3d"]["intrinsics"]).exists() else None
    P = camera_matrix(H, K) if K is not None else None
    cc = {int(k): v for k, v in (cfg["model"].get("class_conf") or {}).items()}

    # cam마다 고정: 가시 영역, 나무 가림 칸 (pipeline.run과 같은 규칙)
    region = np.float64(cam["ground_roi_img"]) if cam.get("ground_roi_img") else image_rect(image_size)
    xs = np.array([p for s in m["slots"] for p in s["polygon"]])
    vis = slot_visibility(slots, visible_region_map(H, region, (*(xs.min(0) - 50), *(xs.max(0) + 50))))
    occ_path = data / "cams" / a.cam / oc.get("mask", "occluder.png")
    occ_mask = cv2.imread(str(occ_path), cv2.IMREAD_GRAYSCALE) if occ_path.exists() else None
    occ_ratio = slot_occlusion(slots, H, occ_mask) if oc["enabled"] and occ_mask is not None else {}
    hidden = {k for k, r in occ_ratio.items() if r >= oc.get("tau", 1.0)}
    uncertain = {k for k, v in vis.items() if o["vis_unknown"] <= v < o["vis_judge"]} | hidden

    zones = {z["id"]: Polygon(z["polygon"]) for z in m.get("aisles", []) + m.get("no_parking", [])}
    tracker = Tracker(cfg, image_size, a.fps) if ic["enabled"] and zones else None
    stops = StopDetector(zones, ic["v_stop_mps"], ic["t_stop_sec"], ic["window_sec"]) if tracker else None

    # 그리기 준비
    bev = cv2.imread(str(data / "lots" / cam["lot_id"] / m["bev_image"]))
    M = map_to_bev_matrix(m["bev_px_per_m"], m["bev_origin_m"])
    Hinv = np.linalg.inv(H)
    ref = (image_size[0] / 2, image_size[1] - 1)
    slots_img = {s["id"]: map_polyline_to_img(s["polygon"], H, ref, closed=True) for s in m["slots"]}
    slots_bev = {s["id"]: [transform_points(np.float32(s["polygon"]), M)] for s in m["slots"]}
    zones_bev = [transform_points(np.float32(z.exterior.coords[:-1]), M) for z in zones.values()]
    occ_contours = [cv2.approxPolyDP(c, 2, True) for c in cv2.findContours(occ_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)[0]
                    if cv2.contourArea(c) > 500] if occ_mask is not None else []

    model = load_model(cfg)
    grab = Grabber(a.source)
    grab.start()
    while grab.frame is None and grab.alive:
        time.sleep(0.05)
    if grab.frame is None:
        raise SystemExit("프레임을 받지 못함")
    if grab.frame.shape[1::-1] != image_size:
        raise SystemExit(f"스트림 해상도 {grab.frame.shape[1::-1]} != H.json {image_size}. IP Webcam 설정에서 해상도를 맞추세요")

    # 판정 결과 (판정 스레드가 통째로 바꿔 끼움)
    empty = dict.fromkeys(slots, UNKNOWN)
    res = {"dets": [], "states": empty, "right": draw_map_view(bev, slots_bev, empty, [], uncertain, [], zones_bev),
           "cars": 0, "illegal": 0, "det_fps": 0.0}
    t_start = time.time()

    def judge_loop() -> None:
        history, n_cars, last = [], [], 0.0
        while grab.alive:
            wait = last + 1 / a.fps - time.time()
            if wait > 0:
                time.sleep(wait)
            last = time.time()
            t = last - t_start
            dets = [d for d in detect_frame(model, grab.frame, cfg) if d["conf"] >= cc.get(d["cls"], cfg["model"]["conf"])]
            dets, raw = process_frame(dets, H, slots, cfg, image_size, P, None, area)
            raw = apply_visibility(raw, vis, o["vis_unknown"])
            raw = {k: UNKNOWN if k in hidden and v == FREE else v for k, v in raw.items()}
            if tracker:
                for d, tid in zip(dets, tracker.update(dets)):
                    d["track_id"] = tid
                now = stops.update(t, [(d["track_id"], d["contact_map"], illegal_zone(d, zones, slots, P, cfg, occ_mask))
                                       for d in dets if d["track_id"] is not None])
                for d in dets:
                    d["illegal"] = d["track_id"] in now
            history.append((t, raw))
            n_cars.append((t, len(dets)))
            history = [h for h in history if h[0] > t - o["smooth_sec"]]  # 최근 smooth_sec초 (판정 속도가 변해도 시간 기준)
            n_cars = [h for h in n_cars if h[0] > t - o["smooth_sec"]]
            states = temporal_smooth([h[1] for h in history], len(history))
            for d in dets:
                d["decision_img"] = transform_points(np.float32([np.asarray(d["contact_map"], float).ravel()[:2]]), Hinv)[0]
            right = draw_map_view(bev, slots_bev, states,
                                  transform_points(np.float32([d["contact_map"] for d in dets]).reshape(-1, 2), M) if dets else [],
                                  uncertain, [transform_points(d["footprint_map"], M) for d in dets if "footprint_map" in d],
                                  zones_bev, [bool(d.get("illegal")) for d in dets], [d.get("track_id") for d in dets])
            res.update(dets=dets, states=states, right=right, cars=int(np.median([c for _, c in n_cars])),
                       illegal=sum(bool(d.get("illegal")) for d in dets), det_fps=1 / max(time.time() - last, 1e-6))

    threading.Thread(target=judge_loop, daemon=True).start()
    writer = None
    win = "live (q: quit)"
    cv2.namedWindow(win, cv2.WINDOW_NORMAL)
    while grab.alive:
        r = res
        judged = [s for s in slots if r["states"][s] != UNKNOWN]
        header = (f"{a.cam} LIVE  t={time.time() - t_start:6.1f}s  free {sum(r['states'][s] == FREE for s in judged)} / {len(judged)}  "
                  f"(unknown {len(slots) - len(judged)})  cars {r['cars']}" + (f"  illegal {r['illegal']}" if tracker else "")
                  + f"  [{r['det_fps']:.1f} det/s max]")
        img = split_view(draw_legend(draw_frame_view(grab.frame, r["dets"], slots_img, r["states"], uncertain, occ_contours)),
                         r["right"], header, cfg["render"]["height"])
        cv2.imshow(win, img)
        if a.save:
            if writer is None:
                writer = cv2.VideoWriter(a.save, cv2.VideoWriter_fourcc(*"mp4v"), 15, img.shape[1::-1])
            writer.write(img)
        if cv2.waitKey(1) & 0xFF == ord("q"):
            break
        time.sleep(1 / 30)
    grab.alive = False
    if writer is not None:
        writer.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
