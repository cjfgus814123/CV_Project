"""실시간 Split-View: 폰(IP Webcam) 스트림 또는 영상 파일 -> 검출·판정 -> 화면 (판정 로직은 pipeline.process_frame 그대로).

    python tools/live.py --cam lotA_cam9 --source http://폰IP:8080/video          # IP Webcam (안드로이드)
    python tools/live.py --cam lotA_cam1 --source data/clips/lotA_cam1_full/video.mp4   # 파일을 실제 속도로 (시연·검증용)

받기 스레드(항상 최신 프레임 1장만 보관, 밀린 프레임은 버림) / 판정 프로세스(YOLO + 판정, GIL을 피하려고 별도 프로세스) /
화면(매 프레임 직전 판정 결과를 덧그림).
--serve 8090이면 다른 컴퓨터(같은 네트워크)에서 브라우저로 http://<노트북 IP>:8090 (설치 불필요, --no-window로 창 없이).
시간 보정은 최근 occupancy.smooth_sec 초 다수결 (지난 프레임만 씀). 키: q 종료.
전제: 삼각대 고정, 스트림 해상도 = H.json image_size, 렌즈 왜곡 없음 (undistort: false, 앱을 바꾸면 체커보드로 다시 확인).
"""
from __future__ import annotations

import argparse
import json
import multiprocessing as mp
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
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


class Mjpeg(BaseHTTPRequestHandler):
    """다른 컴퓨터에서 브라우저로 보기: http://<이 노트북 IP>:<포트>. 최신 화면 JPEG을 초당 15장 계속 보냄."""
    jpg = b""

    def do_GET(self) -> None:
        self.send_response(200)
        self.send_header("Content-Type", "multipart/x-mixed-replace; boundary=f")
        self.end_headers()
        try:
            while True:
                j = Mjpeg.jpg
                self.wfile.write(b"--f\r\nContent-Type: image/jpeg\r\nContent-Length: %d\r\n\r\n" % len(j) + j + b"\r\n")
                time.sleep(1 / 15)
        except (BrokenPipeError, ConnectionResetError):
            pass

    def log_message(self, *args) -> None:
        pass


def setup(a) -> dict:
    """cam마다 고정인 것 (지도, H, 가시 영역, 나무 가림 칸, 그리기용 좌표). 화면·판정 프로세스가 각자 만든다."""
    cfg, data = load_config(a.config), Path(a.data)
    cam = load_cam(data / "cams" / a.cam)
    m = load_map(data / "lots" / cam["lot_id"])
    H, image_size = np.asarray(cam["H"], float), tuple(cam["image_size"])
    slots = slots_from_map(m)
    o, oc = cfg["occupancy"], cfg.get("occlusion", {"enabled": False})
    region = np.float64(cam["ground_roi_img"]) if cam.get("ground_roi_img") else image_rect(image_size)
    xs = np.array([p for s in m["slots"] for p in s["polygon"]])
    vis = slot_visibility(slots, visible_region_map(H, region, (*(xs.min(0) - 50), *(xs.max(0) + 50))))
    occ_path = data / "cams" / a.cam / oc.get("mask", "occluder.png")
    occ_mask = cv2.imread(str(occ_path), cv2.IMREAD_GRAYSCALE) if occ_path.exists() else None
    occ_ratio = slot_occlusion(slots, H, occ_mask) if oc["enabled"] and occ_mask is not None else {}
    hidden = {k for k, r in occ_ratio.items() if r >= oc.get("tau", 1.0)}
    uncertain = {k for k, v in vis.items() if o["vis_unknown"] <= v < o["vis_judge"]} | hidden
    zones = {z["id"]: Polygon(z["polygon"]) for z in m.get("aisles", []) + m.get("no_parking", [])}
    M = map_to_bev_matrix(m["bev_px_per_m"], m["bev_origin_m"])
    ref = (image_size[0] / 2, image_size[1] - 1)
    return dict(
        cfg=cfg, H=H, image_size=image_size, slots=slots, m=m, vis=vis, occ_mask=occ_mask, hidden=hidden,
        uncertain=uncertain, zones=zones, M=M, bev=cv2.imread(str(data / "lots" / cam["lot_id"] / m["bev_image"])),
        slots_img={s["id"]: map_polyline_to_img(s["polygon"], H, ref, closed=True) for s in m["slots"]},
        slots_bev={s["id"]: [transform_points(np.float32(s["polygon"]), M)] for s in m["slots"]},
        zones_bev=[transform_points(np.float32(z.exterior.coords[:-1]), M) for z in zones.values()],
        occ_contours=[cv2.approxPolyDP(c, 2, True) for c in cv2.findContours(occ_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)[0]
                      if cv2.contourArea(c) > 500] if occ_mask is not None else [],
        illegal=cfg["illegal"]["enabled"] and bool(zones))


def judge_worker(a, in_q, out_q) -> None:
    """별도 프로세스: (프레임, 시각) -> YOLO + 판정 + 오른쪽 지도 그림. 같은 프로세스면 GIL 때문에 화면이 멈춘다."""
    c = setup(a)
    cfg, H, slots, o, ic = c["cfg"], c["H"], c["slots"], c["cfg"]["occupancy"], c["cfg"]["illegal"]
    zones, M, P = c["zones"], c["M"], None
    area = lot_polygon(c["m"], cfg["lot_area"]["buffer_m"]) if cfg.get("lot_area", {}).get("enabled") else None
    if Path(cfg["box3d"]["intrinsics"]).exists():
        P = camera_matrix(H, np.array(json.load(open(cfg["box3d"]["intrinsics"]))["K"]))
    cc = {int(k): v for k, v in (cfg["model"].get("class_conf") or {}).items()}
    tracker = Tracker(cfg, c["image_size"], a.fps) if c["illegal"] else None
    stops = StopDetector(zones, ic["v_stop_mps"], ic["t_stop_sec"], ic["window_sec"]) if tracker else None
    Hinv = np.linalg.inv(H)
    model = load_model(cfg)
    history, n_cars = [], []
    out_q.put(None)  # 준비 완료
    while (item := in_q.get()) is not None:
        frame, t = item
        t0 = time.time()
        dets = [d for d in detect_frame(model, frame, cfg) if d["conf"] >= cc.get(d["cls"], cfg["model"]["conf"])]
        dets, raw = process_frame(dets, H, slots, cfg, c["image_size"], P, None, area)
        raw = apply_visibility(raw, c["vis"], o["vis_unknown"])
        raw = {k: UNKNOWN if k in c["hidden"] and v == FREE else v for k, v in raw.items()}
        if tracker:
            for d, tid in zip(dets, tracker.update(dets)):
                d["track_id"] = tid
            now = stops.update(t, [(d["track_id"], d["contact_map"], illegal_zone(d, zones, slots, P, cfg, c["occ_mask"]))
                                   for d in dets if d["track_id"] is not None])
            for d in dets:
                d["illegal"] = d["track_id"] in now
        history = [h for h in history if h[0] > t - o["smooth_sec"]] + [(t, raw)]  # 최근 smooth_sec초 다수결 (시간 기준)
        n_cars = [h for h in n_cars if h[0] > t - o["smooth_sec"]] + [(t, len(dets))]
        states = temporal_smooth([h[1] for h in history], len(history))
        for d in dets:
            d["decision_img"] = transform_points(np.float32([np.asarray(d["contact_map"], float).ravel()[:2]]), Hinv)[0]
        right = draw_map_view(c["bev"], c["slots_bev"], states,
                              transform_points(np.float32([d["contact_map"] for d in dets]).reshape(-1, 2), M) if dets else [],
                              c["uncertain"], [transform_points(d["footprint_map"], M) for d in dets if "footprint_map" in d],
                              c["zones_bev"], [bool(d.get("illegal")) for d in dets], [d.get("track_id") for d in dets])
        out_q.put(dict(dets=dets, states=states, right=right, cars=int(np.median([n for _, n in n_cars])),
                       illegal=sum(bool(d.get("illegal")) for d in dets), sec=time.time() - t0))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--cam", required=True, help="data/cams/<cam> (H.json 필요, occluder.png 있으면 나무 가림 적용)")
    ap.add_argument("--source", required=True, help="스트림 URL (http://IP:8080/video, rtsp://...), 영상 파일, 웹캠 번호")
    ap.add_argument("--config", default="configs/default.yaml")
    ap.add_argument("--data", default="data")
    ap.add_argument("--fps", type=float, default=5, help="판정(검출) 횟수/초 상한. 2fps와 10fps 판정이 같았음 (tune)")
    ap.add_argument("--save", default=None, help="화면을 mp4로 저장할 경로 (선택)")
    ap.add_argument("--serve", type=int, default=None, metavar="PORT", help="다른 컴퓨터 브라우저로 보기 (예: 8090)")
    ap.add_argument("--no-window", action="store_true", help="이 노트북에는 창을 띄우지 않음 (--serve와 함께)")
    a = ap.parse_args()

    c = setup(a)
    slots, image_size = c["slots"], c["image_size"]
    ctx = mp.get_context("spawn")  # CUDA는 fork 금지
    in_q, out_q = ctx.Queue(maxsize=1), ctx.Queue()
    worker = ctx.Process(target=judge_worker, args=(a, in_q, out_q), daemon=True)
    worker.start()
    print("모델 불러오는 중...")
    out_q.get()  # 판정 프로세스 준비될 때까지

    grab = Grabber(a.source)
    grab.start()
    while grab.frame is None and grab.alive:
        time.sleep(0.05)
    if grab.frame is None:
        raise SystemExit("프레임을 받지 못함")
    if grab.frame.shape[1::-1] != image_size:
        raise SystemExit(f"스트림 해상도 {grab.frame.shape[1::-1]} != H.json {image_size}. IP Webcam 설정에서 해상도를 맞추세요")

    empty = dict.fromkeys(slots, UNKNOWN)
    r = dict(dets=[], states=empty, right=draw_map_view(c["bev"], c["slots_bev"], empty, [], c["uncertain"], [], c["zones_bev"]),
             cars=0, illegal=0, sec=0.0)
    t_start, busy, last_sent, writer = time.time(), False, 0.0, None
    win = "live (q: quit)"
    if not a.no_window:
        cv2.namedWindow(win, cv2.WINDOW_NORMAL)
    if a.serve:
        threading.Thread(target=ThreadingHTTPServer(("0.0.0.0", a.serve), Mjpeg).serve_forever, daemon=True).start()
        print(f"다른 컴퓨터 브라우저: http://<이 노트북 IP>:{a.serve}  (IP: hostname -I)")
    last_jpg = 0.0
    while grab.alive:
        t_loop = time.time()
        if busy and not out_q.empty():
            r, busy = out_q.get(), False
        if not busy and time.time() - last_sent >= 1 / a.fps:  # 판정 프로세스가 놀면 최신 프레임을 보냄
            last_sent, busy = time.time(), True
            in_q.put((grab.frame, last_sent - t_start))
        judged = [s for s in slots if r["states"][s] != UNKNOWN]
        header = (f"{a.cam} LIVE  t={time.time() - t_start:6.1f}s  free {sum(r['states'][s] == FREE for s in judged)} / {len(judged)}  "
                  f"(unknown {len(slots) - len(judged)})  cars {r['cars']}" + (f"  illegal {r['illegal']}" if c["illegal"] else "")
                  + f"  [judge {r['sec'] * 1000:.0f} ms]")
        img = split_view(draw_legend(draw_frame_view(grab.frame, r["dets"], c["slots_img"], r["states"], c["uncertain"],
                                                     c["occ_contours"])), r["right"], header, c["cfg"]["render"]["height"])
        if a.serve and t_loop - last_jpg >= 1 / 15:
            Mjpeg.jpg, last_jpg = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 60])[1].tobytes(), t_loop
        if not a.no_window:
            cv2.imshow(win, img)
        if a.save:
            if writer is None:
                writer = cv2.VideoWriter(a.save, cv2.VideoWriter_fourcc(*"mp4v"), 30, img.shape[1::-1])
            writer.write(img)
        if not a.no_window and cv2.waitKey(1) & 0xFF == ord("q"):
            break
        time.sleep(max(0.0, t_loop + 1 / 30 - time.time()))  # 화면 30fps 상한
    grab.alive = False
    in_q.put(None) if not busy else None
    worker.terminate()
    if writer is not None:
        writer.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
