"""실시간 Split-View: 폰(IP Webcam) 스트림 또는 영상 파일 -> 검출·판정 -> 화면 (판정 로직은 pipeline.process_frame 그대로).

    python tools/live.py --cam lotA_cam9 --source http://폰IP:8080/video          # IP Webcam (안드로이드)
    python tools/live.py --cam lotA_cam1 --source data/clips/lotA_cam1_full/video.mp4   # 파일을 실제 속도로 (시연·검증용)
    ... --serve 8000   # 웹 보기: 다른 기기 브라우저에서 http://노트북IP:8000 (2D 맵·빈자리 수, 카메라는 켜면 1초 1장)
    ... --push https://parking-live.cvteam3.workers.dev   # 클라우드 웹 보기 (cloud/, 토큰 data/cloud_token.txt), 어느 망에서나 같은 주소

받기 스레드(항상 최신 프레임 1장만 보관, 밀린 프레임은 버림) / 판정 프로세스(YOLO + 판정, GIL을 피하려고 별도 프로세스) /
화면(매 프레임 직전 판정 결과를 덧그림).
시간 보정은 최근 occupancy.smooth_sec 초 다수결 (지난 프레임만 씀). 키: q 종료.
전제: 삼각대 고정, 스트림 해상도 = H.json image_size, 렌즈 왜곡 없음 (undistort: false, 앱을 바꾸면 체커보드로 다시 확인).
"""
from __future__ import annotations

import argparse
from collections import Counter
import json
import math
import multiprocessing as mp
import signal
import sys
from queue import Empty
import threading
import time
import http.client
import urllib.parse
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import cv2
import numpy as np
from shapely.geometry import Point, Polygon

from parking.autoh import lot_polygon
from parking.detect import detect_frame, load_model
from parking.homography import image_rect, map_polyline_to_img, map_to_bev_matrix, transform_points, visible_region_map
from parking.illegal import StopDetector
from parking.io import load_cam, load_config, load_map
from parking.occupancy import FREE, UNKNOWN, apply_visibility, slot_visibility, slots_from_map, temporal_smooth
from parking.pipeline import illegal_zone, load_projection, process_frame, slot_occlusion
from parking.render import CLS_NAMES, draw_frame_view, draw_legend, draw_map_view, split_view
from parking.slot_volume import visible_regions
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
        self.cap.release()


def setup(a) -> dict:
    """cam마다 고정인 것 (지도, H, 가시 영역, 나무 가림 칸, 그리기용 좌표). 화면·판정 프로세스가 각자 만든다."""
    cfg, data = load_config(a.config), Path(a.data)
    if a.intrinsics:  # 판정 점(roof_frac)·3D 상자의 카메라 P = H + K. IP Webcam은 기본 카메라 앱과 화각이 달라 K가 다름
        cfg["box3d"]["intrinsics"] = a.intrinsics
    cam = load_cam(data / "cams" / a.cam)
    m = load_map(data / "lots" / cam["lot_id"])
    H, image_size = np.asarray(cam["H"], float), tuple(cam["image_size"])
    slots = slots_from_map(m)
    if not slots:
        raise ValueError(f"지도에 주차 칸이 없음: {cam['lot_id']}")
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
    bev_path = data / "lots" / cam["lot_id"] / m["bev_image"]
    bev = cv2.imread(str(bev_path))
    if bev is None:
        raise ValueError(f"탑뷰 이미지를 열 수 없음: {bev_path}")
    return dict(
        cfg=cfg, H=H, image_size=image_size, slots=slots, m=m, vis=vis, occ_mask=occ_mask, hidden=hidden, occ_ratio=occ_ratio,
        uncertain=uncertain, zones=zones, M=M, bev=bev,
        slots_img={s["id"]: map_polyline_to_img(s["polygon"], H, ref, closed=True) for s in m["slots"]},
        slots_bev={s["id"]: [transform_points(np.float32(s["polygon"]), M)] for s in m["slots"]},
        zones_bev=[transform_points(np.float32(z.exterior.coords[:-1]), M) for z in zones.values()],
        occ_contours=[cv2.approxPolyDP(c, 2, True) for c in cv2.findContours(occ_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)[0]
                      if cv2.contourArea(c) > 500] if occ_mask is not None else [],
        illegal=cfg["illegal"]["enabled"] and bool(zones))


def explain_slots(dets: list[dict], raw: dict, history: list, slots: dict) -> dict:
    """칸별 판정 근거 (웹 화면에서 칸을 누르면 보임). 판정은 바꾸지 않고 이미 계산된 값만 모은다.
    cars: [검출 번호, 'point'(판정 점이 칸 안) | 'box'(옆 칸 차의 바닥 사각형이 겹침), 겹침 비율, 경계까지 여유 m (칸 밖이면 음수)]
    near: 판정 점이 든 차가 없을 때 가장 가까운 판정 점까지 거리 m. votes: 최근 smooth_sec 동안 상태별 횟수."""
    pts = [Point(*np.asarray(d["contact_map"], float).ravel()[:2]) for d in dets]
    out = {}
    for k, poly in slots.items():
        cars = []
        for i, (d, p) in enumerate(zip(dets, pts)):
            ov = round(float(d.get("overlap", {}).get(k, 0.0)), 2)
            if d["slot"] == k:
                m = poly.exterior.distance(p)
                cars.append([i, "point", ov, round(m if poly.covers(p) else -m, 2)])
            elif ov >= 0.05:
                cars.append([i, "box", ov, None])
        e = {"raw": raw[k], "votes": dict(Counter(str(h[1][k]) for h in history)), "cars": cars}
        if not any(c[1] == "point" for c in cars) and pts:
            e["near"] = round(min(poly.distance(p) for p in pts), 1)
        out[k] = e
    return out


def judge_worker(a, in_q, out_q) -> None:
    """별도 프로세스: (프레임, 시각) -> YOLO + 판정 + 오른쪽 지도 그림. 같은 프로세스면 GIL 때문에 화면이 멈춘다."""
    c = setup(a)
    cfg, H, slots, o, ic = c["cfg"], c["H"], c["slots"], c["cfg"]["occupancy"], c["cfg"]["illegal"]
    zones, M, P = c["zones"], c["M"], load_projection(cfg, H)
    area = lot_polygon(c["m"], cfg["lot_area"]["buffer_m"]) if cfg.get("lot_area", {}).get("enabled") else None
    sv = cfg.get("slot_volume", {"enabled": False})
    regions = visible_regions(slots, P, sv["height_m"]) if sv["enabled"] else None
    cc = {int(k): v for k, v in (cfg["model"].get("class_conf") or {}).items()}
    rows = {s["id"]: s["row"] for s in c["m"]["slots"] if s.get("row")}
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
        dets, raw = process_frame(dets, H, slots, cfg, c["image_size"], P, regions, area, rows)
        raw = apply_visibility(raw, c["vis"], o["vis_unknown"])
        raw = {k: UNKNOWN if k in c["hidden"] and v == FREE else v for k, v in raw.items()}
        if tracker:
            for d, tid in zip(dets, tracker.update(dets)):
                d["track_id"] = tid
            now = stops.update(t, [(d["track_id"], d["contact_map"], illegal_zone(d, zones, slots, P, cfg))
                                   for d in dets if d["track_id"] is not None])
            for d in dets:
                d["illegal"] = d["track_id"] in now
        history = [h for h in history if h[0] > t - o["smooth_sec"]] + [(t, raw)]  # 최근 smooth_sec초 다수결 (시간 기준)
        n_cars = [h for h in n_cars if h[0] > t - o["smooth_sec"]] + [(t, len(dets))]
        states = temporal_smooth([h[1] for h in history], len(history))
        for d in dets:
            d["decision_img"] = transform_points(np.float32([np.asarray(d["contact_map"], float).ravel()[:2]]), Hinv)[0]
        pts_bev = transform_points(np.float32([d["contact_map"] for d in dets]).reshape(-1, 2), M) if dets else []
        right = draw_map_view(c["bev"], c["slots_bev"], states, pts_bev,
                              c["uncertain"], [transform_points(d["footprint_map"], M) for d in dets if "footprint_map" in d],
                              c["zones_bev"], [bool(d.get("illegal")) for d in dets], [d.get("track_id") for d in dets])
        out_q.put(dict(dets=dets, states=states, right=right, cars=int(np.median([n for _, n in n_cars])),
                       illegal=sum(bool(d.get("illegal")) for d in dets), sec=time.time() - t0, t=t,
                       cars_bev=[[round(float(x), 1), round(float(y), 1), bool(d.get("illegal")),
                                  CLS_NAMES.get(d["cls"], str(d["cls"])), round(float(d["conf"]), 2), d.get("slot")]
                                 for (x, y), d in zip(pts_bev, dets)],
                       expl=explain_slots(dets, raw, history, slots)))


class Web:
    """--serve: 판정 결과를 브라우저로. 영상이 아니라 칸 상태 JSON(SSE)만 보내 느린 와이파이에서도 끊기지 않게.
    지도는 브라우저가 map.json + bev.png로 직접 그린다. 카메라 화면은 요청할 때만 작은 JPEG."""

    def __init__(self, c: dict, cam: str, port: int | None, push: str | None = None, token: str = "", push_sec: float = 1.0):
        self.cond, self.ver, self.msg, self.left = threading.Condition(), 0, b"", None
        self.html = (Path(__file__).with_name("live_web.html")).read_bytes()
        self.bev = cv2.imencode(".jpg", c["bev"], [cv2.IMWRITE_JPEG_QUALITY, 80])[1].tobytes()  # PNG 843KB -> JPEG 약 100KB (느린 터널)
        rows = {s["id"]: s.get("row") or s["id"][:1] for s in c["m"]["slots"]}
        self.map = json.dumps(dict(
            cam=cam, size=c["bev"].shape[1::-1], illegal=c["illegal"], uncertain=sorted(c["uncertain"]), camera=bool(port),
            vis={k: round(float(v), 2) for k, v in c["vis"].items()}, occ={k: round(float(v), 2) for k, v in c["occ_ratio"].items()},
            hidden=sorted(c["hidden"]), th=dict(  # 판정 근거 문장에 쓰는 기준값
                tau_occupy=c["cfg"]["footprint"]["tau_occupy"], vis_unknown=c["cfg"]["occupancy"]["vis_unknown"],
                vis_judge=c["cfg"]["occupancy"]["vis_judge"], occ_tau=c["cfg"].get("occlusion", {}).get("tau", 1.0),
                smooth_sec=c["cfg"]["occupancy"]["smooth_sec"], boundary_tol=c["cfg"]["occupancy"]["boundary_tol_m"]),
            slots=[dict(id=k, row=rows[k], poly=np.round(np.reshape(v[0], (-1, 2)).astype(float), 1).tolist()) for k, v in c["slots_bev"].items()],
            zones=[np.round(np.reshape(z, (-1, 2)).astype(float), 1).tolist() for z in c["zones_bev"]])).encode()
        if port:
            srv = ThreadingHTTPServer(("0.0.0.0", port), self._handler())
            srv.daemon_threads = True
            threading.Thread(target=srv.serve_forever, daemon=True).start()
            print(f"웹 보기: http://<이 노트북 IP>:{port}  (같은 컴퓨터면 http://127.0.0.1:{port})")
        if push:
            threading.Thread(target=self._pusher, args=(push.rstrip("/"), token, push_sec), daemon=True).start()
            print(f"클라우드 웹 보기: {push}")

    def _pusher(self, url: str, token: str, every: float) -> None:
        """클라우드로: 시작할 때 지도·배경 1번, 그다음 새 판정이 나올 때마다 칸 상태 (간격은 최소 every초).
        연결을 유지해 요청마다 TLS 핸드셰이크를 다시 하지 않는다 (1회 약 0.3초 -> 0.05초).
        카메라 화면은 보내지 않는다 (공개 주소 + 무료 한도). 실패해도 판정은 계속, 다시 시도."""
        u = urllib.parse.urlsplit(url)
        headers = {"Authorization": f"Bearer {token}", "User-Agent": "parking-live/1.0"}  # 기본 Python-urllib은 Cloudflare가 403
        conn = None

        def post(path: str, body: bytes, ctype: str) -> None:
            nonlocal conn
            conn = conn or http.client.HTTPSConnection(u.netloc, timeout=5)
            try:
                conn.request("POST", u.path + path, body, {**headers, "Content-Type": ctype})
                r = conn.getresponse()
                r.read()
            except Exception:
                conn.close()
                conn = None
                raise
            if r.status != 200:
                raise RuntimeError(f"HTTP {r.status} {path}")

        map_cloud = json.dumps({**json.loads(self.map), "camera": False}).encode()
        sent_setup, sent_ver, last, err = False, 0, 0.0, None
        while True:
            with self.cond:
                self.cond.wait_for(lambda: self.ver != sent_ver or not sent_setup, timeout=10)
            time.sleep(max(0.0, last + every - time.monotonic()))
            try:
                if not sent_setup:
                    post("/setup/map", map_cloud, "application/json")
                    post("/setup/bev", self.bev, "image/jpeg")
                    sent_setup = True
                with self.cond:
                    ver, msg = self.ver, self.msg
                if ver != sent_ver and msg:
                    last = time.monotonic()
                    post("/push", msg, "application/json")
                    sent_ver = ver
                if err:
                    print("클라우드 전송 다시 연결됨")
                err = None
            except Exception as e:  # 네트워크 끊김·401 등: 한 번만 알리고 계속 시도
                if str(e) != err:
                    print(f"클라우드 전송 실패 (계속 시도): {e}")
                err = str(e)
                time.sleep(2)

    def publish(self, r: dict) -> None:
        msg = dict(states=r["states"], cars=r["cars"], illegal=r["illegal"], judge_ms=r["sec"] * 1000,
                   t=r.get("t", 0.0), cars_bev=r.get("cars_bev", []), expl=r.get("expl", {}))
        with self.cond:
            self.msg, self.ver = json.dumps(msg).encode(), self.ver + 1
            self.cond.notify_all()

    def _handler(self):
        web = self

        class H(BaseHTTPRequestHandler):
            def log_message(self, *args):  # 요청마다 터미널에 찍지 않음
                pass

            def _send(self, body: bytes, ctype: str) -> None:
                self.send_response(200)
                self.send_header("Content-Type", ctype)
                self.send_header("Cache-Control", "no-store")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

            def do_GET(self):
                path = self.path.split("?")[0]
                if path == "/":
                    self._send(web.html, "text/html; charset=utf-8")
                elif path == "/map.json":
                    self._send(web.map, "application/json")
                elif path == "/bev.jpg":
                    self._send(web.bev, "image/jpeg")
                elif path == "/frame.jpg" and web.left is not None:
                    small = cv2.resize(web.left, (640, round(640 * web.left.shape[0] / web.left.shape[1])), interpolation=cv2.INTER_AREA)
                    self._send(cv2.imencode(".jpg", small, [cv2.IMWRITE_JPEG_QUALITY, 60])[1].tobytes(), "image/jpeg")
                elif path == "/events":
                    self.send_response(200)
                    self.send_header("Content-Type", "text/event-stream")
                    self.send_header("Cache-Control", "no-store")
                    self.end_headers()
                    seen = -1
                    try:
                        while True:
                            with web.cond:
                                web.cond.wait_for(lambda: web.ver != seen, timeout=15)
                                ver, msg = web.ver, web.msg
                            self.wfile.write(b"data: " + msg + b"\n\n" if ver != seen and msg else b": ping\n\n")
                            self.wfile.flush()
                            seen = ver
                    except (BrokenPipeError, ConnectionResetError):
                        return
                else:
                    self.send_error(404)

        return H


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--cam", required=True, help="data/cams/<cam> (H.json 필요, occluder.png 있으면 나무 가림 적용)")
    ap.add_argument("--source", required=True, help="스트림 URL (http://IP:8080/video, rtsp://...), 영상 파일, 웹캠 번호")
    ap.add_argument("--config", default="configs/default.yaml")
    ap.add_argument("--data", default="data")
    ap.add_argument("--intrinsics", default=None, help="렌즈 내부 파라미터 calib.json (IP Webcam: data/calib/ipwebcam/calib.json). 없으면 configs의 box3d.intrinsics")
    ap.add_argument("--fps", type=float, default=5, help="판정(검출) 횟수/초 상한. 2fps와 10fps 판정이 같았음 (tune)")
    ap.add_argument("--save", default=None, help="화면을 mp4로 저장할 경로 (선택)")
    ap.add_argument("--serve", type=int, default=None, metavar="PORT", help="웹 보기 포트 (예: 8000). 같은 망의 브라우저에서 2D 맵을 봄")
    ap.add_argument("--push", default=None, metavar="URL", help="클라우드 웹 보기 주소 (cloud/ Worker). 칸 상태를 올림")
    ap.add_argument("--push-token", default="data/cloud_token.txt", help="Worker의 PUSH_TOKEN과 같은 값이 든 파일")
    ap.add_argument("--push-sec", type=float, default=0.5, help="클라우드로 올리는 최소 간격(초). 무료 한도 하루 10만 요청 (0.5초 = 약 13시간)")
    a = ap.parse_args()
    if not math.isfinite(a.fps) or a.fps <= 0:
        ap.error("--fps는 양수여야 함")

    for sig in (signal.SIGTERM, signal.SIGHUP):  # kill·터미널 닫기에도 finally가 돌아 판정 프로세스(GPU)를 정리하게
        signal.signal(sig, lambda *_: sys.exit(0))
    c = setup(a)
    token = Path(a.push_token).read_text().strip() if a.push else ""
    web = Web(c, a.cam, a.serve, a.push, token, a.push_sec) if a.serve or a.push else None
    slots, image_size = c["slots"], c["image_size"]
    ctx = mp.get_context("spawn")  # CUDA는 fork 금지
    in_q, out_q = ctx.Queue(maxsize=1), ctx.Queue()
    worker = ctx.Process(target=judge_worker, args=(a, in_q, out_q), daemon=True)
    worker.start()
    print("모델 불러오는 중...")
    while True:
        try:
            out_q.get(timeout=0.25)
            break
        except Empty:
            if not worker.is_alive():
                worker.join()
                raise SystemExit(f"판정 프로세스 초기화 실패 (종료 코드 {worker.exitcode})")

    grab, writer = None, None
    try:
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
        t_start, busy, last_sent = time.monotonic(), False, float("-inf")
        win = "live (q: quit)"
        cv2.namedWindow(win, cv2.WINDOW_NORMAL)
        while grab.alive:
            if not worker.is_alive():
                worker.join()
                raise SystemExit(f"판정 프로세스 종료 (종료 코드 {worker.exitcode})")
            if busy:
                try:
                    r, busy = out_q.get_nowait(), False
                    if web:
                        web.publish(r)
                except Empty:
                    pass
            if not busy and time.monotonic() - last_sent >= 1 / a.fps:  # 판정 프로세스가 놀면 최신 프레임을 보냄
                last_sent, busy = time.monotonic(), True
                in_q.put((grab.frame, last_sent - t_start))
            judged = [s for s in slots if r["states"][s] != UNKNOWN]
            header = (f"{a.cam} LIVE  t={time.monotonic() - t_start:6.1f}s  free {sum(r['states'][s] == FREE for s in judged)} / {len(judged)}  "
                      f"(unknown {len(slots) - len(judged)})  cars {r['cars']}" + (f"  illegal {r['illegal']}" if c["illegal"] else "")
                      + f"  [judge {r['sec'] * 1000:.0f} ms]")
            left = draw_legend(draw_frame_view(grab.frame, r["dets"], c["slots_img"], r["states"], c["uncertain"], c["occ_contours"]))
            if web:
                web.left = left
            img = split_view(left, r["right"], header, c["cfg"]["render"]["height"])
            cv2.imshow(win, img)
            if a.save:
                if writer is None:
                    writer = cv2.VideoWriter(a.save, cv2.VideoWriter_fourcc(*"mp4v"), 30, img.shape[1::-1])
                    if not writer.isOpened():
                        raise SystemExit(f"출력 영상을 열 수 없음: {a.save}")
                writer.write(img)
            if cv2.waitKey(1) & 0xFF == ord("q"):
                break
    finally:
        if grab is not None:
            grab.alive = False
        if worker.is_alive():
            worker.terminate()
        worker.join()
        if writer is not None:
            writer.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
