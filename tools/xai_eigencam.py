"""YOLO가 어디를 보고 차를 찾았나 (XAI): EigenCAM 히트맵 + YOLO 검출을 나란히 그린다.

    python tools/xai_eigencam.py --clip data/clips/lotA_cam7_t02 --frames 3570 4335 --slot A06
    python tools/xai_eigencam.py --clip data/clips/lotA_cam1_full --frames 300

EigenCAM (Muhammad & Yeasin, 2020): 층 출력(채널 x 위치)의 첫 번째 주성분을 위치마다 그린 것. 미분·클래스 지정이 없어
"이 장면에서 네트워크가 가장 강하게 반응한 곳"을 보여 준다 (박스 하나를 설명하지는 않음).
pytorch-grad-cam 1.5.7의 EigenCAM을 쓰되 투영 함수만 바꿈: full SVD는 1920 입력에서 수만x수만 행렬(약 8GB)이라 economy SVD,
주성분 부호는 원래 임의라 "평균 활성과 반대 쪽"으로 고정.
층·부호 선택 (2026-12-13, tune cam3 프레임 3000·15000, 히트맵 평균 YOLO 박스 안 / 밖):
  10 (백본 끝 C2PSA) 0.85 / 0.24, 19 (넥 P4) 0.40 / 0.24, 22 (P5) 0.19~0.34 / 0.17~0.20, 16 (P3) 0.01 / 0.07 (차를 못 가름).
  부호를 평균 활성 쪽으로 하면 9·10·19층에서 차가 0, 나무·하늘이 밝음 (나무 질감이 평균 활성이 큼) -> 반대 쪽.
  -> 기본 층 10 + 19 (둘의 평균, pytorch-grad-cam 방식). test 프레임(cam7 A06)은 보고 고르지 않음.
결과: outputs/xai/<clip>_f<프레임>.jpg (왼쪽 원본 + YOLO 박스·신뢰도, 오른쪽 히트맵. --slot이면 아래에 그 칸 주변 확대).
"""
from __future__ import annotations

import argparse
from pathlib import Path

import cv2
import numpy as np
import torch
from pytorch_grad_cam import EigenCAM, eigen_cam
from pytorch_grad_cam.utils.image import show_cam_on_image

from parking.detect import detect_frame, load_model
from parking.homography import map_polyline_to_img
from parking.io import load_cam, load_clip_meta, load_config, load_map
from parking.render import CLS_NAMES


def projection(acts: np.ndarray) -> np.ndarray:
    """(B, C, h, w) -> (B, h, w): 중심화한 활성의 첫 주성분 투영. economy SVD + 부호를 평균 활성 반대 쪽으로."""
    out = []
    for a in np.nan_to_num(acts):
        x = a.reshape(a.shape[0], -1).T  # (h*w, C)
        p = (x - x.mean(0)) @ np.linalg.svd(x - x.mean(0), full_matrices=False)[2][0]
        if np.corrcoef(p, x.mean(1))[0, 1] > 0:  # 평균 활성과 반대 쪽 (위 docstring)
            p = -p
        out.append(p.reshape(a.shape[1:]))
    return np.float32(out)


eigen_cam.get_2d_projection = projection  # 라이브러리 EigenCAM이 이 함수를 부름


class FirstTensor(torch.nn.Module):
    """YOLO 출력(튜플·리스트)에서 첫 텐서만: pytorch-grad-cam은 텐서 출력을 가정한다 (EigenCAM은 값을 쓰지 않음)."""

    def __init__(self, m: torch.nn.Module):
        super().__init__()
        self.m = m

    def forward(self, x):
        o = self.m(x)
        while isinstance(o, (list, tuple)):
            o = o[0]
        return o


def read_frames(video: Path, idxs: list[int]) -> dict[int, np.ndarray]:
    """처음부터 순서대로 읽어 번호를 센다 (seek 금지, CLAUDE.md 11)."""
    cap, want, out, i = cv2.VideoCapture(str(video)), set(idxs), {}, 0
    while want and cap.grab():
        if i in want:
            out[i] = cap.retrieve()[1]
            want.discard(i)
        i += 1
    cap.release()
    return out


def draw_dets(img: np.ndarray, dets: list[dict]) -> np.ndarray:
    out = img.copy()
    for d in dets:
        x1, y1, x2, y2 = map(int, d["bbox_img"])
        col = (0, 200, 0) if d["conf"] >= 0.5 else (0, 200, 255) if d["conf"] >= 0.25 else (0, 0, 255)
        cv2.rectangle(out, (x1, y1), (x2, y2), col, 2)
        cv2.putText(out, f"{CLS_NAMES.get(d['cls'], d['cls'])} {d['conf']:.2f}", (x1, max(14, y1 - 5)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.55, col, 2, cv2.LINE_AA)
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--clip", required=True)
    ap.add_argument("--frames", type=int, nargs="+", required=True, help="프레임 번호 (원본 30fps 기준)")
    ap.add_argument("--slot", default=None, help="이 칸 주변을 확대해 아래에 붙임 (예: A06)")
    ap.add_argument("--config", default="configs/default.yaml")
    ap.add_argument("--data", default="data")
    ap.add_argument("--out", default="outputs/xai")
    ap.add_argument("--layers", type=int, nargs="+", default=[10, 19], help="YOLO 층 번호 (기본 10 백본 끝 + 19 넥 P4, docstring 참고)")
    a = ap.parse_args()

    cfg, clip = load_config(a.config), Path(a.clip)
    meta = load_clip_meta(clip)
    yolo = load_model(cfg)
    net = yolo.model.float().eval().to("cuda" if torch.cuda.is_available() else "cpu")
    cam = EigenCAM(FirstTensor(net), target_layers=[net.model[i] for i in a.layers])
    slot_img = None
    if a.slot:
        cam_d = load_cam(Path(a.data) / "cams" / meta["cam"])
        m = load_map(Path(a.data) / "lots" / meta["lot"])
        poly = next(s["polygon"] for s in m["slots"] if s["id"] == a.slot)
        H = np.asarray(cam_d["H"], float)
        slot_img = np.int32(map_polyline_to_img(poly, H, (cam_d["image_size"][0] / 2, cam_d["image_size"][1] - 1), closed=True))
    Path(a.out).mkdir(parents=True, exist_ok=True)

    for f, frame in sorted(read_frames(clip / "video.mp4", a.frames).items()):
        dets = [d for d in detect_frame(yolo, frame, cfg) if d["conf"] >= cfg["model"]["detect_conf"]]
        h, w = frame.shape[:2]
        s = cfg["model"]["imgsz"] / max(h, w)
        nh, nw = int(np.ceil(h * s / 32) * 32), int(np.ceil(w * s / 32) * 32)  # stride 32 배수로 아래·오른쪽만 채움
        rs = cv2.resize(frame, (round(w * s), round(h * s)))
        pad = cv2.copyMakeBorder(rs, 0, nh - rs.shape[0], 0, nw - rs.shape[1], cv2.BORDER_CONSTANT, value=(114, 114, 114))
        x = torch.from_numpy(cv2.cvtColor(pad, cv2.COLOR_BGR2RGB)).permute(2, 0, 1)[None].float().div(255)
        x = x.to(next(net.parameters()).device)
        heat = cam(input_tensor=x, targets=None)[0][: rs.shape[0], : rs.shape[1]]
        heat = cv2.resize(heat, (w, h))
        over = cv2.cvtColor(show_cam_on_image(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB).astype(np.float32) / 255, heat, use_rgb=True),
                            cv2.COLOR_RGB2BGR)
        left = draw_dets(frame, dets)
        if slot_img is not None:
            for im in (left, over):
                cv2.polylines(im, [slot_img.reshape(-1, 1, 2)], True, (255, 255, 0), 3, cv2.LINE_AA)
        top = np.hstack([left, over])
        cv2.putText(top, f"{clip.name} frame {f}  YOLO (green >=0.5, yellow >=0.25, red <0.25)", (12, 34),
                    cv2.FONT_HERSHEY_SIMPLEX, 1.0, (255, 255, 255), 2, cv2.LINE_AA)
        cv2.putText(top, f"EigenCAM (layers {'+'.join(map(str, a.layers))})", (w + 12, 34), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (255, 255, 255), 2, cv2.LINE_AA)
        if slot_img is not None:  # 칸 주변 확대 (칸 박스의 2.5배 범위)
            x0, y0, bw, bh = cv2.boundingRect(slot_img)
            cx, cy, r = x0 + bw // 2, y0 + bh // 2, int(max(bw, bh) * 1.25)
            xa, xb, ya, yb = max(0, cx - r), min(w, cx + r), max(0, cy - r), min(h, cy + r)
            zoom = np.hstack([left[ya:yb, xa:xb], over[ya:yb, xa:xb]])
            zoom = cv2.resize(zoom, (top.shape[1], round(zoom.shape[0] * top.shape[1] / zoom.shape[1])))
            top = np.vstack([top, zoom])
        out = Path(a.out) / f"{clip.name}_f{f}{'_' + a.slot if a.slot else ''}.jpg"
        cv2.imwrite(str(out), top, [cv2.IMWRITE_JPEG_QUALITY, 88])
        print(out, f"검출 {len(dets)}대")


if __name__ == "__main__":
    main()
