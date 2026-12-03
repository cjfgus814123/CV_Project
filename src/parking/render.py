"""Split-View 영상, 2D 맵 그리기 (CLAUDE.md 5.6).

색: 빈칸 초록, 점유 빨강, 침범 노랑(2차), 판단불가 회색. 가시 비율이 낮은(불확실) 칸은 이름 뒤에 '?'.
"""
from __future__ import annotations

import cv2
import numpy as np

from parking.occupancy import ENCROACH, FREE, OCCUPIED, UNKNOWN

ILLEGAL_COLOR = (0, 140, 255)  # 3차 불법주차: 주황
STATE_COLOR = {FREE: (0, 200, 0), OCCUPIED: (0, 0, 230), ENCROACH: (0, 220, 255), UNKNOWN: (150, 150, 150)}


def _fill(img: np.ndarray, polys: dict[str, list[np.ndarray]], states: dict[str, int], uncertain: set[str],
          alpha: float, thick: int, font: float) -> np.ndarray:
    """칸 다각형(픽셀 좌표 조각 목록)을 상태 색으로 반투명 채우고 테두리·이름을 그린다."""
    over = img.copy()
    for sid, pieces in polys.items():
        col = STATE_COLOR[states.get(sid, UNKNOWN)]
        for p in pieces:
            if len(p) >= 3:
                cv2.fillPoly(over, [np.int32(p)], col)
    out = cv2.addWeighted(over, alpha, img, 1 - alpha, 0)
    for sid, pieces in polys.items():
        col = STATE_COLOR[states.get(sid, UNKNOWN)]
        for p in pieces:
            cv2.polylines(out, [np.int32(p)], True, col, thick, cv2.LINE_AA)
        if pieces:
            c = np.concatenate(pieces).mean(0)
            label = sid + ("?" if sid in uncertain else "")
            cv2.putText(out, label, (int(c[0]) - 14, int(c[1]) + 5), cv2.FONT_HERSHEY_SIMPLEX, font, (255, 255, 255),
                        1, cv2.LINE_AA)
    return out


BOX3D_COLOR = (255, 128, 255)  # 연분홍 (BGR)
CLS_NAMES = {2: "car", 5: "bus", 7: "truck"}  # COCO


OCC_COLOR = (200, 0, 140)  # 고정 물체(나무·기둥) 마스크 테두리: 보라 (BGR)


def draw_frame_view(frame_img: np.ndarray, dets: list[dict], slots_img: dict, states: dict[str, int],
                    uncertain: set[str] = frozenset(), occ_contours: list | None = None) -> np.ndarray:
    """왼쪽: 원본 + 칸 폴리곤(H^-1로 투영) + 고정 물체 테두리 + 검출 껍질·라벨 + 판정 점(채운 원).
    dets에는 'contact_img', 'slot', 'truncated'가 있어야 함. 'decision_img'(판정 점을 H^-1로 바닥에 되돌린 점)가 있으면 그린다."""
    out = _fill(frame_img, slots_img, states, uncertain, 0.3, 2, 0.5)
    if occ_contours:
        cv2.polylines(out, occ_contours, True, OCC_COLOR, 2, cv2.LINE_AA)
    for d in dets:
        if d["mask_polys_img"]:
            hull = cv2.convexHull(np.concatenate([np.int32(p) for p in d["mask_polys_img"]]))
            cv2.polylines(out, [hull], True, (255, 220, 0), 1, cv2.LINE_AA)
        if "box3d_img" in d:  # (비교용) 3D 박스 철사틀: 밑면 4점 + 윗면 4점
            q = np.int32(d["box3d_img"])
            for a, b in [(i, (i + 1) % 4) for i in range(4)] + [(i + 4, (i + 1) % 4 + 4) for i in range(4)] + [(i, i + 4) for i in range(4)]:
                cv2.line(out, tuple(q[a]), tuple(q[b]), BOX3D_COLOR, 1, cv2.LINE_AA)
        if "conf" in d:  # YOLO 클래스·신뢰도 (박스 왼쪽 위)
            x1, y1 = np.int32(d["bbox_img"][:2])
            txt = f"{CLS_NAMES.get(d.get('cls'), d.get('cls'))} {d['conf']:.2f}"
            cv2.putText(out, txt, (x1, y1 - 3), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 0, 0), 3, cv2.LINE_AA)
            cv2.putText(out, txt, (x1, y1 - 3), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 1, cv2.LINE_AA)
        col = (0, 255, 255) if d["slot"] else (255, 0, 255)  # 칸에 배정 안 된 접점(통로 등)은 자홍
        if d.get("illegal"):
            col = ILLEGAL_COLOR
        dp = tuple(np.int32(d.get("decision_img", d["contact_img"])))  # 판정 점 (없으면 바닥 접점)
        cv2.circle(out, dp, 6, col, -1)
        if d["truncated"]:
            cv2.circle(out, dp, 10, col, 1)
        if d.get("track_id") is not None:  # 3차: ByteTrack ID
            x, y = dp
            cv2.putText(out, str(d["track_id"]), (x + 8, y - 6), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 0), 4, cv2.LINE_AA)
            cv2.putText(out, str(d["track_id"]), (x + 8, y - 6), cv2.FONT_HERSHEY_SIMPLEX, 0.7, col, 2, cv2.LINE_AA)
    return out


def draw_map_view(bev_img: np.ndarray, slots_bev: dict, states: dict[str, int], contacts_bev: np.ndarray,
                  uncertain: set[str] = frozenset(), footprints_bev: list | None = None,
                  zones_bev: list | None = None, illegal: list[bool] | None = None,
                  track_ids: list | None = None, boxes_bev: list | None = None) -> np.ndarray:
    """오른쪽: map_bev 위 칸 상태 색칠 + (2차) 차 바닥 사각형 + (3차) 통로·금지구역 테두리 + 접점 (불법주차는 주황)."""
    out = _fill(bev_img, slots_bev, states, uncertain, 0.45, 1, 0.38)
    for z in zones_bev or []:
        cv2.polylines(out, [np.int32(z).reshape(-1, 1, 2)], True, (200, 200, 200), 1, cv2.LINE_AA)
    for fp in footprints_bev or []:
        cv2.polylines(out, [np.int32(fp).reshape(-1, 1, 2)], True, (255, 255, 255), 1, cv2.LINE_AA)
    for bx in boxes_bev or []:  # (비교용) 3D 박스 밑면
        cv2.polylines(out, [np.int32(bx).reshape(-1, 1, 2)], True, BOX3D_COLOR, 1, cv2.LINE_AA)
    for i, p in enumerate(np.asarray(contacts_bev).reshape(-1, 2)):
        bad = bool(illegal and illegal[i])
        cv2.circle(out, tuple(np.int32(p)), 7 if bad else 4, ILLEGAL_COLOR if bad else (0, 255, 255), -1)
        if track_ids and track_ids[i] is not None:
            cv2.putText(out, str(track_ids[i]), (int(p[0]) + 6, int(p[1]) - 4), cv2.FONT_HERSHEY_SIMPLEX, 0.4,
                        ILLEGAL_COLOR if bad else (255, 255, 255), 1, cv2.LINE_AA)
    return out


LEGEND = [("decision point", "dot"), ("mask hull", (255, 220, 0)), ("tree/pole mask", OCC_COLOR)]


def draw_legend(img: np.ndarray) -> np.ndarray:
    """왼쪽 그림 왼쪽 아래 범례 (영문: OpenCV 글꼴)."""
    x, y = 10, img.shape[0] - 12 - 26 * (len(LEGEND) - 1)
    cv2.rectangle(img, (x - 6, y - 20), (x + 230, img.shape[0] - 4), (0, 0, 0), -1)
    for name, mark in LEGEND:
        if mark == "dot":
            cv2.circle(img, (x + 10, y - 6), 7, (0, 255, 255), -1)
        else:
            cv2.line(img, (x, y - 6), (x + 22, y - 6), mark, 2, cv2.LINE_AA)
        cv2.putText(img, name, (x + 32, y), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1, cv2.LINE_AA)
        y += 26
    return img


def split_view(left: np.ndarray, right: np.ndarray, header: str, height: int = 720) -> np.ndarray:
    """두 그림을 같은 높이로 맞춰 나란히 + 위쪽 정보 줄."""
    scale = lambda im: cv2.resize(im, (round(im.shape[1] * height / im.shape[0]), height), interpolation=cv2.INTER_AREA)
    out = np.hstack([scale(left), scale(right)])
    bar = np.zeros((44, out.shape[1], 3), np.uint8)
    cv2.putText(bar, header, (12, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2, cv2.LINE_AA)
    return np.vstack([bar, out])
