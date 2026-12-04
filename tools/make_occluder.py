"""cam 기준 프레임에서 고정 물체(나무·기둥·간판 등) 마스크를 만든다 -> data/cams/<cam>/occluder.png (+ occluder_check.jpg).

SegFormer (ADE20K 150클래스) 의미 분할. 1920x1080 프레임을 겹치는 타일 6장(720x1080)으로 나눠 해상도를 유지하고,
겹친 부분은 logit 평균. 판정에서는 occlusion.tau 이상 덮인 칸에 차가 안 보이면 판단불가 (pipeline.slot_occlusion).

    python tools/make_occluder.py --cams lotA_cam4 lotA_cam5
"""
from __future__ import annotations

import argparse
from pathlib import Path

import cv2
import numpy as np

# ADE20K 클래스 이름(';' 앞 첫 단어) 중 칸을 가리는 고정 물체
OCC_CLASSES = ("tree", "plant", "pole", "column", "signboard", "palm", "streetlight", "awning", "canopy", "pillar")


def tiles(h: int, w: int, th: int = 720, tw: int = 1080) -> list[tuple[int, int]]:
    """세로 2줄 x 가로 3칸, 서로 겹치는 타일의 왼쪽 위 좌표."""
    ys = sorted({0, max(h - th, 0)})
    xs = sorted({0, max((w - tw) // 2, 0), max(w - tw, 0)})
    return [(y, x) for y in ys for x in xs]


def segment(img_rgb: np.ndarray, proc, model, device: str) -> np.ndarray:
    """타일별 logit을 원래 크기로 키워 평균 -> 픽셀별 클래스 번호 (H, W)."""
    import torch
    h, w = img_rgb.shape[:2]
    n = model.config.num_labels
    logit = np.zeros((n, h, w), np.float32)
    cnt = np.zeros((h, w), np.float32)
    for y0, x0 in tiles(h, w):
        t = img_rgb[y0:y0 + 720, x0:x0 + 1080]
        with torch.no_grad():
            o = model(**{k: v.to(device) for k, v in proc(images=t, return_tensors="pt").items()}).logits
        o = torch.nn.functional.interpolate(o, size=t.shape[:2], mode="bilinear")[0].cpu().numpy()
        logit[:, y0:y0 + t.shape[0], x0:x0 + t.shape[1]] += o
        cnt[y0:y0 + t.shape[0], x0:x0 + t.shape[1]] += 1
    return (logit / cnt).argmax(0)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--cams", nargs="+", required=True, help="cam id (data/cams/<cam>/ref_frame.png 필요)")
    ap.add_argument("--data", default="data")
    ap.add_argument("--model", default="nvidia/segformer-b5-finetuned-ade-640-640")
    ap.add_argument("--classes", nargs="+", default=list(OCC_CLASSES))
    a = ap.parse_args()

    import torch
    from transformers import SegformerForSemanticSegmentation, SegformerImageProcessor
    device = "cuda" if torch.cuda.is_available() else "cpu"
    proc = SegformerImageProcessor.from_pretrained(a.model)
    model = SegformerForSemanticSegmentation.from_pretrained(a.model).to(device).eval()
    lab = model.config.id2label
    occ_ids = [k for k, v in lab.items() if v.split(";")[0] in a.classes]

    for cam in a.cams:
        d = Path(a.data) / "cams" / cam
        img = cv2.cvtColor(cv2.imread(str(d / "ref_frame.png")), cv2.COLOR_BGR2RGB)
        seg = segment(img, proc, model, device)
        occ = np.isin(seg, occ_ids).astype(np.uint8) * 255
        cv2.imwrite(str(d / "occluder.png"), occ)
        vis = img.copy()
        vis[occ > 0] = (0.5 * vis[occ > 0] + 0.5 * np.array([255, 0, 255])).astype(np.uint8)
        cv2.imwrite(str(d / "occluder_check.jpg"), cv2.cvtColor(vis, cv2.COLOR_RGB2BGR))
        print(cam, f"가림 {occ.mean() / 2.55:.1f}%", {lab[k]: int((seg == k).sum()) for k in occ_ids if (seg == k).any()})


if __name__ == "__main__":
    main()
