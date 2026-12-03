"""베이스라인(논문 ②) vs 제안 방식, ablation 표 (CLAUDE.md 8).

    python eval/compare.py --clips data/clips/lotA_cam3_mid
    python eval/compare.py --clips data/clips/lotA_* --split test

같은 검출 캐시·같은 GT로 설정만 바꿔 파이프라인을 다시 돌린다 (영상 없이 CSV만, clip당 수십 초).
결과: outputs/<clip>/variants/<이름>/occupancy.csv, 표는 outputs/compare_<split>.md
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

from parking.baseline import BASELINE, with_overrides
from parking.io import load_clip_meta, load_config
from parking.detect import cache_name
from parking.pipeline import run

sys.path.insert(0, str(Path(__file__).parent))
from evaluate import evaluate  # noqa: E402

# 이름: (설명, 설정 덮어쓰기). 기본 설정 = 제안 방식 (configs/default.yaml)
S1 = {"footprint": {"enabled": False}}  # 1차만 (접점 1개로 판정)
VARIANTS = {
    "proposed": ("제안 (1차+2차): 접점 칸 항상 점유 + 사각형 20% 겹친 같은 줄 옆 칸, 침범 25% (사각형·3D 박스 둘 다) + 다수결", {}),
    "proposed_box": ("제안, 점유 = 사각형 겹침만 (2026-12-02 이전 기본)", {"footprint": {"occupy_mode": "box"}}),
    "proposed_contact": ("제안, 점유 = 접점 칸 항상 + 사각형 20% 칸", {"footprint": {"occupy_mode": "contact"}}),
    "proposed_contact_adj": ("제안, 점유 = 접점 칸 항상 + 사각형 20% 칸 중 같은 줄 옆 칸만", {"footprint": {"occupy_mode": "contact_adjacent"}}),
    "proposed_rect": ("제안, 침범도 사각형만 (2026-11-26 이전 기본)", {"footprint": {"method": "rect"}}),
    "proposed_occupy0.15": ("제안, 점유 겹침 기준 15% (논문 ③)", {"footprint": {"tau_occupy": 0.15}}),
    "proposed_no_smooth": ("제안, 시간 보정 없음", {"occupancy": {"smooth_sec": 0}}),
    "proposed_straddle0.15": ("제안, 침범 기준 15% (논문 ③)", {"footprint": {"tau_occupy": 0.15, "tau_straddle": 0.15}}),
    "stage1_contact": ("1차만: 지면 접점 + 깊이 오프셋 0.9m + 맵 판정 + 다수결", S1),
    "stage1_offset_0": ("1차만, 깊이 오프셋 없음 (원래 설계)", {**S1, "contact": {"depth": "offset", "depth_offset_m": 0.0}}),
    "stage1_offset_0.9": ("1차만, 시선 방향 0.9m (2026-12-03 이전 판정 점)", {**S1, "contact": {"depth": "offset", "depth_offset_m": 0.9}}),
    "proposed_offset_0.9": ("제안, 판정 점 = 시선 방향 0.9m (2026-12-03 이전)", {"contact": {"depth": "offset", "depth_offset_m": 0.9}}),
    "stage1_bbox_bottom": ("1차만, 접점 = 박스 아래변 중앙", {**S1, "contact": {"mode": "bbox_bottom_center", "depth": "offset"}}),
    "paper_laptiev": ("Laptiev 외 (2026): 열마다 가장 아래 픽셀의 맵 평균 + 칸 안 접점 비율 < 0.5면 침범",
                      {"contact": {"mode": "mask_lowest_mean", "depth": "offset", "depth_offset_m": 0.0}, "footprint": {"enabled": False},
                       "occupancy": {"boundary_tol_m": 0.0, "smooth_sec": 0}, "quality": {"enabled": True}}),
    "box3d": ("제안 + 차 바닥 = 3D 박스 맞추기 밑면 (BoxCars 계열, 카메라 = H + K)", {"footprint": {"method": "box3d"}}),
    "slot_volume": ("Masmoudi 외: 칸 3D 상자의 안 가려진 부분이 마스크로 덮인 비율 >= 0.5", {"slot_volume": {"enabled": True}}),
    "baseline_paper2": ("베이스라인(논문 ②): 박스 중심, 허용 거리 0, 시간 보정 없음", BASELINE),
    "baseline_smooth": ("베이스라인 + 다수결", {**BASELINE, "occupancy": {**BASELINE["occupancy"], "smooth_sec": 2.5}}),
}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--clips", nargs="+", required=True)
    ap.add_argument("--split", choices=["tune", "test"], default=None)
    ap.add_argument("--config", default="configs/default.yaml")
    ap.add_argument("--data", default="data")
    ap.add_argument("--out", default="outputs")
    ap.add_argument("--variants", nargs="+", default=None, help="돌릴 방식 이름 (기본 전부)")
    a = ap.parse_args()

    cfg, out_root, data = load_config(a.config), Path(a.out), Path(a.data)
    clips = [Path(c) for c in a.clips if (Path(c) / "gt_occupancy.csv").exists()
             and (a.split is None or load_clip_meta(c).get("split") == a.split)]
    if not clips:
        raise SystemExit("GT(gt_occupancy.csv)가 있는 clip이 없음")
    rows = []
    for name, (desc, ov) in VARIANTS.items():
        if a.variants and name not in a.variants:
            continue
        for clip in clips:
            c = with_overrides(cfg, ov)
            # 설정 fps의 검출 캐시가 없고 2fps 캐시만 있으면 2fps로 (새 GPU 검출을 돌리지 않음)
            if not (out_root / clip.name / cache_name(c["sampling"]["fps"])).exists() and \
                    (out_root / clip.name / cache_name(2)).exists():
                c["sampling"]["fps"] = 2
            run(clip, c, out_root, data, video=False,
                out_dir=out_root / clip.name / "variants" / name, verbose=False)
        t = evaluate(clips, "occupancy.csv", a.split, data, out_root, f"variants/{name}")["total"]
        rows.append((name, desc, t))
        print(f"{name:22s} 빈칸P {t['free_precision']:.3f}  빈칸R {t['free_recall']:.3f}  "
              f"점유R {t['occ_recall']:.3f}  Acc {t['accuracy']:.3f}  MAE {t['free_count_mae']:.2f}  "
              f"점유→빈(치명) {t['occ_free']}  빈→점유 {t['free_occ']}  침범 P {t['enc_precision']:.2f} R {t['enc_recall']:.2f} "
              f"(맞음 {t['enc_tp']} 오경보 {t['enc_fp']} 놓침 {t['enc_fn']})  장면: 맞음 {t['ev_tp']} 놓침 {t['ev_fn']} 오경보 {t['ev_fp']}")

    md = [f"# 방식 비교 (split={a.split or 'all'}, clips: {', '.join(c.name for c in clips)})", "",
          f"GT {rows[0][2]['frames']}프레임, 칸 판정 {rows[0][2]['n']}건. 설정: {a.config}", "",
          "| 방식 | 설명 | 빈칸 Precision | 빈칸 Recall | 빈칸 F1 | 점유 Recall | Accuracy | 빈자리 수 MAE | 점유→빈칸 (치명) | 빈칸→점유 | 침범 Precision | 침범 Recall | 침범 칸 맞음/오경보/놓침 | 침범 장면 맞음/놓침/오경보 |",
          "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    md += [f"| {n} | {d} | {t['free_precision']:.3f} | {t['free_recall']:.3f} | {t['free_f1']:.3f} | "
           f"{t['occ_recall']:.3f} | {t['accuracy']:.3f} | {t['free_count_mae']:.2f} | {t['occ_free']} | {t['free_occ']} | "
           f"{t['enc_precision']:.3f} | {t['enc_recall']:.3f} | {t['enc_tp']}/{t['enc_fp']}/{t['enc_fn']} | "
           f"{t['ev_tp']}/{t['ev_fn']}/{t['ev_fp']} |" for n, d, t in rows]
    path = out_root / f"compare_{a.split or 'all'}.md"
    path.write_text("\n".join(md) + "\n", encoding="utf-8")
    print(f"-> {path}")


if __name__ == "__main__":
    main()
