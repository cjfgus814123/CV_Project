"""칸 점유 Precision-Recall 곡선과 AP (YOLO 신뢰도 기준을 바꿔 가며 판정).

    python eval/pr_curve.py --clips data/clips/lotA_cam4_a ... --split test

- 검출 캐시(conf >= 0.25)를 읽어 model.conf 를 0.25~0.95로 올려 가며 같은 파이프라인으로 다시 판정한다.
- 클래스별 (빈칸, 점유) Precision·Recall 점 -> AP (VOC all-point), mAP = 두 클래스 AP 평균.
- 주의: 객체 검출의 mAP(박스 IoU 기준)가 아니다. 박스 GT가 없으므로 칸 판정 단위 곡선이다.
  캐시가 0.25 미만을 버려서 곡선은 기준 0.25에서 끝난다 (그 아래 구간은 계산 못 함).
결과: outputs/pr_curve/pr_<split>.json, pr_<split>.png
"""
from __future__ import annotations

import argparse
import json
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from parking.baseline import with_overrides
from parking.detect import cache_name
from parking.io import load_clip_meta, load_config
from parking.pipeline import run

sys.path.insert(0, str(Path(__file__).parent))
from compare import VARIANTS  # noqa: E402
from evaluate import evaluate  # noqa: E402

SHOW = {"proposed": "판정 점 + 가림·트럭 처리 (최종)", "stage1_contact": "지면 접점 + 0.9m (1차만)",
        "baseline_paper2": "영상 박스 중심 (논문 ②)", "proposed_box": "차 바닥 사각형 겹침만"}
NOTE = ("최종: 판정 점(바닥 근점과 지붕 끝 사이 3/4) 칸 + 흰 사각형이 20% 이상 걸친 같은 줄 옆 칸, 나무에 70% 이상 가린 빈칸은 판단불가, 트럭 기준 0.1·높이 2.5m\n"
        "지면 접점 + 0.9m: 바닥 접점을 0.9m 민 점 1개가 든 칸만 점유  |  영상 박스 중심: 검출 박스 중심이 영상 위 칸 안이면 점유  |  트럭 기준은 모든 점에서 0.1로 고정")


def _job(args):
    clip, name, conf, cfg_path, out_root, data = args
    cfg = load_config(cfg_path)
    c = with_overrides(cfg, {**VARIANTS[name][1], "model": {"conf": conf}, "illegal": {"enabled": False}})
    if not (Path(out_root) / clip.name / cache_name(c["sampling"]["fps"])).exists():
        c["sampling"]["fps"] = 2
    run(clip, c, Path(out_root), Path(data), video=False,
        out_dir=Path(out_root) / clip.name / "pr" / f"{name}_{conf:.2f}", verbose=False)


def ap(rec: list[float], prec: list[float]) -> float:
    """VOC 방식 (all-point): Precision을 오른쪽 최댓값으로 감싼 뒤 Recall 0부터 적분.
    가장 작은 Recall 아래 구간은 그 점의 Precision으로 채운다 (측정 못 한 구간)."""
    r, p = np.array(rec, float), np.array(prec, float)
    r, p = r[~np.isnan(p)], p[~np.isnan(p)]  # 예측이 하나도 없어 Precision 정의 안 되는 점은 뺌
    o = np.argsort(r)
    r, p = r[o], p[o]
    p = np.maximum.accumulate(p[::-1])[::-1]
    return float(np.sum(np.diff(np.r_[0.0, r]) * p))


COLORS = {"proposed": "#257de0", "stage1_contact": "#f47230", "baseline_paper2": "#00b894", "proposed_box": "#f2a600"}  # 검증한 4색 (순서 고정)
FONT = "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc"
MARKERS = {"proposed": "o", "stage1_contact": "s", "baseline_paper2": "^", "proposed_box": "D"}


def plot(res: dict, path: Path) -> None:
    """빈칸 PR 곡선 + 기본 기준(0.25)의 핵심 지표 (빈칸 Precision·Accuracy·mAP, 치명 수, 빈자리 수 MAE)."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib import font_manager
    font_manager.fontManager.addfont(FONT)  # 한글 (Noto CJK, .ttc는 자동 등록 안 됨)
    plt.rcParams.update({"font.family": font_manager.FontProperties(fname=FONT).get_name(), "axes.spines.top": False, "axes.spines.right": False,
                         "axes.edgecolor": "#999999", "axes.labelcolor": "#191919", "xtick.color": "#666666",
                         "ytick.color": "#666666", "axes.grid": True, "axes.axisbelow": True, "grid.color": "#e6e6e6", "grid.linewidth": 0.8})
    fig, ax = plt.subplots(2, 2, figsize=(14, 10.5))
    names = list(res)
    base = {v: next(p for p in res[v]["points"] if abs(p["conf"] - 0.25) < 1e-6) for v in names}
    a = ax[0, 0]
    for v, r in res.items():
        pts = sorted(r["points"], key=lambda p: p["free_recall"])
        a.plot([p["free_recall"] for p in pts], [p["free_precision"] for p in pts], color=COLORS[v],
               marker=MARKERS[v], ms=8, lw=2, mec="white", mew=1.5, label=f"{SHOW[v]}  AP {r['ap_free']:.3f}")
    for p in res[names[0]]["points"]:  # 점 = YOLO 신뢰도 기준 하나 (첫 방식에만 숫자, 몰린 0.35~0.55는 생략)
        if 0.3 < p["conf"] < 0.6:
            continue
        a.annotate(f"{p['conf']:.2f}", (p["free_recall"], p["free_precision"]), xytext=(-30, 0),
                   textcoords="offset points", fontsize=8.5, color="#666666", va="center")
    a.set(title="빈칸 Precision-Recall 곡선\n점 하나 = YOLO 신뢰도 기준 하나 (숫자 = 기준값, 0.25에서 0.95로 갈수록 아래로)",
          xlabel="빈칸 Recall (실제 빈칸 중 빈칸으로 맞힌 비율)", ylabel="빈칸 Precision (빈칸 안내 중 실제 빈칸 비율)")
    a.legend(frameon=False, loc="lower left")

    def bars(a, key, title, fmt, ylabel):
        ys = [key(v) for v in names]
        a.bar(range(len(names)), ys, 0.7, color=[COLORS[v] for v in names])
        for i, y in enumerate(ys):
            a.text(i, y, fmt(y), ha="center", va="bottom", fontsize=10, color="#191919")
        a.set_xticks(range(len(names)), [SHOW[v].replace(" (", "\n(") for v in names], fontsize=9)
        a.set(title=title, ylabel=ylabel, ylim=(0, max(ys) * 1.15))
        a.grid(axis="x", visible=False)

    a = ax[0, 1]
    groups = [("빈칸 Precision", lambda v: base[v]["free_precision"]), ("Accuracy", lambda v: base[v]["accuracy"]),
              ("mAP", lambda v: res[v]["map"])]
    w = 0.8 / len(names)
    for i, v in enumerate(names):
        xs = [g + (i - (len(names) - 1) / 2) * w for g in range(len(groups))]
        ys = [f(v) for _, f in groups]
        a.bar(xs, ys, w * 0.9, color=COLORS[v], label=SHOW[v])
        for x, y in zip(xs, ys):
            a.text(x, y + 0.01, f"{y:.3f}", ha="center", fontsize=8, color="#191919", rotation=90, va="bottom")
    a.set_xticks(range(len(groups)), [g for g, _ in groups])
    a.set(ylim=(0, 1.45), title="핵심 지표 (신뢰도 0.25, 높을수록 좋음)", ylabel="값")
    a.grid(axis="x", visible=False)
    a.legend(frameon=False, loc="upper center", ncol=2)
    bars(ax[1, 0], lambda v: base[v]["occ_free"], "치명 실수 수: 차 있는 칸을 빈칸으로 안내 (낮을수록 좋음)",
         lambda y: f"{y:,}", "칸×프레임 수")
    bars(ax[1, 1], lambda v: base[v]["free_count_mae"], "빈자리 수 오차 MAE (낮을수록 좋음)",
         lambda y: f"{y:.2f}", "프레임당 빈자리 수 차이 (칸)")
    fig.text(0.5, 0.005, NOTE, ha="center", va="bottom", fontsize=9, color="#666666")
    fig.tight_layout(rect=(0, 0.04, 1, 1))
    fig.savefig(path, dpi=130)


def main() -> None:
    a_ = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    a_.add_argument("--clips", nargs="+", required=True)
    a_.add_argument("--split", choices=["tune", "test"], default=None)
    a_.add_argument("--config", default="configs/default.yaml")
    a_.add_argument("--data", default="data")
    a_.add_argument("--out", default="outputs")
    a_.add_argument("--variants", nargs="+", default=["proposed", "stage1_contact", "baseline_paper2"])
    a_.add_argument("--confs", nargs="+", type=float, default=[0.25, 0.35, 0.45, 0.55, 0.65, 0.75, 0.85, 0.95])
    a_.add_argument("--workers", type=int, default=12)
    a_.add_argument("--plot-only", action="store_true", help="계산 없이 저장된 json으로 그림만")
    a = a_.parse_args()
    out = Path(a.out) / "pr_curve"
    if a.plot_only:
        res = json.loads((out / f"pr_{a.split or 'all'}.json").read_text())
        clips = [Path(c) for c in a.clips if (Path(c) / "gt_occupancy.csv").exists()
                 and (a.split is None or load_clip_meta(c).get("split") == a.split)]
        for v, r in res.items():  # 예전 json에는 MAE가 없음 -> 저장된 판정 CSV로 채움
            for p in r["points"]:
                if "free_count_mae" not in p:
                    p["free_count_mae"] = evaluate(clips, "occupancy.csv", a.split, Path(a.data), Path(a.out),
                                                   f"pr/{v}_{p['conf']:.2f}")["total"]["free_count_mae"]
        for r in res.values():  # AP는 점에서 다시 계산
            r["ap_free"] = ap([p["free_recall"] for p in r["points"]], [p["free_precision"] for p in r["points"]])
            r["ap_occ"] = ap([p["occ_recall"] for p in r["points"]], [p["occ_precision"] for p in r["points"]])
            r["map"] = (r["ap_free"] + r["ap_occ"]) / 2
            print(f"AP 빈칸 {r['ap_free']:.3f}  AP 점유 {r['ap_occ']:.3f}  mAP {r['map']:.3f}")
        (out / f"pr_{a.split or 'all'}.json").write_text(json.dumps(res, ensure_ascii=False, indent=1))
        plot(res, out / f"pr_{a.split or 'all'}.png")
        return
    clips = [Path(c) for c in a.clips if (Path(c) / "gt_occupancy.csv").exists()
             and (a.split is None or load_clip_meta(c).get("split") == a.split)]
    jobs = [(c, v, t, a.config, a.out, a.data) for v in a.variants for t in a.confs for c in clips]
    with ProcessPoolExecutor(a.workers) as ex:
        for i, _ in enumerate(ex.map(_job, jobs), 1):
            print(f"\r{i}/{len(jobs)}", end="", flush=True)
    print()
    res = {}
    for v in a.variants:
        pts = []
        for t in a.confs:
            m = evaluate(clips, "occupancy.csv", a.split, Path(a.data), Path(a.out), f"pr/{v}_{t:.2f}")["total"]
            pts.append({"conf": t, **{k: m[k] for k in ("free_precision", "free_recall", "occ_precision",
                                                         "occ_recall", "accuracy", "free_f1", "occ_free", "free_occ",
                                                         "free_count_mae")}})
        ap_f = ap([p["free_recall"] for p in pts], [p["free_precision"] for p in pts])
        ap_o = ap([p["occ_recall"] for p in pts], [p["occ_precision"] for p in pts])
        res[v] = {"points": pts, "ap_free": ap_f, "ap_occ": ap_o, "map": (ap_f + ap_o) / 2}
        print(f"{v:18s} AP 빈칸 {ap_f:.3f}  AP 점유 {ap_o:.3f}  mAP {(ap_f + ap_o) / 2:.3f}")
    out.mkdir(parents=True, exist_ok=True)
    (out / f"pr_{a.split or 'all'}.json").write_text(json.dumps(res, ensure_ascii=False, indent=1))
    plot(res, out / f"pr_{a.split or 'all'}.png")
    print(f"-> {out}")


if __name__ == "__main__":
    main()
