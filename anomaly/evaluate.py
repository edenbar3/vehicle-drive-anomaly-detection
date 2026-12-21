"""End-to-end evaluation: raw scores -> vehicle/frame/clip scores -> metrics + figures.

    python -m anomaly.evaluate --split test

Steps:
  1. get ``raw_score`` for train, val and the requested split:
       --source nn       read data/scores/scores_{split}.parquet (written by the NN)
       --source baseline compute the Kalman baseline (cached in data/scores_baseline/)
       --source auto     (default) nn if all three NN files exist, else baseline
  2. fit the normalizer on TRAIN, choose tau on VAL normal clips, freeze both
     (results/scoring_params.json);
  3. score the split, compute metrics (results/metrics.json) and figures
     (results/figures/), and save frame/clip scores for the demo.
"""
from __future__ import annotations

import argparse
import json
from dataclasses import asdict
from pathlib import Path

import pandas as pd

from anomaly import metrics as M
from anomaly import plots
from anomaly.baseline import compute_baseline_scores
from anomaly.scoring import ScoringConfig, ScoringParams, fit_params, score_split

SPLITS = ["train", "val", "test"]


def load_metadata(data_dir: Path) -> pd.DataFrame:
    path = data_dir / "videos_metadata.parquet"
    if not path.exists():
        raise SystemExit(f"{path} not found. Download the Drive files into {data_dir}/ "
                         "or run: python scripts/make_fake_data.py")
    meta = pd.read_parquet(path)
    if "num_frames" not in meta:
        meta["num_frames"] = 0          # frame grid then falls back to the last scored frame
    return meta


def resolve_source(source: str, scores_dir: Path) -> str:
    if source != "auto":
        return source
    have_nn = all((scores_dir / f"scores_{s}.parquet").exists() for s in SPLITS)
    return "nn" if have_nn else "baseline"


def load_scores(split: str, source: str, data_dir: Path, scores_dir: Path,
                baseline_dir: Path) -> pd.DataFrame:
    if source == "nn":
        path = scores_dir / f"scores_{split}.parquet"
        if not path.exists():
            raise SystemExit(f"{path} not found (expected NN output, see anomaly/README.md)")
        return pd.read_parquet(path)
    if source == "baseline":
        return compute_baseline_scores(data_dir, split, baseline_dir)
    raise ValueError(f"unknown source {source!r}")


def fit_and_save_params(meta, source, data_dir, scores_dir, baseline_dir, cfg,
                        params_path: Path) -> ScoringParams:
    train = load_scores("train", source, data_dir, scores_dir, baseline_dir)
    val = load_scores("val", source, data_dir, scores_dir, baseline_dir)
    params = fit_params(train, val, meta[meta["split"] == "val"], cfg, source=source)
    params.to_json(params_path)
    return params


def get_params(data_dir=Path("data"), scores_dir=Path("data/scores"),
               baseline_dir=Path("data/scores_baseline"), results_dir=Path("results"),
               source="auto", refit=False) -> ScoringParams:
    """Load frozen params from results/, or fit them (used by the demo)."""
    path = results_dir / "scoring_params.json"
    if path.exists() and not refit:
        return ScoringParams.from_json(path)
    meta = load_metadata(data_dir)
    return fit_and_save_params(meta, resolve_source(source, scores_dir), data_dir, scores_dir,
                               baseline_dir, ScoringConfig(), path)


def run(split: str, data_dir: Path, scores_dir: Path, baseline_dir: Path, results_dir: Path,
        source: str, cfg: ScoringConfig, make_figures: bool = True) -> dict:
    meta = load_metadata(data_dir)
    source = resolve_source(source, scores_dir)
    params = fit_and_save_params(meta, source, data_dir, scores_dir, baseline_dir, cfg,
                                 results_dir / "scoring_params.json")

    split_meta = meta[meta["split"] == split]
    scores = load_scores(split, source, data_dir, scores_dir, baseline_dir)
    _, frames, clips = score_split(scores, split_meta, params)
    k = cfg.alarm_k
    m = M.compute_metrics(frames, clips, split_meta, params.tau, k)

    report = {
        "split": split,
        "score_source": source,
        "fake_data": (data_dir / "FAKE_DATA.txt").exists(),
        "scoring_config": asdict(cfg),
        "normalizer": asdict(params.normalizer),
        "threshold_selection": f"tau chosen on val normal clips at target FAR "
                               f"{cfg.target_far:.0%}, then frozen",
        **m,
    }
    if split == "val":
        report["warning"] = "tau was chosen on val: these val numbers are optimistic"

    results_dir.mkdir(parents=True, exist_ok=True)
    (results_dir / "metrics.json").write_text(json.dumps(report, indent=2))
    frames.to_parquet(results_dir / f"frame_scores_{split}.parquet", index=False)
    clips_i = M.add_clip_info(clips, split_meta)
    clips_i.to_parquet(results_dir / f"clip_scores_{split}.parquet", index=False)

    if make_figures:
        fl = M.add_frame_labels(frames, split_meta)
        report["figures"] = [str(p) for p in
                             plots.make_all(fl, clips_i, report, results_dir / "figures")]
        (results_dir / "metrics.json").write_text(json.dumps(report, indent=2))
    return report


def _fmt(x, pct=False, unit=""):
    if x is None:
        return "n/a"
    return f"{100 * x:.1f}%" if pct else f"{x:.3f}{unit}"


def print_summary(r: dict) -> None:
    print(f"\n=== {r['split']} split | scores: {r['score_source']}"
          f"{' | FAKE DATA' if r['fake_data'] else ''} ===")
    print(f"clips {r['n_clips']}  frames {r['n_frames']}  tau {r['tau']:.3f}  k {r['alarm_k']}")
    print(f"Frame ROC-AUC {_fmt(r['frame_roc_auc'])}   Frame AP {_fmt(r['frame_ap'])}")
    print(f"Clip  ROC-AUC {_fmt(r['clip_roc_auc'])}   Clip  AP {_fmt(r['clip_ap'])}")
    print(f"False alarm rate {_fmt(r['false_alarm_rate'], pct=True)} of normal clips, "
          f"{_fmt(r['false_alarms_per_minute'])} alarms/min")
    pb = r["pct_detected_before_crash"]
    print(f"Crashes detected before impact: {'n/a' if pb is None else f'{pb:.1f}%'}; "
          f"TTA mean {_fmt(r['tta_mean_s'], unit=' s')}, median {_fmt(r['tta_median_s'], unit=' s')}")
    for by, groups in r["breakdown"].items():
        for g, v in groups.items():
            p = v["pct_detected_before_crash"]
            print(f"  {by}={g:<8} n={v['n_crash_clips']:<4} clip AUC {_fmt(v['clip_roc_auc'])} "
                  f"detected-before {'n/a' if p is None else f'{p:.0f}%'} "
                  f"TTA {_fmt(v['tta_mean_s'], unit=' s')}")
    print("Saved results/metrics.json" + (" and results/figures/" if r.get("figures") else ""))


def main():
    ap = argparse.ArgumentParser(description="Evaluate anomaly scores on a split")
    ap.add_argument("--split", choices=SPLITS[1:], default="test")
    ap.add_argument("--source", choices=["auto", "nn", "baseline"], default="auto")
    ap.add_argument("--data_dir", type=Path, default=Path("data"))
    ap.add_argument("--scores_dir", type=Path, default=Path("data/scores"))
    ap.add_argument("--baseline_dir", type=Path, default=Path("data/scores_baseline"))
    ap.add_argument("--results_dir", type=Path, default=Path("results"))
    d = ScoringConfig()
    ap.add_argument("--frame_agg", choices=["max", "topk"], default=d.frame_agg)
    ap.add_argument("--top_k", type=int, default=d.top_k)
    ap.add_argument("--smoothing", choices=["ma", "ema", "none"], default=d.smoothing)
    ap.add_argument("--smooth_window", type=int, default=d.smooth_window)
    ap.add_argument("--ema_alpha", type=float, default=d.ema_alpha)
    ap.add_argument("--alarm_k", type=int, default=d.alarm_k)
    ap.add_argument("--target_far", type=float, default=d.target_far)
    ap.add_argument("--no_figures", action="store_true")
    a = ap.parse_args()
    cfg = ScoringConfig(transform=d.transform, frame_agg=a.frame_agg, top_k=a.top_k,
                        smoothing=a.smoothing, smooth_window=a.smooth_window,
                        ema_alpha=a.ema_alpha, alarm_k=a.alarm_k, target_far=a.target_far)
    report = run(a.split, a.data_dir, a.scores_dir, a.baseline_dir, a.results_dir, a.source, cfg,
                 make_figures=not a.no_figures)
    print_summary(report)


if __name__ == "__main__":
    main()
