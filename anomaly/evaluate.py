"""End-to-end evaluation: raw scores -> vehicle/frame/clip scores -> metrics + figures.

    python -m anomaly.evaluate --split test

Scorers (where ``raw_score`` comes from):
    kalman    Kalman residual on the raw detections        (anomaly/baseline.py)
    features  acceleration / jerk / TTC on member 2's features (anomaly/feature_baseline.py)
    nn_<cfg>  member 3's network, one scorer per configuration
              (data/nn_member3/{split}_vehicle_scores_<cfg>.csv, see anomaly/nn_import.py)
    nn        data/scores/scores_{split}.parquet, NN scores written directly in the interface format

``--scorer auto`` (default): if any NN has scores for val and test (train is
optional), the NN is used; with several NN configurations, the best one on
VAL. Otherwise the best baseline on VAL is used. "Best on VAL" = warns early
for the most VAL crashes at the val-chosen threshold (tie-break: val frame
ROC-AUC). Choosing on val, never on test, keeps the test numbers
honest. Every available scorer is still evaluated on the split and compared
in results/scorer_comparison.{csv,md}.

For each scorer: the normaliser and the risk scale are fitted on TRAIN (for the
NN without train scores: on VAL normal clips), tau on VAL normal clips, then
frozen for the evaluated split.
"""
from __future__ import annotations

import argparse
import json
import shutil
from dataclasses import asdict

import pandas as pd

from anomaly import metrics as M
from anomaly import plots
from anomaly.config import SPLITS, DataPaths, is_nn, nn_config
from anomaly.scoring import ScoringConfig, ScoringParams, fit_params, score_split

SCORER_INFO = {
    "kalman": "Baseline 1: Kalman-filter prediction residual on raw YOLO boxes",
    "features": "Baseline 2: acceleration, jerk, velocity change and lead-vehicle TTC "
                "(member 2's Kalman features)",
    "nn": "Neural network (LSTM) trained on normal driving (member 3)",
}
SCORER_NAME = {"kalman": "Motion-prediction baseline", "features": "Motion-features baseline",
               "nn": "Neural network"}


def scorer_info(scorer: str) -> str:
    """One-line description of a scorer, for reports."""
    cfg = nn_config(scorer)
    if cfg is not None:
        return f"{SCORER_INFO['nn']}, configuration {cfg}"
    return SCORER_INFO.get(scorer, scorer)


def scorer_name(scorer: str) -> str:
    """Short display name, e.g. 'Neural network (k6_m4)'."""
    cfg = nn_config(scorer)
    if cfg is not None:
        return f"{SCORER_NAME['nn']} ({cfg})"
    return SCORER_NAME.get(scorer, scorer)
SELECTION_METRIC = "pct_detected_before_crash"
TIEBREAK_METRIC = "frame_roc_auc"


# --------------------------------------------------------------------------- #
# Inputs
# --------------------------------------------------------------------------- #
def load_metadata(paths: DataPaths) -> pd.DataFrame:
    if not paths.metadata.exists():
        raise SystemExit(f"{paths.metadata} not found: it is required for labels and "
                         "crash_start_frame. Run `python scripts/download_data.py`.")
    meta = pd.read_parquet(paths.metadata)
    if "num_frames" not in meta:
        meta["num_frames"] = 0          # frame grid then falls back to the last scored frame
    return meta


def sync_nn_scores(paths: DataPaths) -> None:
    """Convert member 3's CSVs to scores_*.parquet if they are new (cheap if up to date)."""
    if paths.nn_csv_configs():
        from anomaly.nn_import import import_all
        import_all(paths)


def available_scorers(paths: DataPaths) -> list[str]:
    sync_nn_scores(paths)
    out = []
    if all(paths.detections(s).exists() for s in SPLITS):
        out.append("kalman")
    if all(paths.features(s).exists() for s in SPLITS):
        out.append("features")
    out += paths.nn_scorers()
    return out


def load_scores(paths: DataPaths, scorer: str, split: str) -> pd.DataFrame:
    if is_nn(scorer):
        path = paths.nn_scores(split, nn_config(scorer))
        if not path.exists():
            from anomaly.nn_import import import_all
            import_all(paths)
        if not path.exists():
            raise SystemExit(f"{path} not found (expected NN output, see anomaly/README.md)")
        return pd.read_parquet(path)
    if scorer == "kalman":
        from anomaly.baseline import compute_kalman_scores
        return compute_kalman_scores(paths, split)
    if scorer == "features":
        from anomaly.feature_baseline import compute_feature_scores
        return compute_feature_scores(paths, split)
    raise ValueError(f"unknown scorer {scorer!r}")


# --------------------------------------------------------------------------- #
# One scorer
# --------------------------------------------------------------------------- #
def fit_scorer(paths: DataPaths, meta: pd.DataFrame, scorer: str,
               cfg: ScoringConfig) -> ScoringParams:
    has_train = not is_nn(scorer) or paths.nn_scores("train", nn_config(scorer)).exists()
    train = load_scores(paths, scorer, "train") if has_train else None
    params = fit_params(train, load_scores(paths, scorer, "val"),
                        meta[meta["split"] == "val"], cfg, source=scorer,
                        train_meta=meta[meta["split"] == "train"])
    params.to_json(paths.params(scorer))
    return params


def evaluate_split(paths, meta, scorer, params, split):
    split_meta = meta[meta["split"] == split]
    _, frames, clips = score_split(load_scores(paths, scorer, split), split_meta, params)
    m = M.compute_metrics(frames, clips, split_meta, params.tau, params.config.alarm_k)
    return m, frames, clips


def selection_key(val_metrics: dict):
    a = val_metrics.get(SELECTION_METRIC)
    b = val_metrics.get(TIEBREAK_METRIC)
    return (-1 if a is None else a, -1 if b is None else b)


# --------------------------------------------------------------------------- #
# Main entry
# --------------------------------------------------------------------------- #
def run(split: str = "test", paths: DataPaths | None = None, scorer: str = "auto",
        cfg: ScoringConfig | None = None, make_figures: bool = True) -> dict:
    paths = paths or DataPaths.resolve()
    cfg = cfg or ScoringConfig()
    meta = load_metadata(paths)
    avail = available_scorers(paths)
    if not avail:
        raise SystemExit("No scores can be computed: neither detections, features nor NN "
                         "scores were found. Run `python scripts/download_data.py`.")
    if scorer != "auto" and scorer not in avail:
        raise SystemExit(f"scorer {scorer!r} not available (have: {avail})")

    # Evaluate every available scorer on val (for selection) and on the split
    rows, results = [], {}
    for name in avail:
        params = fit_scorer(paths, meta, name, cfg)
        val_m = evaluate_split(paths, meta, name, params, "val")[0]
        split_m, frames, clips = evaluate_split(paths, meta, name, params, split)
        results[name] = (params, val_m, split_m, frames, clips)

    if scorer != "auto":
        used, rule = scorer, "chosen with --scorer"
    else:
        nns = [s for s in results if is_nn(s)]
        pool = nns or list(results)
        used = max(pool, key=lambda s: selection_key(results[s][1]))
        crit = f"on VAL by '{SELECTION_METRIC}' (tie-break '{TIEBREAK_METRIC}')"
        if len(nns) == 1:
            rule = "NN scores found (the NN replaces the baselines)"
        elif nns:
            rule = f"best of {len(nns)} NN configurations {crit}"
        else:
            rule = f"best baseline {crit}"

    for name, (params, val_m, m, _, _) in results.items():
        rows.append({
            "scorer": name, "used": name == used,
            "val_pct_warned_early": val_m[SELECTION_METRIC],
            "val_frame_roc_auc": val_m["frame_roc_auc"],
            f"{split}_frame_roc_auc": m["frame_roc_auc"], f"{split}_frame_ap": m["frame_ap"],
            f"{split}_clip_roc_auc": m["clip_roc_auc"], f"{split}_clip_ap": m["clip_ap"],
            f"{split}_false_alarm_rate": m["false_alarm_rate"],
            f"{split}_alarms_per_min": m["false_alarms_per_minute"],
            f"{split}_pct_warned_early": m["pct_detected_before_crash"],
            f"{split}_tta_mean_s": m["tta_mean_s"], f"{split}_tta_median_s": m["tta_median_s"],
            "tau": params.tau,
        })

    params, val_m, m, frames, clips = results[used]
    split_meta = meta[meta["split"] == split]
    report = {
        "split": split,
        "scorer": used,
        "scorer_description": scorer_info(used),
        "scorer_name": scorer_name(used),
        "scorers_evaluated": list(results),
        "scorer_selection": rule,
        "score_source": used,                       # kept for backwards compatibility
        "fake_data": paths.fake or (paths.data_dir / "FAKE_DATA.txt").exists(),
        "scoring_config": asdict(cfg),
        "normalizer": asdict(params.normalizer),
        "risk_scale": params.risk_scale,
        "threshold_selection": f"tau chosen on val normal clips at target FAR "
                               f"{cfg.target_far:.0%}, then frozen; shown as risk 0.5",
        "val_metrics_used_for_selection": {k: val_m[k] for k in
                                           [SELECTION_METRIC, TIEBREAK_METRIC, "false_alarm_rate"]},
        **m,
    }
    if split == "val":
        report["warning"] = "tau was chosen on val: these val numbers are optimistic"

    res = paths.results_dir
    res.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(paths.params(used), paths.params())
    comparison = pd.DataFrame(rows)
    comparison.to_csv(res / "scorer_comparison.csv", index=False)
    (res / "scorer_comparison.md").write_text(comparison_markdown(comparison, split))
    for name, (_, _, mm, _, _) in results.items():
        (res / f"metrics_{name}.json").write_text(json.dumps({"scorer": name, **mm}, indent=2))
    frames.to_parquet(res / f"frame_scores_{split}.parquet", index=False)
    clips_i = M.add_clip_info(clips, split_meta)
    clips_i.to_parquet(res / f"clip_scores_{split}.parquet", index=False)

    if make_figures:
        fl = M.add_frame_labels(frames, split_meta)
        report["figures"] = [str(p) for p in plots.make_all(fl, clips_i, report, paths.figures_dir)]
    (res / "metrics.json").write_text(json.dumps(report, indent=2))
    return report


def comparison_markdown(df: pd.DataFrame, split: str) -> str:
    def f(x, pct=False, unit=""):
        if x is None or pd.isna(x):
            return "n/a"
        return f"{x:.1%}" if pct else f"{x:.3f}{unit}"

    lines = [f"# Scorer comparison ({split} split; threshold chosen on val)", "",
             "| scorer | used | val % warned early | test frame ROC-AUC | frame AP | clip ROC-AUC "
             "| clip AP | false alarm rate | alarms/min | % warned early | TTA mean | TTA median |",
             "|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for r in df.to_dict("records"):
        vp = r["val_pct_warned_early"]
        tp = r[f"{split}_pct_warned_early"]
        lines.append(
            f"| {r['scorer']} | {'**yes**' if r['used'] else ''} | "
            f"{'n/a' if vp is None or pd.isna(vp) else f'{vp:.1f}%'} | "
            f"{f(r[f'{split}_frame_roc_auc'])} | {f(r[f'{split}_frame_ap'])} | "
            f"{f(r[f'{split}_clip_roc_auc'])} | {f(r[f'{split}_clip_ap'])} | "
            f"{f(r[f'{split}_false_alarm_rate'], pct=True)} | {f(r[f'{split}_alarms_per_min'])} | "
            f"{'n/a' if tp is None or pd.isna(tp) else f'{tp:.1f}%'} | "
            f"{f(r[f'{split}_tta_mean_s'], unit=' s')} | {f(r[f'{split}_tta_median_s'], unit=' s')} |")
    lines += ["", "\"used\" = the scorer the demo uses: the NN if present (the best NN configuration "
              "on VAL if there are several), else the best baseline on VAL."]
    return "\n".join(lines) + "\n"


def get_params(paths: DataPaths | None = None, refit: bool = False) -> ScoringParams:
    """Frozen params of the scorer in use, re-evaluating when needed.

    Re-runs the evaluation if there are no params yet, if ``refit``, or if the
    set of available scorers changed since the last run (e.g. a new NN
    configuration was added), so the demo switches by itself.
    """
    paths = paths or DataPaths.resolve()
    path = paths.params()
    stale = False
    report = paths.results_dir / "metrics.json"
    if path.exists():
        evaluated = json.loads(report.read_text()).get("scorers_evaluated") if report.exists() else None
        stale = evaluated is None or set(evaluated) != set(available_scorers(paths))
    if refit or stale or not path.exists():
        run("test", paths, "auto", make_figures=True)
    return ScoringParams.from_json(path)


def _fmt(x, pct=False, unit=""):
    if x is None:
        return "n/a"
    return f"{100 * x:.1f}%" if pct else f"{x:.3f}{unit}"


def print_summary(r: dict) -> None:
    print(f"\n=== {r['split']} split | scorer: {r['scorer']} ({r['scorer_selection']})"
          f"{' | FAKE DATA' if r['fake_data'] else ''} ===")
    print(f"clips {r['n_clips']}  frames {r['n_frames']}  tau {r['tau']:.3f} (= risk 0.5)  "
          f"k {r['alarm_k']}")
    print(f"Frame ROC-AUC {_fmt(r['frame_roc_auc'])}   Frame AP {_fmt(r['frame_ap'])}")
    print(f"Clip  ROC-AUC {_fmt(r['clip_roc_auc'])}   Clip  AP {_fmt(r['clip_ap'])}")
    print(f"False alarm rate {_fmt(r['false_alarm_rate'], pct=True)} of normal clips, "
          f"{_fmt(r['false_alarms_per_minute'])} alarms/min")
    pb = r["pct_detected_before_crash"]
    print(f"Crashes warned before impact: {'n/a' if pb is None else f'{pb:.1f}%'}; "
          f"TTA mean {_fmt(r['tta_mean_s'], unit=' s')}, median {_fmt(r['tta_median_s'], unit=' s')}")
    for by, groups in r["breakdown"].items():
        for g, v in groups.items():
            p = v["pct_detected_before_crash"]
            print(f"  {by}={g:<8} n={v['n_crash_clips']:<4} clip AUC {_fmt(v['clip_roc_auc'])} "
                  f"warned-early {'n/a' if p is None else f'{p:.0f}%'} "
                  f"TTA {_fmt(v['tta_mean_s'], unit=' s')}")
    print("Saved results/metrics.json, results/scorer_comparison.md"
          + (", results/figures/" if r.get("figures") else ""))


def main():
    ap = argparse.ArgumentParser(description="Evaluate anomaly scores on a split")
    ap.add_argument("--split", choices=SPLITS[1:], default="test")
    ap.add_argument("--scorer", default="auto",
                    help="auto, kalman, features, nn or nn_<config> (e.g. nn_k6_m4)")
    ap.add_argument("--data_dir", default=None)
    ap.add_argument("--results_dir", default=None)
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
    paths = DataPaths.resolve(a.data_dir, a.results_dir)
    report = run(a.split, paths, a.scorer, cfg, make_figures=not a.no_figures)
    print_summary(report)
    print("\n" + (paths.results_dir / "scorer_comparison.md").read_text())


if __name__ == "__main__":
    main()
