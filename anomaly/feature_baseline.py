"""Second baseline ``raw_score``, built on member 2's Kalman features.

For every vehicle in every frame we measure 5 things that should be rare in
normal driving. All of them are divided by the vehicle's (smoothed) box
height, so near and far vehicles are comparable ("box heights per second"):

  acc       |acceleration| of the box centre          sqrt(ax^2 + ay^2) / h
  jerk      change of acceleration per second          |a_t - a_{t-1}| / dt / h
  dv        sudden velocity change over ~0.3 s         |v_t - v_{t-3}| / h
  ttc_inv   lead vehicle closing in (low TTC)          1 / lead_ttc   (lead vehicle's row only)
  ttc_drop  TTC falling fast (closing accelerates)     max(0, ttc_inv_t - ttc_inv_{t-3})

Each one is log1p-transformed and standardised with mean/std from the TRAIN
split only (normal driving), clipped at 0 ("only more extreme than usual
counts"), and the five are summed into ``raw_score``.

The first ``WARMUP_ROWS`` (8) rows of a track are skipped: member 2's Kalman
filter starts every track at zero velocity, so its first rows show fake
accelerations and jerks. With a 2-row warm-up, half of all alarms (normal and
crash clips alike) fired at 0.7 s, right after tracks start. 8 rows was chosen
on VAL (same % of crashes warned early, frame ROC-AUC 0.57 -> 0.66).

CLI:
    python -m anomaly.feature_baseline --split test
"""
from __future__ import annotations

import argparse
import json

import numpy as np
import pandas as pd

from anomaly.config import FEATURE_COLUMNS as C
from anomaly.config import SPLITS, DataPaths

COMPONENTS = ["acc", "jerk", "dv", "ttc_inv", "ttc_drop"]
LEAD_ONLY = {"ttc_inv", "ttc_drop"}
MIN_H = 10.0          # pixels: smallest box height used as the unit
WARMUP_ROWS = 8       # first rows of a track: member 2's Kalman filter is still converging
                      # (v = a = 0 on row 0). 8 was chosen on VAL among 2/4/6/8/10/12.
DV_LAG = 3


def feature_components(feat: pd.DataFrame) -> pd.DataFrame:
    """Raw (untransformed) components per (clip, frame, track)."""
    vx, vy, _, vh = C["vel"]
    ax, ay = C["acc"]
    kf_h = C["box_kf"][3]
    cols = ["clip_id", "frame_id", "track_id", vx, vy, vh, ax, ay, kf_h, C["dt"],
            C["lead_track"], C["lead_ttc"]]
    f = feat[cols].sort_values(["clip_id", "track_id", "frame_id"]).reset_index(drop=True)
    g = f.groupby(["clip_id", "track_id"], sort=False)
    row = g.cumcount().to_numpy()
    h = np.maximum(f[kf_h].to_numpy(dtype=float), MIN_H)
    dt = np.maximum(f[C["dt"]].to_numpy(dtype=float), 1e-3)

    out = f[["clip_id", "frame_id", "track_id"]].copy()
    out["acc"] = np.hypot(f[ax], f[ay]).to_numpy() / h
    dax, day = g[ax].diff().to_numpy(), g[ay].diff().to_numpy()
    out["jerk"] = np.hypot(dax, day) / dt / h
    dvx, dvy = g[vx].diff(DV_LAG).to_numpy(), g[vy].diff(DV_LAG).to_numpy()
    out["dv"] = np.hypot(dvx, dvy) / h

    is_lead = (f["track_id"] == f[C["lead_track"]]).to_numpy()
    ttc = f[C["lead_ttc"]].to_numpy(dtype=float)
    inv = np.where(np.isfinite(ttc) & (ttc > 0), 1.0 / ttc, 0.0)
    inv = np.where(is_lead, inv, np.nan)            # only meaningful for the lead vehicle
    out["ttc_inv"] = inv
    prev = pd.Series(inv).groupby([f["clip_id"], f["track_id"]], sort=False).shift(DV_LAG)
    out["ttc_drop"] = np.maximum(inv - prev.to_numpy(), 0.0)
    out["is_lead"] = is_lead

    # warm-up: acceleration is fake on rows 0-1, jerk on row 2, dv until row DV_LAG + 1,
    # and the filter is still converging for the first WARMUP_ROWS rows
    out.loc[row < 3, "jerk"] = np.nan
    out.loc[row < DV_LAG + 1, "dv"] = np.nan
    warm = max(WARMUP_ROWS, 2)
    return out[row >= warm].reset_index(drop=True)


def settings() -> dict:
    """Everything that changes the scores; a cache made with other settings is recomputed."""
    return {"warmup_rows": WARMUP_ROWS, "dv_lag": DV_LAG, "min_h": MIN_H, "components": COMPONENTS}


def fit_stats(train_feat: pd.DataFrame) -> dict:
    """mean/std of log1p(component) on TRAIN rows (lead components: lead rows only)."""
    comp = feature_components(train_feat)
    stats = {"_settings": settings()}
    for c in COMPONENTS:
        x = np.log1p(comp[c].dropna().to_numpy(dtype=float))
        stats[c] = {"mean": float(x.mean()), "std": float(max(x.std(), 1e-8)), "n": int(x.size)}
    return stats


def score_features(feat: pd.DataFrame, stats: dict) -> pd.DataFrame:
    comp = feature_components(feat)
    total = np.zeros(len(comp))
    for c in COMPONENTS:
        z = (np.log1p(comp[c].to_numpy(dtype=float)) - stats[c]["mean"]) / stats[c]["std"]
        total += np.nan_to_num(np.clip(z, 0, None), nan=0.0)
    out = comp[["clip_id", "frame_id", "track_id"]].copy()
    out["raw_score"] = total.astype("float32")
    out["frame_id"] = out["frame_id"].astype("int32")
    out["track_id"] = out["track_id"].astype("int32")
    return out.sort_values(["clip_id", "frame_id", "track_id"]).reset_index(drop=True)


def compute_feature_scores(paths: DataPaths, split: str, force: bool = False) -> pd.DataFrame:
    """Feature-baseline scores for one split, cached in data/scores_baseline/features/."""
    feat_path = paths.features(split)
    if not feat_path.exists():
        raise SystemExit(f"{feat_path} not found (needed for the feature baseline)")
    out_path = paths.baseline_scores("features", split)
    stats_path = out_path.parent / "train_stats.json"
    train_path = paths.features("train")
    stats_ok = (stats_path.exists()
                and stats_path.stat().st_mtime >= train_path.stat().st_mtime
                and json.loads(stats_path.read_text()).get("_settings") == settings())
    newest_input = max(feat_path.stat().st_mtime, train_path.stat().st_mtime,
                       stats_path.stat().st_mtime if stats_ok else 0)
    if not force and stats_ok and out_path.exists() and out_path.stat().st_mtime >= newest_input:
        return pd.read_parquet(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    if force or not stats_ok:
        stats_path.write_text(json.dumps(fit_stats(pd.read_parquet(train_path)), indent=2))
    stats = json.loads(stats_path.read_text())
    scores = score_features(pd.read_parquet(feat_path), stats)
    scores.to_parquet(out_path, index=False)
    return scores


def main():
    ap = argparse.ArgumentParser(description="Feature-based baseline raw scores")
    ap.add_argument("--split", choices=SPLITS, nargs="+", default=list(SPLITS))
    a = ap.parse_args()
    paths = DataPaths.resolve()
    for split in a.split:
        s = compute_feature_scores(paths, split, force=True)
        print(f"{split}: {len(s):,} scored rows -> {paths.baseline_scores('features', split)}")


if __name__ == "__main__":
    main()
