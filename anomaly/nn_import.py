"""Convert member 3's network output to the scorer interface.

    python -m anomaly.nn_import    # data/nn_member3/*.csv -> data/scores/<config>/scores_*.parquet

Member 3's network (trained on normal train clips) comes as one CSV per split
and configuration, in one of two forms:

* vehicle-level ``{split}_vehicle_scores_<config>.csv`` (e.g. ``lstm_v1``):
  ``clip_id, track_id, frame_id, anomaly_score, n_preds``;
* frame-level ``{split}_frame_scores_<config>.csv`` (e.g. ``lstm_k6_m4_h64``):
  ``clip_id, frame_id, anomaly_score, n_vehicles, has_pred``, the score
  already combined over the vehicles of the frame by member 3. Rows with
  ``has_pred == False`` (no prediction yet, score 0) are dropped, so those
  frames count as "no scored vehicle" (held, like the other scorers). Each
  remaining frame becomes one pseudo-vehicle with ``track_id`` 0, which
  matches no real box: the demo shows the scene risk but no per-car colours.
 Each configuration
becomes its own scorer, ``nn_<config>``; ``anomaly.evaluate`` compares them
and uses the best one on VAL.

* ``anomaly_score`` (0-1, higher = more abnormal) becomes ``raw_score``.
* ``n_preds`` (how many sliding-window predictions were averaged for that row)
  is kept as an extra column; the scorer ignores it.
* Val and test are required, train is optional: without it the
  normaliser and the risk scale are fitted on the VAL normal clips (see
  ``anomaly.scoring.fit_params``).

Checks: required columns, finite scores, no duplicate (clip, track, frame),
no track_id == -1. Rows that fail are dropped with a message.
"""
from __future__ import annotations

import argparse

import numpy as np
import pandas as pd

import json

from anomaly.config import FRAME_TRACK_ID, NN_COLUMNS, NN_REQUIRED_SPLITS, SPLITS, DataPaths

OUT_COLUMNS = ["clip_id", "frame_id", "track_id", "raw_score", "n_preds"]


def convert(df: pd.DataFrame) -> pd.DataFrame:
    """Member 3's CSV table -> clip_id, frame_id, track_id, raw_score (+ n_preds)."""
    need = {"clip_id", "track_id", "frame_id", NN_COLUMNS["score"]}
    missing = need - set(df.columns)
    if missing:
        raise ValueError(f"NN file is missing columns {sorted(missing)}; has {list(df.columns)}")
    out = df.rename(columns={NN_COLUMNS["score"]: "raw_score"}).copy()
    if NN_COLUMNS["n_preds"] not in out:
        out["n_preds"] = 1
    out = out.rename(columns={NN_COLUMNS["n_preds"]: "n_preds"})
    out["clip_id"] = out["clip_id"].astype(str)
    out[["frame_id", "track_id"]] = out[["frame_id", "track_id"]].astype("int64")
    out["raw_score"] = out["raw_score"].astype(float)
    n0 = len(out)
    out = out[(out["track_id"] >= 0) & np.isfinite(out["raw_score"])]
    out = out.drop_duplicates(["clip_id", "track_id", "frame_id"], keep="first")
    if len(out) < n0:
        print(f"  dropped {n0 - len(out)} rows (track_id -1, non-finite or duplicate)")
    return (out[OUT_COLUMNS].sort_values(["clip_id", "track_id", "frame_id"])
            .reset_index(drop=True))


def convert_frame(df: pd.DataFrame) -> pd.DataFrame:
    """Frame-level CSV -> the same interface, one pseudo-vehicle per frame."""
    need = {"clip_id", "frame_id", NN_COLUMNS["score"]}
    missing = need - set(df.columns)
    if missing:
        raise ValueError(f"frame-level NN file is missing {sorted(missing)}; has {list(df.columns)}")
    d = df
    if "has_pred" in d:
        d = d[d["has_pred"].astype(str).str.lower().isin(["true", "1"])]
    d = d.assign(track_id=FRAME_TRACK_ID, n_preds=d.get("n_vehicles", 1))
    return convert(d.drop(columns=["n_vehicles"], errors="ignore"))


def import_all(paths: DataPaths, force: bool = False) -> dict[str, list[str]]:
    """Convert every CSV that is new; returns {config: splits available}."""
    done: dict[str, list[str]] = {}
    for cfg, level in paths.nn_csv_configs().items():
        info = paths.data_dir / "scores" / cfg / "info.json"
        info.parent.mkdir(parents=True, exist_ok=True)
        info.write_text(json.dumps({"level": level}))
        for split in SPLITS:
            src, dst = paths.nn_csv(split, cfg, level), paths.nn_scores(split, cfg)
            if not src.exists():
                continue
            if force or not dst.exists() or dst.stat().st_mtime < src.stat().st_mtime:
                out = (convert_frame if level == "frame" else convert)(pd.read_csv(src))
                dst.parent.mkdir(parents=True, exist_ok=True)
                out.to_parquet(dst, index=False)
                print(f"{cfg} {split}: {len(out):,} rows, {out['clip_id'].nunique()} clips -> {dst}")
            done.setdefault(cfg, []).append(split)
    return done


def main() -> None:
    ap = argparse.ArgumentParser(description="Convert member 3's NN CSVs to scores_*.parquet")
    ap.add_argument("--data_dir", default=None)
    ap.add_argument("--force", action="store_true")
    a = ap.parse_args()
    paths = DataPaths.resolve(a.data_dir)
    done = import_all(paths, a.force)
    if not done:
        raise SystemExit(f"no NN CSV found in {paths.nn_csv_dir} "
                         "(run `python scripts/download_data.py`)")
    for cfg, splits in done.items():
        ok = all(s in splits for s in NN_REQUIRED_SPLITS)
        print(f"  nn_{cfg}: {', '.join(splits)}"
              + ("" if ok else "   <- not usable yet: val and test are both needed"))


if __name__ == "__main__":
    main()
