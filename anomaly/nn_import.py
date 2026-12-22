"""Convert member 3's network output to the scorer interface.

    python -m anomaly.nn_import          # data/nn_member3/*.csv -> data/scores/scores_*.parquet

Member 3 (LSTM ``lstm_v1``, trained on normal train clips) delivered one CSV per
split with columns ``clip_id, track_id, frame_id, anomaly_score, n_preds``:

* ``anomaly_score`` (0-1, higher = more abnormal) becomes ``raw_score``.
* ``n_preds`` (how many sliding-window predictions were averaged for that row)
  is kept as an extra column; the scorer ignores it.
* Only val and test were delivered. Train is optional: without it the
  normaliser and the risk scale are fitted on the VAL normal clips (see
  ``anomaly.scoring.fit_params``).

Checks: required columns, finite scores, no duplicate (clip, track, frame),
no track_id == -1. Rows that fail are dropped with a message.
"""
from __future__ import annotations

import argparse

import numpy as np
import pandas as pd

from anomaly.config import NN_COLUMNS, SPLITS, DataPaths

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


def import_all(paths: DataPaths, force: bool = False) -> list[str]:
    """Convert every CSV that exists; returns the splits written."""
    done = []
    for split in SPLITS:
        src, dst = paths.nn_csv(split), paths.nn_scores(split)
        if not src.exists():
            continue
        if dst.exists() and not force and dst.stat().st_mtime >= src.stat().st_mtime:
            done.append(split)
            continue
        out = convert(pd.read_csv(src))
        dst.parent.mkdir(parents=True, exist_ok=True)
        out.to_parquet(dst, index=False)
        print(f"{split}: {len(out):,} rows, {out['clip_id'].nunique()} clips -> {dst}")
        done.append(split)
    return done


def main() -> None:
    ap = argparse.ArgumentParser(description="Convert member 3's NN CSVs to scores_*.parquet")
    ap.add_argument("--data_dir", default=None)
    ap.add_argument("--force", action="store_true")
    a = ap.parse_args()
    paths = DataPaths.resolve(a.data_dir)
    done = import_all(paths, a.force)
    if not done:
        raise SystemExit(f"no NN CSV found in {paths.data_dir / 'nn_member3'} "
                         "(run `python scripts/download_data.py`)")
    print(f"NN scores ready for: {', '.join(done)}"
          + ("" if paths.has_nn_scores() else "  (val and test are both needed)"))


if __name__ == "__main__":
    main()
