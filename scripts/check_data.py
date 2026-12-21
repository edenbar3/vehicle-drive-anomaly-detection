"""Sanity-check the data files (layout from anomaly/config.py).

Prints shapes, columns, split/label counts, empty clips and track_id == -1
rows for the metadata, the detections and member 2's features, and checks the
data owner's rules. Exits with code 1 if a hard check fails.

    python scripts/check_data.py
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from anomaly.config import FEATURE_COLUMNS, KEYS, SPLITS, DataPaths  # noqa: E402

META_REQUIRED = ["clip_id", "rel_path", "label", "crash_start_frame", "timing", "weather",
                 "ego_involve", "img_width", "img_height", "split"]
DET_REQUIRED = ["clip_id", "frame_id", "track_id", "class_id", "class_name", "conf",
                "x1", "y1", "x2", "y2", "x", "y", "w", "h"]


def feature_required() -> list[str]:
    cols = list(KEYS)
    for v in FEATURE_COLUMNS.values():
        cols += list(v) if isinstance(v, tuple) else [v]
    return sorted(set(cols), key=cols.index)


def _empty_list(empty):
    return f"{', '.join(empty[:10])}{' ...' if len(empty) > 10 else ''}"


def check_table(name: str, df: pd.DataFrame, split_meta: pd.DataFrame, required: list[str],
                errors: list[str]) -> set:
    missing = [c for c in required if c not in df.columns]
    present = set(df["clip_id"].unique())
    empty = sorted(set(split_meta["clip_id"]) - present)
    print(f"\n{name}: {df.shape[0]:,} rows x {df.shape[1]} cols")
    print(f"  clips with rows: {len(present):,} / {len(split_meta):,} in split -> "
          f"{len(empty)} clips without rows (scored 0, kept in all metrics)")
    if empty:
        n_crash = split_meta[split_meta["clip_id"].isin(empty)]["label"].sum()
        print(f"    of which {n_crash} crash clips; e.g. {_empty_list(empty)}")
    print(f"  rows with track_id == -1: {(df['track_id'] == -1).sum():,} "
          f"({(df['track_id'] == -1).mean():.2%})")
    tracks = df[df["track_id"] >= 0].groupby(["clip_id", "track_id"]).size()
    print(f"  tracks: {len(tracks):,}, median length {tracks.median():.0f} frames, "
          f"{(tracks < 5).sum():,} shorter than 5 frames")
    if missing:
        errors.append(f"{name}: missing columns {missing}")
    unknown = present - set(split_meta["clip_id"])
    if unknown:
        errors.append(f"{name}: {len(unknown)} clip_ids not in this split of the metadata")
    return present


def check(paths: DataPaths) -> list[str]:
    errors: list[str] = []
    print(f"Data folder: {paths.data_dir}  ({'FAKE data' if paths.fake else 'real data'})\n")
    meta = pd.read_parquet(paths.metadata)
    print(f"videos_metadata.parquet: {meta.shape[0]:,} rows x {meta.shape[1]} cols")
    print(f"  columns: {list(meta.columns)}")
    missing = set(META_REQUIRED) - set(meta.columns)
    if missing:
        errors.append(f"metadata missing columns {sorted(missing)}")
    print("\n  clips per split (label 0 = normal, 1 = crash):")
    print(meta.groupby(["split", "label"]).size().unstack(fill_value=0).to_string())
    if "fps" in meta:
        print(f"  fps values: {sorted(meta['fps'].round(2).unique().tolist())}")
    print(f"  image sizes: {meta.groupby(['img_width', 'img_height']).size().to_dict()}")
    crash = meta[meta["label"] == 1]
    print(f"  crash_start_frame: min {crash['crash_start_frame'].min()}, "
          f"median {crash['crash_start_frame'].median():.0f}, max {crash['crash_start_frame'].max()}"
          f" ({(crash['crash_start_frame'] < 0).sum()} unknown)")
    if meta["clip_id"].duplicated().any():
        errors.append("duplicate clip_id in metadata (a clip in two splits?)")
    if (meta.loc[meta["split"] == "train", "label"] != 0).any():
        errors.append("train split contains crash clips")

    totals = {"detections": 0, "features": 0}
    seen = {"detections": [], "features": []}
    for split in SPLITS:
        sm = meta[meta["split"] == split]
        for kind, path, req in [("detections", paths.detections(split), DET_REQUIRED),
                                ("features", paths.features(split), feature_required())]:
            if not path.exists():
                print(f"\n{path.name}: MISSING")
                errors.append(f"missing {path}")
                continue
            df = pd.read_parquet(path)
            present = check_table(f"{kind}/{path.name}", df, sm, req, errors)
            totals[kind] += len(sm) - len(present)
            seen[kind].append(present)
            if kind == "detections" and not {"x_norm", "h_norm"} <= set(df.columns):
                print("  note: no *_norm columns; computed from img_width/img_height when needed")
            if split == "train" and df["clip_id"].isin(crash["clip_id"]).any():
                errors.append(f"train {kind} contain crash clips")
    for kind, sets in seen.items():
        if len(sets) == 3 and (sets[0] & sets[1] or sets[0] & sets[2] or sets[1] & sets[2]):
            errors.append(f"a clip_id appears in more than one {kind} split (leakage)")
    print(f"\nClips without rows: detections {totals['detections']} "
          f"(the data owner reported 54), features {totals['features']}")
    vids = sorted(p.relative_to(paths.videos_dir).as_posix()
                  for p in paths.videos_dir.rglob("*.mp4")) if paths.videos_dir.exists() else []
    print(f"Demo videos in {paths.videos_dir}: {len(vids)} {vids}")
    return errors


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data_dir", type=Path, default=None)
    paths = DataPaths.resolve(ap.parse_args().data_dir)
    errors = check(paths)
    if errors:
        print("\nFAILED:")
        for e in errors:
            print(f"  - {e}")
        return 1
    print("\nAll checks passed.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
