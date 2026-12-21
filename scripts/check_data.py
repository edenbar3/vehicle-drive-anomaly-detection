"""Sanity-check the Parquet files in data/ (real or fake).

Prints shapes, columns, split/label counts, empty clips and track_id == -1
rows, and checks the data owner's rules. Exits with code 1 if a hard check
fails, so it can also be used in CI.

    python scripts/check_data.py [--data_dir data]
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd

META_REQUIRED = ["clip_id", "rel_path", "label", "crash_start_frame", "timing", "weather",
                 "ego_involve", "img_width", "img_height", "split"]
DET_REQUIRED = ["clip_id", "frame_id", "track_id", "class_id", "class_name", "conf",
                "x1", "y1", "x2", "y2", "x", "y", "w", "h",
                "x_norm", "y_norm", "w_norm", "h_norm"]
SPLITS = ["train", "val", "test"]


def check(data_dir: Path) -> list[str]:
    errors: list[str] = []
    fake = (data_dir / "FAKE_DATA.txt").exists()
    print(f"Data folder: {data_dir.resolve()}  ({'FAKE data' if fake else 'real data'})\n")

    meta_path = data_dir / "videos_metadata.parquet"
    if not meta_path.exists():
        return [f"missing {meta_path} (download it, or run scripts/make_fake_data.py)"]
    meta = pd.read_parquet(meta_path)
    print(f"videos_metadata.parquet: {meta.shape[0]:,} rows x {meta.shape[1]} cols")
    print(f"  columns: {list(meta.columns)}")
    missing = set(META_REQUIRED) - set(meta.columns)
    if missing:
        errors.append(f"metadata missing columns {sorted(missing)}")
    print("\n  clips per split (label 0 = normal, 1 = crash):")
    print(meta.groupby(["split", "label"]).size().unstack(fill_value=0).to_string())
    if "fps" in meta:
        print(f"\n  fps values: {sorted(meta['fps'].round(2).unique().tolist())}")
    if meta["clip_id"].duplicated().any():
        errors.append("duplicate clip_id in metadata (a clip in two splits?)")
    if (meta.loc[meta["split"] == "train", "label"] != 0).any():
        errors.append("train split contains crash clips")
    bad_crash = meta[(meta["label"] == 1) & (meta["crash_start_frame"] < 0)]
    if len(bad_crash):
        print(f"  note: {len(bad_crash)} crash clips have crash_start_frame == -1 "
              "(excluded from time-to-accident)")

    total_empty = 0
    all_ids = []
    for split in SPLITS:
        path = data_dir / f"{split}_detections.parquet"
        if not path.exists():
            errors.append(f"missing {path}")
            continue
        det = pd.read_parquet(path)
        missing = set(DET_REQUIRED) - set(det.columns)
        if missing:
            errors.append(f"{path.name} missing columns {sorted(missing)}")
            continue
        split_meta = meta[meta["split"] == split]
        present = set(det["clip_id"].unique())
        empty = sorted(set(split_meta["clip_id"]) - present)
        unknown = present - set(split_meta["clip_id"])
        total_empty += len(empty)
        all_ids.append(present)
        tracks = det[det["track_id"] >= 0].groupby(["clip_id", "track_id"]).size()
        print(f"\n{path.name}: {det.shape[0]:,} rows x {det.shape[1]} cols")
        print(f"  clips with detections: {len(present):,} / {len(split_meta):,} in split"
              f"  -> {len(empty)} empty clips")
        if empty:
            print(f"  empty clips: {', '.join(empty[:12])}{' ...' if len(empty) > 12 else ''}")
        print(f"  rows with track_id == -1: {(det['track_id'] == -1).sum():,} "
              f"({(det['track_id'] == -1).mean():.2%})")
        print(f"  tracks: {len(tracks):,}, median length {tracks.median():.0f} frames, "
              f"{(tracks < 5).sum():,} shorter than 5 frames")
        print(f"  classes: {det['class_name'].value_counts().to_dict()}")
        if unknown:
            errors.append(f"{path.name}: {len(unknown)} clip_ids not in this split of the metadata")
        if split == "train" and det["clip_id"].isin(meta.loc[meta["label"] == 1, "clip_id"]).any():
            errors.append("train detections contain crash clips")
        dup = det.duplicated(["clip_id", "frame_id", "track_id"]) & (det["track_id"] >= 0)
        if dup.any():
            print(f"  note: {dup.sum()} duplicate (clip, frame, track) rows")

    if len(all_ids) == 3 and (all_ids[0] & all_ids[1] or all_ids[0] & all_ids[2]
                               or all_ids[1] & all_ids[2]):
        errors.append("a clip_id appears in more than one detections split (leakage)")
    print(f"\nTotal empty clips: {total_empty} (real data should have 54: 36 train, 9 val, 9 test)")
    return errors


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data_dir", type=Path, default=Path("data"))
    errors = check(ap.parse_args().data_dir)
    if errors:
        print("\nFAILED:")
        for e in errors:
            print(f"  - {e}")
        return 1
    print("\nAll checks passed.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
