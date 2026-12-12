import argparse
import re
from pathlib import Path

import cv2
import pandas as pd
from sklearn.model_selection import train_test_split
from tqdm import tqdm

LINE_PATTERN = re.compile(
    r"^(\w+),\[([^\]]+)\],(\w+),(\w+),([^,]+),([^,]+),([^,\s]+)$"
)


def parse_crash_annotations(txt_path: Path) -> pd.DataFrame:
    rows = []
    with open(txt_path, "r", encoding="utf-8") as f:
        for line_num, raw in enumerate(f, start=1):
            line = raw.strip()
            if not line:
                continue
            m = LINE_PATTERN.match(line)
            if not m:
                raise ValueError(f"Line {line_num} did not match format: {line[:80]}")

            vidname, bin_str, startframe, youtube_id, timing, weather, ego = m.groups()
            binlabels = [int(x.strip()) for x in bin_str.split(",")]
            crash_start = binlabels.index(1) if 1 in binlabels else -1

            rows.append(
                {
                    "raw_id": vidname,
                    "clip_id": f"Crash_{vidname}",
                    "label": 1,
                    "crash_start_frame": crash_start,
                    "binlabels": binlabels,
                    "startframe": int(startframe),
                    "youtube_id": youtube_id,
                    "timing": timing.strip(),
                    "weather": weather.strip(),
                    "ego_involve": ego.strip().lower() == "yes",
                }
            )
    return pd.DataFrame(rows)


def read_video_props(video_path: Path) -> dict:
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        return {"img_width": -1, "img_height": -1, "fps": -1.0, "num_frames": -1, "valid": False}
    props = {
        "img_width": int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)),
        "img_height": int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)),
        "fps": float(cap.get(cv2.CAP_PROP_FPS)),
        "num_frames": int(cap.get(cv2.CAP_PROP_FRAME_COUNT)),
        "valid": True,
    }
    cap.release()
    return props


def build_metadata(videos_dir: Path, out_path: Path, seed: int = 42) -> None:
    crash_dir = videos_dir / "Crash-1500"
    normal_dir = videos_dir / "Normal"
    ann_path = videos_dir / "Crash-1500.txt"

    crash_ann = parse_crash_annotations(ann_path).set_index("raw_id")

    records = []

    # 1) Crash videos
    for mp4 in tqdm(sorted(crash_dir.glob("*.mp4")), desc="Scanning Crash-1500"):
        raw_id = mp4.stem
        props = read_video_props(mp4)
        ann = crash_ann.loc[raw_id] if raw_id in crash_ann.index else None

        records.append(
            {
                "clip_id": f"Crash_{raw_id}",
                "rel_path": f"Crash-1500/{mp4.name}",
                "label": 1,
                "crash_start_frame": int(ann["crash_start_frame"]) if ann is not None else -1,
                "timing": ann["timing"] if ann is not None else "Unknown",
                "weather": ann["weather"] if ann is not None else "Unknown",
                "ego_involve": bool(ann["ego_involve"]) if ann is not None else False,
                **props,
            }
        )

    # 2) Normal videos
    for mp4 in tqdm(sorted(normal_dir.glob("*.mp4")), desc="Scanning Normal"):
        raw_id = mp4.stem
        props = read_video_props(mp4)
        records.append(
            {
                "clip_id": f"Normal_{raw_id}",
                "rel_path": f"Normal/{mp4.name}",
                "label": 0,
                "crash_start_frame": -1,
                "timing": "Unknown",
                "weather": "Unknown",
                "ego_involve": False,
                **props,
            }
        )

    df = pd.DataFrame(records)
    invalid_count = (~df["valid"]).sum()
    if invalid_count > 0:
        print(f"Warning: dropping {invalid_count} unreadable videos.")
        df = df[df["valid"]].reset_index(drop=True)

    # 3) Video-level Splits (Train = Normal ONLY; Val & Test = Normal + Crash)
    df["split"] = ""

    normal_idx = df.index[df["label"] == 0].tolist()
    n_train, n_val_test = train_test_split(normal_idx, test_size=0.20, random_state=seed)
    n_val, n_test = train_test_split(n_val_test, test_size=0.50, random_state=seed)
    df.loc[n_train, "split"] = "train"
    df.loc[n_val, "split"] = "val"
    df.loc[n_test, "split"] = "test"

    crash_df = df[df["label"] == 1]
    strata = crash_df["timing"] + "_" + crash_df["weather"]
    use_strata = strata if (strata.value_counts() >= 2).all() else None
    c_val, c_test = train_test_split(
        crash_df.index.tolist(),
        test_size=0.80,
        random_state=seed,
        stratify=use_strata,
    )
    df.loc[c_val, "split"] = "val"
    df.loc[c_test, "split"] = "test"

    out_path.parent.mkdir(parents=True, exist_ok=True)
    df.drop(columns=["valid"]).to_parquet(out_path, index=False)

    print(f"\nSaved metadata to {out_path}")
    print(df.groupby(["split", "label"]).size().unstack(fill_value=0))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--videos_dir", type=Path, required=True)
    parser.add_argument("--out", type=Path, default=Path("data/videos_metadata.parquet"))
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    build_metadata(args.videos_dir, args.out, args.seed)
