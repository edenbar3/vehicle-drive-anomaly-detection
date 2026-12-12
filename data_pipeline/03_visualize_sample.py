import argparse
from pathlib import Path

import cv2
import pandas as pd


def color_for_id(track_id: int) -> tuple[int, int, int]:
    if track_id < 0:
        return (180, 180, 180)
    return (
        int((track_id * 67) % 200 + 55),
        int((track_id * 131) % 200 + 55),
        int((track_id * 197) % 200 + 55),
    )


def visualize_clip(
    videos_dir: Path,
    metadata_path: Path,
    detections_path: Path,
    clip_id: str,
    out_path: Path,
) -> None:
    meta = pd.read_parquet(metadata_path)
    row = meta[meta["clip_id"] == clip_id]
    if row.empty:
        raise ValueError(f"clip_id '{clip_id}' not found in {metadata_path}")
    row = row.iloc[0]

    dets = pd.read_parquet(detections_path)
    dets = dets[dets["clip_id"] == clip_id]
    dets_by_frame = {fid: grp for fid, grp in dets.groupby("frame_id")}

    video_path = videos_dir / row["rel_path"]
    cap = cv2.VideoCapture(str(video_path))
    fps = row["fps"] if row["fps"] > 0 else 10.0
    w, h = int(row["img_width"]), int(row["img_height"])
    crash_start = int(row["crash_start_frame"])

    out_path.parent.mkdir(parents=True, exist_ok=True)
    writer = cv2.VideoWriter(str(out_path), cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))

    frame_id = 0
    while True:
        ret, frame = cap.read()
        if not ret:
            break

        if frame_id in dets_by_frame:
            for _, d in dets_by_frame[frame_id].iterrows():
                x1, y1, x2, y2 = int(d["x1"]), int(d["y1"]), int(d["x2"]), int(d["y2"])
                tid = int(d["track_id"])
                color = color_for_id(tid)
                cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
                label = f"ID:{tid} {d['class_name']} {d['conf']:.2f}"
                cv2.putText(
                    frame, label, (x1, max(15, y1 - 6)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2
                )

        # HUD: frame counter + crash indicator
        is_crash = crash_start >= 0 and frame_id >= crash_start
        hud_color = (0, 0, 255) if is_crash else (0, 220, 0)
        status = "CRASH" if is_crash else "NORMAL"
        cv2.putText(
            frame, f"{clip_id} | Frame {frame_id} | {status}",
            (10, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.75, hud_color, 2
        )

        writer.write(frame)
        frame_id += 1

    cap.release()
    writer.release()
    print(f"Saved visualization to {out_path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--videos_dir", type=Path, required=True)
    parser.add_argument("--metadata", type=Path, required=True)
    parser.add_argument("--detections", type=Path, required=True)
    parser.add_argument("--clip_id", type=str, required=True)
    parser.add_argument("--out", type=Path, default=Path("data/sample/vis_output.mp4"))
    args = parser.parse_args()
    visualize_clip(args.videos_dir, args.metadata, args.detections, args.clip_id, args.out)