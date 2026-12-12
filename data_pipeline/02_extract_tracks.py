import argparse
from pathlib import Path

import cv2
import pandas as pd
from tqdm import tqdm
from ultralytics import YOLO

VEHICLE_CLASSES = {2: "car", 3: "motorcycle", 5: "bus", 7: "truck"}


def reset_tracker(model: YOLO) -> None:
    if getattr(model, "predictor", None) is not None:
        trackers = getattr(model.predictor, "trackers", None)
        if trackers:
            for t in trackers:
                t.reset()


def process_video(
    model: YOLO,
    video_path: Path,
    clip_id: str,
    img_w: int,
    img_h: int,
    conf: float,
    imgsz: int,
) -> list[dict]:
    reset_tracker(model)
    cap = cv2.VideoCapture(str(video_path))
    rows = []
    frame_id = 0

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        results = model.track(
            frame,
            persist=True,
            tracker="bytetrack.yaml",
            classes=list(VEHICLE_CLASSES.keys()),
            conf=conf,
            imgsz=imgsz,
            verbose=False,
        )

        boxes = results[0].boxes
        if boxes is not None and len(boxes) > 0:
            xyxy = boxes.xyxy.cpu().numpy()
            xywh = boxes.xywh.cpu().numpy()  # center_x, center_y, w, h
            confs = boxes.conf.cpu().numpy()
            clss = boxes.cls.cpu().numpy().astype(int)
            ids = (
                boxes.id.cpu().numpy().astype(int)
                if boxes.id is not None
                else [-1] * len(boxes)
            )

            for i in range(len(boxes)):
                x1, y1, x2, y2 = xyxy[i]
                cx, cy, w, h = xywh[i]
                cid = int(clss[i])
                rows.append(
                    {
                        "clip_id": clip_id,
                        "frame_id": frame_id,
                        "track_id": int(ids[i]),
                        "class_id": cid,
                        "class_name": VEHICLE_CLASSES.get(cid, "vehicle"),
                        "conf": float(confs[i]),
                        "x1": float(x1),
                        "y1": float(y1),
                        "x2": float(x2),
                        "y2": float(y2),
                        "x": float(cx),
                        "y": float(cy),
                        "w": float(w),
                        "h": float(h),
                        "x_norm": float(cx / img_w) if img_w > 0 else 0.0,
                        "y_norm": float(cy / img_h) if img_h > 0 else 0.0,
                        "w_norm": float(w / img_w) if img_w > 0 else 0.0,
                        "h_norm": float(h / img_h) if img_h > 0 else 0.0,
                    }
                )
        frame_id += 1

    cap.release()
    return rows


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--videos_dir", type=Path, required=True)
    parser.add_argument("--metadata", type=Path, required=True)
    parser.add_argument("--out", type=Path, default=Path("data/detections.parquet"))
    parser.add_argument("--chunks_dir", type=Path, default=Path("data/chunks"))
    parser.add_argument("--model", type=str, default="yolo11s.pt")
    parser.add_argument("--conf", type=float, default=0.25)
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--chunk_size", type=int, default=250)
    parser.add_argument("--sample_n", type=int, default=0, help="If >0, run on N normal + N crash videos")
    args = parser.parse_args()

    meta = pd.read_parquet(args.metadata)
    if args.sample_n > 0:
        meta = pd.concat(
            [
                meta[meta["label"] == 0].head(args.sample_n),
                meta[meta["label"] == 1].head(args.sample_n),
            ],
            ignore_index=True,
        )

    args.chunks_dir.mkdir(parents=True, exist_ok=True)
    model = YOLO(args.model)

    total = len(meta)
    for start in range(0, total, args.chunk_size):
        end = min(start + args.chunk_size, total)
        chunk_file = args.chunks_dir / f"chunk_{start:05d}_{end:05d}.parquet"

        if chunk_file.exists():
            print(f"Skipping existing chunk {chunk_file.name}")
            continue

        chunk_rows = []
        sub = meta.iloc[start:end]
        for _, row in tqdm(sub.iterrows(), total=len(sub), desc=f"Videos {start}-{end}"):
            vpath = args.videos_dir / row["rel_path"]
            chunk_rows.extend(
                process_video(
                    model=model,
                    video_path=vpath,
                    clip_id=row["clip_id"],
                    img_w=int(row["img_width"]),
                    img_h=int(row["img_height"]),
                    conf=args.conf,
                    imgsz=args.imgsz,
                )
            )

        chunk_df = pd.DataFrame(chunk_rows)
        if not chunk_df.empty:
            for col in ["frame_id", "track_id"]:
                chunk_df[col] = chunk_df[col].astype("int32")
            chunk_df["class_id"] = chunk_df["class_id"].astype("int16")
            for col in ["conf", "x1", "y1", "x2", "y2", "x", "y", "w", "h", "x_norm", "y_norm", "w_norm", "h_norm"]:
                chunk_df[col] = chunk_df[col].astype("float32")

        chunk_df.to_parquet(chunk_file, index=False)

    # Merge all chunks
    all_chunks = sorted(args.chunks_dir.glob("chunk_*.parquet"))
    full_df = pd.concat([pd.read_parquet(c) for c in all_chunks], ignore_index=True)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    full_df.to_parquet(args.out, index=False)
    print(f"\nDone! Saved {len(full_df):,} detections to {args.out}")


if __name__ == "__main__":
    main()
