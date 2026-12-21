"""Generate realistic FAKE data with exactly the schema of the real CCD files.

It is only a fallback (tests, or working without the Drive data). It writes
``data/fake/`` (git-ignored) in the same layout as the real data:

    videos_metadata.parquet
    detections/{train,val,test}_detections.parquet   (train = normal clips only)
    features/features_{train,val,test}.parquet       (member-2-like Kalman features)
    FAKE_DATA.txt                                    (marker)

anomaly/config.py uses data/fake/ automatically, with a warning, only when the
real data/videos_metadata.parquet is missing.

How the fake world works (simple pinhole dashcam):
  * every vehicle has a lateral position X (m) and a distance Z (m) in front
    of the camera; it is projected to the image with focal length F, so far
    cars are small and near the horizon, near cars are big and low;
  * vehicles move with a near-constant relative speed plus a little random
    acceleration (normal driving), sometimes a smooth lane change or brake;
  * crash clips: a few frames before ``crash_start_frame`` one vehicle starts
    to swerve / brake hard towards the ego car, then moves erratically after
    the impact. The strength of this signal is random, so some crashes are
    easy and some are almost invisible (realistic, non-perfect AUC);
  * detector noise grows at night and in rain/snow; some frames are missed
    (occlusion), ~0.5% of rows get ``track_id == -1`` and a few clips have no
    detections at all.

Swap in the real files later: nothing downstream depends on this script.

Usage:
    python scripts/make_fake_data.py                 # ~450 clips into data/fake/
    python scripts/make_fake_data.py --n_normal 3000 --n_crash 1500   # full size
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

FPS = 10.0
DT = 1.0 / FPS
N_FRAMES = 50                 # CCD clips are 5 s at 10 FPS
IMG_W, IMG_H = 1280, 720
F = 900.0                     # focal length in pixels
HORIZON = 0.42 * IMG_H        # image row of the horizon
CAM_H = 1.4                   # camera height above the road (m)

# COCO class ids used by 02_extract_tracks.py
CLASSES = [(2, "car", 0.78, 1.8, 1.5), (7, "truck", 0.10, 2.5, 3.2),
           (5, "bus", 0.04, 2.6, 3.2), (3, "motorcycle", 0.08, 0.8, 1.5)]

DET_COLUMNS = ["clip_id", "frame_id", "track_id", "class_id", "class_name", "conf",
               "x1", "y1", "x2", "y2", "x", "y", "w", "h",
               "x_norm", "y_norm", "w_norm", "h_norm"]
META_COLUMNS = ["clip_id", "rel_path", "label", "crash_start_frame", "timing", "weather",
                "ego_involve", "img_width", "img_height", "fps", "num_frames", "split"]

# Fractions of the real dataset: 54 empty clips out of 4,500 (36 train, 9 val, 9 test)
EMPTY_PER_SPLIT = {"train": 36 / 2400, "val": 9 / 600, "test": 9 / 1500}


# --------------------------------------------------------------------------- #
# Metadata
# --------------------------------------------------------------------------- #
def make_metadata(n_normal: int, n_crash: int, rng: np.random.Generator) -> pd.DataFrame:
    rows = []
    for i in range(1, n_crash + 1):
        rows.append({
            "clip_id": f"Crash_{i:06d}",
            "rel_path": f"Crash-1500/{i:06d}.mp4",
            "label": 1,
            "crash_start_frame": int(rng.integers(18, 46)),
            "timing": str(rng.choice(["Day", "Night"], p=[0.75, 0.25])),
            "weather": str(rng.choice(["Normal", "Rainy", "Snowy"], p=[0.70, 0.20, 0.10])),
            "ego_involve": bool(rng.random() < 0.4),
        })
    for i in range(1, n_normal + 1):
        # Real normal clips have no timing/weather annotation
        rows.append({
            "clip_id": f"Normal_{i:06d}",
            "rel_path": f"Normal/{i:06d}.mp4",
            "label": 0,
            "crash_start_frame": -1,
            "timing": "Unknown",
            "weather": "Unknown",
            "ego_involve": False,
        })
    meta = pd.DataFrame(rows)
    meta["img_width"] = IMG_W
    meta["img_height"] = IMG_H
    meta["fps"] = FPS
    meta["num_frames"] = N_FRAMES

    # Video-level splits like 01_build_splits.py: normal 80/10/10, crash 20/80 val/test
    split = np.empty(len(meta), dtype=object)
    normal_idx = rng.permutation(meta.index[meta["label"] == 0].to_numpy())
    n_tr = int(round(0.8 * len(normal_idx)))
    n_va = (len(normal_idx) - n_tr) // 2
    split[normal_idx[:n_tr]] = "train"
    split[normal_idx[n_tr:n_tr + n_va]] = "val"
    split[normal_idx[n_tr + n_va:]] = "test"
    crash_idx = rng.permutation(meta.index[meta["label"] == 1].to_numpy())
    n_cva = int(round(0.2 * len(crash_idx)))
    split[crash_idx[:n_cva]] = "val"
    split[crash_idx[n_cva:]] = "test"
    meta["split"] = split
    return meta[META_COLUMNS]


def pick_empty_clips(meta: pd.DataFrame, rng: np.random.Generator) -> set[str]:
    empty = set()
    for split, frac in EMPTY_PER_SPLIT.items():
        ids = meta.loc[meta["split"] == split, "clip_id"].to_numpy()
        if len(ids) == 0:
            continue
        n = min(len(ids), max(2, int(round(frac * len(ids)))))
        empty.update(rng.choice(ids, size=n, replace=False))
    return empty


# --------------------------------------------------------------------------- #
# Vehicle trajectories
# --------------------------------------------------------------------------- #
def _sample_class(rng):
    probs = np.array([c[2] for c in CLASSES])
    return CLASSES[rng.choice(len(CLASSES), p=probs / probs.sum())]


def simulate_vehicle(rng, n_frames, crash=None, benign_event=False):
    """Return per-frame world state (X, Z, width_m, height_m, visible, erratic)."""
    t0 = int(rng.integers(0, n_frames // 2)) if rng.random() < 0.35 else 0
    lane = rng.choice([-3.5, 0.0, 3.5, 7.0, -7.0], p=[0.3, 0.3, 0.25, 0.08, 0.07])
    X = lane + rng.normal(0, 0.3)
    Z = rng.uniform(8, 60) if crash is None else rng.uniform(10, 22)
    vx = 0.0
    vz = rng.normal(0, 2.0)                        # relative speed (m/s)
    _, _, _, wm, hm = _sample_class(rng)

    xs, zs, vis, err = (np.full(n_frames, np.nan) for _ in range(4))
    ev_start = int(rng.integers(5, n_frames - 10)) if benign_event else -1
    ev_kind = rng.choice(["lane", "brake"]) if benign_event else None
    for f in range(n_frames):
        if f < t0:
            continue
        ax = rng.normal(0, 0.15)
        az = rng.normal(0, 0.4)
        erratic = 0.0
        # Benign manoeuvre in normal driving: smooth, bounded, lasts ~1.5 s
        if ev_start <= f < ev_start + 15:
            if ev_kind == "lane":
                ax += 1.2 * np.sin(np.pi * (f - ev_start) / 15)
            else:
                az -= 2.5
        if crash is not None:
            cs, onset, strength, ego = crash
            if onset <= f < cs:                    # pre-crash: swerve + hard closing
                ax += -np.sign(X) * strength * 4.0 + rng.normal(0, strength)
                az += -strength * (10.0 if ego else 5.0)
            elif f >= cs:                          # impact and aftermath: erratic
                erratic = strength
                vx *= 0.6
                vz *= 0.5
                ax += rng.normal(0, 6.0 * strength)
                az += rng.normal(0, 8.0 * strength)
        vx += ax * DT
        vz += az * DT
        X += vx * DT
        Z = max(Z + vz * DT, 2.5)
        xs[f], zs[f], err[f] = X, Z, erratic
        vis[f] = 1.0
    return xs, zs, wm, hm, vis, err


def project(xs, zs, wm, hm):
    cx = IMG_W / 2 + F * xs / zs
    bottom = HORIZON + F * CAM_H / zs
    w = F * wm / zs
    h = F * hm / zs
    return cx, bottom - h / 2, w, h


def make_clip_detections(clip_id, row, rng) -> pd.DataFrame:
    night = row["timing"] == "Night"
    bad_weather = row["weather"] in ("Rainy", "Snowy")
    if row["label"] == 0:                          # hidden conditions for normal clips
        night = rng.random() < 0.25
        bad_weather = rng.random() < 0.25
    noise = 0.02 * (1.0 + 0.8 * night + 0.6 * bad_weather)   # box jitter, fraction of size
    miss_p = 0.03 + 0.04 * night + 0.03 * bad_weather

    n_veh = int(rng.integers(2, 10))
    crash_spec = None
    if row["label"] == 1:
        cs = int(row["crash_start_frame"])
        onset = max(1, cs - int(rng.integers(3, 16)))
        strength = float(rng.lognormal(mean=-0.2, sigma=0.7))   # some crashes subtle
        crash_spec = (cs, onset, strength, bool(row["ego_involve"]))

    out = []
    next_id = 1
    for v in range(n_veh):
        is_crash_vehicle = crash_spec is not None and v < (1 if crash_spec[3] else 2)
        xs, zs, wm, hm, vis, err = simulate_vehicle(
            rng, N_FRAMES,
            crash=crash_spec if is_crash_vehicle else None,
            benign_event=(not is_crash_vehicle) and rng.random() < 0.12,
        )
        cls = _sample_class(rng)
        tid = next_id
        next_id += 1
        for f in range(N_FRAMES):
            if np.isnan(vis[f]) or rng.random() < miss_p:
                continue
            cx, cy, w, h = project(xs[f], zs[f], wm, hm)
            jitter = noise * (1 + 3 * err[f])
            cx += rng.normal(0, jitter * w)
            cy += rng.normal(0, jitter * h)
            w *= np.exp(rng.normal(0, jitter + 0.15 * err[f]))
            h *= np.exp(rng.normal(0, jitter + 0.10 * err[f]))
            x1, y1 = max(cx - w / 2, 0), max(cy - h / 2, 0)
            x2, y2 = min(cx + w / 2, IMG_W - 1), min(cy + h / 2, IMG_H - 1)
            if x2 - x1 < 6 or y2 - y1 < 6:       # off-screen / too small for YOLO
                continue
            # ByteTrack ID switch: rare, gives the rest of the track a new id
            if rng.random() < 0.004:
                tid = next_id
                next_id += 1
            conf = float(np.clip(0.35 + 0.6 * min(1, (y2 - y1) / 120) - 0.15 * night
                                 + rng.normal(0, 0.08), 0.15, 0.97))
            out.append((clip_id, f, tid, cls[0], cls[1], conf, x1, y1, x2, y2))
    if not out:
        return pd.DataFrame(columns=DET_COLUMNS)
    df = pd.DataFrame(out, columns=DET_COLUMNS[:10])
    # ~0.5% of rows are unconfirmed detections without a track (track_id == -1)
    df.loc[rng.random(len(df)) < 0.005, "track_id"] = -1
    return df


def finalize_detections(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df["w"] = df["x2"] - df["x1"]
    df["h"] = df["y2"] - df["y1"]
    df["x"] = df["x1"] + df["w"] / 2
    df["y"] = df["y1"] + df["h"] / 2
    df["x_norm"] = df["x"] / IMG_W
    df["y_norm"] = df["y"] / IMG_H
    df["w_norm"] = df["w"] / IMG_W
    df["h_norm"] = df["h"] / IMG_H
    df["frame_id"] = df["frame_id"].astype("int32")
    df["track_id"] = df["track_id"].astype("int32")
    df["class_id"] = df["class_id"].astype("int16")
    for col in ["conf", "x1", "y1", "x2", "y2", "x", "y", "w", "h",
                "x_norm", "y_norm", "w_norm", "h_norm"]:
        df[col] = df[col].astype("float32")
    df = df.sort_values(["clip_id", "frame_id", "track_id"]).reset_index(drop=True)
    return df[DET_COLUMNS]


# --------------------------------------------------------------------------- #
# Main
# --------------------------------------------------------------------------- #
def generate(n_normal: int = 300, n_crash: int = 150, seed: int = 42):
    """Return (metadata, {split: detections}) without writing anything."""
    rng = np.random.default_rng(seed)
    meta = make_metadata(n_normal, n_crash, rng)
    empty = pick_empty_clips(meta, rng)
    per_split = {}
    for split in ["train", "val", "test"]:
        parts = [make_clip_detections(r.clip_id, r._asdict(), rng)
                 for r in meta[meta["split"] == split].itertuples(index=False)
                 if r.clip_id not in empty]
        parts = [p for p in parts if len(p)]
        per_split[split] = finalize_detections(pd.concat(parts, ignore_index=True))
    return meta, per_split


def make_features(det: pd.DataFrame, meta: pd.DataFrame) -> pd.DataFrame:
    """Member-2-like features from fake detections (same column names as the real files).

    Smoothing is a causal 3-frame mean instead of a real Kalman filter: good
    enough for fake data. Velocity/acceleration are 0 on a track's first row,
    like member 2's output.
    """
    d = det[det["track_id"] >= 0].sort_values(["clip_id", "track_id", "frame_id"]).copy()
    d = d[d.groupby(["clip_id", "track_id"])["frame_id"].transform("size") >= 5]
    g = d.groupby(["clip_id", "track_id"], sort=False)
    for src, dst in [("x", "kf_x"), ("y", "kf_y"), ("w", "kf_w"), ("h", "kf_h")]:
        d[dst] = g[src].transform(lambda v: v.rolling(3, min_periods=1).mean())
    d["dt"] = (g["frame_id"].diff().fillna(1) * DT).astype(float)
    for p, v in [("kf_x", "vx"), ("kf_y", "vy"), ("kf_w", "vw"), ("kf_h", "vh")]:
        d[v] = (d.groupby(["clip_id", "track_id"], sort=False)[p].diff() / d["dt"]).fillna(0.0)
    for v, a in [("vx", "ax"), ("vy", "ay"), ("vw", "aw"), ("vh", "ah")]:
        d[a] = (d.groupby(["clip_id", "track_id"], sort=False)[v].diff() / d["dt"]).fillna(0.0)
    d["speed"] = np.hypot(d["vx"], d["vy"])
    d["n_vehicles"] = d.groupby(["clip_id", "frame_id"])["track_id"].transform("size")
    width = d["clip_id"].map(meta.set_index("clip_id")["img_width"])
    d["lead_cx_off"] = d["kf_x"] / width - 0.5
    central = d[d["lead_cx_off"].abs() < 0.15]
    lead = central.loc[central.groupby(["clip_id", "frame_id"])["kf_h"].idxmax()]
    ttc = np.where(lead["vh"] > 0, lead["kf_h"] / lead["vh"].where(lead["vh"] > 0, 1), np.inf)
    lead = pd.DataFrame({"clip_id": lead["clip_id"], "frame_id": lead["frame_id"],
                         "lead_track_id": lead["track_id"], "lead_ttc": ttc,
                         "lead_expansion": lead["vh"] / lead["kf_h"]})
    d = d.drop(columns="lead_cx_off").merge(lead, on=["clip_id", "frame_id"], how="left")
    d["lead_track_id"] = d["lead_track_id"].fillna(-1).astype("int64")
    d["lead_ttc"] = d["lead_ttc"].fillna(np.inf)
    d["lead_expansion"] = d["lead_expansion"].fillna(0.0)
    own = np.where(d["vh"] > 0, d["kf_h"] / d["vh"].where(d["vh"] > 0, 1), 1e5)
    d["min_ttc"] = pd.Series(own, index=d.index).groupby([d["clip_id"], d["frame_id"]]).transform("min")
    cols = ["clip_id", "frame_id", "track_id", "class_id", "class_name", "conf",
            "x1", "y1", "x2", "y2", "x", "y", "w", "h", "kf_x", "kf_y", "kf_w", "kf_h",
            "vx", "vy", "vw", "vh", "dt", "ax", "ay", "aw", "ah", "speed", "n_vehicles",
            "lead_track_id", "lead_expansion", "lead_ttc", "min_ttc"]
    return d[cols].sort_values(["clip_id", "frame_id", "track_id"]).reset_index(drop=True)


def write(out_dir: Path, meta: pd.DataFrame, per_split: dict[str, pd.DataFrame]) -> None:
    """Write the fake data in the section-4b layout."""
    (out_dir / "detections").mkdir(parents=True, exist_ok=True)
    (out_dir / "features").mkdir(parents=True, exist_ok=True)
    meta.to_parquet(out_dir / "videos_metadata.parquet", index=False)
    for split, df in per_split.items():
        df.to_parquet(out_dir / "detections" / f"{split}_detections.parquet", index=False)
        make_features(df, meta).to_parquet(out_dir / "features" / f"features_{split}.parquet",
                                           index=False)
    (out_dir / "FAKE_DATA.txt").write_text(
        "Generated by scripts/make_fake_data.py. Only used when the real "
        "data/videos_metadata.parquet is missing.\n")


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--out_dir", type=Path, default=Path("data/fake"))
    ap.add_argument("--n_normal", type=int, default=300)
    ap.add_argument("--n_crash", type=int, default=150)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    meta, per_split = generate(args.n_normal, args.n_crash, args.seed)
    write(args.out_dir, meta, per_split)
    print(f"Wrote fake data to {args.out_dir}/")
    print(meta.groupby(["split", "label"]).size().unstack(fill_value=0))
    for split, df in per_split.items():
        n_clips = (meta["split"] == split).sum()
        print(f"{split:5s}: {len(df):>8,} rows, {df['clip_id'].nunique():>5} clips with "
              f"detections, {n_clips - df['clip_id'].nunique()} empty, "
              f"{(df['track_id'] == -1).sum()} rows with track_id == -1")


if __name__ == "__main__":
    main()
