"""Placeholder ``raw_score`` until the neural network is ready: Kalman residual.

Idea: a constant-velocity Kalman filter predicts where each vehicle's box
(centre x, centre y, width, height) will be in the next frame. Normal traffic
moves smoothly, so the prediction is good. A vehicle that suddenly swerves,
brakes, or spins after an impact lands far from its prediction. We measure that
surprise with the Normalised Innovation Squared (NIS):

    NIS_d = (measured_d - predicted_d)^2 / S_d      for d in (x, y, w, h)
    raw_score = sum_d NIS_d                          (about 4 on normal motion)

where S_d is the filter's own predicted uncertainty. Everything is expressed in
"box heights", so a 10-pixel jump counts more for a small, far car than for a
big, close one. Each of the 4 coordinates is an independent 2-state filter
(position, velocity), which lets us run all tracks of a split at once with
numpy: one loop over time steps, vectorised over tracks.

Output follows the interface in anomaly/README.md:
    clip_id, frame_id, track_id, raw_score

CLI:
    python -m anomaly.baseline --split test     # -> data/scores_baseline/kalman/scores_test.parquet
"""
from __future__ import annotations

import argparse

import numpy as np
import pandas as pd

DT = 0.1                       # all clips are 10 FPS
COORDS = ["x_norm", "y_norm", "w_norm", "h_norm"]
SCORE_COLUMNS = ["clip_id", "frame_id", "track_id", "raw_score"]


def clean_detections(det: pd.DataFrame, min_track_len: int = 5) -> pd.DataFrame:
    """Drop rows without a track and tracks shorter than ``min_track_len`` observations."""
    det = det[det["track_id"] >= 0]
    # ByteTrack should not give one id twice in a frame; keep the most confident if it does
    det = (det.sort_values("conf", ascending=False)
              .drop_duplicates(["clip_id", "frame_id", "track_id"])
              .sort_values(["clip_id", "track_id", "frame_id"]))
    length = det.groupby(["clip_id", "track_id"])["frame_id"].transform("size")
    return det[length >= min_track_len].reset_index(drop=True)


def kalman_scores(
    det: pd.DataFrame,
    dt: float = DT,
    min_track_len: int = 5,
    warmup: int = 2,
    meas_sigma: float = 0.05,
    acc_sigma: float = 1.0,
    init_vel_sigma: float = 2.0,
    min_scale: float = 0.01,
) -> pd.DataFrame:
    """Per-vehicle-per-frame Kalman NIS score.

    Args:
        det: detections with ``clip_id, frame_id, track_id`` and the ``*_norm`` boxes.
        min_track_len: shorter tracks are dropped (no reliable velocity).
        warmup: first observations of a track get no score (velocity not known yet).
        meas_sigma: detector noise, in box heights.
        acc_sigma: random acceleration of normal driving, in box heights / s^2.
        init_vel_sigma: prior uncertainty on the initial velocity, box heights / s.
        min_scale: smallest box height (normalised) used as the unit.

    Returns:
        DataFrame ``clip_id, frame_id, track_id, raw_score`` (frames after warm-up only).
    """
    det = clean_detections(det, min_track_len)
    if det.empty:
        return pd.DataFrame({c: pd.Series(dtype=t) for c, t in
                             zip(SCORE_COLUMNS, ["object", "int32", "int32", "float32"])})

    # Lay every track on a padded (track, time) grid; time 0 = first frame of the track
    tkey = det.groupby(["clip_id", "track_id"], sort=False).ngroup().to_numpy()
    first = det.groupby(["clip_id", "track_id"], sort=False)["frame_id"].transform("min").to_numpy()
    t_idx = det["frame_id"].to_numpy() - first
    n_tracks, n_steps = tkey.max() + 1, t_idx.max() + 1
    Z = np.full((n_tracks, n_steps, 4), np.nan)
    Z[tkey, t_idx] = det[COORDS].to_numpy(dtype=float)

    obs = ~np.isnan(Z[:, :, 0])
    nis = np.full((n_tracks, n_steps), np.nan)
    n_seen = np.zeros(n_tracks, dtype=int)

    # State per track and coordinate: position p, velocity v, covariance [[a, b], [b, c]]
    p = Z[:, 0, :].copy()
    v = np.zeros_like(p)
    scale0 = np.maximum(p[:, 3:4], min_scale)
    a = (meas_sigma * scale0) ** 2 * np.ones_like(p)
    b = np.zeros_like(p)
    c = (init_vel_sigma * scale0) ** 2 * np.ones_like(p)
    n_seen += 1
    q_aa, q_ab, q_bb = dt ** 4 / 4, dt ** 3 / 2, dt ** 2   # white-acceleration process noise

    # A track is "alive" between its first and last observation; gaps = predict only
    last_t = np.where(obs, np.arange(n_steps), -1).max(axis=1)
    for t in range(1, n_steps):
        alive = t <= last_t
        scale = np.maximum(p[:, 3:4], min_scale)          # current box height = unit
        acc = (acc_sigma * scale) ** 2
        # Predict
        p_pred = p + v * dt
        a_pred = a + 2 * dt * b + dt ** 2 * c + q_aa * acc
        b_pred = b + dt * c + q_ab * acc
        c_pred = c + q_bb * acc
        # Update where the vehicle was detected
        m = obs[:, t] & alive
        z = Z[:, t, :]
        r = (meas_sigma * scale) ** 2
        S = a_pred + r
        y = np.where(m[:, None], z - p_pred, 0.0)
        k0, k1 = a_pred / S, b_pred / S
        nis_t = (y ** 2 / S).sum(axis=1)
        n_seen += m
        nis[:, t] = np.where(m & (n_seen > warmup), nis_t, np.nan)

        mm = m[:, None]
        p = np.where(mm, p_pred + k0 * y, p_pred)
        v = np.where(mm, v + k1 * y, v)
        a = np.where(mm, (1 - k0) * a_pred, a_pred)
        b = np.where(mm, (1 - k0) * b_pred, b_pred)
        c = np.where(mm, c_pred - k1 * b_pred, c_pred)

    out = det[["clip_id", "frame_id", "track_id"]].copy()
    out["raw_score"] = nis[tkey, t_idx].astype("float32")
    out = out.dropna(subset=["raw_score"])
    out["frame_id"] = out["frame_id"].astype("int32")
    out["track_id"] = out["track_id"].astype("int32")
    return out.sort_values(["clip_id", "frame_id", "track_id"]).reset_index(drop=True)


def add_normalised_coords(det: pd.DataFrame, meta: pd.DataFrame) -> pd.DataFrame:
    """Add x/y/w/h_norm from the image size in the metadata if the file lacks them.

    (The real detection files have only pixel coordinates.)
    """
    if all(c in det for c in COORDS):
        return det
    size = meta[["clip_id", "img_width", "img_height"]]
    det = det.merge(size, on="clip_id", how="left")
    det["x_norm"] = det["x"] / det["img_width"]
    det["y_norm"] = det["y"] / det["img_height"]
    det["w_norm"] = det["w"] / det["img_width"]
    det["h_norm"] = det["h"] / det["img_height"]
    return det.drop(columns=["img_width", "img_height"])


def compute_kalman_scores(paths, split: str, force: bool = False) -> pd.DataFrame:
    """Kalman baseline scores for one split, cached in data/scores_baseline/kalman/."""
    det_path = paths.detections(split)
    out_path = paths.baseline_scores("kalman", split)
    if not det_path.exists():
        raise SystemExit(f"{det_path} not found (needed for the Kalman baseline)")
    if (not force and out_path.exists()
            and out_path.stat().st_mtime >= det_path.stat().st_mtime):
        return pd.read_parquet(out_path)
    det = pd.read_parquet(det_path)
    det = add_normalised_coords(det, pd.read_parquet(paths.metadata))
    scores = kalman_scores(det)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    scores.to_parquet(out_path, index=False)
    return scores


def main():
    from anomaly.config import SPLITS, DataPaths

    ap = argparse.ArgumentParser(description="Kalman-residual baseline raw scores")
    ap.add_argument("--split", choices=SPLITS, nargs="+", default=list(SPLITS))
    a = ap.parse_args()
    paths = DataPaths.resolve()
    for split in a.split:
        s = compute_kalman_scores(paths, split, force=True)
        print(f"{split}: {len(s):,} scored rows -> {paths.baseline_scores('kalman', split)}")


if __name__ == "__main__":
    main()
