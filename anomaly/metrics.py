"""Evaluation metrics for frame / clip anomaly scores.

Ground truth:
  * frame level: a frame is positive if its clip is a crash clip with a valid
    ``crash_start_frame`` and ``frame_id >= crash_start_frame``. Every other
    frame is negative: all normal frames AND the pre-crash frames of crash
    clips (the crash has not happened yet).
  * clip level: ``label`` (1 crash, 0 normal).

Alarm metrics use the threshold tau chosen on val (see scoring.py):
  * false alarm rate (FAR): share of normal clips with at least one alarm,
    plus alarm events per minute of normal driving;
  * time-to-accident (TTA): for crash clips whose first alarm comes before
    the crash, warning = (crash_start_frame - first_alarm_frame) * 0.1 s.

All functions return plain Python types so the result can go to JSON.
Undefined values (e.g. AUC with a single class) are ``None``.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score

DT = 0.1


def _num(x):
    """float for JSON; None for NaN/inf."""
    if x is None:
        return None
    x = float(x)
    return x if np.isfinite(x) else None


def safe_auc(y, s):
    y = np.asarray(y).astype(int)
    if y.size == 0 or y.min() == y.max():
        return None
    return _num(roc_auc_score(y, s))


def safe_ap(y, s):
    y = np.asarray(y).astype(int)
    if y.size == 0 or y.max() == 0:
        return None
    return _num(average_precision_score(y, s))


def add_frame_labels(frames: pd.DataFrame, meta: pd.DataFrame) -> pd.DataFrame:
    m = meta[["clip_id", "label", "crash_start_frame"]]
    f = frames.merge(m, on="clip_id", how="left", validate="many_to_one")
    f["y"] = ((f["label"] == 1) & (f["crash_start_frame"] >= 0)
              & (f["frame_id"] >= f["crash_start_frame"])).astype(int)
    return f


def add_clip_info(clips: pd.DataFrame, meta: pd.DataFrame) -> pd.DataFrame:
    cols = ["clip_id", "label", "crash_start_frame", "timing", "weather", "ego_involve"]
    c = clips.merge(meta[[x for x in cols if x in meta]], on="clip_id", how="left",
                    validate="one_to_one")
    crash = (c["label"] == 1) & (c["crash_start_frame"] >= 0)
    fa = c["first_alarm_frame"]
    c["detected_before"] = crash & (fa >= 0) & (fa < c["crash_start_frame"])
    c["detected_any"] = (c["label"] == 1) & (fa >= 0)
    c["warning_s"] = np.where(c["detected_before"], (c["crash_start_frame"] - fa) * DT, np.nan)
    return c


def false_alarm_stats(clips: pd.DataFrame) -> dict:
    """clips: output of add_clip_info."""
    normal = clips[clips["label"] == 0]
    minutes = normal["n_frames"].sum() * DT / 60.0
    return {
        "n_normal_clips": int(len(normal)),
        "false_alarm_rate": _num((normal["first_alarm_frame"] >= 0).mean()) if len(normal) else None,
        "false_alarms_per_minute": _num(normal["n_alarm_events"].sum() / minutes) if minutes else None,
        "normal_minutes": _num(minutes),
    }


def tta_stats(clips: pd.DataFrame) -> dict:
    """Warning time on crash clips with a known crash_start_frame."""
    crash = clips[(clips["label"] == 1) & (clips["crash_start_frame"] >= 0)]
    w = crash["warning_s"].dropna()
    n = len(crash)
    return {
        "n_crash_clips": int(n),
        "pct_detected_before_crash": _num(100 * crash["detected_before"].mean()) if n else None,
        "pct_detected_any_time": _num(100 * crash["detected_any"].mean()) if n else None,
        "tta_mean_s": _num(w.mean()) if len(w) else None,
        "tta_median_s": _num(w.median()) if len(w) else None,
    }


def breakdown(frames_l: pd.DataFrame, clips_i: pd.DataFrame, by: str) -> dict:
    """Metrics per value of ``by`` (e.g. timing, weather).

    Normal clips in CCD have no timing/weather annotation ("Unknown"), so each
    group compares the CRASH clips of that group against ALL normal clips.
    """
    out = {}
    normal_clips = clips_i[clips_i["label"] == 0]
    normal_frames = frames_l[frames_l["label"] == 0]
    crashes = clips_i[clips_i["label"] == 1]
    for value, grp in crashes.groupby(by):
        c = pd.concat([normal_clips, grp])
        f = pd.concat([normal_frames, frames_l[frames_l["clip_id"].isin(grp["clip_id"])]])
        out[str(value)] = {
            "frame_roc_auc": safe_auc(f["y"], f["frame_score"]),
            "frame_ap": safe_ap(f["y"], f["frame_score"]),
            "clip_roc_auc": safe_auc(c["label"], c["clip_score"]),
            **tta_stats(grp),
        }
    return out


def warning_matrix(frames: pd.DataFrame, clip_ids, k: int):
    """Matrix [clip, frame] of min(frame_score over the k frames ending at t), -inf before k."""
    sub = frames[frames["clip_id"].isin(set(clip_ids))]
    if sub.empty:
        return np.full((len(clip_ids), 1), -np.inf)
    w = (sub.groupby("clip_id", sort=False)["frame_score"]
            .rolling(k, min_periods=k).min()
            .reset_index(level=0, drop=True).sort_index())
    sub = sub.assign(w=w.fillna(-np.inf))
    piv = sub.pivot(index="clip_id", columns="frame_id", values="w")
    piv = piv.reindex(list(clip_ids)).fillna(-np.inf)
    return piv.to_numpy(dtype=float)


def tta_far_curve(frames: pd.DataFrame, clips_i: pd.DataFrame, k: int, taus) -> list[dict]:
    """FAR and warning time for a sweep of thresholds (the alarm rule is re-applied each time)."""
    normals = clips_i.loc[clips_i["label"] == 0, "clip_id"].tolist()
    crash = clips_i[(clips_i["label"] == 1) & (clips_i["crash_start_frame"] >= 0)]
    Wn = warning_matrix(frames, normals, k)
    Wc = warning_matrix(frames, crash["clip_id"].tolist(), k)
    cs = crash["crash_start_frame"].to_numpy()
    rows = []
    for tau in taus:
        far = float((Wn > tau).any(axis=1).mean()) if len(normals) else np.nan
        hit = Wc > tau
        any_hit = hit.any(axis=1)
        first = np.where(any_hit, hit.argmax(axis=1), -1)
        before = any_hit & (first < cs)
        warn = (cs - first)[before] * DT
        rows.append({
            "tau": _num(tau),
            "false_alarm_rate": _num(far),
            "pct_detected_before_crash": _num(100 * before.mean()) if len(cs) else None,
            "tta_mean_s": _num(warn.mean()) if warn.size else None,
            "tta_median_s": _num(np.median(warn)) if warn.size else None,
        })
    return rows


def compute_metrics(frames: pd.DataFrame, clips: pd.DataFrame, meta: pd.DataFrame,
                    tau: float, k: int, n_curve_points: int = 40) -> dict:
    """All metrics for one split. ``frames``/``clips`` come from scoring.score_split."""
    meta = meta[meta["clip_id"].isin(clips["clip_id"])]
    fl = add_frame_labels(frames, meta)
    ci = add_clip_info(clips, meta)

    lv = ci["alarm_level"].replace(-np.inf, np.nan).dropna()
    taus = sorted(set(np.quantile(lv, np.linspace(0, 1, n_curve_points)).tolist()) | {tau}) \
        if len(lv) else [tau]

    return {
        "tau": _num(tau),
        "alarm_k": int(k),
        "n_clips": int(len(ci)),
        "n_frames": int(len(fl)),
        "n_positive_frames": int(fl["y"].sum()),
        "frame_roc_auc": safe_auc(fl["y"], fl["frame_score"]),
        "frame_ap": safe_ap(fl["y"], fl["frame_score"]),
        "frame_positive_rate": _num(fl["y"].mean()),
        "clip_roc_auc": safe_auc(ci["label"], ci["clip_score"]),
        "clip_ap": safe_ap(ci["label"], ci["clip_score"]),
        **false_alarm_stats(ci),
        **tta_stats(ci),
        "breakdown": {by: breakdown(fl, ci, by)
                      for by in ["timing", "weather", "ego_involve"] if by in ci},
        "tta_vs_far_curve": tta_far_curve(frames, ci, k, taus),
    }
