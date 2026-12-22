"""From ``raw_score`` (per vehicle per frame) to vehicle, frame and clip scores and alarms.

The scorer is model-agnostic: its only input is a DataFrame with columns
``clip_id, frame_id, track_id, raw_score`` (higher = more abnormal), produced
by the baseline (anomaly/baseline.py) or by the neural network.

Pipeline (all steps causal, i.e. frame t only uses frames <= t, so it could
run live in a car):

1. Vehicle score: z = (log1p(raw) - mean_train) / std_train, clipped at 0.
   mean/std come from TRAIN windows only (or VAL normal clips if a scorer
   has no train scores, e.g. the NN). z = 2 means "2 standard deviations
   more abnormal than typical normal driving".
2. Frame score: max (or top-k mean) of the vehicle scores in the frame. A frame
   with no scored vehicle keeps the previous frame's score ("hold": tracks are
   often lost during the impact itself); before the first scored frame it is 0. Then a trailing moving average (or EMA) over a
   few frames removes single-frame spikes.
3. Clip score: max of the frame scores.
4. Alarm: fires at frame t when the frame score has been > tau for k
   consecutive frames (t-k+1 .. t). tau is chosen on VAL normal clips so that
   at most ``target_far`` of them raise an alarm, and then frozen for test.
5. Risk (0-1, for display): risk = sigmoid((score - tau) / s). The threshold
   is therefore always risk 0.5, and s is set so that the median frame of
   normal TRAIN driving has risk ``risk_at_median`` (0.1). It is a monotone
   transform, so AUCs and alarms are identical in score or risk units.
"""
from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd

FPS = 10.0
DT = 1.0 / FPS
SCORE_COLUMNS = ["clip_id", "frame_id", "track_id", "raw_score"]


@dataclass
class ScoringConfig:
    transform: str = "log1p"   # "log1p" (for errors >= 0 with a long tail) or "none"
    frame_agg: str = "max"     # "max" or "topk"
    top_k: int = 2             # used when frame_agg == "topk"
    empty_frames: str = "hold"  # frame with no scored vehicle: "hold" last score or "zero"
    smoothing: str = "ma"      # "ma" (trailing moving average), "ema" or "none"
    smooth_window: int = 3     # frames, for "ma"
    ema_alpha: float = 0.5     # for "ema"
    alarm_k: int = 3           # consecutive frames above tau
    target_far: float = 0.10   # max share of normal VAL clips allowed to alarm
    risk_at_median: float = 0.10   # risk of the median normal TRAIN frame


@dataclass
class Normalizer:
    mean: float
    std: float
    transform: str = "log1p"

    def apply(self, raw) -> np.ndarray:
        x = np.asarray(raw, dtype=float)
        if self.transform == "log1p":
            x = np.log1p(np.clip(x, 0.0, None))
        return np.clip((x - self.mean) / self.std, 0.0, None)


@dataclass
class ScoringParams:
    """Everything fitted on train/val that is needed to score any split."""
    config: ScoringConfig
    normalizer: Normalizer
    tau: float
    risk_scale: float = 1.0
    source: str = "unknown"
    fitted_on: dict = field(default_factory=dict)

    def risk(self, score) -> np.ndarray:
        """Map scores to a 0-1 risk; the alarm threshold tau maps to 0.5."""
        z = (np.asarray(score, dtype=float) - self.tau) / self.risk_scale
        return 1.0 / (1.0 + np.exp(-np.clip(z, -50, 50)))

    def to_json(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(asdict(self), indent=2))

    @classmethod
    def from_json(cls, path: Path) -> "ScoringParams":
        d = json.loads(Path(path).read_text())
        return cls(config=ScoringConfig(**d["config"]), normalizer=Normalizer(**d["normalizer"]),
                   tau=float(d["tau"]), risk_scale=float(d.get("risk_scale", 1.0)),
                   source=d.get("source", "unknown"), fitted_on=d.get("fitted_on", {}))


# --------------------------------------------------------------------------- #
# Input validation
# --------------------------------------------------------------------------- #
def validate_scores(scores: pd.DataFrame) -> pd.DataFrame:
    """Check the interface and drop rows that cannot be used."""
    missing = set(SCORE_COLUMNS) - set(scores.columns)
    if missing:
        raise ValueError(f"scores are missing columns {sorted(missing)}; "
                         f"expected {SCORE_COLUMNS} (see anomaly/README.md)")
    s = scores[SCORE_COLUMNS]
    s = s[(s["track_id"] >= 0) & np.isfinite(s["raw_score"])]
    return s.reset_index(drop=True)


# --------------------------------------------------------------------------- #
# 1. Vehicle scores
# --------------------------------------------------------------------------- #
def fit_normalizer(train_scores: pd.DataFrame, transform: str = "log1p") -> Normalizer:
    """Fit mean/std of the (transformed) raw score on TRAIN rows only."""
    raw = validate_scores(train_scores)["raw_score"].to_numpy(dtype=float)
    if raw.size == 0:
        raise ValueError("cannot fit the normalizer: no train scores")
    x = np.log1p(np.clip(raw, 0, None)) if transform == "log1p" else raw
    return Normalizer(mean=float(x.mean()), std=float(max(x.std(), 1e-8)), transform=transform)


def vehicle_scores(scores: pd.DataFrame, normalizer: Normalizer) -> pd.DataFrame:
    s = validate_scores(scores).copy()
    s["vehicle_score"] = normalizer.apply(s["raw_score"])
    return s


# --------------------------------------------------------------------------- #
# 2. Frame scores
# --------------------------------------------------------------------------- #
def _frame_grid(meta: pd.DataFrame, vs: pd.DataFrame) -> pd.DataFrame:
    """One row per (clip, frame) for every clip in ``meta``, even clips with no scores."""
    n_meta = meta.set_index("clip_id")["num_frames"] if "num_frames" in meta else None
    last = vs.groupby("clip_id")["frame_id"].max() + 1 if len(vs) else pd.Series(dtype=int)
    clip_ids = meta["clip_id"].to_numpy()
    lengths = []
    for cid in clip_ids:
        n = int(n_meta.get(cid, 0)) if n_meta is not None else 0
        n = max(n, int(last.get(cid, 0)), 1)
        lengths.append(n)
    lengths = np.asarray(lengths)
    return pd.DataFrame({
        "clip_id": np.repeat(clip_ids, lengths),
        "frame_id": np.concatenate([np.arange(n) for n in lengths]).astype("int32"),
    })


def frame_scores(vs: pd.DataFrame, meta: pd.DataFrame, cfg: ScoringConfig) -> pd.DataFrame:
    """Aggregate vehicle scores into a smoothed scene score per frame.

    Args:
        vs: output of :func:`vehicle_scores`.
        meta: metadata rows of the clips to score (``clip_id``, optional ``num_frames``).
            Clips in ``meta`` with no scores at all (e.g. no detections) get score 0.

    Returns:
        ``clip_id, frame_id, n_vehicles, frame_raw, frame_score`` sorted by clip, frame.
    """
    vs = vs[vs["clip_id"].isin(meta["clip_id"])]
    grid = _frame_grid(meta, vs)
    if len(vs):
        if cfg.frame_agg == "max":
            agg = vs.groupby(["clip_id", "frame_id"])["vehicle_score"].agg(["max", "size"])
        elif cfg.frame_agg == "topk":
            top = vs.sort_values("vehicle_score", ascending=False)
            top = top[top.groupby(["clip_id", "frame_id"]).cumcount() < cfg.top_k]
            agg = top.groupby(["clip_id", "frame_id"])["vehicle_score"].agg(["mean"])
            agg["size"] = vs.groupby(["clip_id", "frame_id"]).size()
        else:
            raise ValueError(f"unknown frame_agg {cfg.frame_agg!r}")
        agg.columns = ["frame_raw", "n_vehicles"]
        grid = grid.merge(agg.reset_index(), on=["clip_id", "frame_id"], how="left")
    else:
        grid["frame_raw"] = np.nan
        grid["n_vehicles"] = 0
    if cfg.empty_frames == "hold":
        # Tracking often breaks during a crash (truncated boxes, camera shake), so a
        # frame without scored vehicles keeps the previous frame's score (causal).
        grid["frame_raw"] = grid.groupby("clip_id", sort=False)["frame_raw"].ffill()
    elif cfg.empty_frames != "zero":
        raise ValueError(f"unknown empty_frames {cfg.empty_frames!r}")
    grid["frame_raw"] = grid["frame_raw"].fillna(0.0)
    grid["n_vehicles"] = grid["n_vehicles"].fillna(0).astype("int32")
    grid = grid.sort_values(["clip_id", "frame_id"]).reset_index(drop=True)
    grid["frame_score"] = smooth(grid, cfg)
    return grid


def smooth(frames: pd.DataFrame, cfg: ScoringConfig, col: str = "frame_raw") -> np.ndarray:
    """Causal smoothing within each clip (frames must be sorted by clip, frame)."""
    g = frames.groupby("clip_id", sort=False)[col]
    if cfg.smoothing == "none":
        return frames[col].to_numpy(dtype=float)
    if cfg.smoothing == "ma":
        out = g.rolling(cfg.smooth_window, min_periods=1).mean()
    elif cfg.smoothing == "ema":
        out = g.transform(lambda x: x.ewm(alpha=cfg.ema_alpha, adjust=False).mean())
        return out.to_numpy(dtype=float)
    else:
        raise ValueError(f"unknown smoothing {cfg.smoothing!r}")
    return out.reset_index(level=0, drop=True).sort_index().to_numpy(dtype=float)


# --------------------------------------------------------------------------- #
# 3-4. Alarms and clip scores
# --------------------------------------------------------------------------- #
def alarm_mask(frames: pd.DataFrame, tau: float, k: int) -> np.ndarray:
    """True at frame t if frame_score > tau for the k consecutive frames ending at t."""
    above = pd.Series(frames["frame_score"].to_numpy() > tau)
    clip = pd.Series(frames["clip_id"].to_numpy())
    # Each frame below tau starts a new block; the run length is the count of
    # "above" frames since the start of the block, restarted for every clip.
    block = (~above).groupby(clip, sort=False).cumsum()
    run = above.astype(int).groupby([clip, block], sort=False).cumsum()
    return (run >= k).to_numpy()


def alarm_level(frames: pd.DataFrame, k: int) -> pd.Series:
    """Per clip, the largest tau at which the clip would still raise an alarm.

    = max over t of min(frame_score[t-k+1..t]). A clip alarms at threshold tau
    iff alarm_level > tau. Clips shorter than k frames never alarm (-inf).
    """
    w = (frames.groupby("clip_id", sort=False)["frame_score"]
               .rolling(k, min_periods=k).min())
    lvl = w.groupby(level=0).max()
    return lvl.reindex(frames["clip_id"].unique()).fillna(-np.inf)


def select_threshold(val_frames: pd.DataFrame, normal_clip_ids, k: int,
                     target_far: float) -> float:
    """Smallest tau such that at most ``target_far`` of normal val clips alarm."""
    lvl = alarm_level(val_frames[val_frames["clip_id"].isin(set(normal_clip_ids))], k)
    levels = np.sort(lvl.to_numpy())[::-1]
    if levels.size == 0:
        raise ValueError("cannot select tau: no normal clips in validation frames")
    allowed = int(np.floor(target_far * levels.size + 1e-9))
    if allowed >= levels.size:
        return float(min(levels[-1], 0.0) - 1.0)
    return float(levels[allowed])


def clip_scores(frames: pd.DataFrame, tau: float, k: int) -> pd.DataFrame:
    """Per clip: max frame score, first alarm frame (-1 if none), number of alarm events."""
    f = frames[["clip_id", "frame_id", "frame_score"]].copy()
    f["alarm"] = alarm_mask(frames, tau, k)
    onset = f["alarm"] & ~f.groupby("clip_id", sort=False)["alarm"].shift(1, fill_value=False)
    f["onset"] = onset
    first = f[f["alarm"]].groupby("clip_id")["frame_id"].min()
    out = f.groupby("clip_id", sort=False).agg(clip_score=("frame_score", "max"),
                                               n_frames=("frame_id", "size"),
                                               n_alarm_events=("onset", "sum"),
                                               n_alarm_frames=("alarm", "sum"))
    out["first_alarm_frame"] = first.reindex(out.index).fillna(-1).astype(int)
    out["alarm_level"] = alarm_level(frames, k).reindex(out.index)
    return out.reset_index()


def score_split(scores: pd.DataFrame, meta: pd.DataFrame, params: ScoringParams):
    """Full scoring of one split. Returns (vehicle_df, frame_df, clip_df).

    Adds ``vehicle_risk``, ``risk`` (per frame) and ``clip_risk`` in 0-1 units.
    """
    vs = vehicle_scores(scores, params.normalizer)
    vs["vehicle_risk"] = params.risk(vs["vehicle_score"])
    fr = frame_scores(vs, meta, params.config)
    fr["risk"] = params.risk(fr["frame_score"])
    fr["alarm"] = alarm_mask(fr, params.tau, params.config.alarm_k)
    cl = clip_scores(fr, params.tau, params.config.alarm_k)
    cl["clip_risk"] = params.risk(cl["clip_score"])
    return vs, fr, cl


def fit_risk_scale(train_frame_scores, tau: float, risk_at_median: float) -> float:
    """s such that sigmoid((median_train - tau) / s) == risk_at_median."""
    med = float(np.median(train_frame_scores)) if len(train_frame_scores) else 0.0
    logit = np.log(risk_at_median / (1 - risk_at_median))          # negative for < 0.5
    if tau - med <= 1e-6:                                            # degenerate: tau at/below median
        return 1.0
    return float((med - tau) / logit)


def fit_params(train_scores: pd.DataFrame | None, val_scores: pd.DataFrame,
               val_meta: pd.DataFrame, cfg: ScoringConfig | None = None,
               source: str = "unknown", train_meta: pd.DataFrame | None = None) -> ScoringParams:
    """Fit the normalizer on train, tau on the normal clips of val, the risk scale on train.

    ``train_scores=None`` (e.g. the NN was only run on val and test): the
    normalizer and the risk scale are fitted on the NORMAL clips of val
    instead, the same clips tau is chosen on. Test is never touched.
    """
    cfg = cfg or ScoringConfig()
    normals = val_meta.loc[val_meta["label"] == 0, "clip_id"]
    if train_scores is None:
        ref_scores = val_scores[val_scores["clip_id"].isin(set(normals))]
        ref_meta = val_meta[val_meta["label"] == 0]
        ref_name = "val (normal clips; no train scores)"
    else:
        ref_scores, ref_meta, ref_name = train_scores, train_meta, "train"
    norm = fit_normalizer(ref_scores, cfg.transform)
    val_frames = frame_scores(vehicle_scores(val_scores, norm), val_meta, cfg)
    tau = select_threshold(val_frames, normals, cfg.alarm_k, cfg.target_far)
    ref_vs = vehicle_scores(ref_scores, norm)
    if ref_meta is None:
        ref_meta = pd.DataFrame({"clip_id": ref_vs["clip_id"].unique()})
    ref_frames = frame_scores(ref_vs, ref_meta, cfg)
    scale = fit_risk_scale(ref_frames["frame_score"].to_numpy(), tau, cfg.risk_at_median)
    return ScoringParams(config=cfg, normalizer=norm, tau=tau, risk_scale=scale, source=source,
                         fitted_on={"normalizer": ref_name, "tau": "val (normal clips)",
                                    "risk_scale": f"{ref_name}, median normal frame",
                                    "n_val_normal_clips": int(len(normals))})
