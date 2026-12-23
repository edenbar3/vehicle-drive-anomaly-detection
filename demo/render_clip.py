"""Render a demo video: risk-coloured boxes, live risk graph, alarm banner.

    python -m demo.render_clip --clip_id Crash_000028
    python -m demo.render_clip --pick          # choose + render the demo clips

Reads only Parquet files and the clip's .mp4 (no YOLO, no GPU):
  * boxes: member 2's Kalman-smoothed boxes (features); raw detections that
    member 2 filtered out (short tracks, no track id) are drawn thin and grey;
  * scores: the scorer in use (results/scoring_params.json: NN if present,
    else the best baseline on val), shown as a 0-1 risk; risk 0.5 = threshold;
  * video: data/videos/<rel_path> if it exists, else a synthetic road scene
    drawn from the detections, clearly labelled "SYNTHETIC".

Output: results/demo/<clip_id>.mp4 (H.264, plays in browsers/PowerPoint), a
poster frame <clip_id>.png for the slides and <clip_id>.json describing how
it was rendered (used to re-render when the scorer or video changes).
"""
from __future__ import annotations

import argparse
import json

import cv2
import numpy as np
import pandas as pd

from anomaly.config import DT, FEATURE_COLUMNS, DataPaths
from anomaly.evaluate import get_params, load_metadata, load_scores, scorer_info, scorer_name
from anomaly.scoring import ScoringParams, score_split

OUT_W = 1280
GRAPH_H = 230
FONT = cv2.FONT_HERSHEY_SIMPLEX
AA = cv2.LINE_AA
THRESHOLD = 0.5               # risk at tau

# BGR versions of the validated dark-mode palette / status colours
BLUE = (237, 140, 51)        # #338ced scene risk
ORANGE = (36, 102, 231)      # #e76624 crash ground truth
CRITICAL = (61, 60, 220)     # #dc3c3d alarm / high risk
WARNING = (21, 179, 251)     # #fbb315 medium risk
GOOD = (35, 172, 10)         # #0aac23 low risk
INK = (239, 239, 239)
INK2 = (156, 156, 156)
GRIDC = (48, 48, 48)
PANEL = (25, 25, 25)
DARK_TEXT = (11, 11, 11)
UNSCORED = (170, 170, 170)


# --------------------------------------------------------------------------- #
# Data loading
# --------------------------------------------------------------------------- #
def load_boxes(paths: DataPaths, row) -> pd.DataFrame:
    """Boxes to draw for one clip: Kalman boxes from features + filtered raw detections.

    Columns: frame_id, track_id, x1, y1, x2, y2, smoothed (bool).
    """
    clip_id, split = row["clip_id"], row["split"]
    parts = []
    fpath = paths.features(split)
    if fpath.exists():
        kx, ky, kw, kh = FEATURE_COLUMNS["box_kf"]
        f = pd.read_parquet(fpath, columns=["clip_id", "frame_id", "track_id", kx, ky, kw, kh],
                            filters=[("clip_id", "==", clip_id)])
        if len(f):
            parts.append(pd.DataFrame({
                "frame_id": f["frame_id"], "track_id": f["track_id"],
                "x1": f[kx] - f[kw] / 2, "y1": f[ky] - f[kh] / 2,
                "x2": f[kx] + f[kw] / 2, "y2": f[ky] + f[kh] / 2, "smoothed": True}))
    dpath = paths.detections(split)
    if dpath.exists():
        d = pd.read_parquet(dpath, columns=["clip_id", "frame_id", "track_id", "x1", "y1", "x2", "y2"],
                            filters=[("clip_id", "==", clip_id)])
        d = d.drop(columns="clip_id").assign(smoothed=False)
        if parts:   # keep only detections that member 2 filtered out
            have = parts[0].set_index(["frame_id", "track_id"]).index
            d = d[~d.set_index(["frame_id", "track_id"]).index.isin(have)]
        parts.append(d)
    if not parts:
        return pd.DataFrame(columns=["frame_id", "track_id", "x1", "y1", "x2", "y2", "smoothed"])
    return pd.concat(parts, ignore_index=True)


def load_clip(paths: DataPaths, clip_id: str, params: ScoringParams):
    meta = load_metadata(paths)
    row = meta[meta["clip_id"] == clip_id]
    if row.empty:
        raise SystemExit(f"clip_id {clip_id!r} not in {paths.metadata}")
    row = row.iloc[0]
    scores = load_scores(paths, params.source, row["split"])
    scores = scores[scores["clip_id"] == clip_id]
    one = pd.DataFrame([{"clip_id": clip_id, "num_frames": int(row["num_frames"])}])
    vs, frames, _ = score_split(scores, one, params)
    return row, load_boxes(paths, row), vs, frames


def risk_color(risk: float):
    """green (risk 0) -> yellow (0.25) -> red (>= 0.5, the alarm threshold)."""
    v = float(np.clip(risk / THRESHOLD, 0, 1))
    a, b, t = (GOOD, WARNING, v * 2) if v < 0.5 else (WARNING, CRITICAL, (v - 0.5) * 2)
    return tuple(int(round(a[i] + (b[i] - a[i]) * t)) for i in range(3))


def text_on(color) -> tuple:
    lum = 0.114 * color[0] + 0.587 * color[1] + 0.299 * color[2]
    return DARK_TEXT if lum > 140 else (255, 255, 255)


# --------------------------------------------------------------------------- #
# Synthetic video (used when the real .mp4 is not available)
# --------------------------------------------------------------------------- #
class SyntheticScene:
    """Draws a simple dashcam-like road scene with the detected vehicles as boxes."""

    CAR_COLORS = [(200, 200, 205), (60, 60, 65), (40, 40, 160), (150, 90, 30), (230, 230, 230),
                  (90, 110, 120), (30, 120, 200), (70, 70, 110)]

    def __init__(self, row, det: pd.DataFrame, seed: int = 0):
        self.w, self.h = int(row["img_width"]), int(row["img_height"])
        self.night = row["timing"] == "Night"
        self.weather = row["weather"]
        self.horizon = int(0.42 * self.h)
        self.by_frame = {f: g.sort_values("y2") for f, g in det.groupby("frame_id")}
        self.rng = np.random.default_rng(seed)
        self.bg = self._background()

    def _background(self):
        h, w, hz = self.h, self.w, self.horizon
        img = np.zeros((h, w, 3), np.uint8)
        top, bot = ((40, 25, 15), (90, 60, 40)) if self.night else ((235, 200, 150), (250, 230, 205))
        for y in range(hz):
            t = y / max(hz - 1, 1)
            img[y] = [int(top[i] + (bot[i] - top[i]) * t) for i in range(3)]
        img[hz:] = (30, 45, 35) if self.night else (70, 120, 85)
        road = np.array([[w * 0.47, hz], [w * 0.53, hz], [w * 1.15, h], [-w * 0.15, h]], np.int32)
        cv2.fillPoly(img, [road], (45, 45, 48) if self.night else (95, 95, 100))
        return img

    def frame(self, f: int):
        img = self.bg.copy()
        h, w, hz = self.h, self.w, self.horizon
        # moving lane dashes (ego car drives forward)
        for lane_x in (-0.12, 0.12):
            for i in range(8):
                z = ((i * 6.0 - f * 1.2) % 48) + 3
                z2 = z + 3
                y_a, y_b = hz + 900 * 1.4 / z2, hz + 900 * 1.4 / z
                x_a, x_b = w / 2 + lane_x * w * 3.5 / z2 * 5, w / 2 + lane_x * w * 3.5 / z * 5
                if y_a < h:
                    cv2.line(img, (int(x_a), int(y_a)), (int(x_b), int(min(y_b, h))),
                             (200, 200, 200), max(1, int(18 / z)), AA)
        # vehicles, far ones first
        if f in self.by_frame:
            for d in self.by_frame[f].itertuples():
                x1, y1, x2, y2 = int(d.x1), int(d.y1), int(d.x2), int(d.y2)
                col = self.CAR_COLORS[abs(int(d.track_id)) % len(self.CAR_COLORS)]
                if self.night:
                    col = tuple(int(c * 0.4) for c in col)
                cv2.rectangle(img, (x1, y1), (x2, y2), col, -1)
                wh = y2 - y1
                cv2.rectangle(img, (x1 + (x2 - x1) // 6, y1 + wh // 8),
                              (x2 - (x2 - x1) // 6, y1 + wh * 3 // 8), (35, 30, 30), -1)
                tl = max(2, (x2 - x1) // 8)
                light = (40, 40, 255) if self.night else (30, 30, 170)
                cv2.rectangle(img, (x1 + 2, y2 - wh // 3), (x1 + 2 + tl, y2 - wh // 3 + tl // 2 + 1),
                              light, -1)
                cv2.rectangle(img, (x2 - 2 - tl, y2 - wh // 3), (x2 - 2, y2 - wh // 3 + tl // 2 + 1),
                              light, -1)
        if self.weather in ("Rainy", "Snowy"):
            n = 250 if self.weather == "Rainy" else 160
            xs = self.rng.integers(0, w, n)
            ys = self.rng.integers(0, h, n)
            for x, y in zip(xs, ys):
                if self.weather == "Rainy":
                    cv2.line(img, (int(x), int(y)), (int(x) - 4, int(y) + 14), (190, 190, 200), 1, AA)
                else:
                    cv2.circle(img, (int(x), int(y)), 2, (240, 240, 240), -1, AA)
        cv2.putText(img, "SYNTHETIC VIDEO (no .mp4 found) - boxes are real detections",
                    (12, h - 14), FONT, 0.6, (255, 255, 255), 1, AA)
        return img



# --------------------------------------------------------------------------- #
# Drawing
# --------------------------------------------------------------------------- #
def draw_boxes(img, boxes: pd.DataFrame, risks: dict, sx: float, sy: float):
    for d in boxes.sort_values("y2").itertuples():
        x1, y1, x2, y2 = (int(d.x1 * sx), int(d.y1 * sy), int(d.x2 * sx), int(d.y2 * sy))
        r = risks.get(int(d.track_id)) if d.smoothed else None
        if r is None:                    # filtered out / warm-up: not scored
            cv2.rectangle(img, (x1, y1), (x2, y2), UNSCORED, 1, AA)
            continue
        col = risk_color(r)
        cv2.rectangle(img, (x1, y1), (x2, y2), col, 3 if r > THRESHOLD else 2, AA)
        label = f"ID {int(d.track_id)}  {r:.2f}"
        (tw, th), _ = cv2.getTextSize(label, FONT, 0.5, 1)
        ly = max(y1, th + 8)
        cv2.rectangle(img, (x1, ly - th - 8), (x1 + tw + 8, ly), col, -1)
        cv2.putText(img, label, (x1 + 4, ly - 5), FONT, 0.5, text_on(col), 1, AA)


def _panel(img, x1, y1, x2, y2, alpha=0.6):
    sub = img[y1:y2, x1:x2]
    img[y1:y2, x1:x2] = (sub * (1 - alpha) + np.array(PANEL) * alpha).astype(np.uint8)


def draw_hud(img, row, f: int, n_frames: int):
    cs = int(row["crash_start_frame"])
    _panel(img, 0, 0, 470, 96)
    cond = ("" if row["timing"] == "Unknown"
            else f" | {row['timing']}, {row['weather']}")
    cv2.putText(img, f"{row['clip_id']}{cond}", (12, 26), FONT, 0.65, INK, 1, AA)
    cv2.putText(img, f"t = {f * DT:4.1f} s   frame {f + 1}/{n_frames}", (12, 54), FONT, 0.6, INK2, 1, AA)
    is_crash = cs >= 0 and f >= cs
    gt = "CRASH (ground truth)" if is_crash else ("crash clip" if cs >= 0 else "normal clip")
    cv2.circle(img, (20, 78), 6, ORANGE if is_crash else INK2, -1, AA)
    cv2.putText(img, gt, (34, 84), FONT, 0.6, INK, 1, AA)
    # risk legend (top right)
    W = img.shape[1]
    _panel(img, W - 250, 0, W, 50)
    for i in range(160):
        c = risk_color(THRESHOLD * i / 159)
        cv2.line(img, (W - 200 + i, 12), (W - 200 + i, 26), c, 1)
    cv2.putText(img, "risk", (W - 244, 25), FONT, 0.5, INK, 1, AA)
    cv2.putText(img, "0", (W - 203, 43), FONT, 0.45, INK2, 1, AA)
    cv2.putText(img, ">= 0.5 alarm", (W - 132, 43), FONT, 0.45, INK2, 1, AA)


def draw_alarm(img, f: int):
    W = img.shape[1]
    w, h = 420, 74
    x0, y0 = (W - w) // 2, 14
    over = img.copy()
    cv2.rectangle(over, (x0, y0), (x0 + w, y0 + h), CRITICAL, -1)
    a = 0.92 if (f // 2) % 2 == 0 else 0.75          # gentle blink
    img[:] = cv2.addWeighted(over, a, img, 1 - a, 0)
    tri = np.array([[x0 + 46, y0 + 12], [x0 + 18, y0 + 62], [x0 + 74, y0 + 62]], np.int32)
    cv2.fillPoly(img, [tri], WARNING, AA)
    cv2.putText(img, "!", (x0 + 40, y0 + 57), FONT, 1.1, DARK_TEXT, 3, AA)
    cv2.putText(img, "ALARM", (x0 + 96, y0 + 52), FONT, 1.5, (255, 255, 255), 4, AA)
    cv2.putText(img, "abnormal motion", (x0 + 276, y0 + 34), FONT, 0.5, (255, 255, 255), 1, AA)
    cv2.putText(img, "detected", (x0 + 276, y0 + 56), FONT, 0.5, (255, 255, 255), 1, AA)


def draw_graph(fr: pd.DataFrame, f: int, row, first_alarm: int, k: int, scorer: str):
    W, H = OUT_W, GRAPH_H
    g = np.full((H, W, 3), PANEL, np.uint8)
    L, R, T, B = 70, W - 30, 34, H - 40
    n = len(fr)
    s = fr["risk"].to_numpy()
    alarm = fr["alarm"].to_numpy()
    X = lambda i: int(L + (R - L) * i / max(n - 1, 1))                # noqa: E731
    Y = lambda v: int(B - (B - T) * min(max(v, 0.0), 1.0))            # noqa: E731

    cv2.putText(g, "Scene risk (live)", (L, 22), FONT, 0.6, INK, 1, AA)
    cv2.putText(g, f"model: {scorer}   |   alarm = risk above 0.5 for {k} frames in a row",
                (L + 200, 22), FONT, 0.45, INK2, 1, AA)
    for v in (0.0, 0.25, 0.5, 0.75, 1.0):
        cv2.line(g, (L, Y(v)), (R, Y(v)), GRIDC, 1)
        cv2.putText(g, f"{v:.2f}", (14, Y(v) + 5), FONT, 0.45, INK2, 1, AA)
    for sec in range(int(n * DT) + 1):
        i = int(round(sec / DT))
        if i < n:
            cv2.putText(g, f"{sec}s", (X(i) - 8, B + 22), FONT, 0.45, INK2, 1, AA)

    cs = int(row["crash_start_frame"])
    if 0 <= cs < n:                                    # ground truth crash region
        over = g.copy()
        cv2.rectangle(over, (X(cs), T), (R, B), ORANGE, -1)
        g = cv2.addWeighted(over, 0.15, g, 0.85, 0)
        cv2.line(g, (X(cs), T), (X(cs), B), ORANGE, 2, AA)
        cv2.putText(g, f"crash starts {cs * DT:.1f}s", (X(cs) + 6, T + 16), FONT, 0.5, INK, 1, AA)

    for x in range(L, R, 14):                         # threshold (dashed)
        cv2.line(g, (x, Y(THRESHOLD)), (min(x + 7, R), Y(THRESHOLD)), INK2, 1, AA)
    cv2.putText(g, "alarm threshold", (R - 140, Y(THRESHOLD) - 6), FONT, 0.45, INK2, 1, AA)

    for i in range(1, min(f, n - 1) + 1):             # risk up to now (red while alarm is on)
        col = CRITICAL if alarm[i] else BLUE
        cv2.line(g, (X(i - 1), Y(s[i - 1])), (X(i), Y(s[i])), col, 2, AA)
    if f < n:
        cv2.circle(g, (X(f), Y(s[f])), 5, CRITICAL if alarm[f] else BLUE, -1, AA)

    if 0 <= first_alarm <= f:
        x = X(first_alarm)
        cv2.line(g, (x, T), (x, B), CRITICAL, 2, AA)
        if cs >= 0 and first_alarm < cs:
            msg = f"ALARM {(cs - first_alarm) * DT:.1f}s BEFORE crash"
        elif cs >= 0:
            msg = f"alarm {(first_alarm - cs) * DT:.1f}s after crash start"
        else:
            msg = "alarm (false alarm)"
        (tw, _), _ = cv2.getTextSize(msg, FONT, 0.55, 2)
        tx = x - tw - 8 if x + tw + 8 > R else x + 8
        cv2.putText(g, msg, (tx, B - 10), FONT, 0.55, CRITICAL, 2, AA)
    elif cs >= 0 and f >= n - 1 and first_alarm < 0:
        cv2.putText(g, "no alarm: crash missed", (L + 8, B - 10), FONT, 0.55, INK, 1, AA)
    return g


# --------------------------------------------------------------------------- #
# Video writing
# --------------------------------------------------------------------------- #
class VideoOut:
    """H.264 via imageio-ffmpeg if installed (browser-friendly), else OpenCV mp4v."""

    def __init__(self, path: Path, size, fps: float):
        path.parent.mkdir(parents=True, exist_ok=True)
        self.path = path
        try:
            import imageio_ffmpeg
            self.gen = imageio_ffmpeg.write_frames(str(path), size, fps=fps, codec="libx264",
                                                   pix_fmt_in="bgr24", quality=7,
                                                   macro_block_size=1, ffmpeg_log_level="error")
            self.gen.send(None)
            self.cv = None
        except ImportError:
            self.gen = None
            self.cv = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), fps, size)

    def write(self, frame):
        if self.gen is not None:
            self.gen.send(np.ascontiguousarray(frame))
        else:
            self.cv.write(frame)

    def close(self):
        if self.gen is not None:
            self.gen.close()
        else:
            self.cv.release()


def render_info(paths: DataPaths, clip_id: str, params: ScoringParams, force_synthetic: bool):
    """What a render of this clip would use (compared with the saved sidecar)."""
    meta = load_metadata(paths)
    rel = meta.loc[meta["clip_id"] == clip_id, "rel_path"]
    real = (not force_synthetic and len(rel) > 0 and paths.video(str(rel.iloc[0])).exists())
    return {"clip_id": clip_id, "video": "real" if real else "synthetic",
            "scorer": params.source, "tau": round(params.tau, 6)}


def needs_render(paths: DataPaths, clip_id: str, params: ScoringParams,
                 force_synthetic: bool = False) -> bool:
    mp4 = paths.demo_dir / f"{clip_id}.mp4"
    side = paths.demo_dir / f"{clip_id}.json"
    if not mp4.exists() or not side.exists():
        return True
    return json.loads(side.read_text()) != render_info(paths, clip_id, params, force_synthetic)


def render(clip_id: str, paths: DataPaths | None = None, force_synthetic: bool = False,
           params: ScoringParams | None = None):
    paths = paths or DataPaths.resolve()
    params = params or get_params(paths)
    k = params.config.alarm_k
    row, boxes, vs, fr = load_clip(paths, clip_id, params)
    info = render_info(paths, clip_id, params, force_synthetic)
    risks = {fid: dict(zip(g["track_id"].astype(int), g["vehicle_risk"]))
             for fid, g in vs.groupby("frame_id")}
    by_frame = {fid: g for fid, g in boxes.groupby("frame_id")}
    first_alarm = int(fr.loc[fr["alarm"], "frame_id"].min()) if fr["alarm"].any() else -1

    cap = cv2.VideoCapture(str(paths.video(row["rel_path"]))) if info["video"] == "real" else None
    synth = SyntheticScene(row, boxes) if cap is None else None
    src_w, src_h = int(row["img_width"]), int(row["img_height"])
    if cap is not None:
        src_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)) or src_w
        src_h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)) or src_h
    vid_h = int(round(OUT_W * src_h / src_w / 2) * 2)
    sx, sy = OUT_W / int(row["img_width"]), vid_h / int(row["img_height"])  # boxes in metadata px

    out_dir = paths.demo_dir
    out_path = out_dir / f"{clip_id}.mp4"
    writer = VideoOut(out_path, (OUT_W, vid_h + GRAPH_H), 10.0)
    poster_frame = first_alarm if first_alarm >= 0 else min(len(fr) - 1, int(row["crash_start_frame"])
                                                            if row["crash_start_frame"] >= 0
                                                            else len(fr) // 2)
    model_label = scorer_name(params.source).lower()
    if paths.nn_level(params.source) == "frame":     # one score per scene: no per-car risk
        risks = {}
        model_label += ", one score per scene (boxes not scored)"
    f = 0
    while True:
        if cap is not None:
            ok, img = cap.read()
            if not ok:
                break
        else:
            if f >= len(fr):
                break
            img = synth.frame(f)
        img = cv2.resize(img, (OUT_W, vid_h), interpolation=cv2.INTER_AREA)
        if f in by_frame:
            draw_boxes(img, by_frame[f], risks.get(f, {}), sx, sy)
        draw_hud(img, row, f, len(fr))
        if f < len(fr) and fr["alarm"].iat[f]:
            draw_alarm(img, f)
        canvas = np.vstack([img, draw_graph(fr, min(f, len(fr) - 1), row, first_alarm, k,
                                            model_label)])
        writer.write(canvas)
        if f == poster_frame:
            cv2.imwrite(str(out_dir / f"{clip_id}.png"), canvas)
        f += 1
    writer.close()
    if cap is not None:
        cap.release()
    (out_dir / f"{clip_id}.json").write_text(json.dumps(info, indent=2))
    print(f"Saved {out_path} ({f} frames, {info['video']} video, scorer {params.source}, "
          f"first alarm {'none' if first_alarm < 0 else f'{first_alarm * DT:.1f}s'})")
    return out_path


# --------------------------------------------------------------------------- #
# Pre-chosen demo clips
# --------------------------------------------------------------------------- #
def _median_pick(df: pd.DataFrame, col: str, exclude=()):
    df = df[~df["clip_id"].isin(list(exclude))].sort_values([col, "clip_id"])
    return None if df.empty else df.iloc[len(df) // 2]


def choose_demo_clips(paths: DataPaths | None = None, split: str = "test") -> list[dict]:
    """2 normal + a day, a night and a rain/snow crash, all from the TEST split.

    "Typical, not cherry-picked": each clip is the MEDIAN of its group by clip
    risk, so it shows what the system usually does, alarm or not. The day crash
    is the median (by warning time) of the day crashes that WERE warned early,
    so the audience sees one success; its role says how rare that is.
    """
    paths = paths or DataPaths.resolve()
    path = paths.results_dir / f"clip_scores_{split}.parquet"
    if not path.exists():
        from anomaly.evaluate import run
        run(split, paths)
    c = pd.read_parquet(path)
    if "clip_risk" not in c:
        c["clip_risk"] = c["clip_score"]
    picks: list[dict] = []

    def add(r, role):
        if r is not None:
            picks.append({"clip_id": r["clip_id"], "role": role})

    normal = c[c["label"] == 0]
    for i in range(2):
        r = _median_pick(normal, "clip_risk", [p["clip_id"] for p in picks])
        add(r, f"normal driving, typical #{i + 1}" + (" (false alarm)" if r is not None
                                            and r["first_alarm_frame"] >= 0 else ""))
    crash = c[(c["label"] == 1) & (c["crash_start_frame"] >= 0)]
    day = crash[crash["timing"] == "Day"]
    rate = 100 * day["detected_before"].mean() if len(day) else 0
    r = _median_pick(day[day["detected_before"]], "warning_s")
    add(r, f"crash, day, warned early (typical of the {rate:.0f}% of day crashes warned early)")

    def outcome(r):
        return "warned early" if r["detected_before"] else "missed / late"

    for name, mask in [("night", crash["timing"] == "Night"),
                       ("rain/snow", crash["weather"].isin(["Rainy", "Snowy"]))]:
        r = _median_pick(crash[mask], "clip_risk", [p["clip_id"] for p in picks])
        if r is not None:
            add(r, f"crash, {name}, typical ({outcome(r)})")
    out = paths.demo_dir / "clips.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(picks, indent=2))
    return picks


def main():
    ap = argparse.ArgumentParser(description="Render a risk-annotated demo video for a clip")
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--clip_id", nargs="+", help="one or more clip ids, e.g. Crash_000028")
    g.add_argument("--pick", action="store_true", help="choose and render the demo clips")
    ap.add_argument("--data_dir", default=None)
    ap.add_argument("--results_dir", default=None)
    ap.add_argument("--synthetic", action="store_true", help="ignore real .mp4 files")
    ap.add_argument("--refit", action="store_true", help="re-run the evaluation first")
    a = ap.parse_args()

    paths = DataPaths.resolve(a.data_dir, a.results_dir)
    params = get_params(paths, refit=a.refit)
    print(f"Scorer: {params.source} - {scorer_info(params.source)}")
    ids = a.clip_id
    if a.pick:
        picks = choose_demo_clips(paths)
        for p in picks:
            print(f"  {p['clip_id']:<16} {p['role']}")
        ids = [p["clip_id"] for p in picks]
    for cid in ids:
        render(cid, paths, force_synthetic=a.synthetic, params=params)


if __name__ == "__main__":
    main()
