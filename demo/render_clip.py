"""Render a demo video: risk-coloured boxes, live scene-score graph, alarm banner.

    python -m demo.render_clip --clip_id Crash_000028
    python -m demo.render_clip --pick          # choose + render the 4 demo clips

Reads only Parquet files and the clip's .mp4 (no YOLO, no GPU). If the .mp4 is
not in --videos_dir (default data/videos/<rel_path>, i.e. data/videos/Crash-1500/
000028.mp4), a synthetic road scene is drawn from the detections instead, and
the video is clearly labelled "SYNTHETIC".

Output: results/demo/<clip_id>.mp4 (H.264, plays in browsers/PowerPoint) and a
poster frame results/demo/<clip_id>.png for the slides.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

from anomaly.evaluate import get_params, load_metadata, load_scores, resolve_source
from anomaly.scoring import ScoringParams, score_split

DT = 0.1
OUT_W = 1280
GRAPH_H = 230
FONT = cv2.FONT_HERSHEY_SIMPLEX
AA = cv2.LINE_AA

# BGR versions of the validated dark-mode palette / status colours
BLUE = (237, 140, 51)        # #338ced scene score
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
def load_clip(clip_id: str, data_dir: Path, params: ScoringParams, source: str,
              scores_dir: Path, baseline_dir: Path):
    meta = load_metadata(data_dir)
    row = meta[meta["clip_id"] == clip_id]
    if row.empty:
        raise SystemExit(f"clip_id {clip_id!r} not in {data_dir / 'videos_metadata.parquet'}")
    row = row.iloc[0]
    split = row["split"]
    det = pd.read_parquet(data_dir / f"{split}_detections.parquet",
                          filters=[("clip_id", "==", clip_id)])
    scores = load_scores(split, source, data_dir, scores_dir, baseline_dir)
    scores = scores[scores["clip_id"] == clip_id]
    vs, frames, _ = score_split(scores, row.to_frame().T.astype({"num_frames": int}), params)
    return row, det, vs, frames


def risk_color(score: float, tau: float):
    """green (0) -> yellow (tau/2) -> red (>= tau)."""
    v = float(np.clip(score / max(tau, 1e-6), 0, 1))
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
def draw_boxes(img, dets: pd.DataFrame, scores: dict, tau: float, sx: float, sy: float):
    for d in dets.sort_values("y2").itertuples():
        x1, y1, x2, y2 = (int(d.x1 * sx), int(d.y1 * sy), int(d.x2 * sx), int(d.y2 * sy))
        s = scores.get(int(d.track_id))
        if s is None:                              # no track / warm-up: not scored yet
            cv2.rectangle(img, (x1, y1), (x2, y2), UNSCORED, 1, AA)
            continue
        col = risk_color(s, tau)
        cv2.rectangle(img, (x1, y1), (x2, y2), col, 3 if s > tau else 2, AA)
        label = f"ID {int(d.track_id)}  {s:.1f}"
        (tw, th), _ = cv2.getTextSize(label, FONT, 0.5, 1)
        ly = max(y1, th + 8)
        cv2.rectangle(img, (x1, ly - th - 8), (x1 + tw + 8, ly), col, -1)
        cv2.putText(img, label, (x1 + 4, ly - 5), FONT, 0.5, text_on(col), 1, AA)


def _panel(img, x1, y1, x2, y2, alpha=0.6):
    sub = img[y1:y2, x1:x2]
    img[y1:y2, x1:x2] = (sub * (1 - alpha) + np.array(PANEL) * alpha).astype(np.uint8)


def draw_hud(img, row, f: int, n_frames: int, first_alarm: int):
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
        c = risk_color(i / 159, 1.0)
        cv2.line(img, (W - 200 + i, 12), (W - 200 + i, 26), c, 1)
    cv2.putText(img, "risk", (W - 244, 25), FONT, 0.5, INK, 1, AA)
    cv2.putText(img, "low", (W - 200, 43), FONT, 0.45, INK2, 1, AA)
    cv2.putText(img, ">= threshold", (W - 132, 43), FONT, 0.45, INK2, 1, AA)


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


def draw_graph(fr: pd.DataFrame, f: int, tau: float, row, first_alarm: int, k: int):
    W, H = OUT_W, GRAPH_H
    g = np.full((H, W, 3), PANEL, np.uint8)
    L, R, T, B = 70, W - 30, 34, H - 40
    n = len(fr)
    s = fr["frame_score"].to_numpy()
    alarm = fr["alarm"].to_numpy()
    ymax = max(tau * 1.6, np.nanmax(s) * 1.1 if n else 1.0, 1e-3)
    X = lambda i: int(L + (R - L) * i / max(n - 1, 1))                # noqa: E731
    Y = lambda v: int(B - (B - T) * min(v, ymax) / ymax)              # noqa: E731

    cv2.putText(g, "Scene anomaly score (live)", (L, 22), FONT, 0.6, INK, 1, AA)
    for v in np.linspace(0, ymax, 5):
        cv2.line(g, (L, Y(v)), (R, Y(v)), GRIDC, 1)
        cv2.putText(g, f"{v:.1f}", (12, Y(v) + 5), FONT, 0.45, INK2, 1, AA)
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

    # threshold (dashed)
    for x in range(L, R, 14):
        cv2.line(g, (x, Y(tau)), (min(x + 7, R), Y(tau)), INK2, 1, AA)
    cv2.putText(g, f"threshold {tau:.2f}", (R - 150, Y(tau) - 6), FONT, 0.45, INK2, 1, AA)

    # score line up to the current frame (red where the alarm is on)
    for i in range(1, min(f, n - 1) + 1):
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
    cv2.putText(g, f"alarm = score above threshold for {k} frames in a row",
                (L + 300, 22), FONT, 0.45, INK2, 1, AA)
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


def render(clip_id: str, data_dir=Path("data"), videos_dir=Path("data/videos"),
           results_dir=Path("results"), out_dir=None, source="auto",
           scores_dir=Path("data/scores"), baseline_dir=Path("data/scores_baseline"),
           force_synthetic=False, params: ScoringParams | None = None) -> Path:
    out_dir = out_dir or results_dir / "demo"
    source = resolve_source(source, scores_dir)
    params = params or get_params(data_dir, scores_dir, baseline_dir, results_dir, source)
    tau, k = params.tau, params.config.alarm_k
    row, det, vs, fr = load_clip(clip_id, data_dir, params, source, scores_dir, baseline_dir)
    veh = {fid: dict(zip(g["track_id"].astype(int), g["vehicle_score"]))
           for fid, g in vs.groupby("frame_id")}
    det_by_frame = {fid: g for fid, g in det.groupby("frame_id")}
    first_alarm = int(fr.loc[fr["alarm"], "frame_id"].min()) if fr["alarm"].any() else -1

    video_path = videos_dir / str(row["rel_path"])
    cap = None if force_synthetic or not video_path.exists() else cv2.VideoCapture(str(video_path))
    synth = SyntheticScene(row, det) if cap is None else None
    src_w, src_h = int(row["img_width"]), int(row["img_height"])
    if cap is not None:
        src_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)) or src_w
        src_h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)) or src_h
    vid_h = int(round(OUT_W * src_h / src_w / 2) * 2)
    sx_d, sy_d = OUT_W / int(row["img_width"]), vid_h / int(row["img_height"])  # boxes are in metadata px

    out_path = out_dir / f"{clip_id}.mp4"
    writer = VideoOut(out_path, (OUT_W, vid_h + GRAPH_H), 10.0)
    poster_frame = first_alarm if first_alarm >= 0 else len(fr) // 2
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
        if f in det_by_frame:
            draw_boxes(img, det_by_frame[f], veh.get(f, {}), tau, sx_d, sy_d)
        draw_hud(img, row, f, len(fr), first_alarm)
        if f < len(fr) and fr["alarm"].iat[f]:
            draw_alarm(img, f)
        canvas = np.vstack([img, draw_graph(fr, min(f, len(fr) - 1), tau, row, first_alarm, k)])
        writer.write(canvas)
        if f == poster_frame:
            cv2.imwrite(str(out_dir / f"{clip_id}.png"), canvas)
        f += 1
    writer.close()
    if cap is not None:
        cap.release()
    print(f"Saved {out_path} ({f} frames, {'real' if synth is None else 'synthetic'} video, "
          f"first alarm {'none' if first_alarm < 0 else f'{first_alarm * DT:.1f}s'})")
    return out_path


# --------------------------------------------------------------------------- #
# Pre-chosen demo clips
# --------------------------------------------------------------------------- #
def choose_demo_clips(results_dir=Path("results"), data_dir=Path("data"), split="test") -> list[dict]:
    """1 normal + up to 3 crash clips (day, night, bad weather), typical rather than best."""
    path = results_dir / f"clip_scores_{split}.parquet"
    if not path.exists():
        from anomaly.evaluate import run
        from anomaly.scoring import ScoringConfig
        run(split, data_dir, Path("data/scores"), Path("data/scores_baseline"), results_dir,
            "auto", ScoringConfig())
    c = pd.read_parquet(path)
    picks: list[dict] = []

    def typical(df):
        df = df.sort_values("warning_s" if df["warning_s"].notna().any() else "clip_score")
        return df.iloc[len(df) // 2]["clip_id"]

    normal = c[(c["label"] == 0) & (c["first_alarm_frame"] < 0)]
    if normal.empty:
        normal = c[c["label"] == 0]
    if len(normal):
        picks.append({"clip_id": typical(normal), "role": "normal driving (no alarm expected)"})
    crashes = c[(c["label"] == 1) & (c["crash_start_frame"] >= 0)]
    detected = crashes[crashes["detected_before"]]
    pool = detected if len(detected) else crashes
    for role, mask in [("crash, day", pool["timing"] == "Day"),
                       ("crash, night", pool["timing"] == "Night"),
                       ("crash, rain/snow", pool["weather"].isin(["Rainy", "Snowy"]))]:
        cand = pool[mask & ~pool["clip_id"].isin([p["clip_id"] for p in picks])]
        if len(cand):
            picks.append({"clip_id": typical(cand), "role": role})
    out = results_dir / "demo" / "clips.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(picks, indent=2))
    return picks


def main():
    ap = argparse.ArgumentParser(description="Render a risk-annotated demo video for a clip")
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--clip_id", nargs="+", help="one or more clip ids, e.g. Crash_000028")
    g.add_argument("--pick", action="store_true", help="choose and render the demo clips")
    ap.add_argument("--data_dir", type=Path, default=Path("data"))
    ap.add_argument("--videos_dir", type=Path, default=Path("data/videos"))
    ap.add_argument("--results_dir", type=Path, default=Path("results"))
    ap.add_argument("--out_dir", type=Path, default=None)
    ap.add_argument("--source", choices=["auto", "nn", "baseline"], default="auto")
    ap.add_argument("--synthetic", action="store_true", help="ignore real .mp4 files")
    ap.add_argument("--refit", action="store_true", help="refit normalizer and tau first")
    a = ap.parse_args()

    params = get_params(a.data_dir, results_dir=a.results_dir, source=a.source, refit=a.refit)
    ids = a.clip_id
    if a.pick:
        picks = choose_demo_clips(a.results_dir, a.data_dir)
        for p in picks:
            print(f"  {p['clip_id']:<16} {p['role']}")
        ids = [p["clip_id"] for p in picks]
    for cid in ids:
        render(cid, a.data_dir, a.videos_dir, a.results_dir, a.out_dir, a.source,
               force_synthetic=a.synthetic, params=params)


if __name__ == "__main__":
    main()
