"""Report/slide figures (static PNGs, light background, 150 dpi)."""
from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from sklearn.metrics import precision_recall_curve, roc_curve  # noqa: E402

# Validated categorical slots + status colours (see dataviz reference palette)
BLUE, ORANGE = "#257de0", "#f47230"          # series 1 = frame / normal, series 2 = clip / crash
CRITICAL = "#dc3c3d"                         # alarm
INK, INK2, GRID = "#191919", "#666666", "#e7e7e7"
DT = 0.1

plt.rcParams.update({
    "figure.dpi": 150, "savefig.dpi": 150, "font.size": 10,
    "axes.edgecolor": INK2, "axes.labelcolor": INK, "axes.titlecolor": INK,
    "xtick.color": INK2, "ytick.color": INK2, "axes.grid": True,
    "grid.color": GRID, "grid.linewidth": 0.8, "axes.spines.top": False,
    "axes.spines.right": False, "legend.frameon": False, "lines.linewidth": 2,
})


def _save(fig, path: Path):
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(path, facecolor="white")
    plt.close(fig)
    return path


def plot_roc(fl: pd.DataFrame, ci: pd.DataFrame, m: dict, path: Path):
    fig, ax = plt.subplots(figsize=(5, 4.6))
    ax.plot([0, 1], [0, 1], color=INK2, lw=1, ls=":", label="chance")
    for y, s, color, name, auc in [(fl["y"], fl["frame_score"], BLUE, "Frame", m["frame_roc_auc"]),
                                   (ci["label"], ci["clip_score"], ORANGE, "Clip", m["clip_roc_auc"])]:
        if auc is None:
            continue
        fpr, tpr, _ = roc_curve(y, s)
        ax.plot(fpr, tpr, color=color, label=f"{name}-level  AUC = {auc:.3f}")
    ax.set(xlabel="False positive rate", ylabel="True positive rate", xlim=(0, 1), ylim=(0, 1.01),
           title="ROC curve")
    ax.legend(loc="lower right")
    return _save(fig, path)


def plot_pr(fl: pd.DataFrame, ci: pd.DataFrame, m: dict, path: Path):
    fig, ax = plt.subplots(figsize=(5, 4.6))
    for y, s, color, name, ap in [(fl["y"], fl["frame_score"], BLUE, "Frame", m["frame_ap"]),
                                  (ci["label"], ci["clip_score"], ORANGE, "Clip", m["clip_ap"])]:
        if ap is None:
            continue
        p, r, _ = precision_recall_curve(y, s)
        ax.plot(r, p, color=color, label=f"{name}-level  AP = {ap:.3f}")
        ax.axhline(np.mean(y), color=color, lw=1, ls=":")
    ax.set(xlabel="Recall", ylabel="Precision", xlim=(0, 1), ylim=(0, 1.01),
           title="Precision-recall curve (dotted = chance)")
    ax.legend(loc="lower left")
    return _save(fig, path)


def plot_clip_hist(ci: pd.DataFrame, path: Path):
    """Clip risk (0-1) for normal vs crash clips; the alarm threshold is risk 0.5."""
    col = "clip_risk" if "clip_risk" in ci else "clip_score"
    fig, ax = plt.subplots(figsize=(6, 3.6))
    bins = np.linspace(0, 1, 26)
    for lab, color, name in [(0, BLUE, "Normal clips"), (1, ORANGE, "Crash clips")]:
        v = ci.loc[ci["label"] == lab, col]
        if len(v):
            ax.hist(v, bins=bins, histtype="step", lw=2, color=color, density=True,
                    label=f"{name} (n={len(v)})")
    ax.axvline(0.5, color=INK, ls="--", lw=1.2)
    ax.text(0.5, ax.get_ylim()[1] * 0.95, "  alarm threshold", color=INK, va="top")
    ax.set(xlabel="Clip risk (highest frame risk in the clip)", ylabel="Density", xlim=(0, 1),
           title="Clip risk: normal vs crash")
    ax.legend(loc="upper left")
    return _save(fig, path)


def plot_tta_far(curve: list[dict], m: dict, path: Path):
    c = pd.DataFrame(curve).dropna(subset=["false_alarm_rate"]).sort_values("tau", ascending=False)
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.8))
    for ax, col, ylab, val in [
        (axes[0], "tta_mean_s", "Mean warning time (s)", m["tta_mean_s"]),
        (axes[1], "pct_detected_before_crash", "Crashes detected before impact (%)",
         m["pct_detected_before_crash"]),
    ]:
        ax.plot(100 * c["false_alarm_rate"], c[col], color=BLUE, marker="o", ms=3)
        if val is not None and m["false_alarm_rate"] is not None:
            ax.plot(100 * m["false_alarm_rate"], val, "o", ms=9, color=CRITICAL, zorder=5)
            ax.annotate("chosen threshold", (100 * m["false_alarm_rate"], val),
                        textcoords="offset points", xytext=(8, -14), color=INK)
        ax.set(xlabel="False alarm rate on normal clips (%)", ylabel=ylab, xlim=(0, 100))
    fig.suptitle("Warning time vs false alarms as the alarm threshold changes", color=INK)
    return _save(fig, path)


def plot_examples(fl: pd.DataFrame, ci: pd.DataFrame, path: Path):
    """Risk over time for 4 TYPICAL clips (median of each group), 2 per row.

    Crash warned early | crash missed
    normal, no alarm   | normal, false alarm
    """
    col = "risk" if "risk" in fl else "frame_score"
    crash = ci[(ci["label"] == 1) & (ci["crash_start_frame"] >= 0)]
    normal = ci[ci["label"] == 0]

    def median_of(df, by):
        df = df.sort_values([by, "clip_id"])
        return None if df.empty else df.iloc[len(df) // 2]

    panels = [
        (median_of(crash[crash["detected_before"]], "warning_s"), "Crash, warned early"),
        (median_of(crash[~crash["detected_before"]], "clip_risk" if "clip_risk" in ci else "clip_score"),
         "Crash, missed"),
        (median_of(normal[normal["first_alarm_frame"] < 0], "clip_score"), "Normal driving, no alarm"),
        (median_of(normal[normal["first_alarm_frame"] >= 0], "clip_score"), "Normal driving, false alarm"),
    ]
    panels = [(r, t) for r, t in panels if r is not None]
    if not panels:
        return None
    nrow = int(np.ceil(len(panels) / 2))
    fig, axes = plt.subplots(nrow, 2, figsize=(12, 4.0 * nrow), sharey=True, squeeze=False)
    for ax, (p, title) in zip(axes.flat, panels):
        f = fl[fl["clip_id"] == p["clip_id"]]
        t = f["frame_id"] * DT
        is_crash = p["label"] == 1
        ax.plot(t, f[col], color=ORANGE if is_crash else BLUE, lw=2.5, label="scene risk")
        if col == "risk":
            ax.axhline(0.5, color=INK2, ls="--", lw=1.2, label="alarm threshold")
        if is_crash:
            cs = p["crash_start_frame"] * DT
            ax.axvspan(cs, t.max() + DT, color=ORANGE, alpha=0.12, lw=0, label="after crash start")
        if p["first_alarm_frame"] >= 0:
            ax.axvline(p["first_alarm_frame"] * DT, color=CRITICAL, lw=1.8, ls="-.",
                       label="first alarm")
        if is_crash and p["detected_before"]:
            sub = f"alarm {p['warning_s']:.1f} s before the crash"
        elif is_crash:
            sub = "no alarm before the crash"
        elif p["first_alarm_frame"] >= 0:
            sub = f"alarm at {p['first_alarm_frame'] * DT:.1f} s"
        else:
            sub = "risk stays below the threshold"
        ax.set_title(f"{title}: {sub}", fontsize=12, loc="left")
        ax.set_ylim(0, 1.02 if col == "risk" else None)
        ax.set_xlim(0, max(t.max(), 4.9))
        ax.set_xlabel("time in clip (s)", fontsize=11)
        ax.tick_params(labelsize=10)
        ax.legend(loc="upper left", fontsize=9)
    for ax in axes.flat[len(panels):]:
        ax.axis("off")
    for ax in axes[:, 0]:
        ax.set_ylabel("scene risk (0-1)", fontsize=11)
    fig.suptitle("Typical clips from the test set (median of each group)", color=INK, fontsize=13)
    return _save(fig, path)


def make_all(fl, ci, metrics: dict, fig_dir: Path) -> list[Path]:
    paths = [
        plot_roc(fl, ci, metrics, fig_dir / "roc.png"),
        plot_pr(fl, ci, metrics, fig_dir / "pr.png"),
        plot_clip_hist(ci, fig_dir / "clip_risk_hist.png"),
        plot_tta_far(metrics["tta_vs_far_curve"], metrics, fig_dir / "tta_vs_far.png"),
        plot_examples(fl, ci, fig_dir / "risk_over_time_examples.png"),
    ]
    return [p for p in paths if p is not None]
