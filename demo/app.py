"""Streamlit dashboard for the exam demo.

    streamlit run demo/app.py

Tab 1 "Live demo": the pre-chosen clips (results/demo/clips.json, from
``python -m demo.render_clip --pick``) or any clip id, rendered on the real
.mp4 when available. Tab 2 "Results": test metrics, scorer comparison, plots
and breakdowns. Tab 3 "Pipeline": the 4 team stages and which scorer is used.

If the NN's data/scores/scores_{split}.parquet files appear, the evaluation is
re-run automatically and everything switches to the NN.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:                 # streamlit runs this file as a script
    sys.path.insert(0, str(ROOT))
# A running Streamlit server re-runs this script on every change but keeps the
# project modules it imported earlier. Drop them so edits to anomaly/ and demo/
# are always picked up (otherwise new names can look "missing").
for _name in [m for m in sys.modules if m.split(".")[0] in ("anomaly", "demo")]:
    del sys.modules[_name]

import pandas as pd  # noqa: E402
import streamlit as st  # noqa: E402

from anomaly.config import DataPaths  # noqa: E402
from anomaly.evaluate import SCORER_INFO, get_params  # noqa: E402
from demo.render_clip import choose_demo_clips, needs_render, render  # noqa: E402

st.set_page_config(page_title="Crash anticipation from dashcam video", layout="wide")
SCORER_NAME = {"kalman": "Kalman baseline", "features": "Feature baseline",
               "nn": "Neural network"}


def fmt(x, kind="num"):
    if x is None or (isinstance(x, float) and pd.isna(x)):
        return "n/a"
    return {"pct": f"{x:.1%}", "pct100": f"{x:.1f}%", "s": f"{x:.2f} s"}.get(kind, f"{x:.3f}")


# --------------------------------------------------------------------------- #
# Load (and re-evaluate if the scorer changed)
# --------------------------------------------------------------------------- #
try:
    paths = DataPaths.resolve(quiet=True)
except SystemExit as e:
    st.error(str(e))
    st.stop()

with st.spinner("Preparing scores (first run or new NN scores found)..."):
    params = get_params(paths)

metrics_path = paths.results_dir / "metrics.json"
metrics = json.loads(metrics_path.read_text()) if metrics_path.exists() else None
if metrics is None or metrics.get("scorer") != params.source:
    with st.spinner("Re-running the evaluation..."):
        params = get_params(paths, refit=True)
    metrics = json.loads(metrics_path.read_text())

clips_json = paths.demo_dir / "clips.json"
if not clips_json.exists():
    with st.spinner("Choosing demo clips..."):
        choose_demo_clips(paths)
picks = json.loads(clips_json.read_text())
meta = pd.read_parquet(paths.metadata)
clips = pd.read_parquet(paths.results_dir / f"clip_scores_{metrics['split']}.parquet")
scorer = metrics["scorer"]

# --------------------------------------------------------------------------- #
# Sidebar
# --------------------------------------------------------------------------- #
st.sidebar.title("Crash anticipation")
st.sidebar.caption(f"Scores: **{SCORER_NAME.get(scorer, scorer)}**")
if paths.fake:
    st.sidebar.warning("Running on FAKE data (data/fake/). "
                       "Run `python scripts/download_data.py` for the real data.")
options = [f"{p['clip_id']} - {p['role']}" for p in picks]
choice = st.sidebar.radio("Demo clips", options)
custom = st.sidebar.text_input("...or any clip id", "")
clip_id = custom.strip() or choice.split(" - ")[0]
force_synth = st.sidebar.checkbox("Force synthetic video", value=False)

tab_demo, tab_results, tab_pipe = st.tabs(["Live demo", "Results", "Pipeline"])

# --------------------------------------------------------------------------- #
# Tab 1: live demo
# --------------------------------------------------------------------------- #
with tab_demo:
    video = paths.demo_dir / f"{clip_id}.mp4"
    rerender = st.sidebar.button("Re-render this clip")
    try:
        if rerender or needs_render(paths, clip_id, params, force_synth):
            with st.spinner(f"Rendering {clip_id}..."):
                video = render(clip_id, paths, force_synthetic=force_synth, params=params)
    except SystemExit as e:
        st.error(str(e))
        st.stop()

    left, right = st.columns([3, 1])
    with left:
        st.video(str(video), autoplay=True, loop=True, muted=True)
        side = paths.demo_dir / f"{clip_id}.json"
        if side.exists() and json.loads(side.read_text())["video"] == "synthetic":
            st.caption("Synthetic background: the .mp4 of this clip is not in data/videos/. "
                       "Boxes and scores are real.")
    with right:
        st.subheader(clip_id)
        row = meta[meta["clip_id"] == clip_id]
        if len(row):
            r = row.iloc[0]
            lines = [f"**Type:** {'crash' if r['label'] == 1 else 'normal driving'}",
                     f"**Split:** {r['split']}"]
            if r["timing"] != "Unknown" or r["weather"] != "Unknown":
                lines.append(f"**Conditions:** {r['timing']}, {r['weather']}")
            st.markdown("  \n".join(lines))
        c = clips[clips["clip_id"] == clip_id]
        if len(c):
            c = c.iloc[0]
            st.metric("Clip risk (max over the clip)", f"{c['clip_risk']:.2f}",
                      help="0-1 scale; the alarm threshold is 0.5")
            st.metric("First alarm", f"{c['first_alarm_frame'] * 0.1:.1f} s"
                      if c["first_alarm_frame"] >= 0 else "none")
            if c["label"] == 1 and c["crash_start_frame"] >= 0:
                st.metric("Crash starts", f"{c['crash_start_frame'] * 0.1:.1f} s")
                if c["detected_before"]:
                    st.success(f"Warning {c['warning_s']:.1f} s before the crash")
                else:
                    st.error("No alarm before the crash")
            elif c["label"] == 0 and c["first_alarm_frame"] >= 0:
                st.error("False alarm")
            elif c["label"] == 0:
                st.success("No false alarm")
        else:
            st.info(f"{clip_id} is not in the {metrics['split']} split, so it has no metrics.")
        st.caption("Box colour = vehicle risk (green 0 → red ≥ 0.5). Grey thin boxes: "
                   "detections not scored (short or untracked). Alarm = scene risk above 0.5 "
                   f"for {metrics['alarm_k']} frames in a row.")

# --------------------------------------------------------------------------- #
# Tab 2: results
# --------------------------------------------------------------------------- #
with tab_results:
    st.subheader(f"Test-set results: {SCORER_NAME.get(scorer, scorer)}")
    st.caption(f"{metrics['scorer_description']}. Selection: {metrics['scorer_selection']}. "
               f"Threshold chosen on val at ≤ {metrics['scoring_config']['target_far']:.0%} "
               "false alarms, then frozen. "
               + ("**FAKE DATA**" if metrics["fake_data"] else
                  f"{metrics['n_clips']} test clips, {metrics['n_frames']:,} frames."))
    k = st.columns(4)
    k[0].metric("Crashes warned early", fmt(metrics["pct_detected_before_crash"], "pct100"))
    k[1].metric("Median warning time", fmt(metrics["tta_median_s"], "s"))
    k[2].metric("False alarm rate", fmt(metrics["false_alarm_rate"], "pct"))
    k[3].metric("Clip ROC-AUC", fmt(metrics["clip_roc_auc"]))

    table = pd.DataFrame([
        ("Frame ROC-AUC", fmt(metrics["frame_roc_auc"])),
        ("Frame AP (PR-AUC)", fmt(metrics["frame_ap"])),
        ("Clip ROC-AUC", fmt(metrics["clip_roc_auc"])),
        ("Clip AP", fmt(metrics["clip_ap"])),
        ("False alarm rate (normal clips with ≥ 1 alarm)", fmt(metrics["false_alarm_rate"], "pct")),
        ("False alarms per minute of normal driving", fmt(metrics["false_alarms_per_minute"])),
        ("Crashes warned before impact", fmt(metrics["pct_detected_before_crash"], "pct100")),
        ("Mean warning time", fmt(metrics["tta_mean_s"], "s")),
        ("Median warning time", fmt(metrics["tta_median_s"], "s")),
    ], columns=["Metric", "Value"])
    c1, c2 = st.columns([1, 1])
    c1.dataframe(table, hide_index=True, width="stretch")
    comp_path = paths.results_dir / "scorer_comparison.csv"
    if comp_path.exists():
        comp = pd.read_csv(comp_path)
        sp = metrics["split"]
        show = pd.DataFrame({
            "scorer": comp["scorer"].map(lambda s: SCORER_NAME.get(s, s)),
            "used": comp["used"].map({True: "✓", False: ""}),
            "val % warned early": comp["val_pct_warned_early"].map(lambda x: fmt(x, "pct100")),
            "frame AUC": comp[f"{sp}_frame_roc_auc"].map(fmt),
            "clip AUC": comp[f"{sp}_clip_roc_auc"].map(fmt),
            "false alarms": comp[f"{sp}_false_alarm_rate"].map(lambda x: fmt(x, "pct")),
            "% warned early": comp[f"{sp}_pct_warned_early"].map(lambda x: fmt(x, "pct100")),
            "median warning": comp[f"{sp}_tta_median_s"].map(lambda x: fmt(x, "s")),
        })
        c2.markdown("**Scorer comparison** (default = best on *val*, never chosen on test)")
        c2.dataframe(show, hide_index=True, width="stretch")

    figs = paths.figures_dir
    a, b = st.columns(2)
    if (figs / "roc.png").exists():
        a.image(str(figs / "roc.png"))
    if (figs / "pr.png").exists():
        b.image(str(figs / "pr.png"))
    if (figs / "tta_vs_far.png").exists():
        st.image(str(figs / "tta_vs_far.png"))

    st.markdown("**Breakdown** (each group's crash clips vs all normal clips; "
                "CCD normal clips have no day/night/weather labels)")
    rows = []
    for by, groups in metrics["breakdown"].items():
        for g, v in groups.items():
            rows.append({"group": f"{by} = {g}", "crash clips": v["n_crash_clips"],
                         "clip AUC": fmt(v["clip_roc_auc"]), "frame AUC": fmt(v["frame_roc_auc"]),
                         "% warned early": fmt(v["pct_detected_before_crash"], "pct100"),
                         "mean warning": fmt(v["tta_mean_s"], "s"),
                         "median warning": fmt(v["tta_median_s"], "s")})
    st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch")
    a, b = st.columns(2)
    if (figs / "clip_risk_hist.png").exists():
        a.image(str(figs / "clip_risk_hist.png"))
    if (figs / "risk_over_time_examples.png").exists():
        b.image(str(figs / "risk_over_time_examples.png"))

# --------------------------------------------------------------------------- #
# Tab 3: pipeline
# --------------------------------------------------------------------------- #
with tab_pipe:
    st.subheader("Pipeline")

    def node(name, label, active=True):
        style = ('style="rounded,filled", fillcolor="#257de0", fontcolor="white"' if active
                 else 'style="rounded,dashed", color="#9c9c9c", fontcolor="#666666"')
        return f'{name} [label="{label}", shape=box, {style}];'

    used = scorer
    dot = "\n".join([
        "digraph G {", "rankdir=LR; nodesep=0.35; ranksep=0.45;",
        'node [fontname="Helvetica", fontsize=11, margin="0.18,0.1"];',
        'edge [color="#666666"];',
        node("video", "CCD dashcam clips\\n4,500 videos, 10 FPS"),
        node("m1", "Member 1\\nYOLO11 + ByteTrack\\nboxes + track IDs"),
        node("m2", "Member 2\\nKalman filter features\\nvelocity, acceleration, TTC"),
        node("m3", "Member 3\\nNeural network\\n(normal driving only)", used == "nn"),
        node("bk", "Baseline: Kalman residual", used == "kalman"),
        node("bf", "Baseline: feature score", used == "features"),
        node("m4", "Member 4\\nrisk score + alarm\\nmetrics + this demo"),
        "video -> m1; m1 -> m2; m2 -> m3; m1 -> bk; m2 -> bf;",
        f'm3 -> m4 [{"penwidth=2.5" if used == "nn" else "style=dashed"}];',
        f'bk -> m4 [{"penwidth=2.5" if used == "kalman" else "style=dashed"}];',
        f'bf -> m4 [{"penwidth=2.5" if used == "features" else "style=dashed"}];',
        "}"])
    st.graphviz_chart(dot, width="stretch")
    st.markdown(
        f"**Scores used now:** {SCORER_NAME.get(used, used)}: {SCORER_INFO.get(used, '')}.  \n"
        f"**Why:** {metrics['scorer_selection']}.  \n"
        "When `data/scores/scores_{train,val,test}.parquet` from the network appear, the "
        "evaluation re-runs automatically and the demo switches to the network.")
    st.markdown(
        "**From score to alarm:** per-vehicle score → normalised with train statistics → "
        "scene score = most abnormal vehicle, smoothed over 0.3 s (past frames only) → "
        "0–1 risk (0.5 = threshold, chosen on val at ≤ 10% false alarms) → alarm after "
        f"{metrics['alarm_k']} frames above the threshold.")
