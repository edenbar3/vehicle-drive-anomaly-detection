"""Streamlit dashboard for the exam demo.

    streamlit run demo/app.py

Tab 1 "Live demo": the pre-chosen test clips on the real .mp4. Tab 2
"Results": headline numbers, detailed metrics, model comparison, plots and
breakdowns. Tab 3 "How it works": the team pipeline and the scoring steps.
Developer options (any clip id, synthetic video, re-render) are in a
collapsed sidebar section. If the network's scores appear, the evaluation is
re-run and everything switches to them automatically.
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

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import streamlit as st  # noqa: E402

from anomaly.config import DataPaths, is_nn  # noqa: E402
from anomaly.evaluate import get_params, scorer_name  # noqa: E402
from demo.render_clip import choose_demo_clips, needs_render, render  # noqa: E402

st.set_page_config(page_title="Crash anticipation from dashcam video", page_icon="🚗",
                   layout="wide")

MODEL_DESC = {
    "kalman": "flags vehicles whose box moves differently from where a Kalman filter "
              "predicted it would be",
    "features": "flags sudden acceleration, jerky motion, abrupt speed changes and a vehicle "
                "ahead closing in fast",
    "nn": "is a neural network (LSTM) trained only on normal driving; it flags vehicles "
          "whose motion it cannot predict",
}
WEATHER = {"Rainy": "rain", "Snowy": "snow"}


def fmt(x, kind="num"):
    if x is None or (isinstance(x, float) and np.isnan(x)):
        return "n/a"
    return {"pct": f"{x:.1%}", "pct100": f"{x:.1f}%", "s": f"{x:.1f} s"}.get(kind, f"{x:.2f}")


def clip_label(c, n_normal: int) -> str:
    """Short, plain sidebar label from the clip's own outcome."""
    if c["label"] == 0:
        return f"Normal driving {n_normal}" + (": false alarm" if c["first_alarm_frame"] >= 0 else "")
    cond = WEATHER.get(c["weather"]) or ("night" if c["timing"] == "Night" else "day")
    if c["detected_before"]:
        return f"Crash, {cond}: warned {c['warning_s']:.1f} s early"
    return f"Crash, {cond}: " + ("late alarm" if c["first_alarm_frame"] >= 0 else "missed")


def chance_level(clips: pd.DataFrame) -> float:
    """% of crashes 'warned early' by alarms that come at the same times as on normal clips."""
    normal = clips.loc[clips["label"] == 0, "first_alarm_frame"].to_numpy()
    crash = clips.loc[(clips["label"] == 1) & (clips["crash_start_frame"] >= 0), "crash_start_frame"]
    if len(normal) == 0 or len(crash) == 0:
        return float("nan")
    return 100 * float(np.mean([((normal >= 0) & (normal < f)).mean() for f in crash]))


# --------------------------------------------------------------------------- #
# Load (and re-evaluate if the model in use changed)
# --------------------------------------------------------------------------- #
try:
    paths = DataPaths.resolve(quiet=True)
except SystemExit as e:
    st.error(str(e))
    st.stop()

with st.spinner("Preparing the scores..."):
    params = get_params(paths)
metrics_path = paths.results_dir / "metrics.json"
metrics = json.loads(metrics_path.read_text()) if metrics_path.exists() else None
if metrics is None or metrics.get("scorer") != params.source:
    with st.spinner("Updating the results..."):
        params = get_params(paths, refit=True)
    metrics = json.loads(metrics_path.read_text())

clips_json = paths.demo_dir / "clips.json"
if not clips_json.exists():
    with st.spinner("Choosing demo clips..."):
        choose_demo_clips(paths)
picks = json.loads(clips_json.read_text())
meta = pd.read_parquet(paths.metadata)
clips = pd.read_parquet(paths.results_dir / f"clip_scores_{metrics['split']}.parquet")
model = metrics["scorer"]
model_name = scorer_name(model)

# --------------------------------------------------------------------------- #
# Sidebar
# --------------------------------------------------------------------------- #
st.sidebar.title("Crash anticipation")
st.sidebar.caption(f"Model: **{model_name}**")
if paths.fake:
    st.sidebar.warning("Showing generated test data, not the real dataset.")

by_id = clips.set_index("clip_id")
labels, n_normal = {}, 0
for p in picks:
    if p["clip_id"] in by_id.index:
        c = by_id.loc[p["clip_id"]]
        n_normal += int(c["label"] == 0)
        labels[p["clip_id"]] = clip_label(c, n_normal)
    else:
        labels[p["clip_id"]] = p["clip_id"]
chosen = st.sidebar.radio("Demo clips", list(labels), format_func=labels.get)

with st.sidebar.expander("Developer options", expanded=False):
    custom = st.text_input("Any clip id", "", placeholder="e.g. Crash_000412")
    force_synth = st.checkbox("Force synthetic video", value=False)
    rerender = st.button("Re-render this clip")
clip_id = custom.strip() or chosen

tab_demo, tab_results, tab_how = st.tabs(["Live demo", "Results", "How it works"])

# --------------------------------------------------------------------------- #
# Tab 1: live demo
# --------------------------------------------------------------------------- #
with tab_demo:
    try:
        video = paths.demo_dir / f"{clip_id}.mp4"
        if rerender or needs_render(paths, clip_id, params, force_synth):
            with st.spinner("Preparing the video..."):
                video = render(clip_id, paths, force_synthetic=force_synth, params=params)
    except SystemExit:
        st.error(f"Clip '{clip_id}' was not found.")
        st.stop()

    left, right = st.columns([3, 1])
    with left:
        st.video(str(video), autoplay=True, loop=True, muted=True)
        side = paths.demo_dir / f"{clip_id}.json"
        if side.exists() and json.loads(side.read_text())["video"] == "synthetic":
            st.caption("The original video of this clip is not available, so a drawn road "
                       "background is shown. Boxes and risk values are real.")
    with right:
        row = meta[meta["clip_id"] == clip_id]
        c = clips[clips["clip_id"] == clip_id]
        if len(row):
            r = row.iloc[0]
            st.subheader("Crash clip" if r["label"] == 1 else "Normal driving")
            if r["timing"] != "Unknown" or r["weather"] != "Unknown":
                weather = {"Normal": "clear", "Rainy": "rain", "Snowy": "snow"}.get(
                    r["weather"], r["weather"].lower())
                st.markdown(f"{r['timing']}, {weather}")
            st.caption("Test clip: never used for training or for choosing the threshold.")
        if len(c):
            c = c.iloc[0]
            st.metric("Highest risk in the clip", f"{c['clip_risk']:.2f}",
                      help="0 to 1. The alarm threshold is 0.5.")
            if c["label"] == 1 and c["crash_start_frame"] >= 0:
                a, b = st.columns(2)
                a.metric("Crash starts", f"{c['crash_start_frame'] * 0.1:.1f} s")
                b.metric("First alarm", f"{c['first_alarm_frame'] * 0.1:.1f} s"
                         if c["first_alarm_frame"] >= 0 else "none")
                if c["detected_before"]:
                    st.success(f"Warned {c['warning_s']:.1f} s before the crash")
                elif c["first_alarm_frame"] >= 0:
                    st.warning("Alarm only after the crash started")
                else:
                    st.error("Missed: no alarm before the crash")
            else:
                st.metric("First alarm", f"{c['first_alarm_frame'] * 0.1:.1f} s"
                          if c["first_alarm_frame"] >= 0 else "none")
                if c["first_alarm_frame"] >= 0:
                    st.error("False alarm")
                else:
                    st.success("No false alarm")
        st.divider()
        st.caption("**Box colour** = risk of each vehicle, from green (0) to red (0.5 or more). "
                   "Thin grey boxes are vehicles seen too briefly to be scored.  \n"
                   f"**Alarm** when the scene risk stays above 0.5 for "
                   f"{metrics['alarm_k']} frames in a row ({metrics['alarm_k'] / 10:.1f} s).")

# --------------------------------------------------------------------------- #
# Tab 2: results
# --------------------------------------------------------------------------- #
with tab_results:
    st.subheader(f"Results on the test set: {model_name}")
    n_crash, n_normal_clips = metrics["n_crash_clips"], metrics["n_normal_clips"]
    st.caption(f"{metrics['n_clips']:,} unseen clips ({n_crash:,} crashes, {n_normal_clips:,} "
               "normal). The alarm threshold was fixed on the validation set (at most "
               f"{metrics['scoring_config']['target_far']:.0%} of normal clips with an alarm) "
               "before looking at the test set.")
    k = st.columns(4)
    k[0].metric("Crashes warned early", fmt(metrics["pct_detected_before_crash"], "pct100"),
                help="Share of crashes with an alarm before the moment of impact.")
    k[1].metric("Median warning", fmt(metrics["tta_median_s"], "s"),
                help="Time between the first alarm and the crash, for the warned crashes.")
    k[2].metric("False alarm rate", fmt(metrics["false_alarm_rate"], "pct"),
                help="Share of normal clips with at least one alarm.")
    k[3].metric("Clip AUC", fmt(metrics["clip_roc_auc"]),
                help="How well the highest risk in a clip separates crash clips from normal "
                     "ones (0.5 = chance, 1 = perfect).")
    chance = chance_level(clips)
    if not np.isnan(chance) and metrics["pct_detected_before_crash"] is not None:
        st.info(f"For context: alarms at random moments, as often as on normal clips, would "
                f"warn about {chance:.0f}% of crashes early. This model warns "
                f"{metrics['pct_detected_before_crash']:.0f}%.")

    left, right = st.columns(2)
    with left:
        st.markdown("**All metrics**")
        detail = pd.DataFrame([
            ("Crashes warned early", fmt(metrics["pct_detected_before_crash"], "pct100")),
            ("Mean warning time", fmt(metrics["tta_mean_s"], "s")),
            ("Median warning time", fmt(metrics["tta_median_s"], "s")),
            ("False alarm rate (normal clips)", fmt(metrics["false_alarm_rate"], "pct")),
            ("False alarms per minute of normal driving", fmt(metrics["false_alarms_per_minute"])),
            ("Clip ROC-AUC", fmt(metrics["clip_roc_auc"])),
            ("Clip average precision", fmt(metrics["clip_ap"])),
            ("Frame ROC-AUC*", fmt(metrics["frame_roc_auc"])),
            ("Frame average precision*", fmt(metrics["frame_ap"])),
        ], columns=["Metric", "Value"])
        st.dataframe(detail, hide_index=True, width="stretch")
        st.caption("*Frame-level scores are inflated on this dataset: crashes always happen "
                   "late in the clip, so even the time in the clip predicts them well.")
    with right:
        comp_path = paths.results_dir / "scorer_comparison.csv"
        if comp_path.exists():
            comp = pd.read_csv(comp_path)
            sp = metrics["split"]
            st.markdown("**Model comparison**")
            st.dataframe(pd.DataFrame({
                "Model": comp["scorer"].map(scorer_name),
                "In use": comp["used"].map({True: "✓", False: ""}),
                "Warned early": comp[f"{sp}_pct_warned_early"].map(lambda x: fmt(x, "pct100")),
                "Median warning": comp[f"{sp}_tta_median_s"].map(lambda x: fmt(x, "s")),
                "False alarms": comp[f"{sp}_false_alarm_rate"].map(lambda x: fmt(x, "pct")),
                "Clip AUC": comp[f"{sp}_clip_roc_auc"].map(fmt),
            }), hide_index=True, width="stretch")
            st.caption("The neural network is used when its scores exist. Between network "
                       "versions (or between baselines), the one that warned the most "
                       "validation crashes early is used: chosen on validation, never on test.")

    st.markdown("**By driving conditions** (crashes in each group against all normal clips)")
    names = {"timing": {"Day": "Day", "Night": "Night"},
             "weather": {"Normal": "Clear weather", "Rainy": "Rain", "Snowy": "Snow"},
             "ego_involve": {"True": "Our car involved", "False": "Other cars only"}}
    rows = []
    for by, groups in metrics["breakdown"].items():
        for g, v in groups.items():
            rows.append({"Conditions": names.get(by, {}).get(g, f"{by} {g}"),
                         "Crashes": v["n_crash_clips"],
                         "Warned early": fmt(v["pct_detected_before_crash"], "pct100"),
                         "Median warning": fmt(v["tta_median_s"], "s"),
                         "Clip AUC": fmt(v["clip_roc_auc"])})
    st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch")

    figs = paths.figures_dir
    if (figs / "risk_over_time_examples.png").exists():
        st.markdown("**Risk over time in typical clips**")
        st.image(str(figs / "risk_over_time_examples.png"))
    if (figs / "tta_vs_far.png").exists():
        st.markdown("**Trade-off: earlier warnings cost more false alarms**")
        st.image(str(figs / "tta_vs_far.png"))
    a, b = st.columns(2)
    if (figs / "roc.png").exists():
        a.image(str(figs / "roc.png"))
    if (figs / "pr.png").exists():
        b.image(str(figs / "pr.png"))

# --------------------------------------------------------------------------- #
# Tab 3: how it works
# --------------------------------------------------------------------------- #
with tab_how:
    st.subheader("How it works")

    def node(name, label, active=True):
        style = ('style="rounded,filled", fillcolor="#257de0", fontcolor="white", color="#257de0"'
                 if active else 'style="rounded,dashed", color="#9c9c9c", fontcolor="#666666"')
        return f'{name} [label="{label}", shape=box, {style}];'

    def edge(a, b, active):
        style = "penwidth=2.5" if active else 'style=dashed, color="#9c9c9c"'
        return f"{a} -> {b} [{style}];"

    dot = "\n".join([
        "digraph G {", "rankdir=LR; nodesep=0.35; ranksep=0.5;",
        'node [fontname="Helvetica", fontsize=12, margin="0.2,0.12"];',
        'edge [color="#666666"];',
        node("video", "Dashcam videos\\n4,500 clips"),
        node("m1", "1. Detect and track\\nvehicles (YOLO + ByteTrack)"),
        node("m2", "2. Smooth the motion\\nspeed, acceleration,\\ntime to collision"),
        node("m3", "3. Neural network\\nlearns normal driving", is_nn(model)),
        node("bk", "Baseline: motion\\nprediction error", model == "kalman"),
        node("bf", "Baseline: motion\\nfeatures", model == "features"),
        node("m4", "4. Risk score, alarm\\nand this demo"),
        "video -> m1; m1 -> m2; m2 -> m3; m1 -> bk; m2 -> bf;",
        edge("m3", "m4", is_nn(model)), edge("bk", "m4", model == "kalman"),
        edge("bf", "m4", model == "features"),
        "}"])
    st.graphviz_chart(dot, width="stretch")
    st.caption("Blue = used now. Dashed = available, not in use.")

    desc = MODEL_DESC.get("nn" if is_nn(model) else model, "")
    st.markdown(f"**Model in use: {model_name}.** It {desc}.")
    if is_nn(model):
        st.markdown("It needs a few frames of a vehicle's track before it can score it, so "
                    "vehicles that just appeared have no score yet.")
        if paths.nn_level(model) == "frame":
            st.markdown("This version gives **one score for the whole scene**, combined over "
                        "the vehicles by the network, so the boxes in the video are not "
                        "coloured per car.")
    else:
        st.markdown("The neural network is not ready yet. When its scores are added, the demo "
                    "switches to them automatically and this page will say so.")
    st.markdown(
        "**From vehicle motion to an alarm**\n"
        "1. Each vehicle gets an abnormality score in every frame, compared with what is "
        "typical in normal driving.\n"
        "2. The scene score is the most abnormal vehicle, averaged over the last 0.3 s. Only "
        "past frames are used, so it could run live in a car.\n"
        "3. The score becomes a risk from 0 to 1, with the alarm threshold at 0.5.\n"
        f"4. The alarm fires when the risk stays above 0.5 for {metrics['alarm_k']} frames "
        "in a row.\n"
        "5. The threshold is set on validation clips so that at most "
        f"{metrics['scoring_config']['target_far']:.0%} of normal clips raise an alarm, then "
        "frozen for the test set.")
