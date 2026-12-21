"""Streamlit player for the live demo.

    streamlit run demo/app.py

Switch between the pre-chosen clips (results/demo/clips.json, made by
``python -m demo.render_clip --pick``) or type any clip id; missing videos are
rendered on the spot. Everything is read from Parquet: no GPU, no YOLO.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:                 # streamlit runs this file as a script
    sys.path.insert(0, str(ROOT))

import pandas as pd  # noqa: E402
import streamlit as st  # noqa: E402

from demo.render_clip import choose_demo_clips, render  # noqa: E402

DATA = ROOT / "data"
RESULTS = ROOT / "results"
DEMO = RESULTS / "demo"

st.set_page_config(page_title="Crash anticipation demo", layout="wide")


@st.cache_data
def load_tables():
    meta = pd.read_parquet(DATA / "videos_metadata.parquet")
    clips_path = RESULTS / "clip_scores_test.parquet"
    clips = pd.read_parquet(clips_path) if clips_path.exists() else None
    metrics_path = RESULTS / "metrics.json"
    metrics = json.loads(metrics_path.read_text()) if metrics_path.exists() else None
    return meta, clips, metrics


def demo_clips():
    path = DEMO / "clips.json"
    if not path.exists():
        with st.spinner("Choosing demo clips (runs the evaluation once)..."):
            choose_demo_clips(RESULTS, DATA)
    return json.loads(path.read_text())


if not (DATA / "videos_metadata.parquet").exists():
    st.error("No data found. Put the Drive files in data/ or run "
             "`python scripts/make_fake_data.py`.")
    st.stop()

picks = demo_clips()
meta, clips, metrics = load_tables()

st.sidebar.title("Crash anticipation")
options = [f"{p['clip_id']}  ({p['role']})" for p in picks]
choice = st.sidebar.radio("Demo clips", options)
custom = st.sidebar.text_input("...or any clip id", "")
clip_id = custom.strip() or choice.split()[0]
synthetic = st.sidebar.checkbox("Force synthetic video", value=False)
if (DATA / "FAKE_DATA.txt").exists():
    st.sidebar.warning("Running on FAKE data (scripts/make_fake_data.py)")

video = DEMO / f"{clip_id}.mp4"
if st.sidebar.button("Re-render this clip") or not video.exists():
    with st.spinner(f"Rendering {clip_id}..."):
        try:
            video = render(clip_id, DATA, DATA / "videos", RESULTS, force_synthetic=synthetic)
        except SystemExit as e:
            st.error(str(e))
            st.stop()

left, right = st.columns([3, 1])
with left:
    st.video(str(video), autoplay=True, loop=True, muted=True)

with right:
    row = meta[meta["clip_id"] == clip_id]
    st.subheader(clip_id)
    if len(row):
        r = row.iloc[0]
        st.write(f"**Type:** {'crash' if r['label'] == 1 else 'normal'}  \n"
                 f"**Split:** {r['split']}  \n"
                 f"**Conditions:** {r['timing']}, {r['weather']}")
    c = clips[clips["clip_id"] == clip_id] if clips is not None else pd.DataFrame()
    if len(c):
        c = c.iloc[0]
        st.metric("Clip score", f"{c['clip_score']:.2f}")
        if c["first_alarm_frame"] >= 0:
            st.metric("First alarm", f"{c['first_alarm_frame'] * 0.1:.1f} s")
        else:
            st.metric("First alarm", "none")
        if c["label"] == 1 and c["crash_start_frame"] >= 0:
            st.metric("Crash starts", f"{c['crash_start_frame'] * 0.1:.1f} s")
            if c["detected_before"]:
                st.success(f"Warning {c['warning_s']:.1f} s before the crash")
            else:
                st.error("No alarm before the crash")
    if metrics:
        st.caption(f"Threshold τ = {metrics['tau']:.2f} (chosen on val), "
                   f"alarm after {metrics['alarm_k']} frames above τ")

if metrics:
    st.divider()
    st.subheader(f"Test-set results ({metrics['score_source']} scores)")
    cols = st.columns(5)

    def f(x, pct=False):
        return "n/a" if x is None else (f"{x:.1%}" if pct else f"{x:.3f}")

    cols[0].metric("Frame ROC-AUC", f(metrics["frame_roc_auc"]))
    cols[1].metric("Clip ROC-AUC", f(metrics["clip_roc_auc"]))
    cols[2].metric("False alarm rate", f(metrics["false_alarm_rate"], pct=True))
    pb = metrics["pct_detected_before_crash"]
    cols[3].metric("Crashes warned early", "n/a" if pb is None else f"{pb:.0f}%")
    t = metrics["tta_mean_s"]
    cols[4].metric("Mean warning time", "n/a" if t is None else f"{t:.2f} s")
    figs = sorted((RESULTS / "figures").glob("*.png"))
    if figs:
        tabs = st.tabs([p.stem.replace("_", " ") for p in figs])
        for tab, p in zip(tabs, figs):
            tab.image(str(p))
