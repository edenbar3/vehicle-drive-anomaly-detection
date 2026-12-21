import json

import numpy as np
import pandas as pd
import pytest

from anomaly import metrics as M
from anomaly.scoring import clip_scores


def make_split():
    """2 normal clips, 3 crash clips (one with unknown crash start), 1 empty normal clip."""
    meta = pd.DataFrame({
        "clip_id": ["n1", "n2", "c_early", "c_late", "c_nostart", "n_empty"],
        "label": [0, 0, 1, 1, 1, 0],
        "crash_start_frame": [-1, -1, 6, 3, -1, -1],
        "timing": ["Unknown", "Unknown", "Day", "Night", "Day", "Unknown"],
        "weather": ["Unknown", "Unknown", "Normal", "Rainy", "Normal", "Unknown"],
        "ego_involve": [False, False, True, False, False, False],
    })
    series = {
        "n1": [0, 1, 0, 1, 0, 1, 0, 1],
        "n2": [0, 0, 5, 5, 0, 0, 0, 0],      # false alarm at frame 3 (k=2, tau=2)
        "c_early": [0, 0, 3, 3, 4, 4, 9, 9],  # alarm at 3, crash at 6 -> 0.3 s warning
        "c_late": [0, 0, 0, 0, 3, 3, 3, 3],   # alarm at 5, crash at 3 -> after the crash
        "c_nostart": [0, 0, 0, 0, 0, 0, 0, 0],
        "n_empty": [0, 0, 0, 0, 0, 0, 0, 0],
    }
    frames = pd.DataFrame([(c, i, v) for c, vals in series.items() for i, v in enumerate(vals)],
                          columns=["clip_id", "frame_id", "frame_score"])
    return meta, frames, clip_scores(frames, tau=2, k=2)


def test_frame_labels_only_after_crash_start():
    meta, frames, _ = make_split()
    fl = M.add_frame_labels(frames, meta)
    y = fl.groupby("clip_id")["y"].apply(list)
    assert y["c_early"] == [0] * 6 + [1] * 2
    assert y["c_late"] == [0] * 3 + [1] * 5
    assert sum(y["n1"]) == 0 and sum(y["c_nostart"]) == 0     # unknown start -> no positives


def test_tta_and_detection_rates():
    meta, frames, clips = make_split()
    ci = M.add_clip_info(clips, meta).set_index("clip_id")
    assert ci.loc["c_early", "detected_before"]
    assert ci.loc["c_early", "warning_s"] == pytest.approx(0.3)
    assert not ci.loc["c_late", "detected_before"] and ci.loc["c_late", "detected_any"]
    t = M.tta_stats(ci.reset_index())
    assert t["n_crash_clips"] == 2                       # c_nostart excluded
    assert t["pct_detected_before_crash"] == pytest.approx(50.0)
    assert t["pct_detected_any_time"] == pytest.approx(100.0)
    assert t["tta_mean_s"] == pytest.approx(0.3) and t["tta_median_s"] == pytest.approx(0.3)


def test_false_alarm_rate_and_per_minute():
    meta, frames, clips = make_split()
    fa = M.false_alarm_stats(M.add_clip_info(clips, meta))
    assert fa["n_normal_clips"] == 3
    assert fa["false_alarm_rate"] == pytest.approx(1 / 3)
    minutes = 3 * 8 * 0.1 / 60
    assert fa["false_alarms_per_minute"] == pytest.approx(1 / minutes)


def test_auc_is_none_with_one_class_and_perfect_when_separable():
    assert M.safe_auc([0, 0, 0], [1, 2, 3]) is None
    assert M.safe_ap([0, 0], [1, 2]) is None
    assert M.safe_auc([0, 0, 1, 1], [0.1, 0.2, 0.8, 0.9]) == 1.0
    assert M.safe_ap([0, 1], [0.1, 0.9]) == 1.0


def test_tta_far_curve_matches_alarm_rule_at_tau():
    meta, frames, clips = make_split()
    ci = M.add_clip_info(clips, meta)
    curve = M.tta_far_curve(frames, ci, k=2, taus=[2.0, 100.0, -1.0])
    at_tau, high, low = curve
    assert at_tau["false_alarm_rate"] == pytest.approx(1 / 3)
    assert at_tau["pct_detected_before_crash"] == pytest.approx(50.0)
    assert at_tau["tta_mean_s"] == pytest.approx(0.3)
    assert high["false_alarm_rate"] == 0 and high["pct_detected_before_crash"] == 0
    assert low["false_alarm_rate"] == 1.0                # everything alarms at frame 1


def test_compute_metrics_is_json_serialisable_with_breakdowns():
    meta, frames, clips = make_split()
    m = M.compute_metrics(frames, clips, meta, tau=2, k=2)
    json.dumps(m)                                        # no NaN / numpy types
    assert 0 <= m["frame_roc_auc"] <= 1 and 0 <= m["clip_roc_auc"] <= 1
    assert set(m["breakdown"]["timing"]) == {"Day", "Night"}
    night = m["breakdown"]["timing"]["Night"]
    assert night["n_crash_clips"] == 1 and night["pct_detected_before_crash"] == 0
    assert m["breakdown"]["timing"]["Day"]["tta_mean_s"] == pytest.approx(0.3)
    assert any(r["tau"] == 2 for r in m["tta_vs_far_curve"])


def test_metrics_with_only_normal_clips():
    meta, frames, clips = make_split()
    keep = meta["label"] == 0
    m = M.compute_metrics(frames[frames.clip_id.isin(meta.clip_id[keep])],
                          clips[clips.clip_id.isin(meta.clip_id[keep])], meta[keep], tau=2, k=2)
    assert m["clip_roc_auc"] is None and m["frame_ap"] is None
    assert m["tta_mean_s"] is None and m["n_crash_clips"] == 0
    assert m["false_alarm_rate"] == pytest.approx(1 / 3)
