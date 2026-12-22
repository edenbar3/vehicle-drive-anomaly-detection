import numpy as np
import pandas as pd
import pytest

from anomaly.scoring import (Normalizer, ScoringConfig, ScoringParams, alarm_level, alarm_mask,
                             clip_scores, fit_normalizer, fit_params, frame_scores, score_split,
                             select_threshold, smooth, validate_scores, vehicle_scores)


def scores_df(rows):
    return pd.DataFrame(rows, columns=["clip_id", "frame_id", "track_id", "raw_score"])


def frames_df(series: dict):
    """{clip_id: [frame scores]} -> frames DataFrame with frame_score."""
    rows = [(c, i, v) for c, vals in series.items() for i, v in enumerate(vals)]
    return pd.DataFrame(rows, columns=["clip_id", "frame_id", "frame_score"])


NO_SMOOTH = ScoringConfig(transform="none", smoothing="none", empty_frames="zero")


def test_validate_drops_untracked_and_nan_and_checks_columns():
    s = scores_df([("a", 0, -1, 5.0), ("a", 0, 1, np.nan), ("a", 0, 2, 1.0)])
    out = validate_scores(s)
    assert out["track_id"].tolist() == [2]
    with pytest.raises(ValueError, match="missing columns"):
        validate_scores(s.drop(columns="raw_score"))


def test_normalizer_fit_on_train_and_clipped_at_zero():
    train = scores_df([("t", i, 1, v) for i, v in enumerate([1.0, 2.0, 3.0])])
    norm = fit_normalizer(train, transform="none")
    assert norm.mean == pytest.approx(2.0)
    z = norm.apply([0.0, 2.0, 2.0 + norm.std * 3])
    assert z.tolist() == pytest.approx([0.0, 0.0, 3.0])     # below-average -> 0


def test_log1p_transform_handles_negative_raw():
    norm = Normalizer(mean=0.0, std=1.0, transform="log1p")
    assert norm.apply([-5.0, np.e - 1]).tolist() == pytest.approx([0.0, 1.0])


def test_frame_scores_max_topk_and_empty_clip():
    norm = Normalizer(mean=0.0, std=1.0, transform="none")
    s = scores_df([("a", 0, 1, 1.0), ("a", 0, 2, 3.0), ("a", 0, 3, 2.0), ("a", 2, 1, 4.0)])
    meta = pd.DataFrame({"clip_id": ["a", "empty"], "num_frames": [4, 3]})
    vs = vehicle_scores(s, norm)

    fr = frame_scores(vs, meta, NO_SMOOTH)
    a = fr[fr["clip_id"] == "a"]
    assert a["frame_score"].tolist() == [3.0, 0.0, 4.0, 0.0]   # frames without vehicles -> 0
    assert a["n_vehicles"].tolist() == [3, 0, 1, 0]
    e = fr[fr["clip_id"] == "empty"]
    assert len(e) == 3 and (e["frame_score"] == 0).all()        # clip missing from detections

    topk = frame_scores(vs, meta, ScoringConfig(transform="none", smoothing="none",
                                                empty_frames="zero", frame_agg="topk", top_k=2))
    assert topk.loc[(topk.clip_id == "a") & (topk.frame_id == 0), "frame_score"].item() == 2.5


def test_frame_grid_extends_past_num_frames_when_scores_do():
    norm = Normalizer(0.0, 1.0, "none")
    vs = vehicle_scores(scores_df([("a", 5, 1, 1.0)]), norm)
    fr = frame_scores(vs, pd.DataFrame({"clip_id": ["a"], "num_frames": [3]}), NO_SMOOTH)
    assert fr["frame_id"].max() == 5


def test_smoothing_is_causal_and_per_clip():
    fr = pd.DataFrame({"clip_id": ["a"] * 4 + ["b"] * 2,
                       "frame_raw": [0, 0, 9, 0, 6, 0]})
    ma = smooth(fr, ScoringConfig(smoothing="ma", smooth_window=3))
    assert ma.tolist() == pytest.approx([0, 0, 3, 3, 6, 3])       # b starts fresh
    ema = smooth(fr, ScoringConfig(smoothing="ema", ema_alpha=0.5))
    assert ema[:4].tolist() == pytest.approx([0, 0, 4.5, 2.25])
    assert ema[2] > 0 and ema[1] == 0                             # no look-ahead


def test_alarm_needs_k_consecutive_frames_within_a_clip():
    fr = frames_df({"a": [5, 5, 0, 5, 5, 5], "b": [5, 5]})
    assert alarm_mask(fr, tau=1, k=3).tolist() == [0, 0, 0, 0, 0, 1, 0, 0]
    # run must not continue across clips
    fr2 = frames_df({"a": [0, 5, 5], "b": [5, 0]})
    assert not alarm_mask(fr2, tau=1, k=3).any()
    # strictly greater than tau
    assert not alarm_mask(frames_df({"a": [1, 1, 1]}), tau=1, k=1).any()


def test_alarm_level_and_threshold_selection_respect_target_far():
    fr = frames_df({f"n{i}": [0, i, i, i, 0] for i in range(10)})
    lvl = alarm_level(fr, k=3)
    assert lvl["n7"] == 7
    normals = [f"n{i}" for i in range(10)]
    tau = select_threshold(fr, normals, k=3, target_far=0.2)
    assert tau == 7                                  # only n8, n9 (> 7) alarm = 20%
    alarms = clip_scores(fr, tau, k=3)
    assert (alarms["first_alarm_frame"] >= 0).mean() <= 0.2
    # short clip (< k frames) never alarms
    assert alarm_level(frames_df({"s": [9, 9]}), k=3)["s"] == -np.inf


def test_clip_scores_first_alarm_and_events():
    fr = frames_df({"a": [0, 5, 5, 0, 5, 5, 5], "b": [0, 0], "c": [9, 9, 9]})
    cl = clip_scores(fr, tau=1, k=2).set_index("clip_id")
    assert cl.loc["a", "first_alarm_frame"] == 2
    assert cl.loc["a", "n_alarm_events"] == 2
    assert cl.loc["a", "clip_score"] == 5
    assert cl.loc["b", "first_alarm_frame"] == -1 and cl.loc["b", "n_alarm_events"] == 0
    assert cl.loc["c", "first_alarm_frame"] == 1


def test_fit_params_and_score_split_end_to_end(tmp_path):
    rng = np.random.default_rng(0)
    train = scores_df([(f"t{c}", f, 1, rng.exponential()) for c in range(20) for f in range(20)])
    val_rows = [(f"vn{c}", f, 1, rng.exponential()) for c in range(20) for f in range(20)]
    val_rows += [(f"vc{c}", f, 1, rng.exponential() + (30 if f > 12 else 0))
                 for c in range(5) for f in range(20)]
    val_meta = pd.DataFrame({"clip_id": [f"vn{c}" for c in range(20)] + [f"vc{c}" for c in range(5)]
                             + ["v_empty"],
                             "label": [0] * 20 + [1] * 5 + [0], "num_frames": 20})
    params = fit_params(train, scores_df(val_rows), val_meta, ScoringConfig(target_far=0.1))
    assert params.tau > 0

    params.to_json(tmp_path / "p.json")
    loaded = ScoringParams.from_json(tmp_path / "p.json")
    assert loaded.tau == pytest.approx(params.tau)
    assert loaded.config == params.config

    _, fr, cl = score_split(scores_df(val_rows), val_meta, loaded)
    cl = cl.set_index("clip_id")
    assert (cl.loc[[f"vc{c}" for c in range(5)], "first_alarm_frame"] > 12).all()
    assert cl.loc["v_empty", "clip_score"] == 0 and cl.loc["v_empty", "first_alarm_frame"] == -1
    assert set(fr["clip_id"]) == set(val_meta["clip_id"])


def test_empty_frames_hold_last_score_within_clip_only():
    norm = Normalizer(0.0, 1.0, "none")
    s = scores_df([("a", 1, 1, 2.0), ("a", 3, 1, 5.0), ("b", 2, 1, 1.0)])
    meta = pd.DataFrame({"clip_id": ["a", "b", "empty"], "num_frames": [6, 3, 2]})
    fr = frame_scores(vehicle_scores(s, norm), meta,
                      ScoringConfig(transform="none", smoothing="none", empty_frames="hold"))
    got = fr.groupby("clip_id")["frame_score"].apply(list)
    assert got["a"] == [0, 2, 2, 5, 5, 5]       # held forward, 0 before the first score
    assert got["b"] == [0, 0, 1]                # nothing carried over from clip a
    assert got["empty"] == [0, 0]               # clip without any score stays 0


def test_risk_mapping_threshold_is_half_and_median_train_frame_is_low():
    from anomaly.scoring import fit_risk_scale
    scale = fit_risk_scale(np.array([0.0, 1.0, 1.0, 2.0, 9.0]), tau=4.0, risk_at_median=0.1)
    p = ScoringParams(config=ScoringConfig(), normalizer=Normalizer(0, 1, "none"), tau=4.0,
                      risk_scale=scale)
    assert p.risk(4.0) == pytest.approx(0.5)
    assert p.risk(1.0) == pytest.approx(0.1)
    r = p.risk([0, 2, 4, 6, 100])
    assert np.all(np.diff(r) > 0) and 0 < r.min() and r.max() <= 1
    assert fit_risk_scale(np.array([5.0]), tau=1.0, risk_at_median=0.1) == 1.0   # degenerate


def test_score_split_adds_risk_columns_consistent_with_alarm():
    rng = np.random.default_rng(1)
    rows = [(f"c{c}", f, 1, rng.exponential() * (5 if c == 0 and f > 10 else 1))
            for c in range(6) for f in range(20)]
    meta = pd.DataFrame({"clip_id": [f"c{c}" for c in range(6)], "label": [1] + [0] * 5,
                         "num_frames": 20})
    params = fit_params(scores_df(rows), scores_df(rows), meta, ScoringConfig(), train_meta=meta)
    vs, fr, cl = score_split(scores_df(rows), meta, params)
    assert {"vehicle_risk"} <= set(vs) and {"risk"} <= set(fr) and {"clip_risk"} <= set(cl)
    assert ((fr["risk"] > 0.5) == (fr["frame_score"] > params.tau)).all()
    assert fr["risk"].between(0, 1).all()


def test_fit_params_without_train_uses_val_normals():
    from anomaly.scoring import fit_params

    rng = np.random.default_rng(0)
    rows = []
    for i in range(20):
        lab = int(i >= 10)
        for f in range(30):
            rows.append(("c%d" % i, f, 1, rng.random() + (3 * lab if f > 20 else 0)))
    s = pd.DataFrame(rows, columns=["clip_id", "frame_id", "track_id", "raw_score"])
    meta = pd.DataFrame({"clip_id": ["c%d" % i for i in range(20)],
                         "label": [int(i >= 10) for i in range(20)],
                         "crash_start_frame": [-1] * 10 + [20] * 10, "num_frames": 30})
    p = fit_params(None, s, meta, ScoringConfig(target_far=0.1), source="nn")
    normals = s[s.clip_id.isin(meta.clip_id[meta.label == 0])]
    assert p.normalizer.mean == pytest.approx(np.log1p(normals.raw_score).mean())
    assert "val" in p.fitted_on["normalizer"] and p.tau > 0
