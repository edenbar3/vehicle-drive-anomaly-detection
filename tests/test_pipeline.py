"""Baselines, config, fake data, evaluation CLI and demo on a tiny fake dataset.

These tests never touch the real data/ folder: they generate fake data in a
temporary directory with the same (section 4b) layout.
"""
import json
import warnings

import numpy as np
import pandas as pd
import pytest

from anomaly.baseline import add_normalised_coords, clean_detections, kalman_scores
from anomaly.config import DataPaths
from anomaly.scoring import ScoringParams
from anomaly.feature_baseline import COMPONENTS, feature_components, fit_stats, score_features
from scripts.make_fake_data import DET_COLUMNS, META_COLUMNS, generate, write


def track(clip, tid, xs, ys, frames=None, h=0.1):
    frames = range(len(xs)) if frames is None else frames
    return pd.DataFrame({"clip_id": clip, "frame_id": list(frames), "track_id": tid, "conf": 0.9,
                         "x_norm": xs, "y_norm": ys, "w_norm": h, "h_norm": h})


# --------------------------------------------------------------------------- #
# Kalman baseline
# --------------------------------------------------------------------------- #
def test_kalman_low_on_smooth_motion_high_on_jump():
    n = 20
    xs = 0.3 + 0.01 * np.arange(n)
    smooth = track("a", 1, xs, np.full(n, 0.5))
    jumpy_x = xs.copy()
    jumpy_x[12:] += 0.15                                   # 1.5 box heights sideways in 1 frame
    jumpy = track("a", 2, jumpy_x, np.full(n, 0.5))
    s = kalman_scores(pd.concat([smooth, jumpy]))
    assert list(s.columns) == ["clip_id", "frame_id", "track_id", "raw_score"]
    by = s.set_index(["track_id", "frame_id"])["raw_score"]
    assert by.loc[1].max() < 1.0
    assert by.loc[(2, 12)] > 50 * by.loc[1].max()
    assert s["frame_id"].min() == 2                        # warm-up: first 2 frames unscored


def test_kalman_drops_short_and_untracked_and_handles_gaps():
    det = pd.concat([track("a", -1, [0.1] * 10, [0.5] * 10),
                     track("a", 3, [0.1] * 3, [0.5] * 3),
                     track("a", 4, [0.2] * 6, [0.5] * 6, frames=[0, 1, 2, 7, 8, 9]),
                     track("b", 4, [0.2] * 6, [0.5] * 6)])     # same track id, other clip
    assert set(map(tuple, clean_detections(det)[["clip_id", "track_id"]]
                   .drop_duplicates().to_numpy())) == {("a", 4), ("b", 4)}
    s = kalman_scores(det)
    assert set(s.loc[s.clip_id == "a", "frame_id"]) == {2, 7, 8, 9}
    assert np.isfinite(s["raw_score"]).all()
    assert kalman_scores(det[det.track_id == -1]).empty


def test_normalised_coords_computed_from_metadata_when_missing():
    det = pd.DataFrame({"clip_id": ["a", "b"], "x": [640.0, 320.0], "y": [360.0, 180.0],
                        "w": [128.0, 64.0], "h": [72.0, 36.0]})
    meta = pd.DataFrame({"clip_id": ["a", "b"], "img_width": [1280, 640], "img_height": [720, 360]})
    out = add_normalised_coords(det, meta)
    assert out["x_norm"].tolist() == [0.5, 0.5] and out["h_norm"].tolist() == [0.1, 0.1]
    assert "img_width" not in out


# --------------------------------------------------------------------------- #
# Feature baseline
# --------------------------------------------------------------------------- #
def feature_track(clip, tid, n=12, lead=None, ttc=np.inf, jump_at=None):
    vx = np.full(n, 5.0)
    vx[0] = 0.0                                           # member 2: v = a = 0 on the first row
    ax = np.zeros(n)
    if jump_at is not None:
        ax[jump_at] = 3000.0
    return pd.DataFrame({
        "clip_id": clip, "frame_id": np.arange(n), "track_id": tid,
        "vx": vx, "vy": 0.0, "vh": 0.0, "ax": ax, "ay": 0.0, "kf_h": 50.0, "dt": 0.1,
        "lead_track_id": tid if lead is None else lead, "lead_ttc": ttc})


def test_feature_components_warmup_and_lead_only_ttc(monkeypatch):
    import anomaly.feature_baseline as fb
    assert fb.WARMUP_ROWS >= fb.DV_LAG + 1          # default warm-up covers every lag
    f = pd.concat([feature_track("a", 1, ttc=2.0), feature_track("a", 2, lead=1, ttc=2.0)])
    assert feature_components(f)["frame_id"].min() == fb.WARMUP_ROWS
    monkeypatch.setattr(fb, "WARMUP_ROWS", 2)       # check the per-component lags too
    comp = feature_components(f)
    assert comp.groupby("track_id")["frame_id"].min().tolist() == [2, 2]   # rows 0-1 skipped
    lead = comp[comp.track_id == 1]
    other = comp[comp.track_id == 2]
    assert lead["ttc_inv"].dropna().eq(0.5).all()
    assert other["ttc_inv"].isna().all()                  # not the lead vehicle
    assert comp.loc[comp.frame_id == 2, "jerk"].isna().all()
    assert comp.loc[comp.frame_id == 4, "dv"].notna().all() and comp.loc[comp.frame_id == 3, "dv"].isna().all()


def test_feature_score_stats_from_train_and_spike_detected():
    train = pd.concat([feature_track("t", i, n=30) for i in range(5)])
    stats = fit_stats(train)
    assert set(stats) == set(COMPONENTS) | {"_settings"}
    test = pd.concat([feature_track("x", 1, n=20), feature_track("x", 2, n=20, jump_at=12)])
    s = score_features(test, stats).set_index(["track_id", "frame_id"])["raw_score"]
    assert s.loc[(2, 12)] > 5 * max(s.loc[1].max(), 0.1)
    assert (s >= 0).all()


# --------------------------------------------------------------------------- #
# Fake data + config
# --------------------------------------------------------------------------- #
@pytest.fixture(scope="module")
def fake_paths(tmp_path_factory):
    root = tmp_path_factory.mktemp("proj")
    meta, per_split = generate(n_normal=60, n_crash=30, seed=1)
    write(root / "data" / "fake", meta, per_split)
    return DataPaths(root / "data" / "fake", root / "results", fake=True)


def test_fake_data_schema_and_layout(fake_paths):
    meta = pd.read_parquet(fake_paths.metadata)
    assert list(meta.columns) == META_COLUMNS
    assert (meta.loc[meta.split == "train", "label"] == 0).all()
    assert set(meta.loc[meta.split == "test", "label"]) == {0, 1}
    total_empty = 0
    for split in ["train", "val", "test"]:
        det = pd.read_parquet(fake_paths.detections(split))
        assert list(det.columns) == DET_COLUMNS and (det.track_id == -1).any()
        feat = pd.read_parquet(fake_paths.features(split))
        assert (feat.track_id >= 0).all()
        assert (feat.groupby(["clip_id", "track_id"]).size() >= 5).all()
        first = feat.sort_values("frame_id").groupby(["clip_id", "track_id"]).head(1)
        assert (first[["vx", "ax"]] == 0).all().all()
        total_empty += (meta.split == split).sum() - det.clip_id.nunique()
    assert total_empty >= 6


def test_config_falls_back_to_fake_data_with_warning(fake_paths):
    root = fake_paths.data_dir.parent
    with pytest.warns(UserWarning, match="FAKE data"):
        p = DataPaths.resolve(root, fake_paths.results_dir)
    assert p.fake and p.data_dir == fake_paths.data_dir
    with pytest.raises(SystemExit, match="videos_metadata.parquet"):
        DataPaths.resolve(root / "nowhere")


def test_check_data_passes_on_fake(fake_paths):
    from scripts.check_data import check
    assert check(fake_paths) == []


# --------------------------------------------------------------------------- #
# Evaluation + demo
# --------------------------------------------------------------------------- #
def test_evaluate_compares_scorers_and_renders(fake_paths):
    from anomaly.evaluate import run
    from demo.render_clip import choose_demo_clips, needs_render, render

    rep = run("test", fake_paths)
    res = fake_paths.results_dir
    assert rep["fake_data"] and rep["scorer"] in {"kalman", "features"}
    assert "VAL" in rep["scorer_selection"]
    comp = pd.read_csv(res / "scorer_comparison.csv")
    assert set(comp.scorer) == {"kalman", "features"} and comp.used.sum() == 1
    best = comp.sort_values(["val_pct_warned_early", "val_frame_roc_auc"]).iloc[-1]
    assert best.scorer == rep["scorer"]                       # chosen on val, not test
    assert json.loads((res / "metrics.json").read_text())["clip_roc_auc"] > 0.6
    assert (res / "scorer_comparison.md").exists()
    assert {"roc.png", "pr.png", "tta_vs_far.png", "clip_risk_hist.png"} <= \
        {p.name for p in fake_paths.figures_dir.iterdir()}
    clips = pd.read_parquet(res / "clip_scores_test.parquet")
    meta = pd.read_parquet(fake_paths.metadata)
    assert len(clips) == (meta.split == "test").sum()          # empty clips are included
    assert clips["clip_risk"].between(0, 1).all()

    picks = choose_demo_clips(fake_paths)
    assert [p["role"].startswith("normal") for p in picks[:2]] == [True, True]
    params = ScoringParams.from_json(fake_paths.params())
    cid = picks[-1]["clip_id"]
    assert needs_render(fake_paths, cid, params)
    out = render(cid, fake_paths, params=params)
    assert out.exists() and out.stat().st_size > 10_000 and out.with_suffix(".png").exists()
    assert json.loads(out.with_suffix(".json").read_text())["video"] == "synthetic"
    assert not needs_render(fake_paths, cid, params)

    # an empty clip (no detections) still renders, with zero risk-score
    empty = sorted(set(meta.loc[meta.split == "test", "clip_id"])
                   - set(pd.read_parquet(fake_paths.detections("test")).clip_id))
    assert empty
    assert clips.set_index("clip_id").loc[empty[0], "clip_score"] == 0
    assert render(empty[0], fake_paths, params=params).exists()


def test_nn_scores_switch_everything_automatically(fake_paths, tmp_path):
    """Interface contract: once scores_{split}.parquet exist, the NN is used everywhere."""
    from anomaly.evaluate import get_params, run
    from demo.render_clip import needs_render, render

    paths = DataPaths(fake_paths.data_dir, tmp_path / "results", fake=True)
    run("test", paths, make_figures=False)
    params = get_params(paths)
    assert params.source in {"kalman", "features"}
    cid = pd.read_parquet(paths.metadata).query("split == 'test'").clip_id.iloc[0]
    render(cid, paths, params=params)

    nn_dir = paths.data_dir / "scores"
    nn_dir.mkdir()
    try:
        rng = np.random.default_rng(0)
        for split in ["train", "val", "test"]:
            det = pd.read_parquet(paths.detections(split))
            det = det[det.track_id >= 0][["clip_id", "frame_id", "track_id"]]
            det["raw_score"] = rng.random(len(det))           # random "network"
            det.to_parquet(paths.nn_scores(split), index=False)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            params = get_params(paths)                        # detects the new NN files
        assert params.source == "nn"
        rep = json.loads((paths.results_dir / "metrics.json").read_text())
        assert rep["scorer"] == "nn" and "NN" in rep["scorer_selection"]
        assert "nn" in set(pd.read_csv(paths.results_dir / "scorer_comparison.csv").scorer)
        assert needs_render(paths, cid, params)               # old video used another scorer
    finally:
        for f in nn_dir.glob("*"):
            f.unlink()
        nn_dir.rmdir()


def test_member3_csv_val_test_only_is_used(fake_paths, tmp_path):
    """Member 3 delivered CSVs for val and test only: they are converted and used,
    with the normaliser fitted on VAL normal clips (train is never required)."""
    import shutil

    from anomaly.evaluate import get_params

    data = tmp_path / "data"
    shutil.copytree(fake_paths.data_dir, data)
    paths = DataPaths(data, tmp_path / "results", fake=True)
    rng = np.random.default_rng(1)
    for split in ["val", "test"]:
        det = pd.read_parquet(paths.detections(split))
        det = det[det.track_id >= 0][["clip_id", "track_id", "frame_id"]]
        det["anomaly_score"] = rng.random(len(det))
        det["n_preds"] = 5
        paths.nn_csv(split, "lstm_v1").parent.mkdir(parents=True, exist_ok=True)
        det.to_csv(paths.nn_csv(split, "lstm_v1"), index=False)
    assert not paths.has_nn_scores() and paths.nn_csv_configs() == {"lstm_v1": "vehicle"}
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        params = get_params(paths)                            # converts the CSVs itself
    assert paths.nn_scorers() == ["nn_lstm_v1"]
    assert not paths.nn_scores("train", "lstm_v1").exists()
    assert params.source == "nn_lstm_v1"
    assert params.fitted_on["normalizer"].startswith("val")
    s = pd.read_parquet(paths.nn_scores("test", "lstm_v1"))
    assert list(s.columns) == ["clip_id", "frame_id", "track_id", "raw_score", "n_preds"]


def test_nn_convert_checks_and_cleans():
    from anomaly.nn_import import convert

    raw = pd.DataFrame({"clip_id": ["a", "a", "a", "a"], "track_id": [1, 1, -1, 2],
                        "frame_id": [10, 10, 10, 11], "anomaly_score": [0.2, 0.3, 0.5, np.nan],
                        "n_preds": [1, 1, 1, 2]})
    out = convert(raw)
    assert len(out) == 1 and out.raw_score.iloc[0] == 0.2      # dup, -1 and NaN dropped
    with pytest.raises(ValueError):
        convert(raw.drop(columns="anomaly_score"))


def test_several_nn_configs_best_on_val_is_used(fake_paths, tmp_path):
    """Two NN configurations: the one that warns more VAL crashes early is used,
    and adding a configuration later triggers a re-evaluation by itself."""
    import shutil

    from anomaly.evaluate import get_params

    data = tmp_path / "data"
    shutil.copytree(fake_paths.data_dir, data)
    paths = DataPaths(data, tmp_path / "results", fake=True)
    meta = pd.read_parquet(paths.metadata).set_index("clip_id")

    def write(cfg, informative, splits=("train", "val", "test")):
        rng = np.random.default_rng(len(cfg))
        for split in splits:
            det = pd.read_parquet(paths.detections(split))
            det = det[det.track_id >= 0][["clip_id", "track_id", "frame_id"]].copy()
            score = rng.random(len(det))
            if informative:      # high just before and after the crash start
                cs = det["clip_id"].map(meta["crash_start_frame"]).to_numpy()
                score += 5.0 * ((cs >= 0) & (det["frame_id"].to_numpy() >= cs - 8))
            det["anomaly_score"] = score
            det["n_preds"] = 1
            paths.nn_csv_dir.mkdir(parents=True, exist_ok=True)
            det.to_csv(paths.nn_csv(split, cfg), index=False)

    write("k10_m5", informative=False)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        assert get_params(paths).source == "nn_k10_m5"
        write("k6_m4", informative=True, splits=("val", "test"))   # train optional
        params = get_params(paths)                                 # notices the new config
    assert params.source == "nn_k6_m4"
    rep = json.loads((paths.results_dir / "metrics.json").read_text())
    assert "best of 2 NN configurations" in rep["scorer_selection"]
    comp = pd.read_csv(paths.results_dir / "scorer_comparison.csv")
    assert {"nn_k10_m5", "nn_k6_m4"} <= set(comp.scorer)


def test_frame_level_nn_file(fake_paths, tmp_path):
    """Member 3's frame-level CSV (no track_id): frames without a prediction are
    dropped, each frame is one pseudo-vehicle that matches no box, and the demo
    renders the scene risk without per-car risks."""
    import shutil

    from anomaly.config import FRAME_TRACK_ID
    from anomaly.evaluate import get_params
    from demo.render_clip import render

    data = tmp_path / "data"
    shutil.copytree(fake_paths.data_dir, data)
    paths = DataPaths(data, tmp_path / "results", fake=True)
    meta = pd.read_parquet(paths.metadata)
    rng = np.random.default_rng(2)
    paths.nn_csv_dir.mkdir(parents=True, exist_ok=True)
    for split in ["train", "val", "test"]:
        m = meta[meta.split == split]
        fr = pd.DataFrame([(c, f) for c in m.clip_id for f in range(50)],
                          columns=["clip_id", "frame_id"])
        fr["has_pred"] = fr.frame_id >= 6
        fr["anomaly_score"] = np.where(fr.has_pred, rng.random(len(fr)), 0.0)
        fr["n_vehicles"] = 3
        fr.to_csv(paths.nn_csv(split, "k6_m4", "frame"), index=False)
    assert paths.nn_csv_configs() == {"k6_m4": "frame"}
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        params = get_params(paths)
    assert params.source == "nn_k6_m4" and paths.nn_level("nn_k6_m4") == "frame"
    s = pd.read_parquet(paths.nn_scores("test", "k6_m4"))
    assert (s.track_id == FRAME_TRACK_ID).all() and s.frame_id.min() == 6
    cid = meta.query("split == 'test'").clip_id.iloc[0]
    assert render(cid, paths, params=params).exists()
