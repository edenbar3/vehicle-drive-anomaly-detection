"""Baseline, fake data, evaluation CLI and demo renderer on a tiny fake dataset."""
import json

import numpy as np
import pandas as pd
import pytest

from anomaly.baseline import clean_detections, kalman_scores
from scripts.make_fake_data import DET_COLUMNS, META_COLUMNS, generate, write


def track(clip, tid, xs, ys, frames=None, h=0.1):
    frames = range(len(xs)) if frames is None else frames
    return pd.DataFrame({"clip_id": clip, "frame_id": list(frames), "track_id": tid, "conf": 0.9,
                         "x_norm": xs, "y_norm": ys, "w_norm": h, "h_norm": h})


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


@pytest.fixture(scope="module")
def fake_dir(tmp_path_factory):
    d = tmp_path_factory.mktemp("data")
    meta, per_split = generate(n_normal=60, n_crash=30, seed=1)
    write(d, meta, per_split)
    return d


def test_fake_data_schema(fake_dir):
    meta = pd.read_parquet(fake_dir / "videos_metadata.parquet")
    assert list(meta.columns) == META_COLUMNS
    assert (meta.loc[meta.split == "train", "label"] == 0).all()
    assert set(meta.loc[meta.split == "test", "label"]) == {0, 1}
    crash = meta[meta.label == 1]
    assert (crash.crash_start_frame >= 0).all() and (meta[meta.label == 0].crash_start_frame == -1).all()
    total_empty = 0
    for split in ["train", "val", "test"]:
        det = pd.read_parquet(fake_dir / f"{split}_detections.parquet")
        assert list(det.columns) == DET_COLUMNS
        assert (det.track_id == -1).any()
        assert np.allclose(det.x_norm, det.x / meta.img_width.iloc[0], atol=1e-5)
        ids = set(det.clip_id)
        assert ids <= set(meta.loc[meta.split == split, "clip_id"])
        total_empty += (meta.split == split).sum() - len(ids)
    assert total_empty >= 6
    assert len(pd.read_parquet(fake_dir / "detections.parquet")) == sum(
        len(pd.read_parquet(fake_dir / f"{s}_detections.parquet")) for s in ["train", "val", "test"])


def test_evaluate_and_render_end_to_end(fake_dir, tmp_path):
    from anomaly.evaluate import run
    from anomaly.scoring import ScoringConfig
    from demo.render_clip import choose_demo_clips, render

    results = tmp_path / "results"
    rep = run("test", fake_dir, tmp_path / "nn_scores", tmp_path / "baseline", results,
              "auto", ScoringConfig(), make_figures=True)
    assert rep["score_source"] == "baseline" and rep["fake_data"]
    saved = json.loads((results / "metrics.json").read_text())
    assert saved["clip_roc_auc"] > 0.6                       # baseline finds the fake crashes
    assert {"roc.png", "pr.png", "tta_vs_far.png"} <= {p.name for p in (results / "figures").iterdir()}
    clips = pd.read_parquet(results / "clip_scores_test.parquet")
    meta = pd.read_parquet(fake_dir / "videos_metadata.parquet")
    assert len(clips) == (meta.split == "test").sum()          # empty clips are included

    picks = choose_demo_clips(results, fake_dir)
    assert picks and picks[0]["role"].startswith("normal")
    out = render(picks[-1]["clip_id"], fake_dir, tmp_path / "no_videos", results,
                 scores_dir=tmp_path / "nn_scores", baseline_dir=tmp_path / "baseline")
    assert out.exists() and out.stat().st_size > 10_000
    assert out.with_suffix(".png").exists()

    # an empty clip (no detections) still renders, with zero scores
    empty = sorted(set(meta.loc[meta.split == "test", "clip_id"])
                   - set(pd.read_parquet(fake_dir / "test_detections.parquet").clip_id))
    if empty:
        assert clips.set_index("clip_id").loc[empty[0], "clip_score"] == 0
        assert render(empty[0], fake_dir, tmp_path / "no_videos", results,
                      scores_dir=tmp_path / "nn_scores",
                      baseline_dir=tmp_path / "baseline").exists()


def test_nn_scores_are_used_when_present(fake_dir, tmp_path):
    """Interface contract: dropping scores_{split}.parquet in scores_dir switches the source."""
    from anomaly.evaluate import run
    from anomaly.scoring import ScoringConfig

    nn_dir = tmp_path / "scores"
    nn_dir.mkdir()
    rng = np.random.default_rng(0)
    for split in ["train", "val", "test"]:
        det = pd.read_parquet(fake_dir / f"{split}_detections.parquet")
        det = det[det.track_id >= 0][["clip_id", "frame_id", "track_id"]]
        det["raw_score"] = rng.random(len(det))             # random "network"
        det.to_parquet(nn_dir / f"scores_{split}.parquet", index=False)
    rep = run("test", fake_dir, nn_dir, tmp_path / "baseline", tmp_path / "res", "auto",
              ScoringConfig(), make_figures=False)
    assert rep["score_source"] == "nn"
    assert rep["clip_roc_auc"] is not None
