"""All paths and column names in one place.

Default layout (section 4b of the project notes; everything under data/ and
results/ is git-ignored):

    data/videos_metadata.parquet                       labels, crash_start_frame, split
    data/detections/{split}_detections.parquet         raw YOLO + ByteTrack boxes
    data/features/features_{split}.parquet             member 2: Kalman box, velocity, TTC
    data/videos/<rel_path>                             a few .mp4 clips for the demo
    data/nn_member3/{split}_vehicle_scores_<config>.csv  member 3's CSVs, one set per NN
                                                       configuration (e.g. lstm_v1)
    data/nn_member3/{split}_frame_scores_<config>.csv    same, one score per FRAME (scene-level,
                                                       e.g. lstm_k6_m4_h64)
    data/scores/<config>/scores_{split}.parquet        the same, converted (anomaly/nn_import.py)
    data/scores/scores_{split}.parquet                 NN output written directly in the interface
                                                       format (optional, scorer "nn")
      For every NN: val + test required, train optional.
    data/scores_baseline/<scorer>/scores_{split}.parquet   cached baseline scores
    data/fake/...                                      same layout, fake data (fallback only)
    results/                                           metrics, figures, demo videos

If the real metadata is missing but fake data exists, the fake data is used
with a loud warning (``DataPaths.resolve``).
"""
from __future__ import annotations

import warnings
from dataclasses import dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SPLITS = ("train", "val", "test")
FPS = 10.0
DT = 1.0 / FPS

# --------------------------------------------------------------------------- #
# Column names of member 2's features_{split}.parquet (inspected 21 Dec 2026).
# Units: pixels, pixels/s, pixels/s^2, seconds. Lead columns are per FRAME
# (repeated on every row of the frame).
# --------------------------------------------------------------------------- #
FEATURE_COLUMNS = {
    "box_raw": ("x1", "y1", "x2", "y2"),          # raw YOLO box (corners)
    "box_kf": ("kf_x", "kf_y", "kf_w", "kf_h"),   # Kalman-smoothed centre + size
    "vel": ("vx", "vy", "vw", "vh"),              # d(kf_*)/dt, first row of a track = 0
    "acc": ("ax", "ay"),                          # d(vx, vy)/dt, first row of a track = 0
    "dt": "dt",                                   # seconds since the track's previous row
    "speed": "speed",
    "n_vehicles": "n_vehicles",
    "lead_track": "lead_track_id",                # vehicle in front of the ego car
    "lead_ttc": "lead_ttc",                       # = lead kf_h / lead vh, inf if not closing
    "lead_expansion": "lead_expansion",
    "min_ttc": "min_ttc",
    "class_name": "class_name",
}
KEYS = ("clip_id", "frame_id", "track_id")


def is_nn(scorer: str) -> bool:
    return scorer == "nn" or scorer.startswith("nn_")


def nn_config(scorer: str) -> str | None:
    """"nn_k6_m4" -> "k6_m4"; "nn" (flat interface files) -> None."""
    return scorer[3:] if scorer.startswith("nn_") else None

# Member 3's network output (CSV on their Drive, 22 Dec 2026): one row per
# vehicle per frame, columns clip_id, track_id, frame_id, anomaly_score, n_preds.
# One file set per configuration: {split}_vehicle_scores_<config>.csv. Each
# configuration is its own scorer, "nn_<config>"; scorer "nn" is the flat
# data/scores/scores_{split}.parquet interface.
# Frame-level files have no track_id: each frame becomes one pseudo-vehicle
# with track_id FRAME_TRACK_ID (ByteTrack ids start at 1, so it matches no box).
NN_LEVELS = {"vehicle": "_vehicle_scores_", "frame": "_frame_scores_"}
FRAME_TRACK_ID = 0
NN_COLUMNS = {"score": "anomaly_score", "n_preds": "n_preds"}
NN_REQUIRED_SPLITS = ("val", "test")


@dataclass(frozen=True)
class DataPaths:
    data_dir: Path = ROOT / "data"
    results_dir: Path = ROOT / "results"
    fake: bool = False

    # --- inputs -----------------------------------------------------------
    @property
    def metadata(self) -> Path:
        return self.data_dir / "videos_metadata.parquet"

    def detections(self, split: str) -> Path:
        return self.data_dir / "detections" / f"{split}_detections.parquet"

    def features(self, split: str) -> Path:
        return self.data_dir / "features" / f"features_{split}.parquet"

    @property
    def videos_dir(self) -> Path:
        return self.data_dir / "videos"

    def video(self, rel_path: str) -> Path:
        return self.videos_dir / rel_path

    def nn_scores(self, split: str, config: str | None = None) -> Path:
        base = self.data_dir / "scores"
        return (base if config is None else base / config) / f"scores_{split}.parquet"

    def baseline_scores(self, scorer: str, split: str) -> Path:
        return self.data_dir / "scores_baseline" / scorer / f"scores_{split}.parquet"

    # --- outputs ----------------------------------------------------------
    @property
    def demo_dir(self) -> Path:
        return self.results_dir / "demo"

    @property
    def figures_dir(self) -> Path:
        return self.results_dir / "figures"

    def params(self, scorer: str | None = None) -> Path:
        name = "scoring_params.json" if scorer is None else f"scoring_params_{scorer}.json"
        return self.results_dir / name

    # --- helpers ----------------------------------------------------------
    @property
    def nn_csv_dir(self) -> Path:
        return self.data_dir / "nn_member3"

    def nn_csv(self, split: str, config: str, level: str = "vehicle") -> Path:
        return self.nn_csv_dir / f"{split}{NN_LEVELS[level]}{config}.csv"

    def nn_csv_configs(self) -> dict[str, str]:
        """{configuration: "vehicle" | "frame"} for the CSVs in data/nn_member3/."""
        out: dict[str, str] = {}
        for level, sep in NN_LEVELS.items():
            for f in self.nn_csv_dir.glob(f"*{sep}*.csv"):
                split, _, cfg = f.stem.partition(sep)
                if split in SPLITS and cfg:
                    if out.get(cfg, level) != level:
                        raise SystemExit(f"NN configuration {cfg!r} has both vehicle- and "
                                         "frame-level files: keep one kind")
                    out[cfg] = level
        return dict(sorted(out.items()))

    def nn_level(self, scorer: str) -> str:
        """"vehicle" (one score per vehicle) or "frame" (one score per scene)."""
        cfg = nn_config(scorer)
        info = self.data_dir / "scores" / (cfg or "") / "info.json"
        if cfg is None or not info.exists():
            return "vehicle"
        import json
        return json.loads(info.read_text()).get("level", "vehicle")

    def nn_scorers(self) -> list[str]:
        """Usable NN scorers: "nn" (flat files) and "nn_<config>"; each needs val and test."""
        out = []
        if all(self.nn_scores(s).exists() for s in NN_REQUIRED_SPLITS):
            out.append("nn")
        base = self.data_dir / "scores"
        if base.exists():
            for d in sorted(p for p in base.iterdir() if p.is_dir()):
                if all(self.nn_scores(s, d.name).exists() for s in NN_REQUIRED_SPLITS):
                    out.append(f"nn_{d.name}")
        return out

    def has_nn_scores(self) -> bool:
        """At least one NN with val (for tau) and test; train is optional."""
        return bool(self.nn_scorers())

    @classmethod
    def resolve(cls, data_dir: Path | None = None, results_dir: Path | None = None,
                quiet: bool = False) -> "DataPaths":
        """Real data if present, else data/fake/ with a warning, else a clear error."""
        data_dir = Path(data_dir) if data_dir else ROOT / "data"
        results_dir = Path(results_dir) if results_dir else ROOT / "results"
        real = cls(data_dir, results_dir)
        if real.metadata.exists():
            return real
        fake = cls(data_dir / "fake", results_dir, fake=True)
        if fake.metadata.exists():
            if not quiet:
                warnings.warn(f"{real.metadata} not found: using FAKE data from {fake.data_dir}. "
                              "Run `python scripts/download_data.py` for the real data.",
                              stacklevel=2)
            return fake
        raise SystemExit(f"{real.metadata} not found (needed for labels and crash_start_frame).\n"
                         "Run `python scripts/download_data.py`, or for fake data "
                         "`python scripts/make_fake_data.py`.")
