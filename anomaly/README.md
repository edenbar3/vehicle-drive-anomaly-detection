# Anomaly scoring, metrics and demo (member 4)

This part takes a per-vehicle "abnormality" value from any model and turns it
into scores, alarms, metrics and a demo video. It does not run YOLO and does
not need a GPU.

```
detections (Parquet) ──► raw_score per vehicle per frame   (baseline.py now, ale's NN later)
                    ──► vehicle score  (normalised on TRAIN)
                    ──► frame score    (max over vehicles, causal smoothing)
                    ──► alarm          (score > τ for k frames in a row, τ chosen on VAL)
                    ──► clip score     (max frame score)
                    ──► metrics.json + figures/   and   demo videos
```

## Interface with the neural network (please confirm, ale)

The NN writes one file per split to **`data/scores/scores_{split}.parquet`**
(`split` ∈ `train`, `val`, `test`):

| column | type | meaning |
|---|---|---|
| `clip_id` | str | as in `videos_metadata.parquet` |
| `frame_id` | int | **last** frame of the window the score belongs to |
| `track_id` | int | ByteTrack id (unique within a clip only) |
| `raw_score` | float | higher = more abnormal (e.g. reconstruction or prediction error, ≥ 0) |

Rules:
- One row per (clip, frame, track) that the model scored. Frames or vehicles
  the model could not score (short tracks, first frames of a window) are
  simply left out. Missing rows count as "nothing abnormal".
- Scores must be **causal**: a window ending at frame t only uses frames ≤ t.
  Otherwise the warning time would be cheating.
- Train scores must come from the normal train clips the model was trained
  on. They are only used to learn what a normal score looks like.
- Clips with no detections need no rows. The scorer still gives them frame
  score 0, so they never alarm.

As soon as all three files exist, `--source auto` (the default) uses them
instead of the baseline. `--source nn` forces them.

## Setup

```bash
# Python 3.12 (3.11 is not installed on this machine; 3.12 runs the same code)
python3.12 -m venv .venv      # any Python 3.11/3.12 interpreter
.venv\Scripts\activate         # Windows   (source .venv/bin/activate on macOS/Linux)
pip install -r requirements-anomaly.txt
```

`requirements-anomaly.txt` is `requirements.txt` without ultralytics/torch,
plus matplotlib, imageio-ffmpeg, streamlit and pytest. To run the YOLO
pipeline as well, also `pip install -r requirements.txt`.

### Data

Download these files from the team Drive folder into `data/` (git-ignored):

- `videos_metadata.parquet`
- `train_detections.parquet`
- `val_detections.parquet`
- `test_detections.parquet`
- (optional) `detections.parquet`: everything combined; not used by this code
- (optional, for real demo videos) the clips you want to show, at
  `data/videos/<rel_path>`, e.g. `data/videos/Crash-1500/000123.mp4`,
  `data/videos/Normal/000456.mp4`

Until then, generate fake data with the same schema:

```bash
python scripts/make_fake_data.py          # writes data/*.parquet + data/FAKE_DATA.txt
python scripts/check_data.py              # shapes, columns, split counts, empty clips
```

When the real files arrive, delete `data/FAKE_DATA.txt`, `data/scores_baseline/`
and `results/`, then copy the real files into `data/`.

## Run

```bash
python -m anomaly.evaluate --split test            # metrics + figures
python -m demo.render_clip --clip_id Crash_000028  # one demo video
python -m demo.render_clip --pick                  # choose + render 4 demo clips
streamlit run demo/app.py                          # player for the live demo
python -m pytest                                   # tests
```

Useful options for `anomaly.evaluate`: `--source {auto,nn,baseline}`,
`--frame_agg {max,topk} --top_k 2`, `--smoothing {ma,ema,none}`,
`--smooth_window 3`, `--alarm_k 3`, `--target_far 0.1`.
`python -m anomaly.baseline` precomputes only the baseline scores.

Outputs (all in `results/`, git-ignored):

| file | content |
|---|---|
| `metrics.json` | all metrics, breakdowns, the τ sweep and the config used |
| `scoring_params.json` | the frozen normaliser (train) and τ (val), reused by the demo |
| `frame_scores_{split}.parquet`, `clip_scores_{split}.parquet` | per-frame / per-clip scores and alarms |
| `figures/roc.png`, `pr.png` | frame- and clip-level ROC / precision-recall |
| `figures/clip_score_hist.png` | normal vs crash clip scores with τ |
| `figures/tta_vs_far.png` | warning time and % warned crashes vs false alarm rate as τ changes |
| `figures/score_over_time_examples.png` | scene score over time for early / missed crashes and normal clips |
| `demo/<clip_id>.mp4` + `.png` | demo video (H.264) and a poster frame for the slides |
| `demo/clips.json` | the clips chosen by `--pick` |

## Files

| file | what it does |
|---|---|
| `baseline.py` | placeholder `raw_score`: constant-velocity Kalman filter on each box, score = normalised innovation squared (how surprised the filter is by where the box actually is) |
| `scoring.py` | raw → vehicle → frame → clip scores, causal smoothing, k-consecutive-frames alarm, τ selection |
| `metrics.py` | frame/clip ROC-AUC and AP, false alarm rate, alarms/min, time-to-accident, breakdowns, τ sweep |
| `plots.py` | report figures |
| `evaluate.py` | CLI that ties it all together |
| `../demo/render_clip.py` | risk-coloured boxes + live score graph + alarm banner → mp4. Draws a synthetic road scene if the .mp4 is missing |
| `../demo/app.py` | Streamlit player |
| `../scripts/make_fake_data.py`, `check_data.py` | fake data and data checks |

## Decisions (and why)

**Environment and repo**
- Python **3.12.7** instead of 3.11: 3.11 is not installed and 3.12 is
  compatible with every dependency. ultralytics/torch are not installed, as
  nothing here runs YOLO. `data_pipeline/` is untouched.
- `.gitignore` now ignores `data/*` (except `data/sample/`), `results/` and
  `Claude.md`. Before, the train/val/test Parquet files were not ignored.

**Baseline**
- Kalman filter per coordinate (x, y, w, h) with a [position, velocity]
  state, dt = 0.1 s. Errors are measured in **box heights**, so a jump counts
  the same for near and far cars. Score = sum of NIS over the 4 coordinates.
- Rows with `track_id == -1` and tracks with < 5 detections are dropped.
  The first 2 detections of a track are not scored, because the velocity is
  unknown until then. Missed frames inside a track are handled as
  predict-only steps.
- Fully vectorised over tracks (one loop over time), so the whole test
  split takes well under a second.

**Scoring**
- Vehicle score = `(log1p(raw) − mean) / std`, with mean and std from
  **train** only, clipped at 0. Errors have a long tail, so `log1p` keeps a
  few huge values from dominating. Clipping at 0 because only "more abnormal
  than usual" matters, and it makes "no vehicle" (0) a neutral value.
- Frame score = **max** over vehicles. One dangerous vehicle is enough to
  make the scene dangerous. `topk` is available.
- Smoothing = **trailing** moving average over 3 frames. It is causal, so
  the alarm could run live. A centred window would peek into the future and
  inflate the warning time.
- Alarm = frame score > τ for **k = 3** consecutive frames (0.3 s). The
  alarm time is the frame where the third frame arrives (causal).
- τ = the smallest value such that at most **10 %** of **normal val clips**
  raise an alarm (`--target_far`). It is fitted once and frozen for test,
  and saved in `results/scoring_params.json`.
- Clips with no detections, or missing from the scores file, get frame
  score 0 on every frame. They never alarm and are still counted in every
  metric.

**Metrics**
- Frame ground truth: positive = crash clip and `frame_id ≥ crash_start_frame`.
  Pre-crash frames of crash clips count as **negatives**, because the crash
  has not happened yet. Crash clips with `crash_start_frame == -1` count for
  clip AUC but are left out of TTA.
- Frame metrics use the smoothed frame score.
- "Detected before crash" = first alarm frame < `crash_start_frame`. TTA =
  `(crash_start_frame − first_alarm_frame) × 0.1 s`, averaged over those
  clips only. `pct_detected_any_time` also counts alarms after the crash
  start. An early alarm in a crash clip can be unrelated to the crash; CCD
  gives no way to tell.
- False alarm rate = share of normal clips with ≥ 1 alarm. Alarms per minute
  counts alarm *onsets* (rising edges) per minute of normal video.
- Breakdowns: normal CCD clips have no timing/weather labels ("Unknown").
  Each group therefore compares **that group's crash clips against all
  normal clips** (clip AUC, frame AUC/AP, TTA, % detected).
  `ego_involve` is broken down too.
- TTA-vs-FAR curve: τ sweeps 40 quantiles of the clip alarm levels on the
  evaluated split, re-applying the k-frame rule each time. This is a
  reporting curve; the operating point stays the val-chosen τ.

**Demo**
- Box colour: green (score 0) → yellow (τ/2) → red (≥ τ), with track ID and
  score. Grey thin boxes are vehicles that are not scored yet (warm-up or no
  track).
- The graph shows the score only up to the current frame (live), the
  dashed τ line, the ground-truth crash region from the start (so the
  audience can see the warning coming), and the first alarm with
  "X s BEFORE crash".
- Without the real .mp4, a synthetic road scene is drawn from the
  detections and labelled "SYNTHETIC VIDEO" on every frame.
- `--pick` picks *typical* clips, not the best ones: the median warning
  time among detected crashes for day, night and rain/snow, plus a
  median-score normal clip without an alarm.
- Videos are H.264 via imageio-ffmpeg, so they play in the browser
  (Streamlit) and in PowerPoint. Without imageio-ffmpeg it falls back to
  OpenCV mp4v.

**Fake data** (`scripts/make_fake_data.py`)
- Pinhole-camera road world: CCD-like 1280×720, 50 frames, 10 FPS. Real
  split proportions (train normal only, crashes 20/80 val/test). About 1.2 %
  empty clips (at least 2 per split), about 0.5 % `track_id == -1`, missed
  frames, rare ID switches. More detector noise at night and in rain/snow.
  Normal clips are labelled timing/weather "Unknown", like the real ones.
- Crash clips: 0.3–1.5 s before `crash_start_frame`, one vehicle (two if
  the ego car is not involved) swerves or brakes, then moves erratically
  after the impact. The signal strength is random, so some crashes are
  nearly invisible. Some normal clips contain harmless lane changes or brakes
  (source of false alarms). Numbers on fake data say nothing about the real
  model.

## Open points for the team
- ale: does the NN output one score per window **end frame** as above? What
  window length? (A longer window means more warm-up frames without scores.)
- Should τ target a different FAR than 10 %? It's one flag; the curve in
  `tta_vs_far.png` shows the trade-off.
