# Anomaly scoring, metrics and demo (member 4)

This part takes a per-vehicle "abnormality" value from any model and turns it
into a 0–1 risk, alarms, metrics and a demo video. It does not run YOLO and
does not need a GPU.

```
detections / member 2 features / NN ──► raw_score per vehicle per frame   (3 scorers, below)
                                    ──► vehicle score  (normalised on TRAIN)
                                    ──► scene score    (max over vehicles, hold, causal smoothing)
                                    ──► alarm          (score > τ for 3 frames in a row, τ chosen on VAL)
                                    ──► risk 0–1       (τ = 0.5; median normal train frame = 0.1)
                                    ──► metrics.json, scorer_comparison.md, figures/, demo videos
```

## Results on the real CCD test split (23 Dec 2026)

1,500 test clips (300 normal, 1,200 crash). τ was chosen on val (≤ 10 % of
normal val clips alarm) and frozen. **The demo and the report use member
3's `lstm_k6_m4_h64`** (6 past frames → 4 forecast frames, hidden size 64).
Of the two NN configurations, it warned the most VAL crashes early (23.0 %
vs 8.7 %).

| scorer | frame ROC-AUC | frame AP | clip ROC-AUC | clip AP | false alarm rate | alarms/min | crashes warned early | warning mean / median |
|---|---|---|---|---|---|---|---|---|
| Kalman baseline | 0.583 | 0.274 | 0.526 | 0.802 | 10.0 % | 1.56 | 7.7 % | 1.48 s / 1.50 s |
| Feature baseline | 0.640 | 0.294 | 0.584 | 0.838 | 10.3 % | 1.40 | 12.8 % | 1.51 s / 1.50 s |
| NN `lstm_v1` (k10, m5) | **0.672** | 0.335 | 0.550 | 0.834 | 6.3 % | 0.88 | 9.7 % | 1.29 s / 1.20 s |
| **NN `lstm_k6_m4_h64` (used)** | 0.671 | **0.353** | **0.714** | **0.901** | **6.0 %** | 1.00 | **20.8 %** | **1.52 s / 1.40 s** |

The rows are not at quite the same false alarm rate. The τ sweep
(`tta_vs_far_curve` in `metrics_{scorer}.json`) compares them at an equal
rate. These are descriptive test numbers and were not used to choose
anything:

| false alarm rate ≤ | Kalman | Feature | NN `lstm_v1` | NN `lstm_k6_m4_h64` |
|---|---|---|---|---|
| 5 % | 2.5 % | 5.7 % | 5.5 % | **15.9 %** |
| 10 % | 7.7 % | 10.3 % | 13.8 % | **29.0 %** |
| 20 % | 16.1 % | 21.3 % | 22.2 % | **40.2 %** |

(% of crashes warned early.)

How to read these honestly (worth saying in the exam):
- **`lstm_k6_m4_h64` is clearly the best model.** At equal false alarm rates
  it warns 2–3× more crashes early than anything else. It is also the
  first scorer with a real clip-level signal (ROC-AUC 0.71).
- **Chance level:** raising alarms at random times, as often as on normal
  clips, would warn 4.7 % of crashes early. The model warns 20.8 %, about
  4.4× chance, with a mean warning of 1.5 s.
- **Frame ROC-AUC is confounded in CCD.** Crashes always start at frames
  30–49, so the frame number alone scores AUC 0.94. Clip-level metrics and
  warning time are the fairer view.
- **Night and snow are still hardest**, but much less so than before. Clip
  AUC: night 0.60, snow 0.63, day 0.73. Crashes involving the ego car are
  warned more often (26 % vs 15 %).
- **One score per scene:** member 3 delivered this configuration per frame,
  already combined over vehicles, so the demo shows the scene risk and the
  alarm but cannot colour each car (boxes are drawn thin and white).
  Vehicle-level output was asked for (open points).
- **Coverage:** with a 6-frame input, scoring starts at frame 6 (vs 10). 106
  test clips (87 crash, 19 normal) have no NN score. They get score 0, count
  as "no alarm", and stay in every metric.
- The full numbers are in `results/metrics.json` and
  `results/scorer_comparison.md`.

## Interface with the neural network (member 3)

The NN writes one file per split to **`data/scores/scores_{split}.parquet`**
(`split` ∈ `val`, `test` required; `train` optional):

| column | type | meaning |
|---|---|---|
| `clip_id` | str | as in `videos_metadata.parquet` |
| `frame_id` | int | **last** frame of the window the score belongs to |
| `track_id` | int | ByteTrack id (unique within a clip only) |
| `raw_score` | float | higher = more abnormal (e.g. reconstruction or prediction error, ≥ 0) |

Rules:
- One row per (clip, frame, track) that the model scored. Unscored frames or
  vehicles are simply left out.
- Scores must be **causal**: a window ending at frame t only uses frames ≤ t.
- Train scores (optional) come from the normal train clips. They are only
  used to learn what a normal score looks like. Without them, the normal
  **val** clips are used for this (see Decisions).
- Clips with no rows get score 0 and stay in every metric.

**What member 3 actually delivered** (Drive folder `cv_projects`, 22 Dec
2026): `features/{val,test}_vehicle_scores_lstm_v1.csv` with columns
`clip_id, track_id, frame_id, anomaly_score, n_preds`. The anomaly score is
between 0 and 1, with a median of about 0.06. `anomaly/nn_import.py` converts
them: `anomaly_score` → `raw_score`, keeps `n_preds`, drops duplicates,
`track_id == -1` and non-finite values (there were none). `download_data.py`
fetches the two CSVs and converts them. It does **not** download
`artifacts/lstm_v1_checkpoint.pt` or `lstm_v1_scalers.pkl`: scoring doesn't
need them, and unpickling a downloaded file can execute code. Evaluation
also converts any newer CSV automatically.

**Several NN configurations.** Member 3 tries several window settings
(k past frames → m forecast frames). Each configuration goes in
`data/nn_member3/` as `{split}_vehicle_scores_<config>.csv` (one row per
vehicle per frame, as above) or `{split}_frame_scores_<config>.csv` (one row
per frame: `clip_id, frame_id, anomaly_score, n_vehicles, has_pred`, the
score already combined over the vehicles). Splits are train, val and test;
train is optional. It becomes its own scorer,
`nn_<config>`, with its own threshold, metrics and row in
`results/scorer_comparison.md`. **The configuration used for the demo and
the report is the one that warns the most VAL crashes early** at its val
threshold (tie-break: val frame ROC-AUC). It is never chosen on test.
Adding a configuration needs no code change: drop the CSVs in, and the
next `python -m anomaly.evaluate` (or dashboard start) converts them,
re-evaluates everything and switches.

**Automatic switch:** as soon as the val and test files exist, the NN is used
everywhere with no flag needed. `python -m anomaly.evaluate`, the demo
renderer and the dashboard all detect the files, re-fit τ and the risk scale
on the NN scores, re-render the videos, and state "Neural network" as the
scorer. The baselines stay in the comparison table.

## Setup

```bash
python3.12 -m venv .venv               # any Python 3.11/3.12
.venv\Scripts\activate                  # Windows (PowerShell: .venv\Scripts\Activate.ps1)
pip install -r requirements-anomaly.txt
python scripts/download_data.py         # member 2's data + member 3's NN scores (re-runnable)
python scripts/check_data.py            # shapes, splits, empty clips
```

`download_data.py` fetches the files one by one by Drive id:
`videos_metadata.parquet`, the three detection files, and the `features/`
folder. It never downloads the 4,500 videos, `checkpoints/`, `downloads/` or
the notebook. The videos only exist on Drive inside `Crash-1500.zip` (0.8 GB)
and `Normal.zip` (6.4 GB). The script reads just the zip index over HTTP
range requests and copies out the 5 demo clips (about 12 MB of traffic). If
Google blocks a download, it stops and prints which file to fetch by hand and
where to put it. "Quota exceeded" means Drive's per-file download limit was
reached; it usually resets within 24 h, so just re-run the script later.

### Data layout (all git-ignored; paths live in `anomaly/config.py`)

```
data/videos_metadata.parquet
data/detections/{train,val,test}_detections.parquet
data/features/features_{split}.parquet, clip_summary_{split}.parquet (unused here)
data/videos/{Normal,Crash-1500}/<id>.mp4     # only the 5 demo clips
data/nn_member3/{split}_vehicle_scores_<config>.csv   # member 3's CSVs, one set per configuration
data/scores/<config>/scores_{split}.parquet  # the same, converted by nn_import (scorer nn_<config>)
data/scores/scores_{split}.parquet           # optional: NN output written directly (scorer nn)
data/scores_baseline/{kalman,features}/      # cached baseline scores
data/fake/...                                # fake data, same layout (fallback only)
```

If `data/videos_metadata.parquet` is missing but `data/fake/` exists, the code
uses the fake data with a warning. The tests build their own fake data in a
temporary folder and never touch `data/`.

## Run

```bash
python -m anomaly.nn_import                 # member 3's CSVs -> data/scores/ (also done automatically)
python -m anomaly.evaluate --split test     # NN + both baselines, comparison, metrics, figures
python -m demo.render_clip --pick           # choose the 5 typical demo clips (test split)
python scripts/download_data.py             # fetch the videos of the picked clips
python -m demo.render_clip --pick           # render them on the real video
streamlit run demo/app.py                   # dashboard: Live demo / Results / How it works
python -m pytest                            # 35 tests
```

`anomaly.evaluate` options: `--scorer {auto,kalman,features,nn,nn_<config>}`,
`--frame_agg {max,topk}`, `--smoothing {ma,ema,none}`, `--alarm_k 3`,
`--target_far 0.1`.

Outputs (in `results/`, git-ignored):

| file | content |
|---|---|
| `metrics.json` | all metrics of the scorer in use, breakdowns, τ sweep, config, selection rule |
| `metrics_{scorer}.json` | the same per scorer |
| `scorer_comparison.{csv,md}` | baselines (and NN) side by side, val selection metric included |
| `scoring_params.json` | frozen normaliser, τ and risk scale of the scorer in use (per scorer: `scoring_params_{scorer}.json`) |
| `frame_scores_test.parquet`, `clip_scores_test.parquet` | per-frame / per-clip score, risk and alarms |
| `figures/` | `roc.png`, `pr.png`, `tta_vs_far.png`, `clip_risk_hist.png`, `risk_over_time_examples.png` |
| `demo/<clip>.mp4 / .png / .json` | demo video (H.264), poster frame, how it was rendered |
| `demo/clips.json` | the clips chosen by `--pick`, with their role |

## Files

| file | what it does |
|---|---|
| `config.py` | all paths (section-4b layout) and **member 2's feature column names** |
| `baseline.py` | baseline 1: constant-velocity Kalman filter on raw boxes, score = normalised innovation squared |
| `feature_baseline.py` | baseline 2: acceleration, jerk, velocity change and lead-vehicle TTC from member 2's features |
| `scoring.py` | raw → vehicle → frame → clip scores, hold + causal smoothing, alarm rule, τ selection, 0–1 risk |
| `metrics.py` | frame/clip ROC-AUC and AP, false alarm rate, alarms/min, time-to-accident, breakdowns, τ sweep |
| `plots.py` | report figures |
| `nn_import.py` | member 3's CSVs (one set per configuration) → `data/scores/<config>/scores_{split}.parquet` |
| `evaluate.py` | runs all scorers, picks the default (NN if present, else best baseline on val), writes everything |
| `../demo/render_clip.py` | Kalman boxes coloured by risk + live risk graph + alarm banner → mp4 |
| `../demo/app.py` | Streamlit dashboard (presentation settings in `../.streamlit/config.toml`: no Deploy button or developer menu; developer options in a collapsed sidebar section) |
| `../scripts/download_data.py`, `check_data.py`, `make_fake_data.py` | data download, checks, fake fallback |

## Decisions (and why)

**Data**
- The real detection files have only pixel coordinates (no `*_norm`). The
  Kalman baseline normalises with `img_width`/`img_height` from the metadata
  (sizes are 1280×720, 960×720 and 640×360).
- Member 2's feature columns, as inspected: Kalman box `kf_x, kf_y, kf_w,
  kf_h`; velocities `vx, vy, vw, vh` (px/s); accelerations `ax, ay`
  (px/s²); `dt`; per-frame lead-vehicle columns `lead_track_id`, `lead_ttc`
  (= lead `kf_h / vh` in s, `inf` when not closing) and `min_ttc`. They are
  mapped once in `config.FEATURE_COLUMNS`. `clip_summary_*` is not used.
- Clips without rows: 54 in the detections (as reported), 198 in the
  features (member 2's filtering). All are scored 0 and kept.

**Baselines**
- *Kalman residual* (unchanged): surprise of a constant-velocity filter, in
  box heights, 2-frame warm-up.
- *Feature score*: 5 components per vehicle per frame, all in box heights
  so that distance does not matter. They are |a|, jerk, |Δv| over 0.3 s,
  1/TTC of the lead vehicle, and the rise of 1/TTC over 0.3 s (TTC falling).
  Each is `log1p` → z-score with **train-only** mean/std → clipped at 0. The
  5 are summed with equal weights (no tuning).
- Feature warm-up = **8 rows per track**. Member 2's filter starts every
  track at zero velocity. With a 2-row warm-up, half of all alarms fired at
  0.7 s, in normal and crash clips alike (start-up transients). 8 was chosen
  on **val** among 2/4/6/8/10/12, with the same rule as below.
- **Default scorer = best on val**: highest % of val crashes warned early at
  the val τ, tie-break val frame ROC-AUC. It is never chosen on test. The
  NN, when present, replaces both.

**Neural network (member 3)**
- *Frame-level files* (`lstm_k6_m4_h64`): frames with `has_pred == False`
  (score 0, no forecast yet) are dropped, so they count as "no scored
  vehicle" and are held, like every other scorer. Each remaining frame
  becomes one pseudo-vehicle with `track_id` 0 (ByteTrack ids start at 1,
  so it matches no box). The frame score then passes through the same
  max → hold → 3-frame average → alarm pipeline unchanged. The level is
  recorded in `data/scores/<config>/info.json`.
- `lstm_k6_m4_h64` has train scores, so its normaliser and risk scale are
  fitted on train like the baselines.
- `lstm_v1` had no train scores, so its normaliser (mean/std of
  `log1p(raw)`) and risk scale are fitted on the **300 normal val clips**,
  the same clips τ is chosen on. That uses no crash labels and never touches
  test. The normaliser is a monotone transform, so it changes neither the
  ranking nor which frames cross τ; it only sets the units. With train
  scores, the code would use them as for the baselines, and nothing else
  changes. `scoring_params.json → fitted_on` records which split was used.
- **Causal (confirmed by member 3, for every configuration).** `lstm_v1` reads 10 frames (0–9) and
  forecasts the next 5 (10–14), then slides forward by 1 frame. The score
  of a vehicle at frame t is the average forecast error of every window
  that forecast frame t. Each of those windows only saw frames before t,
  so the score at t uses frames ≤ t. This also explains `n_preds`: 1 at
  frame 10, rising to 5 (the most windows that can forecast one frame).
  94.5 % of test rows match it; the rest are around gaps inside tracks,
  where `n_preds` restarts.
- Same scoring pipeline as the baselines: hold, 3-frame average, k = 3,
  10 % val false alarm target. Nothing was tuned for the NN.

**Scoring**
- Vehicle score: `(log1p(raw) − mean) / std` from train (NN: val normal
  clips), clipped at 0.
- Scene score: max over vehicles. **Frames with no scored vehicle hold the
  previous score** (0 before the first one). On real data, 51 % of
  post-crash frames have no scored vehicle, against 13 % of normal frames
  (55 % vs 25 % with the final 8-row feature warm-up).
  Tracking breaks at impact, so "no vehicle = 0 risk" was exactly wrong
  there and pushed frame AUC below 0.5. "hold" vs "zero" was chosen on val:
  frame AUC 0.39 → 0.57 to 0.59 for both baselines.
- Trailing 3-frame moving average (causal). Alarm after 3 consecutive frames
  above τ. τ = smallest value with ≤ 10 % of **normal val clips** alarming.
- **Risk** = `sigmoid((score − τ)/s)`, so the threshold is always 0.5, with
  `s` set so the median normal **train** frame has risk 0.1. It uses no
  crash labels, and since it is monotone, AUCs and alarms are unchanged.

**Metrics** (unchanged)
- Frame positives = crash-clip frames ≥ `crash_start_frame`. Pre-crash frames
  are negatives.
- "Warned early" = first alarm before `crash_start_frame`. Warning time =
  `(crash_start_frame − first_alarm) × 0.1 s`. An early alarm can be
  unrelated to the crash; the chance level above shows how much of that is
  luck.
- Breakdowns compare each group's crash clips with **all** normal clips:
  CCD normal clips have no timing/weather labels.

**Demo**
- Boxes are member 2's **Kalman-smoothed** boxes, coloured by vehicle risk
  (green 0 → yellow 0.25 → red ≥ 0.5). Raw detections that member 2
  filtered out are drawn thin and grey.
- The graph is on the 0–1 risk scale with the threshold at 0.5. The
  ground-truth crash start is visible from the beginning, the first alarm is
  marked with "X s BEFORE crash", and missed crashes say so.
- `--pick` takes from the **test** split 2 normal clips (median risk), a
  night and a rain/snow crash (median risk, whatever the outcome; both are
  missed with the NN), and one day crash: the median warning time among
  the day crashes that *were* warned early. The success is shown, and its
  label says how rare it is (21 % of day crashes with `lstm_k6_m4_h64`).
  The picks are Normal_002868, Normal_000652, Crash_000621 (day, warned
  1.4 s early), Crash_000289 (night), Crash_000119 (rain/snow).
- A clip is re-rendered automatically when its video, scorer or τ changed
  (`results/demo/<clip>.json`). Without the .mp4, a synthetic road scene is
  drawn and labelled.

## Open points for the team
- Member 3: could you also export `lstm_k6_m4_h64` **per vehicle**
  (`{split}_vehicle_scores_lstm_k6_m4_h64.csv`, same format as `lstm_v1`)?
  Then the demo can colour each car by its own risk again. Also, how is
  the frame score combined over the vehicles (max or mean)?
- Member 2: 56 test crash clips lose all their tracks in your filtering. Could
  the minimum track length be relaxed, or could those clips be kept?
- Is 10 % the false-alarm target we want? `tta_vs_far.png` shows the
  trade-off.
