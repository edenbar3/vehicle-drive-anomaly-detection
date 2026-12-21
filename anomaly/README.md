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

## Results on the real CCD test split (21 Dec 2026)

1,500 test clips (300 normal, 1,200 crash). τ was chosen on val (≤ 10 % of
normal val clips alarm) and frozen. The demo uses the feature baseline: it
warned more val crashes early than the Kalman baseline.

| scorer | frame ROC-AUC | frame AP | clip ROC-AUC | clip AP | false alarm rate | alarms/min | crashes warned early | warning mean / median |
|---|---|---|---|---|---|---|---|---|
| Kalman baseline | 0.583 | 0.274 | 0.526 | 0.802 | 10.0 % | 1.56 | 7.7 % | 1.48 s / 1.50 s |
| **Feature baseline (used)** | **0.640** | **0.294** | **0.584** | **0.838** | 10.3 % | 1.40 | **12.8 %** | 1.51 s / 1.50 s |

How to read these honestly (worth saying in the exam):
- **They are weak baselines.** Raising an alarm at random times, as often as
  on normal clips, would warn 6.3 % of crashes early. The feature baseline
  warns 12.8 %, about 2× chance.
- **Frame ROC-AUC is confounded in CCD.** Crashes always start at frames
  30–49, so the frame number alone scores AUC 0.94. Clip-level metrics and
  warning time are the fairer view.
- **Night and snow are hardest:** clip AUC 0.40 (night) and 0.49 (snow) vs
  0.61 (day). Ego-involved crashes are warned more often (17 % vs 8 %).
- **56 test crash clips have no rows in member 2's features** (all their
  tracks were filtered out). They count as missed, never dropped.
- The full numbers are in `results/metrics.json` and
  `results/scorer_comparison.md`.

## Interface with the neural network (member 3)

The NN writes one file per split to **`data/scores/scores_{split}.parquet`**
(`split` ∈ `train`, `val`, `test`):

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
- Train scores come from the normal train clips. They are only used to learn
  what a normal score looks like.
- Clips with no rows get score 0 and stay in every metric.

**Automatic switch:** as soon as all three files exist, the NN is used
everywhere with no flag needed. `python -m anomaly.evaluate`, the demo
renderer and the dashboard all detect the files, re-fit τ and the risk scale
on the NN scores, re-render the videos, and state "Neural network" as the
scorer. The baselines stay in the comparison table.

## Setup

```bash
python3.12 -m venv .venv               # any Python 3.11/3.12
.venv\Scripts\activate                  # Windows (PowerShell: .venv\Scripts\Activate.ps1)
pip install -r requirements-anomaly.txt
python scripts/download_data.py         # real data from member 2's Drive (re-runnable)
python scripts/check_data.py            # shapes, splits, empty clips
```

`download_data.py` fetches the files one by one by Drive id:
`videos_metadata.parquet`, the three detection files, and the `features/`
folder. It never downloads the 4,500 videos, `checkpoints/`, `downloads/` or
the notebook. The videos only exist on Drive inside `Crash-1500.zip` (0.8 GB)
and `Normal.zip` (6.4 GB). The script reads just the zip index over HTTP
range requests and copies out the 5 demo clips (about 12 MB of traffic). If
Google blocks a download, it stops and prints which file to fetch by hand and
where to put it.

### Data layout (all git-ignored; paths live in `anomaly/config.py`)

```
data/videos_metadata.parquet
data/detections/{train,val,test}_detections.parquet
data/features/features_{split}.parquet, clip_summary_{split}.parquet (unused here)
data/videos/{Normal,Crash-1500}/<id>.mp4     # only the 5 demo clips
data/scores/scores_{split}.parquet           # NN output, when ready
data/scores_baseline/{kalman,features}/      # cached baseline scores
data/fake/...                                # fake data, same layout (fallback only)
```

If `data/videos_metadata.parquet` is missing but `data/fake/` exists, the code
uses the fake data with a warning. The tests build their own fake data in a
temporary folder and never touch `data/`.

## Run

```bash
python -m anomaly.evaluate --split test     # both baselines (+NN), comparison, metrics, figures
python -m demo.render_clip --pick           # choose the 5 typical demo clips (test split)
python scripts/download_data.py             # fetch the videos of the picked clips
python -m demo.render_clip --pick           # render them on the real video
streamlit run demo/app.py                   # dashboard: Live demo / Results / How it works
python -m pytest                            # 30 tests
```

`anomaly.evaluate` options: `--scorer {auto,kalman,features,nn}`,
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
| `evaluate.py` | runs all scorers, picks the default on val, writes everything |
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

**Scoring**
- Vehicle score: `(log1p(raw) − mean) / std` from train, clipped at 0.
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
  missed with this baseline), and one day crash: the median warning time among
  the day crashes that *were* warned early. The success is shown, and its
  label says how rare it is (14 % of day crashes).
- A clip is re-rendered automatically when its video, scorer or τ changed
  (`results/demo/<clip>.json`). Without the .mp4, a synthetic road scene is
  drawn and labelled.

## Open points for the team
- Member 3: one score per window **end frame**? Which window length? Longer
  windows mean more warm-up frames without a score.
- Member 2: 56 test crash clips lose all their tracks in your filtering. Could
  the minimum track length be relaxed, or could those clips be kept?
- Is 10 % the false-alarm target we want? `tta_vs_far.png` shows the
  trade-off.
