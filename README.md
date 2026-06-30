# Versatile Indoor Positioning System

WiFi RSSI fingerprint-based indoor positioning, fusing in accelerometer
data, built from real self-collected readings across two independent
rooms — not a public benchmark dataset.

## Background

The original 2020-2021 final-year project proposal set out to fuse WiFi
RSSI with accelerometer and gyroscope data, with an eventual goal of
designing custom positioning hardware. That didn't happen as planned:
studies went fully remote during COVID-19, and with two weeks left before
evaluation, two of the three planned components (the NN implementation,
and a measurement-capture app + Kalman filtering) hadn't been delivered
by the teammates responsible for them.

The data collection itself — the one part that *was* delivered — still
went ahead, across two real rooms at home in Sri Lanka, using a home
WiFi router and two phone hotspots as the three access points. But the
NN model that was actually trained and submitted only used the WiFi
columns, never the accelerometer data that had already been recorded
alongside it — understandable, given it was adapted from an online
template under serious time pressure, not designed from scratch. The
fusion the original proposal asked for was never actually built.

## Data: two real rooms, one set of three devices

All data is real WiFi RSSI + accelerometer readings taken at home, across
two physically distinct rooms, each with its own three physical access
points (WAP1/WAP2/WAP3 — one home router + two phone hotspots per room).
Some sessions labeled the RSSI columns generically (`AP1/AP2/AP3`) and
others by device name; that naming similarity across sessions initially
looked like it meant "same room" in one case, which turned out to be
wrong — working out the actual room boundaries required cross-checking
the recorded position ranges against hand-drawn room diagrams found in
old project photos, and verifying AP placement by correlating each one's
signal strength against distance to its hypothesized corner (closer
should mean a stronger, less-negative RSSI):

| AP (hypothesized position) | Correlation with distance |
|---|---|
| Room A: WAP1 (top-right corner) | -0.62 |
| Room A: WAP3 (top-left corner) | -0.54 |
| Room B: WAP1 (right edge) | -0.62 to -0.64 (consistent across all 3 sessions) |

(One AP per room — Room A's WAP2 — didn't correlate cleanly with either
remaining corner; its exact placement is shown on the sketch below but
treated as less certain.)

Two real data-quality bugs were also found and fixed in the raw
spreadsheets while consolidating this: positions with a missing
separating comma (e.g. `"80120"` meant `"80,120"`, resolved by preferring
the split whose result falls within the room's observed coordinate
range), and a locale issue where a cell typed as `"200,25"` was saved as
the float `200.25` (the comma's position survives as the decimal point).

**Room A** — 733×370cm, one session with real accelerometer data (82
usable rows after dropping the first reading, needed as the dead-reckoning
anchor):

![Room A sketch](docs/room_a_sketch.png)

**Room B** — 456×382cm, six sessions sharing the same WAP1/WAP2/WAP3
(352 total readings; 102 of them, across 3 sessions, have real
accelerometer data):

![Room B sketch](docs/room_b_sketch.png)

## Feature design: relative displacement, not absolute position

An accelerometer can't give you a fingerprint the way WiFi RSSI does — a
WiFi access point is a fixed external reference point, so signal strength
is tied to where you are relative to it. An accelerometer has no external
reference at all; it only measures how the phone's *own* motion is
changing right now. The same reading (phone at rest, ~9.8 m/s² on z from
gravity) could occur at any position in the room.

So accelerometer data can only ever describe **relative** motion, never
an absolute fix — and turning "how far did I move" into a coordinate
requires anchoring it to a known starting point:

- `dx_est, dy_est` — `0.5 * a * dt²`, a basic constant-acceleration
  kinematic estimate of displacement since the previous reading in that
  session. A rough approximation, not precision dead reckoning (these are
  sparse, single-snapshot readings, not a continuous high-rate stream).
- `prev_x, prev_y` — the previous reading's true position, the anchor
  point that displacement estimate is relative to. This mirrors the
  original proposal's own architecture diagram, which explicitly fed
  "previous position" back into the network alongside WiFi and motion
  sensor inputs.

Final fusion feature set: `wap1, wap2, wap3` (WiFi RSSI) + `dx_est, dy_est`
(accelerometer-derived relative motion) + `prev_x, prev_y` (previous
position) → predict `x, y`.

## Models

Both KNN and an ANN are evaluated with **5-fold cross-validation** rather
than a single small train/test split (the prior attempt's ~8-row holdout
was too small to mean anything), comparing **RSSI-only** against the
**fusion** feature set above.

```mermaid
flowchart TD
    Q["Query fingerprint\nwap1, wap2, wap3, dx_est, dy_est, prev_x, prev_y"]
    Q --> D["Compute distance to every\ntraining fingerprint"]
    D --> K["Select k nearest training points"]
    K --> A["Average their recorded x, y positions"]
    A --> P["Predicted position x, y"]
```

The ANN's hidden-layer size isn't guessed — it's calculated from a
standard rule of thumb for small datasets, `N_h = N_s / (alpha * (N_i + N_o))`,
where `N_s` is the *training fold* size (not the full dataset), and a
small range of `alpha` (4, 6, 8) is tried under cross-validation rather
than picked by guesswork:

```mermaid
flowchart LR
    subgraph Inputs
        W1[wap1 RSSI]
        W2[wap2 RSSI]
        W3[wap3 RSSI]
        DX[dx_est]
        DY[dy_est]
        PX[prev_x]
        PY[prev_y]
    end
    subgraph Hidden["Hidden layer, ReLU"]
        H["N units"]
    end
    subgraph Outputs
        OX[x]
        OY[y]
    end
    W1 --> H
    W2 --> H
    W3 --> H
    DX --> H
    DY --> H
    PX --> H
    PY --> H
    H --> OX
    H --> OY
```

### Preprocessing and training details

Both models apply the same per-fold pipeline so that no test-fold
information leaks into training:

- **Feature scaling**: `StandardScaler` (zero mean, unit variance) is
  fitted on the training fold only, then applied to the test fold.
  This step is essential for KNN, whose Euclidean distance metric is
  scale-sensitive — without it, `prev_x`/`prev_y` (range 0–700 cm)
  would completely dominate `dx_est`/`dy_est` (range ±few cm).
- **Target scaling (ANN only)**: the output coordinates `(x, y)` are
  also standardised before training and inverse-transformed back to
  centimetres after prediction. KNN predicts by averaging raw
  training-fold coordinates directly, so no target scaling is needed.
- **ANN training loss**: MSE on the standardised `(x, y)` outputs,
  with a single ReLU hidden layer and Adam optimiser. The number
  reported in the tables is **mean Euclidean distance**,
  `mean(√(Δx² + Δy²))` in centimetres, computed after
  inverse-transforming predictions — not the raw training loss.
- **KNN k sweep**: `k ∈ {1, 3, 5}`; best k selected by lowest mean
  CV error per feature set.
- **ANN hidden-layer sweep**: `alpha ∈ {4, 6, 8}` in the
  `N_h = N_s / (alpha × (N_i + N_o))` formula above; best alpha
  selected the same way.

## Results

"Accuracy" below means **% of predictions within 100cm of the true
position** — chosen over a looser threshold (e.g. 150cm) because it
discriminates between configs far more clearly (e.g. Room A: RSSI-only
39% vs. fusion 74%, at 150cm that gap shrinks to 61% vs. 92%) and 1 meter
is a practically meaningful bar for indoor positioning generally.

**Room B, full RSSI-only baseline** (352 rows — all 6 sessions; an
RSSI-only model doesn't need accelerometer data, so it can use every
session, not just the 3 with real accelerometer readings):

| Model | Best config | Mean error (cm) | Std (cm) | Accuracy (≤100cm) |
|---|---|---|---|---|
| KNN | k=5 | **72.77** | 5.92 | **78.7%** |
| ANN | 14 hidden units | 80.87 | 2.92 | 74.7% |

**Room B, controlled comparison** (102-row accelerometer subset, same
rows for both feature sets):

| Model | Features | Augmentation | Best config | Mean error (cm) | Std (cm) | Accuracy (≤100cm) |
|---|---|---|---|---|---|---|
| KNN | RSSI-only | none | k=5 | 97.69 | 16.47 | 57.8% |
| KNN | fusion | none | k=5 | **87.06** | 17.12 | **65.7%** |
| ANN | RSSI-only | none | 2 units | 105.04 | 8.82 | 52.0% |
| ANN | fusion | none | 2 units | 108.52 | 17.41 | 52.0% |

**Room A** (82 rows, a different, larger room):

| Model | Features | Augmentation | Best config | Mean error (cm) | Std (cm) | Accuracy (≤100cm) |
|---|---|---|---|---|---|---|
| KNN | RSSI-only | none | k=5 | 145.88 | 4.92 | 39.0% |
| KNN | fusion | none | k=5 | **80.10** | 12.89 | **74.4%** |
| ANN | RSSI-only | none | 3 units | 159.01 | 5.28 | 30.5% |
| ANN | fusion | none | 1 unit | 146.69 | 32.83 | 34.1% |

Fusion clearly helps in both rooms (Room B: KNN accuracy 57.8%→65.7%;
Room A: 39.0%→74.4%), confirming the original proposal's central
hypothesis. One honest, non-obvious result worth stating plainly:
**Room B's full 352-row RSSI-only baseline (72.77cm, 78.7% accuracy)
actually beats every fusion result on the smaller 102-row subset
(87.06cm, 65.7% accuracy).** With this little data, having *more*
same-type data outperformed adding a second sensor modality on less
data — a genuinely useful, if humbling, finding.

## Growing the dataset

Real measurements can't be re-collected (this data was taken at home in
Sri Lanka, not somewhere currently accessible), so several ways to
extend or stabilize the dataset were evaluated rather than assumed:

- **Noise injection (used)**: small Gaussian jitter added to RSSI
  (std=2 dBm, matching natural WiFi signal fluctuation at a fixed spot)
  and to the accelerometer-derived displacement features (std=0.2cm,
  propagated from ~0.05 m/s² of realistic accelerometer noise), applied
  only to each fold's *training* data, never the test fold.

  | Room | Model | Features | No augmentation | With augmentation (4x) |
  |---|---|---|---|---|
  | B | KNN | fusion | 87.06 cm | 93.10 cm |
  | B | ANN | fusion | 108.52 cm | **108.07 cm** |
  | A | KNN | fusion | 80.10 cm | 79.76 cm |
  | A | ANN | fusion | 146.69 cm | **113.96 cm** |

  In Room B, augmentation consistently **helps the ANN, not KNN** (though
  in Room B's case the effect is now small, ~0.5cm, after a determinism
  fix described below removed most of the run-to-run noise that earlier
  made it look larger): KNN has no training phase that compresses
  anything — every individual training point, including every noisy
  synthetic copy, sits directly in the pool of candidates it searches at
  prediction time, so noisy copies directly compete as (slightly wrong)
  candidate answers. The ANN trains on the *aggregate* gradient signal
  across many examples, where random noise on different copies tends to
  cancel out and helps it find a more robust pattern instead of
  overfitting to single examples. Room A's ANN shows the same direction
  (146.69→113.96cm) and more strongly, though its specific numbers are
  the least trustworthy in this whole project — see below.

  **A genuine training-stability finding, not just a tooling footnote:**
  re-running Room A's fusion ANN config identically gave meaningfully
  different results across three separate runs (128.83, 114.62, then
  146.69cm for the same no-augmentation case). The first fix tried —
  TensorFlow's CPU backend (oneDNN) isn't bit-reproducible even with a
  fixed seed, since multi-threaded floating-point summation order can
  vary between runs — only partially helped. Forcing single-threaded
  execution (`tf.config.threading.set_*_op_parallelism_threads(1)`)
  reduced the swings substantially for Room B's larger ANN configs
  (e.g. augmented fusion: 109.14→108.07cm across two runs, a ~1cm
  difference) but **not** for Room A's smallest network (1-2 neurons,
  66 training rows per fold) — variance there stayed large even after
  the fix. That's a real result in itself: training stability for a
  network this tiny depends on how much data it sees, not just on
  removing nondeterminism from the tooling. Treat Room A's specific ANN
  numbers as illustrative, not precise; the reliable takeaway is the one
  that holds across every run regardless: **KNN+fusion is the
  consistently strongest result in both rooms**, with or without
  augmentation.

- **Path-loss modeling (tried, not used)**: fitting a log-distance path
  loss model (`RSSI = A - 10*n*log10(d)`) to estimate each AP's effective
  position and generate synthetic RSSI at new positions. The fit was
  poor (R²=0.23-0.29, RMSE 6-7.5 dBm — worse than the 2 dBm noise used
  above), because a model that assumes signal strength depends only on
  straight-line distance can't capture how real indoor environments
  behave: walls, furniture, and multipath reflections mean two points at
  the same distance from an AP can have very different signal strength.
  Using it would have injected more error than it removed, so it wasn't
  used. (Ray tracing, which does model reflections off real geometry, was
  considered too — but needs a 3D floor plan and wall-material data this
  project doesn't have.)
- **Considered and rejected**: GAN/VAE-style synthetic data generation
  (needs far more than ~100 rows to train reliably) and interpolating
  RSSI values between known positions (assumes smooth signal propagation
  between points, which indoor multipath makes unrealistic).

## Limitations

- Two physically separate single-room datasets (82 and up to 352 rows
  depending on feature set) — a genuine proof of concept, not a
  generalizable result.
- Each room has accelerometer data from a subset of its sessions only;
  Room B's other sessions recorded magnetic field + orientation instead,
  which weren't used here, to keep the fusion methodology identical
  across both rooms.
- The ANN's small hidden-layer sizes are dictated by how little data
  there is, not chosen freely.
- Room A's smallest ANN configs show real run-to-run training variance
  even after fixing TensorFlow's threading-related nondeterminism — its
  specific reported numbers are illustrative, not precise (see "Growing
  the dataset" below).
- One AP's exact position in Room A (WAP2) is shown on the sketch per
  the original hand-drawn diagram, but its RSSI-distance correlation was
  weak, so treat that specific placement as uncertain.

## Repository structure

```
custom_dataset/
  consolidate_data.py         builds Room B's two CSVs from the raw sessions
  consolidate_data_room_a.py  builds Room A's CSV from its raw session
  fusion_model.py             KNN/ANN cross-validation + augmentation, Room B
  fusion_model_room_a.py      same, Room A
  data/
    room_b_full_rssi.csv      352 rows, RSSI + position only
    room_b_fusion.csv         102 rows, RSSI + accelerometer features + position
    room_a_fusion.csv         82 rows, RSSI + accelerometer features + position
docs/                         sketches and diagrams used in this README
```

Raw `.xlsx` source files are not committed — only the consolidated CSVs
and the scripts that produce them.
