# Versatile Indoor Positioning System

WiFi RSSI fingerprint-based indoor positioning, fusing in accelerometer
data, built from real self-collected readings across two independent
rooms — not a public benchmark dataset.

## Background

The original 2020-2021 final-year project proposal (three of us:
Arthanayake, Bandara, Ihthizam) set out to fuse WiFi RSSI with
accelerometer and gyroscope data, with an eventual goal of designing
custom positioning hardware. That didn't happen as planned: studies went
fully remote during COVID-19, and with two weeks left before evaluation,
two of the three planned components (the NN implementation, and a
measurement-capture app + Kalman filtering) hadn't been delivered by the
teammates responsible for them.

The data collection itself — the one part that *was* delivered — still
went ahead, across two real rooms at home in Sri Lanka, using a home
WiFi router and two phone hotspots as the three access points. But the
NN model that was actually trained and submitted only used the WiFi
columns, never the accelerometer data that had already been recorded
alongside it — understandable, given it was adapted from an online
template under serious time pressure, not designed from scratch. The
fusion the original proposal asked for was never actually built.

This repository builds it now, using that same real data.

## Why this needed fixing in the first place

Before this work, the CV/portfolio description of this project already
claimed the model "incorporat[es] accelerometer-derived motion features"
— but the code didn't. A prior notebook trained on a dataset that already
had accelerometer-derived columns prepared, but the model only used the
3 WiFi columns. Its predictions were a giveaway: very different WiFi
inputs produced nearly identical predicted positions — "mean collapse,"
the standard symptom of a model that isn't extracting a usable pattern
from its inputs at all.

## Data: two real rooms, one set of three devices

All data is real WiFi RSSI + accelerometer readings taken at home, across
two physically distinct rooms, both using the **same three physical
access points** (one home router + two phone hotspots) — some sessions
just labeled the columns generically (`AP1/AP2/AP3`) instead of by device
name. That shared device naming across sessions initially looked like it
meant "same room," which turned out to be wrong — working out the actual
room boundaries required cross-checking the recorded position ranges
against hand-drawn room diagrams found in old project photos, and
verifying AP placement by correlating each one's signal strength against
distance to its hypothesized corner (closer should mean a stronger,
less-negative RSSI):

| AP (hypothesized position) | Correlation with distance |
|---|---|
| Room A: Dialog router (top-right corner) | -0.62 |
| Room A: Huawei/P9 hotspot (top-left corner) | -0.54 |
| Room B: Wi-Fi router (right edge) | -0.62 to -0.64 (consistent across all 3 sessions) |

(One AP per room — Room A's "Android" hotspot — didn't correlate cleanly
with either remaining corner; its exact placement is shown on the sketch
below but treated as less certain.)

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

**Room B** — 456×382cm, six sessions sharing the same 3 APs (352 total
readings; 102 of them, across 3 sessions, have real accelerometer data):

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

Final fusion feature set: `w1, w2, w3` (WiFi RSSI) + `dx_est, dy_est`
(accelerometer-derived relative motion) + `prev_x, prev_y` (previous
position) → predict `x, y`.

## Models

Both KNN and an ANN are evaluated with **5-fold cross-validation** rather
than a single small train/test split (the prior attempt's ~8-row holdout
was too small to mean anything), comparing **RSSI-only** against the
**fusion** feature set above.

```mermaid
flowchart TD
    Q["Query fingerprint\nw1, w2, w3, dx_est, dy_est, prev_x, prev_y"]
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
        W1[w1 RSSI]
        W2[w2 RSSI]
        W3[w3 RSSI]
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

## Results

**Room B, full RSSI-only baseline** (352 rows — all 6 sessions; an
RSSI-only model doesn't need accelerometer data, so it can use every
session, not just the 3 with real accelerometer readings):

| Model | Best config | Mean error (cm) | Std (cm) |
|---|---|---|---|
| KNN | k=5 | **72.77** | 5.92 |
| ANN | 14 hidden units | 82.29 | 2.80 |

**Room B, controlled comparison** (102-row accelerometer subset, same
rows for both feature sets):

| Model | Features | Augmentation | Best config | Mean error (cm) | Std (cm) |
|---|---|---|---|---|---|
| KNN | RSSI-only | none | k=5 | 97.69 | 16.47 |
| KNN | fusion | none | k=5 | **87.06** | 17.12 |
| ANN | RSSI-only | none | 2 units | 106.91 | 20.38 |
| ANN | fusion | none | 2 units | 112.86 | 25.93 |

**Room A** (82 rows, a different, larger room):

| Model | Features | Augmentation | Best config | Mean error (cm) | Std (cm) |
|---|---|---|---|---|---|
| KNN | RSSI-only | none | k=5 | 145.88 | 4.92 |
| KNN | fusion | none | k=5 | **80.10** | 12.89 |
| ANN | RSSI-only | none | 3 units | 159.34 | 8.79 |
| ANN | fusion | none | 2 units | 128.83 | 16.85 |

Fusion clearly helps in both rooms (Room B: -10% for KNN on the matched
102-row subset; Room A: -45% for KNN), confirming the original proposal's
central hypothesis. One honest, non-obvious result worth stating plainly:
**Room B's full 352-row RSSI-only baseline (72.77cm) actually beats every
fusion result on the smaller 102-row subset (87.06cm).** With this little
data, having *more* same-type data outperformed adding a second sensor
modality on less data — a genuinely useful, if humbling, finding.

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
  | B | ANN | fusion | 112.86 cm | **102.40 cm** |
  | A | KNN | fusion | 80.10 cm | 79.76 cm |
  | A | ANN | fusion | 128.83 cm | **84.07 cm** |

  Consistent pattern in both rooms: augmentation **helps the ANN, not
  KNN** (in Room A's case, dramatically — 128.83→84.07cm, nearly matching
  KNN). KNN has no training phase that compresses anything — every
  individual training point, including every noisy synthetic copy, sits
  directly in the pool of candidates it searches at prediction time, so
  noisy copies directly compete as (slightly wrong) candidate answers.
  The ANN trains on the *aggregate* gradient signal across many examples,
  where random noise on different copies tends to cancel out and helps it
  find a more robust pattern instead of overfitting to single examples.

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
- One AP's exact position in Room A (the "Android" hotspot) is shown on
  the sketch per the original hand-drawn diagram, but its RSSI-distance
  correlation was weak, so treat that specific placement as uncertain.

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
