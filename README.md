# Versatile Indoor Positioning System

WiFi RSSI fingerprint-based indoor positioning, in two parts:

1. **A KNN/ANN comparison on the public UJIIndoorLoc benchmark** — the
   software-only scope this project was narrowed down to during the
   original 2020-2021 final-year project.
2. **WiFi + accelerometer sensor fusion on real, self-collected data** —
   added later, actually building the fusion the original proposal called
   for but never delivered, using real readings taken at home rather than
   a public dataset.

## Background

The original proposal (three of us: Arthanayake, Bandara, Ihthizam) set
out to fuse WiFi RSSI with accelerometer and gyroscope data, with an
eventual goal of designing custom positioning hardware. That didn't
happen as planned: studies went fully remote during COVID-19, and with
two weeks left before evaluation, two of the three planned components
(the NN implementation, and a measurement-capture app + Kalman filtering)
hadn't been delivered by the teammates responsible for them. Rather than
submit nothing, the scope was independently narrowed to replicating a
WiFi-only fingerprinting pipeline on the public UJIIndoorLoc dataset —
Part 1 below.

The accelerometer fusion the original proposal envisioned was never
actually built at the time. Years later, real self-collected WiFi +
accelerometer data from that original effort was rediscovered and used to
actually build it — Part 2 below.

---

## Part 1: KNN and ANN on the public UJIIndoorLoc dataset

A comparison of two machine-learning approaches to WiFi RSSI fingerprint
positioning, evaluated on the public
[UJIIndoorLoc](https://doi.org/10.1109/IPIN.2014.7275492) dataset
(Torres-Sospedra et al., 2014).

### How WiFi fingerprinting works

A "radio map" is built offline by recording the RSSI seen from every
nearby access point at many known reference points. A new device's RSSI
vector is then matched against that map to estimate its location. Both
methods here implement the "match algorithm" step differently — KNN via
distance search, the ANN via a learned classifier — on top of the same
underlying fingerprint data (520 WiFi access points, 3 buildings, 5
floors each).

### K-Nearest Neighbors (`knn/knn.py`)

Two separate KNN models share the same preprocessed, normalized RSSI
features:
- **`KNeighborsClassifier`** predicts discrete `FLOOR` and `BUILDINGID`.
- **`KNeighborsRegressor`** predicts continuous `LONGITUDE`/`LATITUDE`.

Both use a `VarianceThreshold` filter to drop near-constant (uninformative)
access-point columns, and `k=1` by default (chosen to avoid over-smoothing
position estimates — see below for why higher `k` doesn't help here).

**Results (k=1, verified by re-running the script):**

| Metric | Value |
|---|---|
| Building accuracy | 99.79% |
| Floor accuracy | 99.76% |
| Mean positioning error | 1.28 m |
| Error < 10 m probability | 97.30% |

**Effect of k:** increasing `k` from 1 to 4 *reduces* accuracy (floor
accuracy 99.76% → 99.53%, mean error 1.28 m → 1.94 m) and increases runtime
(~48 s → ~60 s) — averaging over more neighbors smooths out exactly the
fine-grained signal differences that distinguish nearby fingerprints, so for
this dataset `k=1` is the better choice, not a sign of insufficient
regularization.

![KNN predicted vs actual positions](docs/knn_2d_scatter.png)
![KNN predicted vs actual positions by floor](docs/knn_3d_scatter.png)

### Artificial Neural Network (`ann/artificial_neural_network.ipynb`)

A single-hidden-layer network (1600 neurons, ReLU, softmax output) frames
positioning as a **single multi-class classification problem**: every
unique `(longitude, latitude, floor, building)` combination in the dataset
becomes its own class (1997 classes), and the network predicts which one a
given RSSI fingerprint belongs to. Predictions are mapped back to
coordinates via a lookup table built from the training data.

**Results (held-out `validationData.csv` as test set):**

| Metric | Value |
|---|---|
| Building accuracy | 100% |
| Floor accuracy | 90.28% |
| Mean positioning error | 8.67 m |

### Why the two results aren't directly comparable

The KNN evaluation uses a **random 80/20 split of the combined
training+validation CSVs**, while the ANN evaluates against
`validationData.csv` — UJIIndoorLoc's own, genuinely separate measurement
session, collected at different times. A random split lets near-duplicate
fingerprints from physically nearby points end up on both sides of the
split — KNN (k=1) can then find a near-clone of a test point sitting in
its own training set and just copy its label, which isn't really
generalization, just leakage. This is the same caveat behind "uniform vs.
random sampling" comparisons in WiFi fingerprinting research generally.
KNN's headline numbers here are real, but the ANN's evaluation against a
genuinely separate session is the fairer measure of true generalization.

---

## Part 2: WiFi + accelerometer fusion on real, self-collected data

This part actually builds the sensor fusion the original 2020-2021
proposal called for, using real WiFi + accelerometer readings collected
at home — not a public dataset — across two independent rooms.

### Why this needed fixing in the first place

Before this work, the CV/portfolio description of this project already
claimed the ANN "incorporat[es] accelerometer-derived motion features" —
but the actual prior code didn't. A prior notebook
(`code/New folder/fcode/neural network.ipynb`, not in this repo) trained
on a dataset that already had accelerometer-derived columns (`ax`, `ay`)
prepared — but the model only used `dataset.iloc[:,:3]`, the 3 WiFi
columns, never the accelerometer ones. Its predictions were a giveaway:
very different WiFi inputs produced nearly identical predicted positions
— "mean collapse," the standard symptom of a model that isn't extracting
a usable pattern from its inputs at all, here from a combination of the
unused features, a tiny dataset (83 rows), and a single ~8-row test split.
This makes sense given the circumstances it was built under: with two
teammates' deliverables never arriving, the NN script was adapted from an
online template two weeks before evaluation, not written from scratch —
wiring in every prepared feature wasn't something there was time for.

### Data: two independent rooms

Two physically distinct self-collected environments exist across the
original data, identified by their access point naming:

- **Room A** (generic `AP1/AP2/AP3` labels, 25cm position grid)
- **Room B** (named `Wi-Fi router` / `Wi-Fi Hotspot 1` / `Wi-Fi Hotspot 2`)

These can't be merged into one fingerprint model — different physical
APs means a different, room-specific signal-to-position mapping. Each
room has exactly one data-collection session with real accelerometer
readings (the rest of the original sessions recorded magnetic field +
orientation instead, a different sensor combination):

- Room B: 3 sessions, 120 usable rows, consolidated by
  `custom_dataset/consolidate_data.py`
- Room A: 1 session, 64 usable rows, consolidated by
  `custom_dataset/consolidate_data_room_a.py`

Both scripts read directly from the original raw `.xlsx` sessions (not
included in this repo) and fix a real parsing bug found in the source
data: some position cells are missing their separating comma (e.g.
`"80120"` meant to be `"80,120"`), ambiguous because a greedy split can
misread it (`"99305"` greedily reads as `993,05` instead of the correct
`99,305`) — resolved by preferring the split whose result falls within
the room's actual observed coordinate range.

### Feature design: relative displacement, not absolute position

An accelerometer can't give you a fingerprint the way WiFi RSSI does — a
WiFi access point is a fixed external reference point, so signal strength
is tied to where you are relative to it. An accelerometer has no external
reference at all; it only measures how the phone's *own* motion is
changing right now. The same reading (phone at rest, ~9.8 m/s² on z from
gravity) could occur at any position in the room.

So accelerometer data can only ever describe **relative** motion, never
an absolute fix — and turning "how far did I move" into a coordinate
requires anchoring it to a known starting point. That's the role of two
features computed during consolidation:

- `dx_est, dy_est` — `0.5 * a * dt²`, a basic constant-acceleration
  kinematic estimate of displacement since the previous reading in that
  session. Documented explicitly as a rough approximation (these are
  sparse, single-snapshot readings, not a continuous high-rate stream),
  not precision dead reckoning.
- `prev_x, prev_y` — the previous reading's true position, the anchor
  point that displacement estimate is relative to. This mirrors the
  original proposal's own architecture diagram, which explicitly fed
  "previous position" back into the network alongside WiFi and motion
  sensor inputs.

Final feature set, identical for both rooms and both models:
`w1, w2, w3` (WiFi RSSI) + `dx_est, dy_est` (accelerometer-derived
relative motion) + `prev_x, prev_y` (previous position) → predict `x, y`.

### Models: KNN and ANN, sized for very little data

Both models are evaluated with **5-fold cross-validation** rather than a
single small train/test split (the prior attempt's ~8-row holdout was too
small to mean anything), comparing **RSSI-only** (`w1,w2,w3`) against the
**fusion** feature set above — directly testing the original proposal's
own question: does fusing in accelerometer data actually help?

The ANN's hidden-layer size isn't guessed — it's calculated from a
standard rule of thumb for small datasets:

```
N_h = N_s / (alpha * (N_i + N_o))
```

where `N_s` is the *training fold* size (not the full dataset — using the
full size would bias the formula toward an oversized network relative to
what it actually trains on), `N_i`/`N_o` are the input/output counts, and
`alpha` (2-10) trades off capacity against overfitting risk. A small
range of `alpha` (4, 6, 8) is tried under cross-validation and the best
is kept, rather than picking one value by guesswork. At Room A's data
scale, every `alpha` in that range rounds to a single hidden neuron for
the fusion model — there's no meaningful architecture to sweep there.

### Results

**Room B** (120 rows):

| Model | Features | Best config | Mean error (cm) | Std (cm) |
|---|---|---|---|---|
| KNN | RSSI-only | k=5 | 147.13 | 11.13 |
| ANN | RSSI-only | 5 hidden units | 145.01 | 6.58 |
| KNN | fusion | k=5 | **96.93** | 7.76 |
| ANN | fusion | 3 hidden units | 120.94 | 17.06 |

**Room A** (64 rows):

| Model | Features | Best config | Mean error (cm) | Std (cm) |
|---|---|---|---|---|
| KNN | RSSI-only | k=5 | 87.37 | 8.65 |
| ANN | RSSI-only | 3 hidden units | 83.08 | 7.25 |
| KNN | fusion | k=3 | **59.68** | 12.63 |
| ANN | fusion | 1 hidden unit | 81.71 | 11.51 |

The same pattern replicates in both, independent rooms: **fusion clearly
helps**, by almost the same margin for KNN (Room B: -34%, Room A: -32%
relative to RSSI-only), and **KNN consistently outperforms the ANN** at
this data scale. That's not the result you might expect going in, but it
makes sense given how little data there is to train a network from
scratch — with only ~50-100 rows per training fold, KNN's simple
distance-lookup generalizes more reliably than a trained model.

### Growing the dataset

Real measurements can't be re-collected (this data was taken at home in
Sri Lanka, not somewhere currently accessible), so several ways to
extend or stabilize the dataset were evaluated rather than assumed:

- **Noise injection (used)**: small Gaussian jitter added to RSSI
  (std=2 dBm, matching natural WiFi signal fluctuation at a fixed spot)
  and to the accelerometer-derived displacement features (std=0.2cm,
  propagated from ~0.05 m/s² of realistic accelerometer noise through
  the same `0.5*a*dt²` formula), applied only to each fold's *training*
  data, never the test fold. Result: **helped the ANN, didn't help
  KNN** — consistent with the instance-based-vs-model-based distinction
  above. KNN looks up individual nearest neighbors, so noisy synthetic
  copies directly compete as (slightly wrong) candidate answers; the ANN
  trains on the *aggregate* gradient signal across many examples, where
  random noise on different copies tends to cancel out and helps it find
  a more robust pattern instead of overfitting to single examples.

  | Room | Model | Features | No augmentation | With augmentation (4x) |
  |---|---|---|---|---|
  | B | KNN | fusion | 96.93 cm | 97.40 cm |
  | B | ANN | fusion | 120.94 cm | **111.73 cm** |
  | A | KNN | fusion | 59.68 cm | 58.63 cm |
  | A | ANN | fusion | 81.71 cm | **72.79 cm** |

- **Path-loss modeling (tried, not used)**: fitting a log-distance path
  loss model (`RSSI = A - 10*n*log10(d)`) to estimate each AP's effective
  position and generate synthetic RSSI at new positions. The fit was
  poor (R²=0.23-0.29, RMSE 6-7.5 dBm — worse than the 2 dBm noise used
  above), because a model that assumes signal strength depends only on
  straight-line distance can't capture how real indoor environments
  behave: walls, furniture, and multipath reflections mean two points at
  the same distance from an AP can have very different signal strength.
  Using it would have injected more error than it removed, so it wasn't
  used. (Ray tracing, which does model reflections off real geometry,
  was considered too — but needs a 3D floor plan and wall-material data
  this project doesn't have.)
- **Considered and rejected**: GAN/VAE-style synthetic data generation
  (needs far more than ~100 rows to train reliably) and interpolating
  RSSI values between known positions (assumes smooth signal propagation
  between points, which indoor multipath makes unrealistic).

### Limitations

- Two physically separate single-room datasets (64 and 120 rows) — a
  genuine proof of concept, not a generalizable result.
- Each room has exactly one accelerometer-covered session; the original
  data also includes magnetic-field + orientation sessions in Room A
  that weren't used here, to keep the methodology identical across both
  rooms.
- The ANN's small hidden-layer sizes are dictated by how little data
  there is, not chosen freely — Room A's fusion model in particular had
  no real architecture to search over.

## Repository structure

```
knn/                          KNN comparison on UJIIndoorLoc (Part 1)
ann/                          ANN comparison on UJIIndoorLoc (Part 1)
custom_dataset/
  consolidate_data.py         builds room_b_consolidated.csv from raw sessions
  consolidate_data_room_a.py  builds room_a_consolidated.csv from raw sessions
  fusion_model.py             KNN/ANN cross-validation + augmentation, Room B
  fusion_model_room_a.py      same, Room A
  data/
    room_b_consolidated.csv
    room_a_consolidated.csv
docs/                         result plots used in this README
```

Raw `.xlsx` source files are not committed — only the consolidated CSVs
and the scripts that produce them.

## Dataset

[UJIIndoorLoc](https://doi.org/10.1109/IPIN.2014.7275492) — Torres-Sospedra,
J., Montoliu, R., Martínez-Usó, A., Avariento, J.P., Arnau, T.J.,
Benedito-Bordonau, M., Huerta, J. (2014). *UJIIndoorLoc: A new
multi-building and multi-floor database for WLAN fingerprint-based indoor
localization problems.* IPIN 2014. Not included in this repo — download it
from the UCI Machine Learning Repository and place `trainingData.csv` /
`validationData.csv` alongside the scripts to run them.
