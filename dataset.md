# CholecT50 Dataset — Contents and Code Mapping

This document describes the on-server CholecT50 export used by this repo and how
each part maps to the pilot code (Steps 1–2). All facts below were verified by
direct inspection of the files on `madeira`.

---

## 1. Location and layout

Root: `/nfs/data8/jingpei/vitagent/SurgAgentGym/data/cholect50`

```
cholect50/
├── videos/            # 50 dirs (VID01 … VID111), one per surgery
│   └── VIDxx/         # frames at 1 fps, named 000000.png, 000001.png, ...
├── labels/            # 50 per-video annotation files: VIDxx.json
├── train/             # official train split as task .jsonl files
├── test/              # official test split as task .jsonl files
├── CholecT50/         # (upstream raw export; unused by this repo)
└── templates/         # (prompt templates; unused by this repo)
```

- **50 videos**, with **non-contiguous IDs** up to `VID111` (e.g. `VID103`, `VID110`).
- Frames are pre-sampled at **1 fps**; filenames are zero-padded 6-digit indices
  equal to the frame number (`000000.png` → frame 0).
- Per video, **`#frames in videos/VIDxx` == `num_frames` in the label JSON**
  (verified: VID01 = 1734, VID110 = 2177). So at 1 fps the label/feature timelines
  coincide exactly.

---

## 2. Label JSON schema (`labels/VIDxx.json`)

```json
{
  "annotations": {
    "0": [[7, 0, 1, -1, -1, -1, -1, 0, 0, 1, -1, -1, -1, -1, 0]],
    "1": [[7, ...], [96, ...]]
  },
  "num_frames": 1734,
  "fps": 1,
  "video": 1,
  "categories": { "instrument": {...}, "verb": {...}, "target": {...},
                  "triplet": {...}, "phase": {...} }
}
```

- `annotations` maps a **frame-index string** → a **list of instance rows**.
- A frame can contain **multiple simultaneous instances** (verified up to 3 per
  frame). Each instance is a **15-integer row**.

### 2.1 The 15-column instance row

Decoded by matching observed value ranges to the `categories` sizes (CholecT50
detection format: instrument and target each followed by a presence flag and a
4-value bounding box, which are not annotated in this export → `-1`):

| Col | Field | Range | Notes |
|----:|-------|-------|-------|
| 0 | **triplet** | `-1, 0..99` | 100 classes; `-1` = no triplet / background |
| 1 | instrument | `-1, 0..5` | 6 instruments |
| 2 | instrument presence | `1` | constant flag |
| 3–6 | instrument bbox (x,y,w,h) | `-1` | not annotated here |
| 7 | verb | `-1, 0..9` | 10 verbs |
| 8 | target | `-1, 0..14` | 15 targets |
| 9 | target presence | `1` | constant flag |
| 10–13 | target bbox (x,y,w,h) | `-1` | not annotated here |
| 14 | **phase** | `0..6` | 7 phases; constant across a frame's instances |

> **Only columns 0 (triplet) and 14 (phase) are used by the pilot.** Instrument,
> verb, target, presence flags and bounding boxes are ignored for now (they are
> available for future hierarchy / readout extensions).

> **Note on the original spec:** an earlier draft spec read phase from `row[0]`
> and triplet from `row[-1]` (reversed), assumed 16-element single-instance rows,
> and `.txt` files. All four were corrected against the data:
> `row[0]` = triplet, `row[-1]` = phase, 15-element multi-instance rows, JSON files.

### 2.2 Category vocabularies

- **instrument (6):** grasper, bipolar, hook, scissors, clipper, irrigator
- **verb (10):** grasp, retract, dissect, coagulate, clip, cut, aspirate, irrigate, pack, null_verb
- **target (15):** gallbladder, cystic_plate, cystic_duct, cystic_artery, cystic_pedicle, blood_vessel, fluid, abdominal_wall_cavity, liver, adhesion, omentum, peritoneum, gut, specimen_bag, null_target
- **triplet (100):** `<instrument, verb, target>` combinations, e.g. `0 = grasper,dissect,cystic_plate`
- **phase (7):** preparation, calot-triangle-dissection, clipping-and-cutting, gallbladder-dissection, gallbladder-packaging, cleaning-and-coagulation, gallbladder-extraction

---

## 3. Official split and our split

The `train/` and `test/` folders hold task `.jsonl` files
(`triplet_detection.jsonl`, `phase_recognition.jsonl`, …). The video membership
extracted from them:

- **Official train:** 45 videos (`VID01 … VID80`)
- **Official test:** 5 videos (`VID92, VID96, VID103, VID110, VID111`)
- No validation split is provided.

This repo (`configs/pilot.yaml`) holds out the **last 5 official-train videos**
(`VID74, 75, 78, 79, 80`) as validation:

| Split | Count | Video IDs |
|-------|------:|-----------|
| train | 40 | 1,2,4,5,6,8,10,12,13,14,15,18,22,23,25,26,27,29,31,32,35,36,40,42,43,47,48,49,50,51,52,56,57,60,62,65,66,68,70,73 |
| val   | 5  | 74,75,78,79,80 |
| test  | 5  | 92,96,103,110,111 |

The test set matches the official benchmark, so results stay comparable.

---

## 4. How the data flows through the code

```
videos/VIDxx/*.png ──(extract_features.py)──▶ features/VIDxx_features.pt
                                                  {features: (T,D), frame_ids: (T,)}
labels/VIDxx.json  ──(cholect50.py parser)───▶ aligned triplet multi-hot + phase
                                                  │
                            features + labels ────┴──▶ CholecT50FeatureDataset
                                                          │ sliding windows
                                                          ▼
                                                  DataLoader ──▶ train.py (Step 2)
```

### 4.1 Step 1 — feature extraction (`scripts/extract_features.py`)

- Reads `videos/VIDxx/*.png`, sorted (lexicographic order = numeric order),
  subsampled by `data.sample_rate` (= 1 here → all frames).
- A **frozen encoder** (`models/encoder.py`, ResNet-50 by default) maps each frame
  to a `D`-dim latent.
- Saves `features/VIDxx_features.pt` = `{"features": (T,D), "frame_ids": (T,)}`,
  where `frame_ids[i]` is the original frame index of feature row `i`.

### 4.2 Annotation parsing (`data/cholect50.py`)

- `_parse_label_json` reads the JSON and builds, indexed by **original frame id**:
  - `triplets_raw`: `(num_frames, 100)` **multi-hot** = union of `row[0]` over a
    frame's instances (`-1` ignored).
  - `phase_map`: `{frame_id: row[-1]}` (first valid phase; `-1` if missing).
- `_align_to_frames` resamples these onto the **feature timeline** using
  `frame_ids`. At `sample_rate: 1` this is an identity map, but it keeps labels
  correctly aligned if frames are ever subsampled (`feature row i` ↔ `frame_ids[i]`).

### 4.3 Windowed samples (`CholecT50FeatureDataset`)

For an anchor feature index `t` and horizon `h` (in frames), each sample is:

| Key | Shape | Meaning |
|-----|-------|---------|
| `context_features` | `(L, D)` | observed latents `z_{t-L+1:t}` |
| `current_triplet` | `(100,)` | multi-hot triplet at `t` (current action `a_t`) |
| `future_features` | `(D,)` | target latent `z_{t+h}` |
| `future_triplet` | `(100,)` | multi-hot triplet at `t+h` |
| `future_phase` | `()` | phase id at `t+h` (`-1` if missing) |
| `state_changed` | `()` | `1` if triplet set differs `t → t+h` |
| `phase_changed` | `()` | `1` if phase differs `t → t+h` |
| `valid` | `()` | `1` if the future target is in-bounds / annotated |
| `video_id`, `t_frame` | `()` | provenance |

Window construction guarantees both a full context (`t ≥ L-1`) and an in-bounds
future (`t + h ≤ T-1`), so out-of-range futures are never produced (the spec's
"validity mask for boundary cases" is enforced structurally).

Horizons are configured in **seconds** (`data.horizons_sec`) and converted to
frames using the effective fps (`fps / sample_rate` = 1 here), so `5s/10s/30s`
→ `5/10/30` frames.

### 4.4 Step 2 — forecasting (`scripts/train.py`)

- Trains predictors with a **pure latent-regression loss** (default
  `l2_normalized`) on `future_features`. Triplet/phase labels are **not** used as
  training signal in Step 2 (that is Step 4); they are used only to **stratify
  evaluation** into transition (`state_changed`) vs. static frames.
- `current_triplet` is reserved for **action conditioning** in Step 3 (collapsed
  to a scalar action index via `argmax`).

---

## 5. Fields used vs. reserved (pilot scope)

| Data field | Step 1–2 | Later steps |
|------------|:--------:|-------------|
| frames → latents | ✅ encoder input | — |
| triplet (col 0) | ✅ eval stratification, `current_triplet` | Step 3 action, Step 4 readout |
| phase (col 14) | ✅ eval (`phase_changed`) | Step 4 readout, Step 6 RSD |
| instrument / verb / target | ❌ | possible hierarchy / aux heads |
| bounding boxes | ❌ | not planned |
| `num_frames` → RSD | ❌ | Step 6 remaining-surgery-duration |
