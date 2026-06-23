# MA — Surgical Latent World Model (Pilot)

A semantic latent world model for surgical videos.  
The model learns how the surgical scene evolves in latent space and uses the predicted future trajectory for downstream anticipation tasks (action triplets, phases, remaining surgery duration).

This repository contains the **Stage 0 pilot**: Steps 1 and 2 of the plan.

---

## Stage 0 scope

| Step | What |
|------|------|
| **Step 1** | Data & feature preparation — extract and cache per-timestamp latents from CholecT50 with a frozen encoder (SurgMotion clip ViT by default) |
| **Step 2** | Future latent forecasting — train and evaluate predictors; compare copy-last, linear, MLP, GRU across horizons 5 s / 10 s / 30 s |

Steps 3–6 (action conditioning, readout utility, rollout, RSD) come after the core latent prediction is validated.

---

## Cluster setup

```bash
# madeira is submit-only: do not run Python, pip, extraction, or training here.
ssh parikh@madeira.dbs.ifi.lmu.de
cd ~/MA

# One-time paths (large artifacts stay on /nfs/data8)
ln -sfn /nfs/data8/jingpei/vitagent/SurgAgentGym/data/cholect50 datasets/cholect50
mkdir -p /nfs/data8/parikh/cholect50_features
```

The SLURM scripts activate or create their required virtual environments on a
compute node. Never use `sudo`, never run compute on `madeira`, and never submit
to the forbidden `all` partition. See [`execute.md`](execute.md) and
[`cluster_instructions.md`](cluster_instructions.md).

---

## Configuration

`configs/pilot.yaml` is preset for the on-server dataset:

```yaml
data:
  root: "datasets/cholect50"
  ...
```

Key fields:

| Field | Meaning |
|-------|---------|
| `data.root` | Path to the CholecT50 dataset directory |
| `data.sample_rate` | Keep every Nth stored frame (`1` here; frames are already 1 fps) |
| `data.context_len` | Number of context frames L |
| `data.horizons_sec` | Prediction horizons in seconds |
| `features.encoder` | `surgmotion` (default, V-JEPA2 clip ViT) / `resnet50` / `vit_b_16` |
| `predictor.use_action` | `false` (Step 2) → `true` (Step 3) |

---

## Step 1 — Extract features

Default encoder is **SurgMotion** (V-JEPA2 clip ViT). See [`execute.md`](execute.md)
for the full cluster runbook (HF token, venv, partitions).

```bash
# SurgMotion (default): one-time setup (venv + gated weights), then extract
HF_TOKEN=hf_xxx sbatch -p minor slurm/setup_surgmotion.sh
sbatch -p minor slurm/extract_surgmotion.sh all

# ResNet-50 baseline (set features.encoder: resnet50, dim: 2048)
sbatch -p minor slurm/extract_features.sh all
```

Output (either path): `<cache_dir>/VIDxx_features.pt` with `features` (T, D),
`frame_ids` (T,), and encoder provenance metadata. SurgMotion encodes a 64-frame
causal clip per timestamp at 1 fps and pools to one latent `z_t`; the prior 63
frames are temporal context. Legacy caches containing only `features` and
`frame_ids` remain supported.

---

## Step 2 — Train predictors

Step 2 is **pure latent forecasting**: the only training signal is a latent
regression loss between the predicted future latent `ẑ_{t+h}` and the true future
latent `z_{t+h}`. No downstream readout heads are trained here — that is Step 4 —
so the core question stays unconfounded.

```bash
# On madeira: run all predictors × all horizons on a compute node
cd ~/MA
sbatch -p major --qos=major_student --time=24:00:00 slurm/train.sh

# Smaller smoke run
PREDICTOR=mlp HORIZON=10 \
  sbatch -p major --qos=major_student --time=04:00:00 slurm/train.sh

# Monitor
tail -f ~/MA/res_train.txt
```

Before constructing windows, the loader validates every cached feature file:
features must be finite and two-dimensional, `frame_ids` must be aligned and
strictly increasing, and all videos must use the same feature dimension.

Reported test metrics (written to `outputs/results.csv`):

| Metric | Meaning |
|--------|---------|
| `nmse` | MSE between L2-normalized predicted and target latents (primary) |
| `cos` | cosine similarity `cos(ẑ_{t+h}, z_{t+h})` (scale-invariant) |
| `mse` | raw per-dim L2 distance (absolute degradation vs. horizon) |
| `cos_trans` | cosine on **transition** samples (triplet changes `t → t+h`) |
| `cos_static` | cosine on **static** samples (triplet unchanged) |

The transition/static split directly answers the plan's question of whether the
learned model beats copy-last *around transitions* (where copy-last is weakest).

Checkpoints are saved to `outputs/<predictor>_h<N>s/best.pt` (selected by best
validation cosine).

The run also writes `outputs/comparison.csv` and `outputs/comparison.md`. These
rank predictors independently at each horizon and report deltas against
copy-last, including the transition-only cosine delta. Positive deltas always
mean improvement. To regenerate them from an existing results file:

```bash
# Run on an allocated compute node, not directly on madeira.
python scripts/compare_results.py --results outputs/results.csv
```

The linear baseline uses constant-velocity extrapolation scaled to the complete
future horizon, `z_t + h(z_t - z_{t-1})`. The GRU comparison uses recurrent
temporal memory over the context window; the MLP uses the configured pooled
memory.

---

## Repository layout

```
MA/
├── configs/
│   └── pilot.yaml          — main configuration
├── data/
│   └── cholect50.py        — annotation loading + sliding-window dataset
├── models/
│   ├── encoder.py          — frozen encoders: SurgMotion (V-JEPA2 clip ViT) + ResNet50/ViT
│   ├── memory.py           — temporal memory (mean-pool / GRU)
│   ├── predictor.py        — future latent predictors (copy-last, linear, MLP, GRU)
│   └── readout.py          — downstream heads (triplet, phase)
├── scripts/
│   ├── extract_surgmotion.py — Step 1 (default): SurgMotion clip feature extraction
│   ├── extract_features.py — Step 1 (baseline): per-frame feature extraction
│   ├── train.py            — Step 2: training + evaluation
│   └── compare_results.py  — rankings and deltas against copy-last
├── slurm/
│   ├── setup_surgmotion.sh   — one-time: venv + download gated weights
│   ├── extract_surgmotion.sh
│   ├── extract_features.sh
│   └── train.sh
├── tests/
│   └── test_comparison.py  — comparison, metric, and linear-baseline tests
└── requirements.txt
```

---

## Dataset (verified on-server)

See [`dataset.md`](dataset.md) for the full schema, the 15-column row decode, the
category vocabularies, and the complete data→code flow.

Root: `/nfs/data8/jingpei/vitagent/SurgAgentGym/data/cholect50`

```
cholect50/
├── videos/VIDxx/000000.png, 000001.png, ...   # frames at 1 fps (6-digit names)
├── labels/VIDxx.json                           # per-video annotations
├── train/ , test/                              # official split .jsonl files
```

Label JSON (`labels/VIDxx.json`):
```json
{
  "annotations": {
    "0": [[7, 0, 1, -1, -1, -1, -1, 0, 0, 1, -1, -1, -1, -1, 0]],
    "1": [[7, ...], [96, ...]]
  },
  "num_frames": 1734, "fps": 1, "categories": {...}
}
```
Each frame maps to a **list of instance rows** (15 ints; a frame may hold several
simultaneous instances). Verified against the JSON `categories` metadata
(triplet = 100 classes, phase = 7 classes):

| Column | Meaning |
|--------|---------|
| `row[0]` | **triplet id** (0–99, or −1 = no triplet / background) |
| `row[-1]` | **phase id** (0–6, constant across a frame's instances) |

The parser builds a 100-way **multi-hot triplet** vector per frame (union over
instances) and takes the single phase id. (An earlier draft spec had triplet and
phase reversed and assumed a single instance — both corrected here.)

**Official split:** 45 train / 5 test videos with non-contiguous IDs
(up to `VID111`). We hold out the last 5 official-train videos as validation,
giving 40 train / 5 val / 5 test (see `configs/pilot.yaml`).

**Label/feature alignment:** features may be temporally subsampled
(`data.sample_rate > 1`), so feature row `i` is not necessarily original frame
`i`. The extractor stores `frame_ids` with each feature file, and the dataset
resamples annotations onto the feature timeline using them. At the server's 1 fps
(`sample_rate: 1`) this is an identity mapping, but the mechanism keeps labels
aligned if you ever subsample. If the annotation format changes, only the parser
in `data/cholect50.py` needs updating.

---

## Key research question (Step 2)

> Can future surgical latent states be predicted **better than copy-last** or linear extrapolation,  
> especially at longer horizons and around action/phase transitions?

The primary metric is normalized latent MSE. Secondary metrics are overall
cosine similarity and cosine similarity on transition/static subsets. Future
triplet and phase readouts belong to Step 4 and are intentionally not trained in
this pilot stage.
