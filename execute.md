# Running the Pilot (Steps 1 & 2) on the DBS SLURM Cluster

End-to-end commands to extract features (Step 1) and train/evaluate predictors
(Step 2). Read the **cluster rules** box first — breaking them can suspend your
account.

---

## Cluster rules (must follow)

- **Login node `madeira` is submit-only.** Never run Python / training directly
  on it. All compute goes through SLURM (`sbatch` or `srun`).
- **Stud accounts:** use partition **`minor`** (unlimited concurrent jobs) or
  **`major`** (one job at a time). **Never `-p all`** — it is forbidden.
- **No `sudo`.** Use a Python **venv** (no system installs).
- **Big data → `/nfs/data8`** (writable; `/home` is nearly full). Put the feature
  cache there.
- Required `#SBATCH` header style is already baked into `slurm/*.sh`.

The `minor` partition has 1080Ti / 2080 / 2080Ti GPUs; `--gres=gpu:1` (generic)
is correct and already set in the job scripts.

---

## 0. Connect and start a persistent tmux session

`tmux` keeps your monitoring session alive if your SSH drops (jobs themselves run
under SLURM regardless, but tmux is convenient for tailing logs).

```bash
ssh parikh@madeira.dbs.ifi.lmu.de        # password: <your password>

tmux new -s ma                            # create session  (reattach: tmux attach -t ma)
# detach anytime with:  Ctrl-b then d
```

---

## 1. One-time storage setup

Storage rule of thumb: **code in `~/MA`** (tiny), **big artifacts on
`/nfs/data8/parikh`** (feature cache, etc.). `/home` is a shared filesystem
that is ~97% full *across all users* — your own repo is only a few hundred MB,
but large outputs still belong on `data8`.

The config is already wired for this; you only need to (re)create the dataset
symlink and the scratch dir if they are missing:

```bash
# Dataset symlink: datasets/cholect50 -> the read-only dataset on data8
ln -sfn /nfs/data8/jingpei/vitagent/SurgAgentGym/data/cholect50 ~/MA/datasets/cholect50

# Personal scratch for the feature cache (config points here already)
mkdir -p /nfs/data8/parikh/cholect50_features
```

> The symlink resolves on the **cluster nodes** (madeira/workers), where
> `/nfs/data8` is mounted with the real data. It will look broken on the `mafia`
> dev node — that is expected; jobs run on the cluster.

Config values already set for you (`configs/pilot.yaml`): `data.root:
datasets/cholect50`, `labels_dir: labels`, `fps: 1`, `sample_rate: 1`, the
40 / 5 / 5 splits, and `features.cache_dir: /nfs/data8/parikh/cholect50_features`.

The Python **venv** is created automatically on the first SLURM job (in
`~/MA/venv`, with CUDA 11.8 PyTorch). You do **not** create it on the login node.

---

## 2. Step 1 — Extract features

The config uses the **SurgMotion** encoder by default (`features.encoder:
surgmotion`). There are two extractor paths; pick one.

### 2a. SurgMotion (default, V-JEPA2 clip encoder)

One-time setup — builds a dedicated venv on `/nfs/data8` and downloads the gated
checkpoint (needs your HF token with read access to `CAIR-HKISI/SurgMotion`):

```bash
cd ~/MA
HF_TOKEN=hf_xxx sbatch -p minor slurm/setup_surgmotion.sh
tail -f ~/MA/res_sm_setup.txt        # ends with "SMOKE OK z.shape = (1, 1024)"
```

Then extract clip features (one pooled latent per frame, 64-frame causal clips):

```bash
sbatch -p minor slurm/extract_surgmotion.sh all
tail -f ~/MA/res_sm_extract.txt
```

> **Memory:** ViT-L on 64×256² clips can OOM on `minor` GPUs (~11 GB). If you see
> CUDA OOM, either set `features.surgmotion.batch_size: 1` in the config, or run
> on the bigger-GPU `major` partition (one stud job at a time):
> `sbatch -p major slurm/extract_surgmotion.sh`. ViT-g needs `major` + xformers.

### 2b. ResNet-50 baseline (per-frame, fast sanity option)

Set `features.encoder: resnet50` and `features.dim: 2048` in the config, then:

```bash
cd ~/MA
sbatch -p minor slurm/extract_features.sh all      # all 50 videos
tail -f ~/MA/res_extract.txt
```

> The first per-frame job also builds `~/MA/venv` (CUDA 11.8 PyTorch).
> `all` = train+val+test; you can also pass `train`, `val`, or `test`.

### Verify either way

```bash
squeue -p minor -u $USER                        # job state (PD pending / R running)
ls -lh /nfs/data8/parikh/cholect50_features/    # expect 50 × VIDxx_features.pt
```

> Whichever encoder you use, the output format is identical
> (`{features: (T,D), frame_ids: (T,)}`), so Step 2 is unchanged — just make sure
> `features.dim` matches (`1024` for SurgMotion ViT-L, `2048` for ResNet-50).

---

## 3. Step 2 — Train & evaluate predictors

Runs all predictors (`copy_last`, `linear`, `mlp`, `gru`) across all horizons
(5 s / 10 s / 30 s):

```bash
cd ~/MA
sbatch -p minor slurm/train.sh
```

Single predictor / horizon (faster sanity run):

```bash
PREDICTOR=mlp HORIZON=10 sbatch -p minor slurm/train.sh
```

Monitor and read results:

```bash
squeue -p minor -u $USER
tail -f ~/MA/res_train.txt                 # training log + final summary table
cat ~/MA/outputs/results.csv               # machine-readable metrics
ls  ~/MA/outputs/*/best.pt                  # saved checkpoints
```

The summary reports, per predictor × horizon: `cos`, `mse`, and the
transition-stratified `cos_trans` / `cos_static` (the key Step-2 signal is
whether the learned models beat `copy_last`, especially on `cos_trans`).

---

## 4. Interactive mode (for debugging only)

Grab an interactive GPU shell on a compute node (allowed — this is still SLURM,
not the login node):

```bash
srun -p minor --gres=gpu:1 --time=1:00:00 --pty bash

# now ON a worker node:
cd ~/MA
source venv/bin/activate                   # venv must already exist (from a prior job)
python -c "import torch; print(torch.cuda.is_available(), torch.cuda.get_device_name(0))"

# e.g. one quick horizon to iterate fast:
python scripts/train.py --predictor mlp --horizon 5
exit                                        # releases the allocation
```

If the venv does not exist yet, create it here once:

```bash
python3 -m venv venv && source venv/bin/activate
pip install -U pip setuptools wheel
pip install torch torchvision torchaudio --extra-index-url https://download.pytorch.org/whl/cu121
pip install -r requirements.txt
```

---

## 5. Handy SLURM commands

```bash
squeue -p minor -u $USER         # your jobs on minor
scancel <JOBID>                  # cancel a job
scancel -u $USER                 # cancel all your jobs
sinfo -p minor -o "%n %G %t"     # node / GPU / state on minor
scontrol show job <JOBID>        # full job detail (why pending, etc.)
sacct -j <JOBID> --format=JobID,State,Elapsed,MaxRSS   # post-mortem
```

---

## 6. Order to read the code for manual verification

Read in this order — it follows the data flow, so each file builds on the last.

| # | File | What to check |
|---|------|---------------|
| 1 | `dataset.md` | Ground truth for the data: layout, 15-column row, **triplet = col 0**, **phase = col 14**, splits. |
| 2 | `configs/pilot.yaml` | Paths, `fps/sample_rate`, `context_len`, `horizons_sec`, split video IDs, `training.loss`. |
| 3 | `data/cholect50.py` | **Core correctness.** `_parse_label_json` (multi-hot triplet from col 0, phase from col -1), `_align_to_frames` (uses `frame_ids` → label/feature alignment), `CholecT50FeatureDataset` window bounds and the sample dict. |
| 4 | `models/encoder.py` | `SurgMotionEncoder` (V-JEPA2 ViT-L: builds vit, loads ckpt key `encoder`, pools tokens → `z_t`) and the per-frame `SurgicalEncoder` (ResNet-50). |
| 5a | `scripts/extract_surgmotion.py` | **Step 1 (default).** Causal 64-frame clip per timestamp at 1 fps, ImageNet-norm, frozen SurgMotion → pooled `z_t`, `{features, frame_ids}` per video. Check `build_clip_indices` (padding) and `_pool`. |
| 5b | `scripts/extract_features.py` | Step 1 (ResNet baseline): per-frame globbing + dump, same output format. |
| 6 | `models/memory.py` | Temporal memory (mean-pool default; GRU/last-frame options); `out_dim`. |
| 7 | `models/predictor.py` | The four predictors: `CopyLast`, `Linear` (no params), `MLP`, `GRU`; `build_predictor` factory; action path is wired but **off** in Step 2. |
| 8 | `scripts/train.py` | Step 2 orchestration: `build_loaders` (one per horizon, reused), **pure latent loss** `latent_loss`, `MetricAccumulator` (transition stratification), `train_learned`, `run_predictor`, CSV + table output. |
| 9 | `models/readout.py` | Reserved for **Step 4** (triplet/phase heads). Not trained in Step 2 — skim only. |

Quick correctness checks to confirm by eye:
- In `data/cholect50.py`: triplet comes from `inst[_TRIPLET_COL]` (`0`) and phase
  from `inst[_PHASE_COL]` (`-1`) — **not** reversed.
- Window indices guarantee a full context (`t ≥ L-1`) and in-bounds future
  (`t+h ≤ T-1`), so boundary cases are excluded structurally.
- `scripts/train.py` loss uses only `future_features` (latents) — triplet/phase
  are used for **evaluation stratification only**, never as a Step-2 training
  signal.
- `models/encoder.py` `SurgMotionEncoder` mirrors SurgMotion's own
  `vit_encoder_multiclip.init_module`: same `vit_large(img_size=256,
  num_frames=64, patch_size=16, tubelet_size=2, uniform_power=True,
  use_rope=True)` build, checkpoint key `encoder`, `module.`/`backbone.` prefix
  stripping, `strict=False`. The only thing we add is the pooling of the
  `[B, N, D]` tokens to a single `z_t` (default: spatial mean of the last
  temporal token group). The `setup_surgmotion.sh` smoke test prints
  `z.shape = (1, 1024)` if the load + forward are correct.
