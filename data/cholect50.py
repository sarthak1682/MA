"""CholecT50 annotation loading and sliding-window feature dataset.

Annotation format (verified on-server, SurgAgentGym CholecT50 export):
  Per-video JSON  (<labels_dir>/VIDxx.json):
      {
        "annotations": {
            "0": [[triplet, instrument, verb, ..., phase], [<another instance>], ...],
            "1": [[...]],
            ...
        },
        "num_frames": 1734, "fps": 1, "categories": {...}, ...
      }
      Each frame maps to a LIST of instance rows (15 ints each). A frame can hold
      multiple simultaneous instances. Per verified inspection of the data:
          row[0]  = triplet id   (0..99, or -1 for "no triplet"/background)
          row[-1] = phase id     (0..6; constant across instances of a frame)
      (NOTE: an earlier spec had triplet/phase reversed and the row length wrong;
       the mapping here was confirmed against the JSON `categories` metadata:
       triplet=100 classes, phase=7 classes.)

Feature files (pre-extracted by scripts/extract_features.py):
  <feature_dir>/VIDxx_features.pt  →  {"features": Tensor(T, D), "frame_ids": Tensor(T,)}

IMPORTANT — feature/annotation alignment:
  Features may be temporally subsampled (sample_rate > 1), so feature row i does
  NOT necessarily correspond to original frame i.  The extractor stores `frame_ids`
  giving the original frame index of each feature row.  Annotations (indexed by
  original frame id) are resampled onto the feature timeline using these
  `frame_ids`, guaranteeing label/feature alignment regardless of sampling rate.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
from torch import Tensor
from torch.utils.data import Dataset

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

NUM_TRIPLETS = 100
NUM_PHASES = 7

PHASE_NAMES = [
    "Preparation",
    "CalotTriangleDissection",
    "ClippingCutting",
    "GallbladderDissection",
    "GallbladderPackaging",
    "CleaningCoagulation",
    "GallbladderRetraction",
]

CHOLECT50_SPLITS: Dict[str, List[int]] = {
    "train": list(range(1, 41)),   # VID01-VID40
    "val":   list(range(41, 46)),  # VID41-VID45
    "test":  list(range(46, 51)),  # VID46-VID50
}

# Module-level cache so feature files are read from disk only once per process,
# even when many (horizon x predictor) dataset instances are constructed.
_FEATURE_CACHE: Dict[str, Dict[str, Tensor]] = {}


def _load_feature_file(path: Path) -> Dict[str, Tensor]:
    key = str(path)
    if key not in _FEATURE_CACHE:
        data = torch.load(path, weights_only=True)
        if "features" not in data:
            raise ValueError(f"Feature cache has no 'features' tensor: {path}")
        feats = data["features"]
        if not isinstance(feats, Tensor) or feats.ndim != 2 or feats.shape[0] == 0:
            raise ValueError(f"Expected non-empty (T,D) features in {path}, got {getattr(feats, 'shape', None)}")
        if not torch.isfinite(feats).all():
            raise ValueError(f"Feature cache contains NaN/Inf values: {path}")
        if "frame_ids" in data:
            frame_ids = data["frame_ids"]
            if frame_ids.ndim != 1 or len(frame_ids) != len(feats):
                raise ValueError(f"frame_ids/features length mismatch in {path}")
            if len(frame_ids) > 1 and not torch.all(frame_ids[1:] > frame_ids[:-1]):
                raise ValueError(f"frame_ids must be strictly increasing in {path}")
        _FEATURE_CACHE[key] = data
    return _FEATURE_CACHE[key]


def clear_feature_cache() -> None:
    _FEATURE_CACHE.clear()


# ---------------------------------------------------------------------------
# Annotation loading
# ---------------------------------------------------------------------------

@dataclass
class VideoAnnotations:
    video_id: int
    num_frames: int               # number of (sampled) feature rows
    triplets: np.ndarray          # (T, 100) float32 multi-hot, aligned to features
    phases: Optional[np.ndarray]  # (T,) int64, -1 for unlabelled; None if unavailable


# Column positions within an instance row (verified against JSON `categories`).
_TRIPLET_COL = 0
_PHASE_COL = -1


def _parse_label_json(path: Path) -> Tuple[np.ndarray, Dict[int, int]]:
    """Parse a per-video label JSON.

    Returns:
        triplets_raw: (max_fid+1, 100) float32 multi-hot, indexed by ORIGINAL
                      frame id (alignment to the feature timeline happens later).
        phase_map:    {original_frame_id: phase_id}  (phase_id in 0..6, or -1).
    """
    with open(path) as f:
        obj = json.load(f)

    ann = obj.get("annotations", {})
    if not ann:
        raise ValueError(f"No 'annotations' in label file: {path}")

    # Number of original frames: prefer explicit num_frames, else max key + 1.
    int_keys = [int(k) for k in ann.keys()]
    n_frames = int(obj.get("num_frames", max(int_keys) + 1))
    n_frames = max(n_frames, max(int_keys) + 1)

    triplets_raw = np.zeros((n_frames, NUM_TRIPLETS), dtype=np.float32)
    phase_map: Dict[int, int] = {}

    for k, instances in ann.items():
        fid = int(k)
        if not instances:
            continue
        phase_val = -1
        for inst in instances:
            if not inst:
                continue
            tid = int(inst[_TRIPLET_COL])
            if 0 <= tid < NUM_TRIPLETS:
                triplets_raw[fid, tid] = 1.0
            # phase is constant across instances; take the first valid one
            pid = int(inst[_PHASE_COL])
            if phase_val == -1 and 0 <= pid < NUM_PHASES:
                phase_val = pid
        phase_map[fid] = phase_val

    return triplets_raw, phase_map


def _align_to_frames(
    triplets_raw: np.ndarray,
    phase_map: Optional[Dict[int, int]],
    frame_ids: np.ndarray,
) -> Tuple[np.ndarray, Optional[np.ndarray]]:
    """Resample raw annotations onto the feature timeline given by `frame_ids`.

    Args:
        triplets_raw: (N_orig, 100) multi-hot indexed by original frame id.
        phase_map:    {original_frame_id: phase_id} or None.
        frame_ids:    (T,) original frame index of each feature row.

    Returns:
        triplets_aligned: (T, 100)
        phases_aligned:   (T,) int64 with -1 for missing, or None.
    """
    T = len(frame_ids)
    n_orig = triplets_raw.shape[0]

    triplets_aligned = np.zeros((T, NUM_TRIPLETS), dtype=np.float32)
    for i, fid in enumerate(frame_ids):
        if 0 <= fid < n_orig:
            triplets_aligned[i] = triplets_raw[fid]
        # frames beyond the annotation range stay all-zero (background)

    phases_aligned: Optional[np.ndarray] = None
    if phase_map is not None:
        phases_aligned = np.full(T, fill_value=-1, dtype=np.int64)
        for i, fid in enumerate(frame_ids):
            if fid in phase_map:
                phases_aligned[i] = phase_map[fid]

    return triplets_aligned, phases_aligned


def load_video_annotations(
    labels_dir: Path,
    video_id: int,
    frame_ids: np.ndarray,
) -> VideoAnnotations:
    """Load and frame-align triplet + phase annotations for one video."""
    label_path = Path(labels_dir) / f"VID{video_id:02d}.json"
    triplets_raw, phase_map = _parse_label_json(label_path)

    triplets, phases = _align_to_frames(triplets_raw, phase_map, frame_ids)

    return VideoAnnotations(
        video_id=video_id,
        num_frames=len(frame_ids),
        triplets=triplets,
        phases=phases,
    )


# ---------------------------------------------------------------------------
# Dataset
# ---------------------------------------------------------------------------

class CholecT50FeatureDataset(Dataset):
    """Sliding-window dataset over pre-extracted CholecT50 frame features.

    Each sample corresponds to a single (video, anchor_frame t, horizon h) triple,
    where t indexes the (subsampled) feature timeline.  Annotations are aligned to
    that timeline at construction via the feature file's `frame_ids`.

    Sample keys (dict, compatible with default DataLoader collate):
        context_features  : (L, D)  — observed latent context z_{t-L+1 : t+1}
        current_triplet   : (100,)  — multi-hot triplet at time t (current action)
        future_features   : (D,)    — ground-truth future latent z_{t+h}
        future_triplet    : (100,)  — multi-hot triplet at time t+h
        future_phase      : ()      — phase id at t+h, -1 if unavailable
        state_changed     : ()      — bool: triplet changed between t and t+h?
        phase_changed     : ()      — bool: phase changed between t and t+h?
        valid             : ()      — bool: future target fully annotated?
        video_id          : ()      — int video identifier
        t_frame           : ()      — int anchor feature index
    """

    def __init__(
        self,
        feature_dir: Path,
        labels_dir: Path,
        video_ids: List[int],
        context_len: int,
        horizon: int,               # horizon in (sampled) frames
    ) -> None:
        super().__init__()
        self.context_len = context_len
        self.horizon = horizon
        self._feature_dim: Optional[int] = None

        self._features: Dict[int, Tensor] = {}
        self._annotations: Dict[int, VideoAnnotations] = {}
        self._index: List[Tuple[int, int]] = []  # (video_id, t)

        feature_dir = Path(feature_dir)
        labels_dir = Path(labels_dir)

        for vid in video_ids:
            feat_path = feature_dir / f"VID{vid:02d}_features.pt"
            if not feat_path.exists():
                print(f"[CholecT50FeatureDataset] WARNING: {feat_path} not found - skipping VID{vid:02d}")
                continue

            data = _load_feature_file(feat_path)
            feats: Tensor = data["features"]                # (T, D)
            T_feat = feats.shape[0]

            # frame_ids tells us which original frame each feature row came from.
            # Fall back to identity (0..T-1) for legacy feature files.
            if "frame_ids" in data:
                frame_ids = data["frame_ids"].cpu().numpy().astype(np.int64)
            else:
                frame_ids = np.arange(T_feat, dtype=np.int64)

            self._features[vid] = feats
            if self._feature_dim is None:
                self._feature_dim = int(feats.shape[1])
            elif int(feats.shape[1]) != self._feature_dim:
                raise ValueError(
                    f"Mixed feature dimensions: VID{vid:02d} has {feats.shape[1]}, "
                    f"expected {self._feature_dim}. Clear or separate encoder caches."
                )

            ann = load_video_annotations(labels_dir, vid, frame_ids)
            self._annotations[vid] = ann

            # Valid anchor frames: need full context and future target in bounds.
            start = context_len - 1          # earliest t with a full context window
            end   = T_feat - horizon - 1     # latest t where z_{t+h} exists
            for t in range(start, end + 1):
                self._index.append((vid, t))

    @property
    def feature_dim(self) -> Optional[int]:
        return self._feature_dim

    def __len__(self) -> int:
        return len(self._index)

    def __getitem__(self, idx: int) -> Dict:
        vid, t = self._index[idx]
        L = self.context_len
        h = self.horizon

        feats = self._features[vid]      # (T, D)
        ann   = self._annotations[vid]

        context      = feats[t - L + 1 : t + 1].clone()   # (L, D)
        future_feats = feats[t + h].clone()               # (D,)

        current_triplet = torch.from_numpy(ann.triplets[t].copy())
        future_triplet  = torch.from_numpy(ann.triplets[t + h].copy())

        has_phase = ann.phases is not None
        cur_phase    = int(ann.phases[t])     if has_phase else -1
        future_phase = int(ann.phases[t + h]) if has_phase else -1

        state_changed = torch.tensor(
            not np.array_equal(ann.triplets[t], ann.triplets[t + h]),
            dtype=torch.bool,
        )
        phase_changed = torch.tensor(
            bool(has_phase and cur_phase >= 0 and future_phase >= 0 and cur_phase != future_phase),
            dtype=torch.bool,
        )
        valid = torch.tensor(
            bool((not has_phase) or future_phase >= 0),
            dtype=torch.bool,
        )

        return {
            "context_features": context,
            "current_triplet":  current_triplet,
            "future_features":  future_feats,
            "future_triplet":   future_triplet,
            "future_phase":     torch.tensor(future_phase, dtype=torch.long),
            "state_changed":    state_changed,
            "phase_changed":    phase_changed,
            "valid":            valid,
            "video_id":         torch.tensor(vid, dtype=torch.long),
            "t_frame":          torch.tensor(t,   dtype=torch.long),
        }
