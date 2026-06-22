"""Step 1 (SurgMotion variant) - clip-based feature extraction.

SurgMotion is a V-JEPA2 video ViT: it encodes a CLIP of `clip_frames` frames
(default 64) at 1 fps, where the LAST frame is the "current" timestamp and the
preceding frames are causal temporal context. We follow that setting exactly and
produce ONE pooled latent z_t per frame t, so the downstream Step-2 pipeline
(memory + predictor over a z_t sequence) is unchanged.

For each video:
  - load all frames once (decoded + resized + center-cropped to uint8),
  - for each anchor t, gather a causal clip [t-(F-1) .. t] (padded at the start),
  - normalise (ImageNet stats) and run the frozen SurgMotion encoder,
  - pool tokens -> z_t (embed_dim,),
  - save {"features": (T, D), "frame_ids": (T,)} to the feature cache, matching
    the format produced by scripts/extract_features.py.

Requires the SurgMotion repo on PYTHONPATH (SURGMOTION_REPO) and its deps.

Usage:
    SURGMOTION_REPO=/nfs/data8/parikh/SurgMotion_repo \
    python scripts/extract_surgmotion.py --config configs/pilot.yaml --split all
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import List

import numpy as np
import torch
from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import yaml
from models.encoder import build_surgmotion_encoder

IMAGENET_MEAN = torch.tensor([0.485, 0.456, 0.406]).view(3, 1, 1, 1)
IMAGENET_STD  = torch.tensor([0.229, 0.224, 0.225]).view(3, 1, 1, 1)


# ---------------------------------------------------------------------------
# Frame loading (decode each frame once, store as uint8 CHW)
# ---------------------------------------------------------------------------

def load_video_frames_uint8(
    video_dir: Path, frame_ext: str, img_size: int, sample_rate: int
) -> tuple[torch.Tensor, List[int]]:
    """Return (frames_u8 [T,3,img,img] uint8, frame_ids) for one video."""
    from PIL import Image
    import torchvision.transforms.functional as TF

    paths = sorted(video_dir.glob(f"*.{frame_ext}"))
    if not paths:
        paths = sorted(video_dir.glob("*.jpg"))
    if not paths:
        raise FileNotFoundError(f"No frames in {video_dir}")
    paths = paths[::sample_rate]
    frame_ids = [int(p.stem) for p in paths]

    out = torch.empty((len(paths), 3, img_size, img_size), dtype=torch.uint8)
    for i, p in enumerate(paths):
        img = Image.open(p).convert("RGB")
        img = TF.resize(img, img_size)              # shorter side -> img_size
        img = TF.center_crop(img, [img_size, img_size])
        out[i] = TF.pil_to_tensor(img)              # uint8 [3,H,W]
    return out, frame_ids


def build_clip_indices(t: int, clip_frames: int, n: int, pad_mode: str) -> List[int]:
    """Causal clip [t-(F-1) .. t] with start padding for early frames."""
    idx = list(range(t - clip_frames + 1, t + 1))
    if pad_mode == "anchor":          # SurgMotion doc: repeat the current (last) frame
        return [j if j >= 0 else t for j in idx]
    # default "edge": clamp to the first available frame
    return [max(j, 0) for j in idx]


def clip_to_tensor(frames_u8: torch.Tensor, indices: List[int]) -> torch.Tensor:
    """Gather + normalise a clip -> [3, F, H, W] float."""
    clip = frames_u8[torch.tensor(indices)].float() / 255.0   # [F,3,H,W]
    clip = clip.permute(1, 0, 2, 3)                            # [3,F,H,W]
    return (clip - IMAGENET_MEAN) / IMAGENET_STD


# ---------------------------------------------------------------------------
# Extraction
# ---------------------------------------------------------------------------

@torch.no_grad()
def extract_video(encoder, frames_u8, frame_ids, clip_frames, pad_mode,
                  batch_size, device, use_bf16) -> torch.Tensor:
    n = frames_u8.shape[0]
    feats: List[torch.Tensor] = []
    for start in range(0, n, batch_size):
        anchors = range(start, min(start + batch_size, n))
        clips = torch.stack([
            clip_to_tensor(frames_u8, build_clip_indices(t, clip_frames, n, pad_mode))
            for t in anchors
        ]).to(device, non_blocking=True)            # [B,3,F,H,W]
        # Construct a fresh context per batch. BF16 is a CUDA extraction option;
        # keeping CPU smoke tests in FP32 avoids a mismatched CUDA autocast.
        autocast = (
            torch.autocast(device_type="cuda", dtype=torch.bfloat16)
            if use_bf16 and device.type == "cuda" else _nullctx()
        )
        with autocast:
            z = encoder.extract(clips)               # [B, D]
        feats.append(z.float().cpu())
    return torch.cat(feats, dim=0)                   # [n, D]


class _nullctx:
    def __enter__(self): return None
    def __exit__(self, *a): return False


def parse_args():
    p = argparse.ArgumentParser(description="SurgMotion clip-based feature extraction.")
    p.add_argument("--config", default="configs/pilot.yaml")
    p.add_argument("--split", default="all", choices=["train", "val", "test", "all"])
    p.add_argument("--overwrite", action="store_true")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    with open(args.config) as f:
        cfg = yaml.safe_load(f)

    data_cfg = cfg["data"]
    feat_cfg = cfg["features"]
    sm = feat_cfg["surgmotion"]

    data_root   = Path(data_cfg["root"])
    frame_dir   = data_root / data_cfg["frame_dir"]
    frame_ext   = data_cfg.get("frame_ext", "png")
    sample_rate = data_cfg.get("sample_rate", 1)
    cache_dir   = Path(feat_cfg["cache_dir"])
    cache_dir.mkdir(parents=True, exist_ok=True)

    img_size    = sm.get("resolution", 256)
    clip_frames = sm.get("clip_frames", 64)
    pad_mode    = sm.get("pad_mode", "edge")
    batch_size  = sm.get("batch_size", 2)
    use_bf16    = sm.get("use_bf16", True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")

    encoder = build_surgmotion_encoder(
        checkpoint=sm["checkpoint"],
        repo_path=sm.get("repo_path"),
        model_name=sm.get("model_name", "vit_large"),
        img_size=img_size,
        num_frames=clip_frames,
        patch_size=sm.get("patch_size", 16),
        tubelet_size=sm.get("tubelet_size", 2),
        uniform_power=sm.get("uniform_power", True),
        use_rope=sm.get("use_rope", True),
        pool=sm.get("pool", "last_frame"),
    ).to(device)
    encoder.eval()
    print(f"SurgMotion encoder: {sm.get('model_name','vit_large')}  embed_dim={encoder.embed_dim}  "
          f"clip_frames={clip_frames}  pool={sm.get('pool','last_frame')}  pad={pad_mode}")

    if args.split == "all":
        video_ids = data_cfg["splits"]["train"] + data_cfg["splits"]["val"] + data_cfg["splits"]["test"]
    else:
        video_ids = data_cfg["splits"][args.split]

    for vid in video_ids:
        out_path = cache_dir / f"VID{vid:02d}_features.pt"
        if out_path.exists() and not args.overwrite:
            print(f"[VID{vid:02d}] exists, skip (--overwrite to redo)")
            continue
        vdir = frame_dir / f"VID{vid:02d}"
        if not vdir.exists():
            print(f"[VID{vid:02d}] WARNING: missing frame dir {vdir}")
            continue

        print(f"[VID{vid:02d}] loading frames ...", flush=True)
        frames_u8, frame_ids = load_video_frames_uint8(vdir, frame_ext, img_size, sample_rate)
        print(f"[VID{vid:02d}] encoding {frames_u8.shape[0]} clips ...", flush=True)
        feats = extract_video(encoder, frames_u8, frame_ids, clip_frames, pad_mode,
                              batch_size, device, use_bf16)
        torch.save(
            {
                "features": feats,
                "frame_ids": torch.tensor(frame_ids, dtype=torch.long),
                "encoder": "surgmotion",
                "model_name": sm.get("model_name", "vit_large"),
                "pool": sm.get("pool", "last_frame"),
                "clip_frames": clip_frames,
                "sample_rate": sample_rate,
            },
            out_path,
        )
        print(f"[VID{vid:02d}] saved {tuple(feats.shape)} -> {out_path}")

    print("SurgMotion feature extraction complete.")


if __name__ == "__main__":
    main()
