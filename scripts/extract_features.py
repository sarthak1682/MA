"""Step 1 – Feature extraction.

Extracts per-frame features from CholecT50 using a frozen encoder and saves
them as .pt files in the feature cache directory.

Expected frame directory layout:
    <data.root>/<data.frame_dir>/VIDxx/000000000.png
                                       000000001.png
                                       ...

Frame filenames are sorted lexicographically to determine temporal order.
Frames are subsampled by sample_rate (e.g., sample_rate=25 at 25fps → 1fps).

Output:
    <features.cache_dir>/VIDxx_features.pt
        {
            "features":  Tensor(T, D),   # T subsampled frames
            "frame_ids": Tensor(T,),     # original frame indices (before subsampling)
        }

Usage:
    python scripts/extract_features.py --config configs/pilot.yaml [--split train]
"""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

import torch
import torchvision.transforms as T
from torch.utils.data import DataLoader, Dataset
from tqdm import tqdm

# Allow imports from project root
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import yaml
from models.encoder import build_encoder

# ---------------------------------------------------------------------------
# Image transforms (ImageNet normalisation – used for all torchvision backbones)
# ---------------------------------------------------------------------------

IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD  = [0.229, 0.224, 0.225]

DEFAULT_TRANSFORM = T.Compose([
    T.Resize(256),
    T.CenterCrop(224),
    T.ToTensor(),
    T.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
])


# ---------------------------------------------------------------------------
# Frame dataset for a single video
# ---------------------------------------------------------------------------

class VideoFrameDataset(Dataset):
    """Loads pre-extracted frames from a per-video directory."""

    def __init__(self, frame_dir: Path, frame_ext: str = "png", sample_rate: int = 1) -> None:
        self.transform = DEFAULT_TRANSFORM
        all_frames = sorted(frame_dir.glob(f"*.{frame_ext}"))
        if not all_frames:
            # Also try jpg
            all_frames = sorted(frame_dir.glob("*.jpg"))
        if not all_frames:
            raise FileNotFoundError(f"No .{frame_ext} frames found in {frame_dir}")

        # Subsample
        self.frames = all_frames[::sample_rate]
        self.frame_ids = [int(f.stem) for f in self.frames]

    def __len__(self) -> int:
        return len(self.frames)

    def __getitem__(self, idx: int):
        from PIL import Image
        img = Image.open(self.frames[idx]).convert("RGB")
        return self.transform(img), self.frame_ids[idx]


# ---------------------------------------------------------------------------
# Extraction
# ---------------------------------------------------------------------------

@torch.no_grad()
def extract_video_features(
    encoder,
    video_dir: Path,
    frame_ext: str,
    sample_rate: int,
    batch_size: int,
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return (features, frame_ids) for one video."""
    ds     = VideoFrameDataset(video_dir, frame_ext, sample_rate)
    loader = DataLoader(ds, batch_size=batch_size, num_workers=4, pin_memory=True)

    all_feats: list[torch.Tensor] = []
    all_ids:   list[torch.Tensor] = []

    for imgs, fids in loader:
        imgs = imgs.to(device, non_blocking=True)
        feats = encoder.extract(imgs).cpu()
        all_feats.append(feats)
        all_ids.append(torch.tensor(fids, dtype=torch.long))

    return torch.cat(all_feats), torch.cat(all_ids)


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def parse_args():
    p = argparse.ArgumentParser(description="Extract CholecT50 frame features.")
    p.add_argument("--config", default="configs/pilot.yaml")
    p.add_argument("--split", default="all", choices=["train", "val", "test", "all"],
                   help="Which split to process.")
    p.add_argument("--overwrite", action="store_true",
                   help="Re-extract even if cache file already exists.")
    return p.parse_args()


def main() -> None:
    args = parse_args()

    with open(args.config) as f:
        cfg = yaml.safe_load(f)

    data_root   = Path(cfg["data"]["root"])
    frame_dir   = data_root / cfg["data"]["frame_dir"]
    frame_ext   = cfg["data"].get("frame_ext", "png")
    sample_rate = cfg["data"].get("sample_rate", 1)
    splits_cfg  = cfg["data"]["splits"]

    cache_dir   = Path(cfg["features"]["cache_dir"])
    enc_name    = cfg["features"]["encoder"]
    pretrained  = cfg["features"].get("pretrained", True)
    batch_size  = cfg["features"].get("batch_size", 64)

    cache_dir.mkdir(parents=True, exist_ok=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")

    encoder = build_encoder(enc_name, pretrained=pretrained).to(device)
    encoder.eval()
    print(f"Encoder: {enc_name}  output_dim={encoder.out_dim}")

    if args.split == "all":
        video_ids = splits_cfg["train"] + splits_cfg["val"] + splits_cfg["test"]
    else:
        video_ids = splits_cfg[args.split]

    for vid in video_ids:
        out_path = cache_dir / f"VID{vid:02d}_features.pt"
        if out_path.exists() and not args.overwrite:
            print(f"[VID{vid:02d}] cache exists, skipping (--overwrite to redo)")
            continue

        vdir = frame_dir / f"VID{vid:02d}"
        if not vdir.exists():
            print(f"[VID{vid:02d}] WARNING: frame directory not found: {vdir}")
            continue

        print(f"[VID{vid:02d}] extracting … ", end="", flush=True)
        try:
            feats, fids = extract_video_features(
                encoder, vdir, frame_ext, sample_rate, batch_size, device
            )
            torch.save(
                {
                    "features": feats,
                    "frame_ids": fids,
                    "encoder": enc_name,
                    "sample_rate": sample_rate,
                },
                out_path,
            )
            print(f"done  {feats.shape}  →  {out_path}")
        except Exception as exc:
            print(f"ERROR: {exc}")

    print("Feature extraction complete.")


if __name__ == "__main__":
    main()
