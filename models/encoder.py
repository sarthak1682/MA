"""Frozen visual encoders for surgical feature extraction.

Two families, used by different extraction scripts:

Per-frame backbones (input [B, 3, H, W] -> [B, D]) — used by extract_features.py:
    resnet50  — torchvision ResNet-50, 2048-dim pool features
    vit_b_16  — torchvision ViT-B/16, 768-dim CLS token

Video-clip backbone (input [B, 3, F, H, W] -> [B, D]) — used by extract_surgmotion.py:
    surgmotion — V-JEPA2 ViT (SurgMotion); processes a 64-frame clip and returns a
                 pooled per-clip latent. Requires the SurgMotion repo on PYTHONPATH
                 (set SURGMOTION_REPO) and the pretrained checkpoint.
"""

from __future__ import annotations

import os
import sys
from pathlib import Path
from typing import Optional

import torch
import torch.nn as nn
from torch import Tensor


# ---------------------------------------------------------------------------
# Backbone wrappers
# ---------------------------------------------------------------------------

class _ResNet50Encoder(nn.Module):
    def __init__(self, pretrained: bool = True) -> None:
        super().__init__()
        from torchvision.models import resnet50, ResNet50_Weights
        weights = ResNet50_Weights.IMAGENET1K_V2 if pretrained else None
        base = resnet50(weights=weights)
        # Remove classification head; keep up to avgpool
        self.backbone = nn.Sequential(*list(base.children())[:-1])  # → (B, 2048, 1, 1)
        self.out_dim = 2048

    def forward(self, x: Tensor) -> Tensor:  # x: (B, 3, H, W)
        return self.backbone(x).flatten(1)   # (B, 2048)


class _ViTB16Encoder(nn.Module):
    def __init__(self, pretrained: bool = True) -> None:
        super().__init__()
        from torchvision.models import vit_b_16, ViT_B_16_Weights
        weights = ViT_B_16_Weights.IMAGENET1K_V1 if pretrained else None
        base = vit_b_16(weights=weights)
        self.vit = base
        # We extract CLS token after the transformer encoder
        self.out_dim = 768

    def forward(self, x: Tensor) -> Tensor:  # x: (B, 3, 224, 224)
        # torchvision ViT forward returns logits; we tap into the hidden state instead
        x = self.vit._process_input(x)
        n = x.shape[0]
        cls = self.vit.class_token.expand(n, -1, -1)
        x = torch.cat([cls, x], dim=1)
        x = self.vit.encoder(x)
        return x[:, 0]  # CLS token (B, 768)


# ---------------------------------------------------------------------------
# SurgMotion (V-JEPA2 ViT) video-clip encoder
# ---------------------------------------------------------------------------

class SurgMotionEncoder(nn.Module):
    """Frozen SurgMotion (V-JEPA2 ViT) clip encoder.

    Loads the V-JEPA2 ViT from the SurgMotion repo and the pretrained checkpoint,
    runs a video clip [B, 3, F, H, W] through it to get spatiotemporal tokens
    [B, N, D] with N = T * S  (T = F // tubelet_size temporal tokens, S spatial
    tokens), then pools to one latent vector per clip.

    Pooling modes (`pool`):
        last_frame : spatial mean of the LAST temporal token group -> state at the
                     clip's final (current) frame. Most aligned with z_t. (default)
        mean_all   : mean over all N tokens (whole-clip embedding).

    Construction mirrors SurgMotion's `vit_encoder_multiclip.init_module`
    (checkpoint key + "module."/"backbone." prefix stripping, strict=False).
    """

    def __init__(
        self,
        repo_path: str,
        checkpoint: str,
        model_name: str = "vit_large",
        img_size: int = 256,
        num_frames: int = 64,
        patch_size: int = 16,
        tubelet_size: int = 2,
        uniform_power: bool = True,
        use_rope: bool = True,
        checkpoint_key: str = "encoder",
        pool: str = "last_frame",
    ) -> None:
        super().__init__()
        repo_path = str(Path(repo_path).expanduser())
        if repo_path not in sys.path:
            sys.path.insert(0, repo_path)
        try:
            import src.models.vision_transformer as vit  # from the SurgMotion repo
        except Exception as exc:  # pragma: no cover - depends on external repo
            raise ImportError(
                f"Could not import SurgMotion's vision_transformer from {repo_path!r}. "
                "Set SURGMOTION_REPO to the cloned repo and ensure its deps are installed.\n"
                f"Underlying error: {exc}"
            )

        if not Path(checkpoint).exists():
            raise FileNotFoundError(f"SurgMotion checkpoint not found: {checkpoint}")

        ckpt = torch.load(checkpoint, map_location="cpu")
        if checkpoint_key not in ckpt:
            raise KeyError(
                f"checkpoint_key {checkpoint_key!r} not in checkpoint "
                f"(keys: {list(ckpt.keys())})"
            )

        self.model = vit.__dict__[model_name](
            img_size=img_size,
            num_frames=num_frames,
            patch_size=patch_size,
            tubelet_size=tubelet_size,
            uniform_power=uniform_power,
            use_rope=use_rope,
        )

        state = ckpt[checkpoint_key]
        state = {k.replace("module.", ""): v for k, v in state.items()}
        state = {k.replace("backbone.", ""): v for k, v in state.items()}
        model_state = self.model.state_dict()
        n_missing = 0
        for k, v in model_state.items():
            if k not in state:
                n_missing += 1
            elif state[k].shape != v.shape:
                state[k] = v  # keep model's param when shapes disagree
        msg = self.model.load_state_dict(state, strict=False)
        print(f"[SurgMotionEncoder] loaded {model_name} from {checkpoint} "
              f"(missing-in-ckpt: {n_missing}); load_state_dict: {msg}")
        del ckpt

        self.embed_dim = int(self.model.embed_dim)
        self.out_dim = self.embed_dim
        self.tubelet_size = int(self.model.tubelet_size)
        self.num_frames = num_frames
        self.pool = pool
        self._freeze()

    def _freeze(self) -> None:
        for p in self.model.parameters():
            p.requires_grad_(False)
        self.model.eval()

    def train(self, mode: bool = True):
        super().train(mode)
        self.model.eval()
        return self

    def _pool(self, tokens: Tensor) -> Tensor:
        # tokens: [B, N, D] with N = T * S
        B, N, D = tokens.shape
        T = self.num_frames // self.tubelet_size
        if N % T != 0:
            # Unexpected layout; fall back to mean over all tokens.
            return tokens.mean(dim=1)
        S = N // T
        tok = tokens.view(B, T, S, D)
        if self.pool == "last_frame":
            return tok[:, -1].mean(dim=1)      # [B, D]
        if self.pool == "mean_all":
            return tok.reshape(B, N, D).mean(dim=1)
        raise ValueError(f"Unknown pool mode: {self.pool!r}. Choose last_frame | mean_all")

    @torch.no_grad()
    def extract(self, clips: Tensor) -> Tensor:
        """clips: [B, 3, F, H, W] -> pooled latents [B, D]."""
        tokens = self.model(clips)             # [B, N, D]
        return self._pool(tokens)

    def forward(self, clips: Tensor) -> Tensor:
        return self.extract(clips)


def build_surgmotion_encoder(
    checkpoint: str,
    repo_path: Optional[str] = None,
    model_name: str = "vit_large",
    img_size: int = 256,
    num_frames: int = 64,
    patch_size: int = 16,
    tubelet_size: int = 2,
    uniform_power: bool = True,
    use_rope: bool = True,
    pool: str = "last_frame",
) -> SurgMotionEncoder:
    """Build a frozen SurgMotion clip encoder.

    `repo_path` defaults to the SURGMOTION_REPO env var.
    """
    repo = repo_path or os.environ.get("SURGMOTION_REPO", "")
    if not repo:
        raise ValueError("Set repo_path or the SURGMOTION_REPO env var to the cloned repo.")
    return SurgMotionEncoder(
        repo_path=repo,
        checkpoint=checkpoint,
        model_name=model_name,
        img_size=img_size,
        num_frames=num_frames,
        patch_size=patch_size,
        tubelet_size=tubelet_size,
        uniform_power=uniform_power,
        use_rope=use_rope,
        pool=pool,
    )


# ---------------------------------------------------------------------------
# Per-frame encoder public interface
# ---------------------------------------------------------------------------

class SurgicalEncoder(nn.Module):
    """Frozen surgical video frame encoder.

    Wraps a backbone and ensures no gradients flow through it during training.
    Use .extract() for batched feature extraction without autograd overhead.
    """

    def __init__(self, backbone: nn.Module, out_dim: int) -> None:
        super().__init__()
        self.backbone = backbone
        self.out_dim  = out_dim
        self._freeze()

    def _freeze(self) -> None:
        for p in self.backbone.parameters():
            p.requires_grad_(False)
        self.backbone.eval()

    def train(self, mode: bool = True):
        # Keep backbone frozen regardless of outer training mode
        super().train(mode)
        self.backbone.eval()
        return self

    @torch.no_grad()
    def extract(self, x: Tensor) -> Tensor:
        """Extract features without gradient computation. Preferred at inference."""
        return self.backbone(x)

    def forward(self, x: Tensor) -> Tensor:
        return self.backbone(x)


def build_encoder(
    name: str = "resnet50",
    pretrained: bool = True,
) -> SurgicalEncoder:
    """Build a frozen per-frame SurgicalEncoder (resnet50 | vit_b_16).

    For the SurgMotion video encoder use `build_surgmotion_encoder` instead.
    """
    name = name.lower()
    if name == "resnet50":
        backbone = _ResNet50Encoder(pretrained=pretrained)
        out_dim  = backbone.out_dim
    elif name == "vit_b_16":
        backbone = _ViTB16Encoder(pretrained=pretrained)
        out_dim  = backbone.out_dim
    else:
        raise ValueError(f"Unknown per-frame encoder: {name!r}. Choose resnet50 | vit_b_16")

    return SurgicalEncoder(backbone=backbone, out_dim=out_dim)
