"""Hiera-B 16x224 with linear verb and noun heads on its pooled features (mean over all last-stage tokens, then
Hiera's final LayerNorm), for EPIC-KITCHENS-100, Something-Something v2 and Ego-Exo4D keystep recognition.

The backbone starts from Hiera's MAE Kinetics-400 weights; --ckpt then overwrites the backbone with the
video_tower.backbone.* weights of a MotorSense pretraining checkpoint.
"""
from __future__ import annotations

import hiera
import torch
from torch import nn


def load_backbone(backbone: nn.Module, path: str) -> int:
    ckpt = torch.load(path, map_location="cpu", weights_only=False)
    state = ckpt.get("model", ckpt)
    prefix = "video_tower.backbone."
    own = backbone.state_dict()
    sub = {k[len(prefix):]: v for k, v in state.items() if k.startswith(prefix)}
    sub = {k: v for k, v in sub.items() if k in own and v.shape == own[k].shape}  # drops the unused head
    missing, _ = backbone.load_state_dict(sub, strict=False)
    if not sub or missing:
        raise RuntimeError(f"{path}: loaded {len(sub)} backbone tensors, missing {missing[:5]}")
    return len(sub)


class HieraVideoClassifier(nn.Module):
    def __init__(self, num_verbs: int, num_nouns: int, ckpt: str | None = None, drop_path: float = 0.1,
                 dropout: float = 0.0, freeze_backbone: bool = False):
        super().__init__()
        self.backbone = hiera.hiera_base_16x224(num_classes=1, pretrained=True, checkpoint="mae_k400", strict=False,
                                                drop_path_rate=drop_path)
        feat_dim = int(self.backbone.head.projection.in_features)
        # backbone(x) then returns the pooled, normalised features
        self.backbone.head.projection = nn.Identity()
        self.backbone.head.act_func = nn.Identity()
        if ckpt:
            print(f"[init] loaded {load_backbone(self.backbone, ckpt)} backbone tensors from {ckpt}", flush=True)
        if freeze_backbone:
            self.backbone.requires_grad_(False)
        self.dropout = nn.Dropout(dropout) if dropout > 0 else nn.Identity()
        self.verb_head = nn.Linear(feat_dim, num_verbs)
        self.noun_head = nn.Linear(feat_dim, num_nouns)

    def forward(self, x: torch.Tensor) -> dict[str, torch.Tensor]:  # x: [B, T, C, H, W]
        feats = self.dropout(self.backbone(x.permute(0, 2, 1, 3, 4).contiguous()))
        return {"verb": self.verb_head(feats), "noun": self.noun_head(feats)}
