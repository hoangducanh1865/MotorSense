"""Verb/noun classifier over a Hiera-B 16x224 video encoder.

Initialisations (--init)
  scratch     random Hiera-B
  k400_mae    Hiera MAE self-supervised on Kinetics-400 (the start point of MotorSense pretraining)
  k400_ft     Hiera MAE on K400 + supervised K400 fine-tuning
  motorsense  video_tower.backbone.* of a MotorSense pretraining checkpoint (--ckpt)

Features (--video_pool)
  spacetime  Hiera's own readout: mean over (T', H', W') then its final LayerNorm (768-d). Used in the paper.
  space      the pretraining readout: mean over (H', W') only, LayerNorm per time step, the T' = 8 steps
             flattened (8 x 768 = 6144-d).
Linear verb and noun heads on the (dropped-out) features. --freeze_backbone gives a linear probe: the encoder is
frozen in eval mode and its features pass through a parameter-free BatchNorm (MAE linear-probe protocol).
"""
from __future__ import annotations

import hiera
import torch
from torch import nn

HIERA_CKPT = {"k400_mae": "mae_k400", "k400_ft": "mae_k400_ft_k400", "motorsense": "mae_k400"}


def load_motorsense_backbone(module: nn.Module, path: str) -> None:
    ckpt = torch.load(path, map_location="cpu", weights_only=False)
    state = ckpt.get("model", ckpt)
    prefix = "video_tower.backbone."
    sub = {k[len(prefix):]: v for k, v in state.items() if k.startswith(prefix) and not k.startswith(prefix + "head.")}
    missing, unexpected = module.load_state_dict(sub, strict=False)
    missing = [k for k in missing if not k.startswith("head.")]
    if not sub or missing or unexpected:
        raise RuntimeError(f"loading '{prefix}*' from {path}: {len(sub)} tensors, "
                           f"missing={missing[:5]}, unexpected={unexpected[:5]}")
    print(f"[init] loaded {len(sub)} MotorSense backbone tensors from {path} (epoch {ckpt.get('epoch')})", flush=True)


class ActionClassifier(nn.Module):
    def __init__(self, num_verbs: int, num_nouns: int, init="k400_mae", ckpt=None, drop_path=0.1, head_dropout=0.5,
                 freeze_backbone=False, video_pool="spacetime"):
        super().__init__()
        assert video_pool in ("space", "spacetime"), video_pool
        self.video_pool = video_pool
        self.video = hiera.hiera_base_16x224(
            num_classes=1, pretrained=init != "scratch", checkpoint=HIERA_CKPT.get(init, "mae_k400"),
            strict=False, drop_path_rate=drop_path)
        if init == "motorsense":
            if not ckpt:
                raise ValueError("--init motorsense needs --ckpt")
            load_motorsense_backbone(self.video, ckpt)
        self.video.head = nn.Identity()
        steps = self.video.tokens_spatial_shape[0] if video_pool == "space" else 1  # T' = 8 for 16 frames
        dim = steps * self.video.norm.normalized_shape[0]
        self.freeze_backbone = freeze_backbone
        if freeze_backbone:
            self.video.requires_grad_(False)
            self.feat_norm = nn.BatchNorm1d(dim, affine=False, eps=1e-6)
        self.dropout = nn.Dropout(head_dropout)
        self.verb_head = nn.Linear(dim, num_verbs)
        self.noun_head = nn.Linear(dim, num_nouns)

    def train(self, mode=True):
        super().train(mode)
        if self.freeze_backbone:  # keep dropout / drop-path off in the frozen encoder
            self.video.eval()
        return self

    def video_features(self, video):  # [B, T, C, H, W]
        x = video.permute(0, 2, 1, 3, 4)
        if self.video_pool == "spacetime":
            return self.video(x)  # mean over all last-stage tokens -> norm -> head (Identity)
        _, intermediates = self.video(x, return_intermediates=True)
        return self.video.norm(intermediates[-1].mean(dim=(2, 3))).flatten(1)  # [B, T' * C]

    def forward(self, video):
        with torch.set_grad_enabled(torch.is_grad_enabled() and not self.freeze_backbone):
            x = self.video_features(video)
        if self.freeze_backbone:
            x = self.feat_norm(x.float())
        x = self.dropout(x)
        return self.verb_head(x), self.noun_head(x)

    def param_groups(self, lr_video, lr_head, weight_decay, layer_decay=1.0):
        """layer_decay < 1: layer-wise LR decay for Hiera (MAE fine-tuning recipe). Patch/pos embeddings get
        lr * d^(L+1), block i gets lr * d^(L-i), the final norm gets lr."""
        groups = []
        if not self.freeze_backbone:
            buckets = {}
            num = len(self.video.blocks)
            for n, p in self.video.named_parameters():
                if n.startswith("blocks."):
                    layer = int(n.split(".")[1]) + 1
                elif n.startswith(("patch_embed", "pos_embed")):
                    layer = 0
                else:  # final norm
                    layer = num + 1
                scale = layer_decay ** (num + 1 - layer)
                wd = weight_decay if (p.ndim > 1 and "pos_embed" not in n) else 0.0
                buckets.setdefault((scale, wd), []).append(p)
            for (scale, wd), ps in sorted(buckets.items(), key=lambda kv: (-kv[0][0], -kv[0][1])):
                groups.append(dict(params=ps, lr=lr_video * scale, weight_decay=wd, name=f"video_x{scale:.3g}_wd{wd}"))
        head = list(self.verb_head.parameters()) + list(self.noun_head.parameters())
        groups.append(dict(params=head, lr=lr_head, weight_decay=weight_decay, name="head"))
        return groups
