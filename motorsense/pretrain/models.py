"""Video and EMG/IMU towers for MotorSense contrastive pretraining.

Video: Hiera-B (K400 MAE init) or a frame-wise ResNet-50 (ImageNet init). Neither pools over time: Hiera keeps its
T' = T/2 temporal tokens (spatial grid mean-pooled), ResNet-50 keeps one token per frame. Each token is projected to
embed_dim. The EMG/IMU towers (signal_temporal.py) are read out at the same token times, and the contrastive loss
compares the L2-normalised concatenation of all tokens of a clip (train.py).
"""
from __future__ import annotations

from types import SimpleNamespace

import torch
import torch.nn as nn
import torch.nn.functional as F

try:
    import hiera
except Exception:
    hiera = None

try:
    from torchvision.models import ResNet50_Weights, resnet50
except Exception:
    ResNet50_Weights = None
    resnet50 = None

from .signal_temporal import EMGIMUTemporalTower, SignalTemporalTower


def _cfg_get(cfg: SimpleNamespace, name: str, default):
    return getattr(cfg, name, default)


class HieraVideoTower(nn.Module):
    """Pretrained Hiera video encoder with a per-time-step projection head: [B, T, C, H, W] -> [B, T', embed_dim]."""

    def __init__(
        self,
        variant: str = "hiera_base_16x224",
        checkpoint: str = "mae_k400",
        pretrained: bool = True,
        strict: bool = False,
        drop_path: float = 0.0,
        embed_dim: int = 1024,
        input_layout: str = "BTCHW",
        freeze_backbone: bool = False,
        unfreeze_last_blocks: int = 0,
    ):
        super().__init__()
        if hiera is None:
            raise ImportError("hiera-transformer is required for HieraVideoTower")
        if not hasattr(hiera, variant):
            raise ValueError(f"Unknown Hiera variant: {variant}")

        self.input_layout = str(input_layout).upper()
        self.backbone = getattr(hiera, variant)(
            num_classes=1,
            pretrained=bool(pretrained),
            checkpoint=str(checkpoint),
            strict=bool(strict),
            drop_path_rate=float(drop_path),
        )
        self.proj = nn.Linear(int(self.backbone.head.projection.in_features), int(embed_dim))

        if freeze_backbone:
            for p in self.backbone.parameters():
                p.requires_grad = False
            if int(unfreeze_last_blocks) > 0:
                for block in list(self.backbone.blocks)[-int(unfreeze_last_blocks):]:
                    for p in block.parameters():
                        p.requires_grad = True

    def _to_bcthw(self, video: torch.Tensor) -> torch.Tensor:
        if self.input_layout == "BCTHW":
            return video
        if self.input_layout == "BTCHW":
            return video.permute(0, 2, 1, 3, 4).contiguous()
        raise ValueError(f"input_layout must be BTCHW or BCTHW, got {self.input_layout}")

    def temporal_features(self, video: torch.Tensor) -> torch.Tensor:
        """Last-stage features mean-pooled over space, then Hiera's final LayerNorm: [B, T', C]."""
        _, intermediates = self.backbone(self._to_bcthw(video), return_intermediates=True)
        feats = intermediates[-1]  # [B, T', H', W', C]
        return self.backbone.norm(feats.mean(dim=(2, 3)))

    def forward(self, video: torch.Tensor) -> torch.Tensor:
        if video.ndim != 5:
            raise ValueError(f"Expected video [B, T, C, H, W], got {tuple(video.shape)}")
        return self.proj(self.temporal_features(video))


class ResNet50VideoTower(nn.Module):
    """Frame-wise ResNet-50: [B, T, C, H, W] -> [B, T, embed_dim], one projected token per frame (not pooled)."""

    def __init__(
        self,
        pretrained: bool = True,
        weights: str = "IMAGENET1K_V2",
        embed_dim: int = 1024,
        input_layout: str = "BTCHW",
        dropout: float = 0.0,
        freeze_backbone: bool = False,
    ):
        super().__init__()
        if resnet50 is None:
            raise ImportError("torchvision is required for ResNet50VideoTower")
        self.input_layout = str(input_layout).upper()
        if pretrained:
            weight_enum = getattr(ResNet50_Weights, str(weights), None)
            if weight_enum is None:
                raise ValueError(f"Unknown ResNet50 weights={weights!r}. Options: {[w.name for w in ResNet50_Weights]}")
            self.backbone = resnet50(weights=weight_enum)
        else:
            self.backbone = resnet50(weights=None)
        feat_dim = int(self.backbone.fc.in_features)
        self.backbone.fc = nn.Identity()
        self.dropout = nn.Dropout(float(dropout))
        self.proj = nn.Linear(feat_dim, int(embed_dim))
        if freeze_backbone:
            for p in self.backbone.parameters():
                p.requires_grad = False

    def forward(self, video: torch.Tensor) -> torch.Tensor:
        if video.ndim != 5:
            raise ValueError(f"Expected video [B, T, C, H, W], got {tuple(video.shape)}")
        if self.input_layout == "BCTHW":
            video = video.permute(0, 2, 1, 3, 4)
        b, t, c, h, w = video.shape
        feats = self.backbone(video.reshape(b * t, c, h, w)).reshape(b, t, -1)
        return self.proj(self.dropout(feats))


class VideoEMGContrastiveModel(nn.Module):
    """Video tower + EMG tower (+ IMU tower for separate retrieval) and a temperature (logit scale)."""

    def __init__(
        self,
        video_tower: nn.Module,
        emg_tower: nn.Module,
        imu_tower: nn.Module | None = None,
        logit_scale_init: float = 1 / 0.07,
    ):
        super().__init__()
        self.video_tower = video_tower
        self.emg_tower = emg_tower
        self.imu_tower = imu_tower
        self.logit_scale = nn.Parameter(torch.tensor(float(logit_scale_init)).log())

    @staticmethod
    def _flatten_temporal(z: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """[B, T', D] per-token embeddings -> (normalised flattened [B, T'*D], normalised mean [B, D])."""
        return F.normalize(z.reshape(z.size(0), -1), dim=-1), F.normalize(z.mean(dim=1), dim=-1)

    def encode_video_temporal(self, video: torch.Tensor) -> torch.Tensor:
        return F.normalize(self.video_tower(video), dim=-1)

    def encode_emg_temporal(self, emg: torch.Tensor) -> torch.Tensor:
        return F.normalize(self.emg_tower(emg), dim=-1)

    def forward(self, video: torch.Tensor, emg: torch.Tensor, imu: torch.Tensor | None = None) -> dict[str, torch.Tensor]:
        video_temporal = self.encode_video_temporal(video)
        video_features, video_pooled = self._flatten_temporal(video_temporal)
        emg_temporal = self.encode_emg_temporal(emg)
        emg_features, emg_pooled = self._flatten_temporal(emg_temporal)
        if video_features.shape != emg_features.shape:
            raise ValueError(
                "Temporal video/EMG features must match for contrastive training: "
                f"video={tuple(video_features.shape)} emg={tuple(emg_features.shape)}"
            )
        output = {
            "video_features": video_features,
            "video_features_pooled": video_pooled,
            "video_features_temporal": video_temporal,
            "emg_features": emg_features,
            "emg_features_pooled": emg_pooled,
            "emg_features_temporal": emg_temporal,
            "logit_scale": self.logit_scale.exp().clamp(max=100.0),
        }
        if imu is not None:
            if self.imu_tower is None:
                raise ValueError("IMU input was provided but this model has no IMU tower")
            imu_temporal = F.normalize(self.imu_tower(imu), dim=-1)
            imu_features, imu_pooled = self._flatten_temporal(imu_temporal)
            if video_features.shape != imu_features.shape:
                raise ValueError(
                    "Temporal video/IMU features must match for contrastive training: "
                    f"video={tuple(video_features.shape)} imu={tuple(imu_features.shape)}"
                )
            output.update(
                imu_features=imu_features,
                imu_features_pooled=imu_pooled,
                imu_features_temporal=imu_temporal,
            )
        return output


def build_model(
    cfg: SimpleNamespace, emg_channels: int, imu_channels: int | None = None
) -> VideoEMGContrastiveModel:
    """emg_channels / imu_channels: bilateral channel counts of the batch tensors fed to the towers
    (separate_retrieval: 16 EMG and 12 IMU; fused: 28 = [left EMG, left IMU, right EMG, right IMU])."""
    model_cfg = cfg.model
    data_cfg = cfg.data
    embed_dim = int(_cfg_get(model_cfg, "embed_dim", 1024))
    num_frames = int(_cfg_get(data_cfg, "num_frames", 16))

    video_cfg = _cfg_get(model_cfg, "video", SimpleNamespace())
    arch = str(_cfg_get(video_cfg, "arch", "hiera")).lower()
    if arch == "hiera":
        video_tower = HieraVideoTower(
            variant=str(_cfg_get(video_cfg, "variant", "hiera_base_16x224")),
            checkpoint=str(_cfg_get(video_cfg, "checkpoint", "mae_k400")),
            pretrained=bool(_cfg_get(video_cfg, "pretrained", True)),
            strict=bool(_cfg_get(video_cfg, "strict", False)),
            drop_path=float(_cfg_get(video_cfg, "drop_path", 0.0)),
            embed_dim=embed_dim,
            input_layout=str(_cfg_get(video_cfg, "input_layout", "BTCHW")),
            freeze_backbone=bool(_cfg_get(video_cfg, "freeze_backbone", False)),
            unfreeze_last_blocks=int(_cfg_get(video_cfg, "unfreeze_last_blocks", 0)),
        )
        backbone = video_tower.backbone
        if len(backbone.patch_stride) != 3 or backbone.q_stride[0] != 1:
            raise ValueError("The signal towers need a video Hiera without temporal query pooling")
        # One video token per Hiera tubelet (2 frames for hiera_base_16x224).
        signal_tubelet_size = int(backbone.patch_stride[0])
    elif arch in {"resnet50", "resnet50_video"}:
        video_tower = ResNet50VideoTower(
            pretrained=bool(_cfg_get(video_cfg, "pretrained", True)),
            weights=str(_cfg_get(video_cfg, "weights", "IMAGENET1K_V2")),
            embed_dim=embed_dim,
            input_layout=str(_cfg_get(video_cfg, "input_layout", "BTCHW")),
            dropout=float(_cfg_get(video_cfg, "dropout", 0.0)),
            freeze_backbone=bool(_cfg_get(video_cfg, "freeze_backbone", False)),
        )
        # One token per frame, so the signal towers read out at every frame time.
        signal_tubelet_size = 1
    else:
        raise ValueError("model.video.arch must be 'hiera' or 'resnet50_video'")

    emg_cfg = _cfg_get(model_cfg, "emg", SimpleNamespace())
    if str(_cfg_get(emg_cfg, "arch", "emg_imu_temporal")) != "emg_imu_temporal":
        raise ValueError("model.emg.arch must be 'emg_imu_temporal'")
    if str(_cfg_get(data_cfg, "hand_mode", "both")) != "both" or not bool(_cfg_get(data_cfg, "combine_hands", True)):
        raise ValueError("The signal towers need bilateral inputs (data.hand_mode: both, data.combine_hands: true)")
    e = int(_cfg_get(emg_cfg, "emg_channels_per_hand", 8))
    i = int(_cfg_get(emg_cfg, "imu_channels_per_hand", 6))
    common = dict(
        embed_dim=embed_dim,
        sample_rate=int(_cfg_get(data_cfg, "fs", 500)),
        context_sec=float(_cfg_get(data_cfg, "signal_context_sec", 0.0)),
        num_frames=num_frames,
        tubelet_size=signal_tubelet_size,
        hidden_dim=int(_cfg_get(emg_cfg, "hidden_dim", 256)),
        dropout=float(_cfg_get(emg_cfg, "dropout", 0.1)),
    )
    objective_mode = str(_cfg_get(cfg.train, "objective_mode", "separate_retrieval"))
    if objective_mode == "separate_retrieval":
        # An EMG-only and an IMU-only tower (bilateral, left then right), each with its own video retrieval loss.
        if int(emg_channels) != 2 * e or imu_channels is None or int(imu_channels) != 2 * i:
            raise ValueError("separate_retrieval channel counts do not match configured EMG/IMU channels per hand")
        emg_tower = SignalTemporalTower(int(emg_channels), width=int(_cfg_get(emg_cfg, "emg_width", 128)), **common)
        imu_tower = SignalTemporalTower(int(imu_channels), width=int(_cfg_get(emg_cfg, "imu_width", 64)), **common)
    elif objective_mode == "fused":
        # One tower over EMG+IMU (late fusion inside the tower) and a single video retrieval loss.
        if int(emg_channels) != 2 * (e + i):
            raise ValueError("Fused channel count does not match configured EMG/IMU channel counts")
        emg_tower = EMGIMUTemporalTower(
            emg_per_hand=e, imu_per_hand=i,
            emg_width=int(_cfg_get(emg_cfg, "emg_width", 128)),
            imu_width=int(_cfg_get(emg_cfg, "imu_width", 64)),
            **common,
        )
        imu_tower = None
    else:
        raise ValueError("train.objective_mode must be 'separate_retrieval' or 'fused'")

    model = VideoEMGContrastiveModel(
        video_tower=video_tower, emg_tower=emg_tower, imu_tower=imu_tower,
        logit_scale_init=float(_cfg_get(model_cfg, "logit_scale_init", 1 / 0.07)),
    )
    model.logit_scale.requires_grad_(bool(_cfg_get(model_cfg, "train_logit_scale", False)))
    return model
