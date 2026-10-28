"""Temporal EMG/IMU encoders (strided convolutions + bidirectional LSTM), read out at the video token times.

The design follows the TDS + recurrent encoders of emg2pose; the towers are randomly initialized.
Symmetric convolutions and a bidirectional LSTM intentionally use future context.
"""
import torch
from torch import nn
from torch.nn import functional as F


class TemporalSeparableBlock(nn.Module):
    """Residual temporal filtering followed by per-time feature mixing."""

    def __init__(self, width: int, dropout: float):
        super().__init__()
        self.temporal = nn.Conv1d(width, width, 9, padding=4, groups=width)
        self.norm1 = nn.LayerNorm(width)
        self.mix = nn.Sequential(nn.Linear(width, 2 * width), nn.GELU(),
                                 nn.Dropout(dropout), nn.Linear(2 * width, width))
        self.norm2 = nn.LayerNorm(width)

    def forward(self, x):
        x = self.norm1((x + F.gelu(self.temporal(x))).transpose(1, 2))
        return self.norm2(x + self.mix(x)).transpose(1, 2)


class SignalBranch(nn.Module):
    def __init__(self, channels: int, width: int, dropout: float):
        super().__init__()
        # Odd kernels with symmetric padding keep centers at 0, 10, 20, ...
        # in original sample coordinates after the two strided convolutions.
        self.net = nn.Sequential(
            nn.Conv1d(channels, width, 15, stride=5, padding=7), nn.GELU(),
            TemporalSeparableBlock(width, dropout),
            nn.Conv1d(width, width, 5, stride=2, padding=2), nn.GELU(),
            TemporalSeparableBlock(width, dropout),
        )

    def forward(self, x):
        return self.net(x)


class EMGIMUTemporalTower(nn.Module):
    """Separate modality encoders, late fusion, then video-aligned readout.

    Input ordering: left EMG, left IMU, right EMG, right IMU.
    The surrounding signal context informs features but is not stretched into
    the video's time span. Readout uses nominal video tubelet midpoint times.
    """

    def __init__(self, embed_dim=1024, emg_per_hand=8, imu_per_hand=6,
                 sample_rate=500, context_sec=1.0, num_frames=16, tubelet_size=2,
                 emg_width=128, imu_width=64, hidden_dim=256, dropout=0.1):
        super().__init__()
        if min(emg_per_hand, imu_per_hand, sample_rate, emg_width, imu_width, hidden_dim) < 1:
            raise ValueError("Signal channel counts, sample rate, and widths must be positive")
        if hidden_dim % 2 or context_sec < 0:
            raise ValueError("hidden_dim must be even and context_sec non-negative")
        if tubelet_size < 1 or num_frames < 2 or num_frames % tubelet_size:
            raise ValueError("num_frames must be >=2 and divisible by tubelet_size")
        self.emg_per_hand, self.imu_per_hand = emg_per_hand, imu_per_hand
        self.context_samples = round(context_sec * sample_rate)
        self.num_frames, self.tubelet_size = num_frames, tubelet_size
        self.emg_encoder = SignalBranch(2 * emg_per_hand, emg_width, dropout)
        self.imu_encoder = SignalBranch(2 * imu_per_hand, imu_width, dropout)
        self.fusion = nn.Sequential(nn.Linear(emg_width + imu_width, hidden_dim),
                                    nn.LayerNorm(hidden_dim), nn.GELU())
        self.context_encoder = nn.LSTM(hidden_dim, hidden_dim // 2, num_layers=2,
                                       batch_first=True, bidirectional=True, dropout=dropout)
        self.proj = nn.Sequential(nn.LayerNorm(hidden_dim), nn.Dropout(dropout),
                                  nn.Linear(hidden_dim, embed_dim))

    def split_modalities(self, signal):
        e, i = self.emg_per_hand, self.imu_per_hand
        if signal.ndim != 3 or signal.shape[1] != 2 * (e + i):
            raise ValueError(f"Expected fused [B, {2 * (e + i)}, T] bilateral EMG/IMU")
        left_emg, left_imu, right_emg, right_imu = signal.split([e, i, e, i], dim=1)
        return torch.cat((left_emg, right_emg), 1), torch.cat((left_imu, right_imu), 1)

    def readout_positions(self, signal_length, device, dtype):
        video_samples = signal_length - 2 * self.context_samples
        if video_samples < 2:
            raise ValueError("Signal window must contain a video interval plus both context margins")
        frames = torch.arange(self.num_frames, device=device, dtype=dtype)
        midpoints = frames.reshape(-1, self.tubelet_size).mean(1)
        return self.context_samples + midpoints / (self.num_frames - 1) * (video_samples - 1)

    def forward(self, signal):
        emg, imu = self.split_modalities(signal)
        x = torch.cat((self.emg_encoder(emg), self.imu_encoder(imu)), 1).transpose(1, 2)
        x, _ = self.context_encoder(self.fusion(x))
        positions = self.readout_positions(signal.shape[-1], x.device, torch.float32) / 10.0
        # Linear interpolation along the downsampled sequence, keeping the
        # central video's timestamps instead of pooling the entire context.
        left = positions.floor().long().clamp(0, x.shape[1] - 1)
        right = (left + 1).clamp(max=x.shape[1] - 1)
        weight = (positions - left).clamp(0, 1).to(x.dtype)[None, :, None]
        aligned = x[:, left] * (1 - weight) + x[:, right] * weight
        return self.proj(aligned)


class SignalTemporalTower(nn.Module):
    """Single-modality version of EMGIMUTemporalTower, for separate video<->EMG and video<->IMU retrieval.

    Same design with one branch: SignalBranch -> projection to hidden_dim -> bidirectional LSTM over the
    signal plus context -> linear readout at the video tubelet midpoints -> projection to embed_dim.
    Input: [B, channels, T] (e.g. left+right EMG, or left+right IMU).
    """

    def __init__(self, channels, embed_dim=1024, sample_rate=500, context_sec=1.0, num_frames=16,
                 tubelet_size=2, width=128, hidden_dim=256, dropout=0.1):
        super().__init__()
        if min(channels, sample_rate, width, hidden_dim) < 1:
            raise ValueError("Signal channel count, sample rate, and widths must be positive")
        if hidden_dim % 2 or context_sec < 0:
            raise ValueError("hidden_dim must be even and context_sec non-negative")
        if tubelet_size < 1 or num_frames < 2 or num_frames % tubelet_size:
            raise ValueError("num_frames must be >=2 and divisible by tubelet_size")
        self.channels = channels
        self.context_samples = round(context_sec * sample_rate)
        self.num_frames, self.tubelet_size = num_frames, tubelet_size
        self.encoder = SignalBranch(channels, width, dropout)
        self.fusion = nn.Sequential(nn.Linear(width, hidden_dim), nn.LayerNorm(hidden_dim), nn.GELU())
        self.context_encoder = nn.LSTM(hidden_dim, hidden_dim // 2, num_layers=2,
                                       batch_first=True, bidirectional=True, dropout=dropout)
        self.proj = nn.Sequential(nn.LayerNorm(hidden_dim), nn.Dropout(dropout),
                                  nn.Linear(hidden_dim, embed_dim))

    readout_positions = EMGIMUTemporalTower.readout_positions

    def forward(self, signal):
        if signal.ndim != 3 or signal.shape[1] != self.channels:
            raise ValueError(f"Expected [B, {self.channels}, T] signal, got {tuple(signal.shape)}")
        x = self.encoder(signal).transpose(1, 2)
        x, _ = self.context_encoder(self.fusion(x))
        positions = self.readout_positions(signal.shape[-1], x.device, torch.float32) / 10.0
        left = positions.floor().long().clamp(0, x.shape[1] - 1)
        right = (left + 1).clamp(max=x.shape[1] - 1)
        weight = (positions - left).clamp(0, 1).to(x.dtype)[None, :, None]
        aligned = x[:, left] * (1 - weight) + x[:, right] * weight
        return self.proj(aligned)
