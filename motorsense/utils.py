from __future__ import annotations

import random
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import pandas as pd
import torch
import yaml
from scipy.signal import butter, filtfilt, iirnotch


def load_config(path: str | Path) -> SimpleNamespace:
    with open(path, "r") as f:
        return _to_namespace(yaml.safe_load(f))


def namespace_to_dict(value: Any) -> Any:
    if isinstance(value, SimpleNamespace):
        return {k: namespace_to_dict(v) for k, v in vars(value).items()}
    if isinstance(value, list):
        return [namespace_to_dict(v) for v in value]
    return value


def _to_namespace(value: Any) -> Any:
    if isinstance(value, dict):
        return SimpleNamespace(**{k: _to_namespace(v) for k, v in value.items()})
    if isinstance(value, list):
        return [_to_namespace(v) for v in value]
    return value


def set_seed(seed: int) -> None:
    random.seed(int(seed))
    np.random.seed(int(seed))
    torch.manual_seed(int(seed))
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(int(seed))


def moving_window_rms(signal: np.ndarray, window_size: int) -> np.ndarray:
    signal = np.asarray(signal, dtype=np.float64)
    window_size = max(1, int(window_size))
    kernel = np.ones(window_size, dtype=np.float64) / float(window_size)
    return np.sqrt(np.convolve(signal ** 2, kernel, mode="same"))


def get_emg_data(
    data: np.ndarray,
    window_size: int,
    fs: int = 500,
    cutoff: float = 8.0,
    notch_freq: float = 60.0,
    notch_q: float = 30.0,
    highpass_order: int = 4,
) -> np.ndarray:
    """Convert raw EMG into the envelope used by the earlier VQ-VAE pipeline."""
    data = np.asarray(data, dtype=np.float64)
    if data.ndim != 2:
        raise ValueError(f"get_emg_data expects [time, channels], got {data.shape}")

    nyq = 0.5 * float(fs)
    if cutoff >= nyq:
        raise ValueError(f"cutoff={cutoff} must be less than Nyquist={nyq}")

    b_high, a_high = butter(int(highpass_order), float(cutoff) / nyq, btype="high")
    b_notch, a_notch = iirnotch(float(notch_freq), float(notch_q), int(fs))
    out = np.zeros_like(data, dtype=np.float32)

    for ch in range(data.shape[1]):
        x = data[:, ch]
        x = filtfilt(b_high, a_high, x)
        x = filtfilt(b_notch, a_notch, x)
        x = np.abs(x)
        x = moving_window_rms(x, window_size=window_size)
        out[:, ch] = x.astype(np.float32)

    return out


def highpass_only_emg(data: np.ndarray, fs: int = 500, cutoff: float = 10.0, order: int = 4) -> np.ndarray:
    nyq = 0.5 * float(fs)
    b, a = butter(int(order), float(cutoff) / nyq, btype="high")
    return filtfilt(b, a, data, axis=0)


def zscore_per_channel(x: np.ndarray, eps: float = 1e-6) -> np.ndarray:
    mean = np.mean(x, axis=0, keepdims=True)
    std = np.std(x, axis=0, keepdims=True)
    std = np.where(std < eps, 1.0, std)
    return (x - mean) / std


def pick_signal_columns(
    df: pd.DataFrame,
    include_imu: bool = True,
    emg_only: bool = False,
    imu_only: bool = False,
) -> tuple[list[str], list[str], list[str]]:
    numeric_cols = [c for c in df.columns if pd.api.types.is_numeric_dtype(df[c])]
    time_like = {"unix_time_s", "unix_time", "timestamp", "time", "time_s"}
    signal_cols = [c for c in numeric_cols if c not in time_like]

    emg_cols = [c for c in signal_cols if "raw" in str(c).lower() and "emg" in str(c).lower()]
    accel_cols = [
        c
        for c in signal_cols
        if any(k in str(c).lower() for k in ["accel", "acc_", "accx", "accy", "accz"])
    ]
    gyro_cols = [
        c
        for c in signal_cols
        if any(k in str(c).lower() for k in ["gyro", "gyr_", "gyrox", "gyroy", "gyroz"])
    ]

    if imu_only:
        return [], accel_cols, gyro_cols

    if not emg_cols:
        emg_cols = signal_cols
        accel_cols = []
        gyro_cols = []

    if emg_only or not include_imu:
        return emg_cols, [], []

    accel_cols = [c for c in accel_cols if c not in emg_cols]
    gyro_cols = [c for c in gyro_cols if c not in emg_cols and c not in accel_cols]
    return emg_cols, accel_cols, gyro_cols
