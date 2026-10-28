from __future__ import annotations

import hashlib
import json
import math
import os
import bisect
import random
import time
from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace
from typing import Sequence

import numpy as np
import pandas as pd
import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset, Sampler

from ..utils import get_emg_data, highpass_only_emg, pick_signal_columns, zscore_per_channel
from ..video_transforms import build_video_transforms


def _as_list(value) -> list[str]:
    if value is None:
        return []
    if isinstance(value, str):
        return [value]
    return [str(v) for v in value]


def _participant_name(recording_name: str) -> str:
    return str(recording_name).split("_", 1)[0]


def _nearest_index(sorted_values: np.ndarray, value: float) -> int:
    idx = int(np.searchsorted(sorted_values, value))
    if idx <= 0:
        return 0
    if idx >= len(sorted_values):
        return len(sorted_values) - 1
    left = idx - 1
    right = idx
    if abs(sorted_values[right] - value) < abs(sorted_values[left] - value):
        return right
    return left


def _cfg_get(cfg: SimpleNamespace, name: str, default):
    return getattr(cfg, name, default)


def _parse_unix_times(df: pd.DataFrame, csv_path: Path) -> pd.DataFrame:
    """Accept numeric timestamps and numpy-scalar strings written by sync scripts."""
    column = "unix_time_s"
    if column not in df.columns:
        raise ValueError(f"{csv_path} must contain {column}")
    raw = df[column]
    if not pd.api.types.is_numeric_dtype(raw):
        cleaned = raw.astype("string").str.strip().str.replace(
            r"^np\.float(?:32|64)\(([^()]*)\)$", r"\1", regex=True
        )
        parsed = pd.to_numeric(cleaned, errors="coerce")
    else:
        parsed = pd.to_numeric(raw, errors="coerce")
    invalid = parsed.isna() & raw.notna()
    if invalid.any():
        examples = raw[invalid].astype(str).head(3).tolist()
        raise ValueError(
            f"{csv_path} has {int(invalid.sum())} invalid {column} values; examples: {examples}"
        )
    out = df.copy()
    out[column] = parsed.astype(np.float64)
    return out.sort_values(column).reset_index(drop=True)


def _train_window_sec_range(data_cfg: SimpleNamespace) -> tuple[float, float]:
    default_window_sec = float(_cfg_get(data_cfg, "window_sec", 1.5))
    range_value = _cfg_get(data_cfg, "train_window_sec_range", None)
    if range_value is not None:
        values = list(range_value)
        if len(values) != 2:
            raise ValueError("data.train_window_sec_range must contain exactly two values")
        lo, hi = float(values[0]), float(values[1])
    else:
        lo = float(_cfg_get(data_cfg, "train_window_sec_min", default_window_sec))
        hi = float(_cfg_get(data_cfg, "train_window_sec_max", default_window_sec))
    if lo <= 0 or hi <= 0:
        raise ValueError("Training window_sec values must be positive")
    if lo > hi:
        raise ValueError("Training window_sec min must be <= max")
    return lo, hi


EMG_ARM_REQUIREMENTS = ("either", "both")


def _emg_arm_requirement(data_cfg: SimpleNamespace) -> str:
    """With hand_mode both: "either" keeps windows where at least one arm's EMG
    passes the checks (a failing arm is zero-filled in the sample); "both" needs
    both arms."""
    value = str(_cfg_get(data_cfg, "emg_arm_requirement", "either"))
    if value not in EMG_ARM_REQUIREMENTS:
        raise ValueError(f"data.emg_arm_requirement must be one of {EMG_ARM_REQUIREMENTS}")
    return value


def _train_window_grid(data_cfg: SimpleNamespace) -> np.ndarray | None:
    """Training window lengths when data.train_window_sec_step is set, else None.

    With a grid, eligibility is decided separately for every window length, so a
    center whose EMG is clean for a short window is not discarded because the
    longest window would touch a gap.
    """
    step = _cfg_get(data_cfg, "train_window_sec_step", None)
    if step is None:
        return None
    step = float(step)
    if not math.isfinite(step) or step <= 0:
        raise ValueError("data.train_window_sec_step must be positive")
    lo, hi = _train_window_sec_range(data_cfg)
    grid = np.round(lo + step * np.arange(int(math.floor((hi - lo) / step + 1e-9)) + 1), 6)
    return grid


def _window_sec_for_bounds(data_cfg: SimpleNamespace) -> float:
    default_window_sec = float(_cfg_get(data_cfg, "window_sec", 1.5))
    val_window_sec = float(_cfg_get(data_cfg, "val_window_sec", default_window_sec))
    train_window_sec_min, train_window_sec_max = _train_window_sec_range(data_cfg)
    if _train_window_grid(data_cfg) is not None:
        # Per-length eligibility re-checks bounds for longer windows, so keep
        # every center usable by the shortest window.
        return min(val_window_sec, train_window_sec_min)
    return max(default_window_sec, val_window_sec, train_window_sec_max)


def _nearest_indices(sorted_values: np.ndarray, values: np.ndarray) -> np.ndarray:
    """Vectorized _nearest_index (ties go to the left neighbour, as there)."""
    values = np.asarray(values, dtype=np.float64)
    if len(sorted_values) == 1:
        return np.zeros(values.shape, dtype=np.int64)
    right = np.clip(np.searchsorted(sorted_values, values), 1, len(sorted_values) - 1)
    left = right - 1
    use_right = np.abs(sorted_values[right] - values) < np.abs(sorted_values[left] - values)
    return np.where(use_right, right, left).astype(np.int64)


def _signal_context_sec(data_cfg: SimpleNamespace) -> float:
    value = float(_cfg_get(data_cfg, "signal_context_sec", 0.0))
    if not math.isfinite(value) or value < 0:
        raise ValueError("data.signal_context_sec must be finite and non-negative")
    return value


# Per-second EMG quality flags (one bit per check). Thresholds are in the
# armband's raw units (uV).
EMG_QA_BITS = {"lost": 1, "artifact": 2, "limit": 4, "swing": 8}
EMG_QA_DEFAULTS = {
    "min_received_fraction": 0.98,  # a second may miss at most 2% of its samples
    "lost_lookahead_sec": 0.25,     # packets stamped up to this late still count
    "min_duplicate_rows": 2,      # rows where all channels repeat (SDK-filled losses)
    "highpass_hz": 20.0,
    "notch_hz": [60.0, 120.0, 180.0],
    "notch_q": 30.0,
    "artifact_peak_uv": 5000.0,   # after high-pass + notches
    "artifact_rms_uv": 1000.0,
    "limit_uv": 377000.0,         # amplifier maximum
    "swing_std_uv": 10000.0,      # raw standard deviation over the second
}


def _emg_qa_settings(data_cfg: SimpleNamespace) -> tuple[dict[str, object] | None, int]:
    """Return (thresholds, bitmask of enforced checks), or (None, 0) when disabled."""
    qa_cfg = _cfg_get(data_cfg, "emg_qa", None)
    if qa_cfg is None or not bool(_cfg_get(qa_cfg, "enabled", True)):
        return None, 0
    params = {k: _cfg_get(qa_cfg, k, v) for k, v in EMG_QA_DEFAULTS.items()}
    params["notch_hz"] = [float(v) for v in params["notch_hz"]]
    checks = list(_cfg_get(qa_cfg, "checks", list(EMG_QA_BITS)))
    unknown = set(checks) - set(EMG_QA_BITS)
    if unknown:
        raise ValueError(f"data.emg_qa.checks has unknown checks: {sorted(unknown)}")
    return params, sum(EMG_QA_BITS[c] for c in set(checks))


def compute_emg_qa_flags(times: np.ndarray, raw_emg: np.ndarray, params: dict[str, object]) -> tuple[int, np.ndarray]:
    """Flag each whole Unix second of one armband's raw EMG.

    Returns (first_second, flags) where flags[i] holds EMG_QA_BITS for the
    second starting at first_second + i. Rows must be sorted by time.
    """
    from scipy import signal as sps

    t = np.asarray(times, dtype=np.float64)
    x = np.nan_to_num(np.asarray(raw_emg, dtype=np.float64))
    seconds = np.floor(t).astype(np.int64)
    first = int(seconds[0])
    idx = seconds - first
    flags = np.zeros(int(idx[-1]) + 1, dtype=np.uint8)

    # Lost samples. Some recordings stamp packets on arrival, so a delayed packet
    # leaves a gap followed by a burst without losing anything. Track how far the
    # running row count falls behind the band's rate: delays dip and recover, lost
    # samples are a lasting step down. Taking the best value just after each second
    # boundary ignores the dips. Seconds holding well under a second's worth of rows
    # (pauses) are lost too. Rows identical to the previous one on all channels are
    # SDK-filled losses.
    lost = np.zeros(len(flags), dtype=bool)
    if len(t) > 1 and t[-1] > t[0]:
        rate = (len(t) - 1) / (t[-1] - t[0])
        fraction = float(params["min_received_fraction"])
        lookahead = float(params["lost_lookahead_sec"])
        behind = np.arange(len(t)) - rate * (t - t[0])
        bounds = first + np.arange(len(flags) + 1, dtype=np.float64)
        j0 = np.searchsorted(t, bounds, side="left")
        j1 = np.searchsorted(t, bounds + lookahead, side="right")
        level = np.array([behind[a:b].max() if b > a else behind[min(a, len(t) - 1)]
                          for a, b in zip(j0, j1)])
        lost = level[1:] < level[:-1] - (1.0 - fraction) * rate
        starts = bounds[:-1]
        covered = np.clip(np.minimum(starts + 1.0, t[-1]) - np.maximum(starts, t[0]), 0.0, 1.0)
        received = (np.searchsorted(t, starts + 1.0 + lookahead, side="left")
                    - np.searchsorted(t, starts, side="left"))
        lost |= (covered > 0.5) & (received < fraction * rate * covered)
    duplicate = np.all(x[1:] == x[:-1], axis=1)
    lost |= np.bincount(idx[1:][duplicate], minlength=len(flags)) >= int(params["min_duplicate_rows"])
    flags[lost] |= EMG_QA_BITS["lost"]

    if len(t) > 1 and t[-1] > t[0]:
        fs = (len(t) - 1) / (t[-1] - t[0])
        nyquist = 0.5 * fs
        centered = x - x.mean(axis=0)
        filtered = centered
        if len(filtered) > 64:
            sos = sps.butter(4, float(params["highpass_hz"]), "highpass", fs=fs, output="sos")
            filtered = sps.sosfiltfilt(sos, filtered, axis=0)
            for hz in params["notch_hz"]:
                if hz < nyquist:
                    b, a = sps.iirnotch(hz, float(params["notch_q"]), fs=fs)
                    filtered = sps.filtfilt(b, a, filtered, axis=0)
        starts = np.concatenate([[0], np.flatnonzero(np.diff(idx)) + 1])
        bins = idx[starts]
        counts = np.diff(np.concatenate([starts, [len(idx)]]))[:, None]
        peak = np.maximum.reduceat(np.abs(filtered), starts, axis=0).max(axis=1)
        rms = np.sqrt(np.add.reduceat(filtered ** 2, starts, axis=0) / counts).max(axis=1)
        raw_peak = np.maximum.reduceat(np.abs(x), starts, axis=0).max(axis=1)
        mean = np.add.reduceat(centered, starts, axis=0) / counts
        var = np.add.reduceat(centered ** 2, starts, axis=0) / counts - mean ** 2
        std = np.sqrt(np.maximum(var, 0.0)).max(axis=1)
        enough = counts[:, 0] >= 2
        artifact = enough & ((peak > float(params["artifact_peak_uv"])) | (rms > float(params["artifact_rms_uv"])))
        flags[bins[artifact]] |= EMG_QA_BITS["artifact"]
        flags[bins[raw_peak >= 0.999 * float(params["limit_uv"])]] |= EMG_QA_BITS["limit"]
        flags[bins[enough & (std > float(params["swing_std_uv"]))]] |= EMG_QA_BITS["swing"]
    return first, flags


def _ns_to_builtin(value):
    if hasattr(value, "__dict__"):
        return {k: _ns_to_builtin(v) for k, v in vars(value).items()}
    if isinstance(value, list):
        return [_ns_to_builtin(v) for v in value]
    return value


@dataclass(frozen=True)
class Recording:
    name: str
    participant: str
    root: Path
    frames_dir: Path
    left_csv: Path
    right_csv: Path
    camera_poses_csv: Path
    hand_bboxes_csv: Path


class NoValidCenterTimesError(ValueError):
    """A recording has no camera/left/right interval after configured bounds."""


def discover_recordings(emg_root: str | Path) -> list[Recording]:
    root = Path(emg_root)
    recordings: list[Recording] = []
    for child in sorted(root.iterdir()):
        if not child.is_dir():
            continue
        required = {
            "camera_poses_csv": child / "camera_poses.csv",
            "hand_bboxes_csv": child / "hand_bboxes.csv",
            "left_csv": child / "left.csv",
            "right_csv": child / "right.csv",
            "frames_dir": child / "frames",
        }
        if not all(path.exists() for path in required.values()):
            continue
        recordings.append(
            Recording(
                name=child.name,
                participant=_participant_name(child.name),
                root=child,
                **required,
            )
        )
    if not recordings:
        raise ValueError(f"No valid recordings found under {root}")
    return recordings


def limit_participants(recordings: Sequence[Recording], max_participants: int | None, seed: int) -> list[Recording]:
    if max_participants is None:
        return list(recordings)

    participant_to_recordings: dict[str, list[Recording]] = {}
    for rec in recordings:
        participant_to_recordings.setdefault(rec.participant, []).append(rec)

    participants = sorted(participant_to_recordings)
    rng = random.Random(int(seed))
    rng.shuffle(participants)
    keep = set(participants[: int(max_participants)])
    return [rec for rec in recordings if rec.participant in keep]


class SimpleVideoTransform:
    def __init__(
        self,
        image_size: int,
        mean: Sequence[float] = (0.485, 0.456, 0.406),
        std: Sequence[float] = (0.229, 0.224, 0.225),
    ):
        self.image_size = int(image_size)
        self.mean = torch.tensor(mean, dtype=torch.float32).view(3, 1, 1)
        self.std = torch.tensor(std, dtype=torch.float32).view(3, 1, 1)

    def __call__(self, frames: Sequence[Image.Image]) -> torch.Tensor:
        tensors = []
        resample = getattr(getattr(Image, "Resampling", Image), "BILINEAR")
        for frame in frames:
            frame = frame.resize((self.image_size, self.image_size), resample)
            arr = np.asarray(frame, dtype=np.float32) / 255.0
            tensor = torch.from_numpy(arr).permute(2, 0, 1).contiguous()
            tensors.append((tensor - self.mean) / self.std)
        return torch.stack(tensors, dim=0)


class RecordingState:
    def __init__(self, recording: Recording, data_cfg: SimpleNamespace):
        self.recording = recording
        self.fs = int(_cfg_get(data_cfg, "fs", 500))
        self.window_sec = _window_sec_for_bounds(data_cfg)
        self.signal_context_sec = _signal_context_sec(data_cfg)
        self.emg_window_size = int(_cfg_get(data_cfg, "emg_window_size", 5))
        self.include_imu = bool(_cfg_get(data_cfg, "include_imu", True))
        self.emg_only = bool(_cfg_get(data_cfg, "emg_only", False))
        self.imu_only = bool(_cfg_get(data_cfg, "imu_only", False))
        self.log_emg = bool(_cfg_get(data_cfg, "log_emg", False))
        self.emg_preprocess = str(_cfg_get(data_cfg, "emg_preprocess", "envelope")).lower()
        self.emg_highpass_hz = float(_cfg_get(data_cfg, "emg_highpass_hz", 10.0))
        self.emg_standardize = bool(_cfg_get(data_cfg, "emg_standardize", True))
        self.min_filter_len = int(_cfg_get(data_cfg, "min_filter_len", 128))
        self.skip_initial_sec = float(_cfg_get(data_cfg, "skip_initial_sec", 4 * 60.0))
        self.max_timestamp_error_sec = float(
            _cfg_get(data_cfg, "max_timestamp_error_sec", 0.01)
        )
        self.min_signal_rows_per_sec = float(
            _cfg_get(data_cfg, "min_signal_rows_per_sec", 495.0)
        )
        signal_cache_dir = _cfg_get(data_cfg, "signal_cache_dir", None)
        self.signal_cache_dir = Path(signal_cache_dir) if signal_cache_dir else None
        self.emg_qa_params, self.emg_qa_mask = _emg_qa_settings(data_cfg)
        if self.emg_preprocess not in {"envelope", "highpass", "none", "raw"}:
            raise ValueError("data.emg_preprocess must be envelope, highpass, none, or raw")
        if self.max_timestamp_error_sec < 0:
            raise ValueError("data.max_timestamp_error_sec must be non-negative")
        if self.min_signal_rows_per_sec <= 0:
            raise ValueError("data.min_signal_rows_per_sec must be positive")

        self.camera_df = pd.read_csv(recording.camera_poses_csv).sort_values("frame_idx").reset_index(drop=True)
        self.hand_bboxes_df = pd.read_csv(recording.hand_bboxes_csv).sort_values("frame_idx").reset_index(drop=True)
        self.frame_manifest = self._load_and_validate_frame_manifest()
        self.frame_df = self._build_frame_table()
        self.frame_indices = self.frame_df["frame_idx"].to_numpy(dtype=np.int64)
        self.frame_times = self.frame_df["time_s"].to_numpy(dtype=np.float64)
        self.frame_row_positions = {
            int(frame_idx): position
            for position, frame_idx in enumerate(self.frame_indices)
        }

        cached_signals = self._load_signal_cache()
        cached_qa = self._load_qa_cache() if self.emg_qa_params is not None else None
        raw = {}
        if cached_signals is None or (self.emg_qa_params is not None and cached_qa is None):
            raw = {
                hand: _parse_unix_times(pd.read_csv(path), path)
                for hand, path in (("left", recording.left_csv), ("right", recording.right_csv))
            }
        if self.emg_qa_params is not None:
            if cached_qa is None:
                # From raw EMG, before _build_signal_array fills NaNs and filters.
                cached_qa = {}
                for hand in ("left", "right"):
                    cached_qa[f"{hand}_qa_start"], cached_qa[f"{hand}_qa_flags"] = self._compute_emg_qa(raw[hand])
                self._save_qa_cache(cached_qa)
            for name, array in cached_qa.items():
                setattr(self, name, array)
        if cached_signals is None:
            self.left_times, self.left_signal, self.left_emg, self.left_imu = self._build_signal_array(raw["left"])
            self.right_times, self.right_signal, self.right_emg, self.right_imu = self._build_signal_array(raw["right"])
            self._save_signal_cache()
        else:
            for name, array in cached_signals.items():
                setattr(self, name, array)
        del raw
        self._emg_qa_cumulative = {}
        if self.emg_qa_params is not None:
            for hand in ("left", "right"):
                bad = (np.asarray(getattr(self, f"{hand}_qa_flags")) & self.emg_qa_mask) != 0
                self._emg_qa_cumulative[hand] = (
                    int(np.asarray(getattr(self, f"{hand}_qa_start")).reshape(-1)[0]),
                    np.concatenate([[0], np.cumsum(bad)]),
                )
        self.signal_channels = int(self.left_signal.shape[1])
        self.emg_channels = int(self.left_emg.shape[1])
        self.imu_channels = int(self.left_imu.shape[1])

        self.min_center_time, self.max_center_time = self._center_time_bounds()
        self.valid_center_indices = np.flatnonzero(
            (self.frame_times >= self.min_center_time) & (self.frame_times <= self.max_center_time)
        ).astype(np.int64)
        if len(self.valid_center_indices) == 0:
            raise NoValidCenterTimesError(f"Recording {recording.name} has no valid center times")

    @staticmethod
    def _bool_column_matches(series: pd.Series, expected: bool) -> bool:
        normalized = series.astype(str).str.strip().str.lower()
        expected_text = "true" if expected else "false"
        return bool((normalized == expected_text).all())

    def _load_and_validate_frame_manifest(self) -> dict[str, object] | None:
        """Ensure saved pixels and hand boxes describe the same image geometry."""
        path = self.recording.frames_dir / "manifest.json"
        if not path.exists():
            return None  # No manifest: frames and hand boxes are used as stored.
        with path.open("r", encoding="utf-8") as handle:
            manifest = json.load(handle)

        operations = manifest.get("operations", {})
        rectified = bool(operations.get("rectify", False))
        resized = bool(operations.get("resize", operations.get("resize_half", False)))
        output = manifest.get("output", {})
        width = int(output.get("image_width", 0))
        height = int(output.get("image_height", 0))
        coordinate_space = str(
            output.get("coordinate_space", "rectified_linear" if rectified else "native_distorted")
        )
        if width <= 0 or height <= 0:
            raise ValueError(f"{path} has invalid output image dimensions")

        frame_paths = sorted(self.recording.frames_dir.glob("frame_*.jpg"))
        if not frame_paths:
            raise ValueError(f"No frame_*.jpg files found in {self.recording.frames_dir}")
        with Image.open(frame_paths[0]) as image:
            if image.size != (width, height):
                raise ValueError(
                    f"{frame_paths[0]} is {image.width}x{image.height}, but {path} "
                    f"declares {width}x{height}"
                )

        geometry_columns = {
            "image_width", "image_height", "coordinate_space", "rectified", "resized"
        }
        missing = geometry_columns.difference(self.hand_bboxes_df.columns)
        if missing:
            if rectified or resized:
                raise ValueError(
                    f"{self.recording.hand_bboxes_csv} predates the frame geometry in {path}; "
                    "regenerate hand_bboxes.csv for the current frames "
                    f"(missing columns: {sorted(missing)})"
                )
            return manifest

        bbox_widths = pd.to_numeric(self.hand_bboxes_df["image_width"], errors="coerce")
        bbox_heights = pd.to_numeric(self.hand_bboxes_df["image_height"], errors="coerce")
        if not (bbox_widths.eq(width).all() and bbox_heights.eq(height).all()):
            raise ValueError(
                f"{self.recording.hand_bboxes_csv} dimensions do not match {path}: "
                f"expected {width}x{height}"
            )
        if not self.hand_bboxes_df["coordinate_space"].astype(str).eq(coordinate_space).all():
            raise ValueError(
                f"{self.recording.hand_bboxes_csv} coordinate space does not match {path}: "
                f"expected {coordinate_space!r}"
            )
        if not self._bool_column_matches(self.hand_bboxes_df["rectified"], rectified):
            raise ValueError(f"{self.recording.hand_bboxes_csv} has the wrong rectified flag")
        if not self._bool_column_matches(self.hand_bboxes_df["resized"], resized):
            raise ValueError(f"{self.recording.hand_bboxes_csv} has the wrong resized flag")
        return manifest

    def _build_frame_table(self) -> pd.DataFrame:
        df = self.camera_df.copy()
        if "utc_timestamp_ns" not in df.columns:
            raise ValueError(f"{self.recording.camera_poses_csv} must contain utc_timestamp_ns")
        df["time_s"] = df["utc_timestamp_ns"].astype(np.float64) / 1e9
        prev_same = df["utc_timestamp_ns"].eq(df["utc_timestamp_ns"].shift(1))
        next_same = df["utc_timestamp_ns"].eq(df["utc_timestamp_ns"].shift(-1))
        df["has_duplicate_timestamp_neighbor"] = (prev_same | next_same).fillna(False)

        bbox_cols = [
            "frame_idx",
            "has_left",
            "left_xmin",
            "left_ymin",
            "left_xmax",
            "left_ymax",
            "has_right",
            "right_xmin",
            "right_ymin",
            "right_xmax",
            "right_ymax",
        ]
        missing = [c for c in bbox_cols if c not in self.hand_bboxes_df.columns]
        if missing:
            raise ValueError(f"{self.recording.hand_bboxes_csv} missing required columns: {missing}")

        merged = df.merge(self.hand_bboxes_df[bbox_cols], on="frame_idx", how="left")
        for col in ["has_left", "has_right"]:
            merged[col] = merged[col].where(merged[col].notna(), False).astype(bool)
        return merged.dropna(subset=["time_s"]).drop_duplicates("frame_idx").reset_index(drop=True)

    def _signal_cache_identity(self) -> dict[str, object]:
        def source_identity(path: Path) -> dict[str, object]:
            stat = path.stat()
            return {
                "path": str(path.resolve()),
                "size": int(stat.st_size),
                "mtime_ns": int(stat.st_mtime_ns),
            }

        identity = {
            "version": 1,
            "recording": self.recording.name,
            "left_csv": source_identity(self.recording.left_csv),
            "right_csv": source_identity(self.recording.right_csv),
            "preprocessing": {
                "fs": self.fs,
                "emg_window_size": self.emg_window_size,
                "include_imu": self.include_imu,
                "emg_only": self.emg_only,
                "imu_only": self.imu_only,
                "log_emg": self.log_emg,
                "emg_preprocess": self.emg_preprocess,
                "emg_highpass_hz": self.emg_highpass_hz,
                "emg_standardize": self.emg_standardize,
                "min_filter_len": self.min_filter_len,
            },
        }
        return identity

    def _signal_cache_array_names(self) -> tuple[str, ...]:
        return tuple(f"{hand}_{kind}" for hand in ("left", "right")
                     for kind in ("times", "signal", "emg", "imu"))

    def _qa_cache_path(self) -> Path | None:
        """EMG QA flags are cached apart from the signals, keyed by the raw CSVs and
        the QA thresholds, so changing a threshold does not rebuild the signals."""
        if self.signal_cache_dir is None:
            return None
        base = self._signal_cache_identity()
        identity = {"version": 2, "recording": base["recording"], "left_csv": base["left_csv"],
                    "right_csv": base["right_csv"], "emg_qa": self.emg_qa_params}
        serialized = json.dumps(identity, sort_keys=True, separators=(",", ":")).encode("utf-8")
        return self.signal_cache_dir / self.recording.name / f"qa_{hashlib.sha256(serialized).hexdigest()[:16]}"

    def _load_qa_cache(self) -> dict[str, np.ndarray] | None:
        path = self._qa_cache_path()
        if path is None or not (path / "complete").is_file():
            return None
        try:
            return {f"{hand}_qa_{kind}": np.load(path / f"{hand}_qa_{kind}.npy", allow_pickle=False)
                    for hand in ("left", "right") for kind in ("start", "flags")}
        except (OSError, ValueError) as exc:
            print(f"[contrastive] ignoring invalid EMG QA cache for {self.recording.name}: {exc}", flush=True)
            return None

    def _save_qa_cache(self, arrays: dict[str, np.ndarray]) -> None:
        path = self._qa_cache_path()
        if path is None:
            return
        path.mkdir(parents=True, exist_ok=True)
        for name, array in arrays.items():
            temporary = path / f".{name}.{os.getpid()}.tmp"
            with temporary.open("wb") as file:
                np.save(file, np.atleast_1d(array), allow_pickle=False)
            os.replace(temporary, path / f"{name}.npy")
        (path / "complete").write_text("")

    def _signal_cache_path(self, identity: dict[str, object]) -> Path | None:
        if self.signal_cache_dir is None:
            return None
        serialized = json.dumps(identity, sort_keys=True, separators=(",", ":")).encode("utf-8")
        fingerprint = hashlib.sha256(serialized).hexdigest()[:16]
        return self.signal_cache_dir / self.recording.name / fingerprint

    def _load_signal_cache(self) -> dict[str, np.ndarray] | None:
        identity = self._signal_cache_identity()
        cache_path = self._signal_cache_path(identity)
        if cache_path is None:
            return None
        manifest_path = cache_path / "manifest.json"
        array_names = self._signal_cache_array_names()
        if not manifest_path.is_file():
            return None
        try:
            with manifest_path.open("r") as file:
                manifest = json.load(file)
            if manifest.get("identity") != identity:
                return None
            arrays = {
                name: np.load(cache_path / f"{name}.npy", mmap_mode="r", allow_pickle=False)
                for name in array_names
            }
            if any(array.ndim != (1 if name.endswith("times") else 2) for name, array in arrays.items()):
                raise ValueError("cached signal arrays have invalid dimensions")
            for hand in ("left", "right"):
                if len(arrays[f"{hand}_times"]) != len(arrays[f"{hand}_signal"]):
                    raise ValueError("cached timestamps and signals have different row counts")
        except (OSError, ValueError, KeyError, json.JSONDecodeError) as exc:
            print(f"[contrastive] ignoring invalid signal cache for {self.recording.name}: {exc}", flush=True)
            return None
        print(f"[contrastive] loaded signal cache for {self.recording.name} from {cache_path}", flush=True)
        return arrays

    def _save_signal_cache(self) -> None:
        identity = self._signal_cache_identity()
        cache_path = self._signal_cache_path(identity)
        if cache_path is None:
            return
        cache_path.mkdir(parents=True, exist_ok=True)
        arrays = {name: np.atleast_1d(getattr(self, name)) for name in self._signal_cache_array_names()}
        temporary_paths = []
        try:
            for name, array in arrays.items():
                final_path = cache_path / f"{name}.npy"
                temporary_path = cache_path / f".{name}.{os.getpid()}.tmp"
                temporary_paths.append(temporary_path)
                with temporary_path.open("wb") as file:
                    np.save(file, np.asarray(array), allow_pickle=False)
                os.replace(temporary_path, final_path)
            manifest_path = cache_path / "manifest.json"
            temporary_manifest = cache_path / f".manifest.{os.getpid()}.tmp"
            temporary_paths.append(temporary_manifest)
            with temporary_manifest.open("w") as file:
                json.dump({"identity": identity}, file, sort_keys=True)
            os.replace(temporary_manifest, manifest_path)
        finally:
            for temporary_path in temporary_paths:
                temporary_path.unlink(missing_ok=True)
        print(f"[contrastive] saved signal cache for {self.recording.name} to {cache_path}", flush=True)

    def _compute_emg_qa(self, df: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
        emg_cols, _, _ = pick_signal_columns(df, include_imu=False, emg_only=True)
        first, flags = compute_emg_qa_flags(
            df["unix_time_s"].to_numpy(dtype=np.float64),
            df[emg_cols].to_numpy(dtype=np.float64),
            self.emg_qa_params,
        )
        return np.array([first], dtype=np.int64), flags

    def arm_window_is_usable(self, center_time: float, window_sec: float, hand: str) -> bool:
        """One arm ("left_hand"/"right_hand") passes the timestamp, density and EMG QA checks."""
        return self.signal_window_is_valid(center_time, window_sec, hand) and \
            self.signal_window_passes_qa(center_time, window_sec, hand)

    def signal_window_passes_qa(self, center_time: float, window_sec: float, hand_mode: str) -> bool:
        """False if the signal window touches a second flagged by an enforced EMG QA check."""
        cumulative = getattr(self, "_emg_qa_cumulative", None)
        if not cumulative:
            return True
        hands = {"left_hand": ["left"], "right_hand": ["right"], "both": ["left", "right"]}[hand_mode]
        half = 0.5 * float(window_sec)
        for hand in hands:
            first, cum = cumulative[hand]
            lo = min(max(int(math.floor(center_time - half)) - first, 0), len(cum) - 2)
            hi = min(max(int(math.floor(center_time + half)) - first, 0), len(cum) - 2)
            if cum[hi + 1] - cum[lo] > 0:
                return False
        return True

    def _build_signal_array(self, df: pd.DataFrame) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        emg_cols, accel_cols, gyro_cols = pick_signal_columns(
            df,
            include_imu=self.include_imu,
            emg_only=self.emg_only,
            imu_only=self.imu_only,
        )
        selected_cols = emg_cols + accel_cols + gyro_cols
        if not selected_cols:
            raise ValueError(f"No usable signal columns found for recording {self.recording.name}")

        for col in selected_cols:
            if df[col].isna().any():
                df[col] = df[col].fillna(df[col].mean())

        emg_proc = np.empty((len(df), 0), dtype=np.float32)
        imu_proc = np.empty((len(df), 0), dtype=np.float32)
        if not self.imu_only:
            emg = df[emg_cols].to_numpy(dtype=np.float32)
            if self.emg_preprocess == "envelope" and len(emg) >= self.min_filter_len:
                emg_proc = get_emg_data(emg, window_size=self.emg_window_size, fs=self.fs)
            elif self.emg_preprocess == "highpass" and len(emg) >= self.min_filter_len:
                emg_proc = highpass_only_emg(emg, fs=self.fs, cutoff=self.emg_highpass_hz).astype(np.float32)
            else:
                emg_proc = emg.astype(np.float32)
            if self.log_emg:
                emg_proc = np.log1p(np.maximum(emg_proc, 0.0)).astype(np.float32)

        if not self.emg_only:
            imu_parts = []
            if accel_cols:
                imu_parts.append(df[accel_cols].to_numpy(dtype=np.float32))
            if gyro_cols:
                imu_parts.append(df[gyro_cols].to_numpy(dtype=np.float32))
            if imu_parts:
                imu_proc = np.concatenate(imu_parts, axis=1).astype(np.float32)

        # Normalize the modalities independently. Concatenating these arrays gives
        # the fused input, while keeping them separate for the separate EMG and IMU towers.
        if emg_proc.shape[1] and self.emg_standardize:
            emg_proc = zscore_per_channel(emg_proc).astype(np.float32)
        if imu_proc.shape[1]:
            imu_proc = zscore_per_channel(imu_proc).astype(np.float32)
        arr = np.concatenate([x for x in (emg_proc, imu_proc) if x.shape[1]], axis=1)
        times = df["unix_time_s"].to_numpy(dtype=np.float64)
        return times, arr, emg_proc, imu_proc

    def _center_time_bounds(self) -> tuple[float, float]:
        half = 0.5 * self.window_sec
        frame_min = float(self.frame_times.min()) + self.skip_initial_sec + half
        frame_max = float(self.frame_times.max()) - half
        signal_half = half + self.signal_context_sec
        left_min = float(self.left_times.min()) + signal_half
        left_max = float(self.left_times.max()) - signal_half
        right_min = float(self.right_times.min()) + signal_half
        right_max = float(self.right_times.max()) - signal_half
        return max(frame_min, left_min, right_min), min(frame_max, left_max, right_max)

    def _signal_window_is_valid(
        self,
        times: np.ndarray,
        center_time: float,
        window_sec: float,
    ) -> bool:
        """Reject timestamp-misaligned windows with insufficient row density."""
        if len(times) == 0:
            return False

        half = 0.5 * float(window_sec)
        window_start = float(center_time) - half
        window_end = float(center_time) + half
        start_error = abs(float(times[_nearest_index(times, window_start)]) - window_start)
        end_error = abs(float(times[_nearest_index(times, window_end)]) - window_end)
        if max(start_error, end_error) > self.max_timestamp_error_sec:
            return False

        start_idx = int(np.searchsorted(times, window_start, side="left"))
        end_idx = int(np.searchsorted(times, window_end, side="right"))
        window_times = times[start_idx:end_idx]
        # Rows arrive in bursts, so consecutive timestamp gaps are not a valid
        # continuity measure. The CSV is sorted by unix_time_s on ingestion;
        # assess continuity using row density across the selected time window.
        required_samples = int(math.ceil(float(window_sec) * self.min_signal_rows_per_sec))
        if len(window_times) < required_samples:
            return False
        return True

    def signal_window_is_valid(
        self,
        center_time: float,
        window_sec: float,
        hand_mode: str,
    ) -> bool:
        if hand_mode == "left_hand":
            streams = [self.left_times]
        elif hand_mode == "right_hand":
            streams = [self.right_times]
        elif hand_mode == "both":
            streams = [self.left_times, self.right_times]
        else:
            raise ValueError(f"Unknown hand_mode: {hand_mode}")
        return all(self._signal_window_is_valid(times, center_time, window_sec) for times in streams)

    def clip_has_duplicate_timestamps(self, center_idx: int, num_frames: int, window_sec: float | None = None) -> bool:
        half = 0.5 * float(self.window_sec if window_sec is None else window_sec)
        center_time = float(self.frame_times[int(center_idx)])
        target_times = np.linspace(center_time - half, center_time + half, int(num_frames))
        table_indices = [_nearest_index(self.frame_times, float(t)) for t in target_times]
        return bool(self.frame_df.iloc[table_indices]["has_duplicate_timestamp_neighbor"].any())

    def load_frame(self, frame_idx: int) -> Image.Image:
        path = self.recording.frames_dir / f"frame_{int(frame_idx):06d}.jpg"
        return Image.open(path).convert("RGB")

    def row_for_frame(self, frame_idx: int) -> pd.Series | None:
        position = self.frame_row_positions.get(int(frame_idx))
        if position is None:
            return None
        return self.frame_df.iloc[position]


def augment_emg_arm(x: np.ndarray, rng: np.random.Generator, cfg, fs: int) -> np.ndarray:
    """Train-time EMG augmentation for one arm's (channels, samples) window (data.emg_augment).

    Each transform is applied independently with probability p; they target per-session nuisances: spectral tilt (skin / contact filtering), per-channel
    gain, near-identity cross-channel mixing and a fractional ring rotation (electrode placement / crosstalk; assumes
    the arm's channels are ordered around the forearm), and additive noise (noise floor)."""
    p = float(_cfg_get(cfg, "p", 0.5))
    x = x.astype(np.float64, copy=True)
    channels = x.shape[0]
    if rng.random() < p:  # spectral tilt: |X(f)| * (f / 100 Hz)^alpha, per-channel power kept
        alpha = rng.uniform(-1.0, 1.0) * float(_cfg_get(cfg, "tilt_alpha", 0.7))
        spec = np.fft.rfft(x, axis=1)
        freqs = np.fft.rfftfreq(x.shape[1], 1.0 / fs)
        weight = np.where(freqs > 0, (np.maximum(freqs, 1.0) / 100.0) ** alpha, 0.0)
        y = np.fft.irfft(spec * weight, n=x.shape[1], axis=1)
        x = y * (x.std(axis=1, keepdims=True) / (y.std(axis=1, keepdims=True) + 1e-8))
    if rng.random() < p:  # per-channel gain
        x = x * np.exp(float(_cfg_get(cfg, "gain_sigma", 0.3)) * rng.standard_normal((channels, 1)))
    if rng.random() < p:  # near-identity cross-channel mixing
        x = (np.eye(channels) + float(_cfg_get(cfg, "mix_eps", 0.1)) * rng.standard_normal((channels, channels))) @ x
    if rng.random() < p:  # fractional ring rotation of the electrode order
        shift = rng.uniform(-1.0, 1.0) * float(_cfg_get(cfg, "rotate_max_ch", 0.5))
        k, frac = int(np.floor(shift)), shift - np.floor(shift)
        x = (1.0 - frac) * np.roll(x, -k, axis=0) + frac * np.roll(x, -(k + 1), axis=0)
    if rng.random() < p:  # additive white noise at a random SNR
        lo, hi = _cfg_get(cfg, "noise_snr_db", [10.0, 30.0])
        snr = rng.uniform(float(lo), float(hi))
        x = x + x.std(axis=1, keepdims=True) * 10.0 ** (-snr / 20.0) * rng.standard_normal(x.shape)
    return x.astype(np.float32)


def augment_imu_arm(x: np.ndarray, rng: np.random.Generator, cfg) -> np.ndarray:
    """Train-time IMU augmentation for one arm's (6, samples) window: accel xyz then gyro xyz (data.imu_augment).

    Each transform is applied independently with probability p: one random 3-D rotation of both triplets (band orientation on the wrist; approximate on z-scored channels),
    per-channel gain, a slow random-walk drift, and additive noise."""
    p = float(_cfg_get(cfg, "p", 0.5))
    x = x.astype(np.float64, copy=True)
    if x.shape[0] == 6 and rng.random() < p:
        axis = rng.standard_normal(3)
        axis /= np.linalg.norm(axis) + 1e-12
        angle = np.deg2rad(rng.uniform(-1.0, 1.0) * float(_cfg_get(cfg, "rotate_max_deg", 30.0)))
        k = np.array([[0.0, -axis[2], axis[1]], [axis[2], 0.0, -axis[0]], [-axis[1], axis[0], 0.0]])
        rot = np.eye(3) + np.sin(angle) * k + (1.0 - np.cos(angle)) * k @ k
        x = np.concatenate([rot @ x[:3], rot @ x[3:6]])
    if rng.random() < p:  # per-channel gain
        x = x * np.exp(float(_cfg_get(cfg, "gain_sigma", 0.3)) * rng.standard_normal((x.shape[0], 1)))
    if rng.random() < p:  # slow drift: zero-mean random walk scaled to std drift_sigma
        walk = np.cumsum(rng.standard_normal(x.shape), axis=1)
        walk -= walk.mean(axis=1, keepdims=True)
        x = x + float(_cfg_get(cfg, "drift_sigma", 0.4)) * walk / (walk.std(axis=1, keepdims=True) + 1e-8)
    if rng.random() < p:  # additive white noise at a random SNR
        lo, hi = _cfg_get(cfg, "noise_snr_db", [20.0, 40.0])
        snr = rng.uniform(float(lo), float(hi))
        x = x + x.std(axis=1, keepdims=True) * 10.0 ** (-snr / 20.0) * rng.standard_normal(x.shape)
    return x.astype(np.float32)


class ContrastiveWindowDataset(Dataset):
    def __init__(
        self,
        recording_states: Sequence[RecordingState],
        center_indices_by_recording: dict[str, np.ndarray],
        data_cfg: SimpleNamespace,
        split: str,
        transform: SimpleVideoTransform,
        center_indices_by_window: dict[str, dict[float, np.ndarray]] | None = None,
    ):
        """center_indices_by_window: optional recording -> {window_sec: centers}; when
        given, a sample's center is drawn from the set for its window length."""
        self.recording_states = [
            state for state in recording_states if state.recording.name in center_indices_by_recording
        ]
        if not self.recording_states:
            raise ValueError(f"No eligible recordings for split={split}")

        self.center_indices_by_recording = {
            name: np.asarray(indices, dtype=np.int64)
            for name, indices in center_indices_by_recording.items()
            if len(indices) > 0
        }
        self.center_indices_by_window = None
        if center_indices_by_window is not None:
            self.center_indices_by_window = {
                name: {float(w): np.asarray(v, dtype=np.int64) for w, v in by_window.items()}
                for name, by_window in center_indices_by_window.items()
            }
        self.split = str(split)
        self.transform = transform
        self.window_sec = float(_cfg_get(data_cfg, "window_sec", 1.5))
        self.val_window_sec = float(_cfg_get(data_cfg, "val_window_sec", self.window_sec))
        self.signal_context_sec = _signal_context_sec(data_cfg)
        self.fs = int(_cfg_get(data_cfg, "fs", 500))
        self.num_frames = int(_cfg_get(data_cfg, "num_frames", 16))
        self.samples_per_epoch = int(_cfg_get(data_cfg, f"{self.split}_samples_per_epoch", 1000))
        self.hand_mode = str(_cfg_get(data_cfg, "hand_mode", "both"))
        self.require_visible_hands = bool(_cfg_get(data_cfg, "require_visible_hands", True))
        self.prefer_visible_hands = bool(_cfg_get(data_cfg, "prefer_visible_hands", False))
        self.visible_hand_preference_attempts = int(
            _cfg_get(data_cfg, "visible_hand_preference_attempts", 16)
        )
        self.use_hand_crops = bool(_cfg_get(data_cfg, "use_hand_crops", True))
        self.bbox_crop_image_scale = float(_cfg_get(data_cfg, "bbox_crop_image_scale", 0.5))
        self.no_hand_crop_image_scale = float(
            _cfg_get(data_cfg, "no_hand_crop_image_scale", self.bbox_crop_image_scale)
        )
        self.combine_hands = bool(_cfg_get(data_cfg, "combine_hands", True))
        self.emg_arm_requirement = _emg_arm_requirement(data_cfg)
        self.diagnostic_data = bool(_cfg_get(data_cfg, "diagnostic_data", False))
        # Optional train-time EMG/IMU augmentation; off unless data.{emg,imu}_augment.enabled is true.
        self.emg_augment = _cfg_get(data_cfg, "emg_augment", None)
        self.emg_augment_enabled = bool(_cfg_get(self.emg_augment, "enabled", False)) if self.emg_augment else False
        self.imu_augment = _cfg_get(data_cfg, "imu_augment", None)
        self.imu_augment_enabled = bool(_cfg_get(self.imu_augment, "enabled", False)) if self.imu_augment else False

        if self.hand_mode not in {"left_hand", "right_hand", "both"}:
            raise ValueError("data.hand_mode must be left_hand, right_hand, or both")
        if self.visible_hand_preference_attempts <= 0:
            raise ValueError("data.visible_hand_preference_attempts must be positive")

    def __len__(self) -> int:
        return self.samples_per_epoch

    def _hands(self) -> list[str]:
        if self.hand_mode == "left_hand":
            return ["left_hand"]
        if self.hand_mode == "right_hand":
            return ["right_hand"]
        return ["left_hand", "right_hand"]

    def _frame_is_visible(self, state: RecordingState, frame_idx: int) -> bool:
        row = state.row_for_frame(frame_idx)
        if row is None:
            return False
        if self.hand_mode == "left_hand":
            return bool(row["has_left"])
        if self.hand_mode == "right_hand":
            return bool(row["has_right"])
        return bool(row["has_left"]) or bool(row["has_right"])

    def _candidate_bboxes(self, state: RecordingState, frame_idx: int) -> list[tuple[float, float, float, float]]:
        row = state.row_for_frame(frame_idx)
        if row is None:
            return []
        out: list[tuple[float, float, float, float]] = []
        if self.hand_mode in {"left_hand", "both"} and bool(row["has_left"]):
            coords = [row["left_xmin"], row["left_ymin"], row["left_xmax"], row["left_ymax"]]
            if not any(pd.isna(v) for v in coords):
                out.append(tuple(float(v) for v in coords))
        if self.hand_mode in {"right_hand", "both"} and bool(row["has_right"]):
            coords = [row["right_xmin"], row["right_ymin"], row["right_xmax"], row["right_ymax"]]
            if not any(pd.isna(v) for v in coords):
                out.append(tuple(float(v) for v in coords))
        return out

    def _frame_ids_for_center(self, state: RecordingState, center_time: float, window_sec: float) -> list[int]:
        half = 0.5 * float(window_sec)
        target_times = np.linspace(center_time - half, center_time + half, self.num_frames)
        return [int(state.frame_indices[_nearest_index(state.frame_times, float(t))]) for t in target_times]

    def _clip_has_visible_hand(
        self,
        state: RecordingState,
        center_time: float,
        window_sec: float,
    ) -> bool:
        return any(
            self._candidate_bboxes(state, frame_idx)
            for frame_idx in self._frame_ids_for_center(state, center_time, window_sec)
        )

    def _sample_center_time(self, state: RecordingState, window_sec: float | None = None) -> float:
        indices = self.center_indices_by_recording[state.recording.name]
        by_window = (self.center_indices_by_window or {}).get(state.recording.name)
        if by_window is not None and window_sec is not None:
            lengths = np.array(list(by_window))
            nearest = float(lengths[np.argmin(np.abs(lengths - float(window_sec)))])
            if abs(nearest - float(window_sec)) > 1e-6:
                raise ValueError(f"window_sec {window_sec} is not one of the eligible window lengths")
            indices = by_window[nearest]
            if len(indices) == 0:
                raise ValueError(f"{state.recording.name} has no eligible centers for {window_sec:g} s windows")
        center_idx = int(indices[random.randint(0, len(indices) - 1)])
        return float(state.frame_times[center_idx])

    def _sample_crop_box(
        self,
        image: Image.Image,
        bbox: tuple[float, float, float, float] | None = None,
    ) -> tuple[int, int, int, int]:
        w, h = image.size
        if not self.use_hand_crops or self.split == "val":
            return 0, 0, w, h

        if bbox is None:
            crop_w = min(w, max(1, int(round(w * random.uniform(self.no_hand_crop_image_scale, 1.0)))))
            crop_h = min(h, max(1, int(round(h * random.uniform(self.no_hand_crop_image_scale, 1.0)))))
            crop_x1 = random.randint(0, max(0, w - crop_w))
            crop_y1 = random.randint(0, max(0, h - crop_h))
            return crop_x1, crop_y1, crop_x1 + crop_w, crop_y1 + crop_h

        x1, y1, x2, y2 = bbox
        bbox_w = max(float(x2) - float(x1), 1.0)
        bbox_h = max(float(y2) - float(y1), 1.0)
        crop_w = min(w, max(int(math.ceil(bbox_w)), int(round(w * random.uniform(self.bbox_crop_image_scale, 1.0)))))
        crop_h = min(h, max(int(math.ceil(bbox_h)), int(round(h * random.uniform(self.bbox_crop_image_scale, 1.0)))))

        min_x = max(0, int(math.ceil(x2 - crop_w)))
        max_x = min(int(math.floor(x1)), max(0, w - crop_w))
        min_y = max(0, int(math.ceil(y2 - crop_h)))
        max_y = min(int(math.floor(y1)), max(0, h - crop_h))
        if min_x > max_x or min_y > max_y:
            return 0, 0, w, h
        crop_x1 = random.randint(min_x, max_x)
        crop_y1 = random.randint(min_y, max_y)
        return crop_x1, crop_y1, crop_x1 + crop_w, crop_y1 + crop_h

    def _sample_video(
        self,
        state: RecordingState,
        center_time: float,
        window_sec: float,
        timing: dict[str, float] | None = None,
    ) -> tuple[torch.Tensor, list[int]]:
        start = time.perf_counter()
        frame_ids = self._frame_ids_for_center(state, center_time, window_sec)
        if timing is not None:
            timing["frame_ids"] = timing.get("frame_ids", 0.0) + time.perf_counter() - start

        start = time.perf_counter()
        visible_options = [
            (frame_idx, bbox)
            for frame_idx in frame_ids
            for bbox in self._candidate_bboxes(state, frame_idx)
        ]
        if timing is not None:
            timing["bbox_lookup"] = timing.get("bbox_lookup", 0.0) + time.perf_counter() - start
        start = time.perf_counter()
        if not visible_options:
            if self.require_visible_hands:
                raise ValueError(f"No visible hand in sampled clip for {state.recording.name}")
            anchor_frame_idx = frame_ids[0]
            anchor = state.load_frame(anchor_frame_idx)
            crop_box = self._sample_crop_box(anchor)
        else:
            anchor_frame_idx, anchor_bbox = visible_options[random.randint(0, len(visible_options) - 1)]
            anchor = state.load_frame(anchor_frame_idx)
            crop_box = self._sample_crop_box(anchor, anchor_bbox)
        if timing is not None:
            timing["anchor_load_crop_box"] = timing.get("anchor_load_crop_box", 0.0) + time.perf_counter() - start

        start = time.perf_counter()
        # Keep only cropped images in this clip-local cache to avoid retaining
        # full-resolution decodes. Reuse the already decoded crop anchor too.
        cropped_frames = {anchor_frame_idx: anchor.crop(crop_box)}
        del anchor
        frames = []
        for frame_idx in frame_ids:
            if frame_idx not in cropped_frames:
                cropped_frames[frame_idx] = state.load_frame(frame_idx).crop(crop_box)
            # Preserve order, duplicates, and independent images for transforms
            # that mutate their inputs or sample randomness per occurrence.
            frames.append(cropped_frames[frame_idx].copy())
        del cropped_frames
        if timing is not None:
            timing["frame_load_crop"] = timing.get("frame_load_crop", 0.0) + time.perf_counter() - start

        start = time.perf_counter()
        transformed = self.transform(frames)
        if timing is not None:
            timing["video_transform"] = timing.get("video_transform", 0.0) + time.perf_counter() - start
        if torch.is_tensor(transformed):
            video = transformed
        else:
            video = torch.stack(list(transformed), dim=0)
        return video, frame_ids

    def _extract_signal_window(
        self,
        times: np.ndarray,
        signal: np.ndarray,
        center_time: float,
        window_sec: float,
    ) -> np.ndarray:
        target_size = int(round(float(window_sec) * self.fs))
        half = 0.5 * float(window_sec)
        start_idx = int(np.searchsorted(times, center_time - half, side="left"))
        end_idx = int(np.searchsorted(times, center_time + half, side="right"))
        window = signal[start_idx:end_idx]

        if len(window) == 0:
            anchor = min(max(start_idx, 0), len(signal) - 1)
            window = signal[anchor : anchor + 1]
        if len(window) < target_size:
            pad = target_size - len(window)
            left = pad // 2
            right = pad - left
            window = np.pad(window, ((left, right), (0, 0)), mode="edge")
        elif len(window) > target_size:
            offset = max(0, (len(window) - target_size) // 2)
            window = window[offset : offset + target_size]
        return window.astype(np.float32)

    def _sample_visible_clip(
        self,
        state: RecordingState,
        window_sec: float,
        timing: dict[str, float] | None = None,
    ) -> tuple[float, torch.Tensor, list[int]]:
        if self.prefer_visible_hands and not self.require_visible_hands:
            center_time = 0.0
            for attempt in range(self.visible_hand_preference_attempts):
                start = time.perf_counter()
                center_time = self._sample_center_time(state, window_sec)
                if timing is not None:
                    timing["center_sample"] = (
                        timing.get("center_sample", 0.0) + time.perf_counter() - start
                    )
                if not self._clip_has_visible_hand(state, center_time, window_sec):
                    continue
                video, frame_ids = self._sample_video(
                    state,
                    center_time,
                    window_sec,
                    timing=timing,
                )
                if timing is not None:
                    timing["visible_attempts"] = float(attempt + 1)
                    timing["visible_fallback"] = 0.0
                return center_time, video, frame_ids

            # No visible-hand center was found. Keep the final valid center and
            # let _sample_video use its ordinary no-hand random crop.
            video, frame_ids = self._sample_video(
                state,
                center_time,
                window_sec,
                timing=timing,
            )
            if timing is not None:
                timing["visible_attempts"] = float(self.visible_hand_preference_attempts)
                timing["visible_fallback"] = 1.0
            return center_time, video, frame_ids

        if not self.require_visible_hands:
            start = time.perf_counter()
            center_time = self._sample_center_time(state, window_sec)
            if timing is not None:
                timing["center_sample"] = time.perf_counter() - start
            video, frame_ids = self._sample_video(
                state,
                center_time,
                window_sec,
                timing=timing,
            )
            if timing is not None:
                timing["visible_attempts"] = 1.0
            return center_time, video, frame_ids

        last_error: Exception | None = None
        for attempt in range(128):
            start = time.perf_counter()
            center_time = self._sample_center_time(state, window_sec)
            if timing is not None:
                timing["center_sample"] = (
                    timing.get("center_sample", 0.0) + time.perf_counter() - start
                )
            try:
                video, frame_ids = self._sample_video(
                    state,
                    center_time,
                    window_sec,
                    timing=timing,
                )
                if timing is not None:
                    timing["visible_attempts"] = float(attempt + 1)
                return center_time, video, frame_ids
            except ValueError as exc:
                last_error = exc
        raise ValueError(f"Could not sample visible clip for {state.recording.name}") from last_error

    def __getitem__(self, idx: int | tuple[int, float] | tuple[int, float, int]) -> dict[str, object]:
        sample_start = time.perf_counter()
        timing: dict[str, float] | None = {} if self.diagnostic_data else None
        window_sec = self.val_window_sec
        recording_index = None
        center_position = None  # frame-table position of the window centre, when the batch sampler chose it
        if isinstance(idx, tuple):
            if len(idx) not in {2, 3, 4}:
                raise ValueError("Dataset tuple indices must be (sample, window_sec[, recording_index[, center]])")
            _, sampled_window_sec, *recording_indices = idx
            window_sec = float(sampled_window_sec)
            if recording_indices:
                recording_index = int(recording_indices[0])
            if len(recording_indices) > 1:
                center_position = int(recording_indices[1])

        start = time.perf_counter()
        if recording_index is None:
            recording_index = random.randint(0, len(self.recording_states) - 1)
        if not 0 <= recording_index < len(self.recording_states):
            raise IndexError(f"recording_index {recording_index} is outside the dataset")
        state = self.recording_states[recording_index]
        if timing is not None:
            timing["state_sample"] = time.perf_counter() - start

        start = time.perf_counter()
        if center_position is not None:
            center_time = float(state.frame_times[center_position])
            video, frame_ids = self._sample_video(state, center_time, window_sec, timing=timing)
        else:
            center_time, video, frame_ids = self._sample_visible_clip(state, window_sec, timing=timing)
        signal_window_sec = window_sec + 2.0 * self.signal_context_sec
        if timing is not None:
            timing["sample_visible_clip"] = time.perf_counter() - start

        emg_by_hand = {}
        imu_by_hand = {}
        signal_by_hand = {}
        # With emg_arm_requirement "either", one arm may fail this window's checks;
        # its EMG and IMU are replaced by zeros and arm_valid marks it.
        arm_valid = {}
        usable = getattr(state, "arm_window_is_usable", None)
        for hand in self._hands():
            arm_valid[hand] = True
            if self.hand_mode == "both" and self.emg_arm_requirement == "either" and usable is not None:
                arm_valid[hand] = bool(usable(center_time, signal_window_sec, hand))
            start = time.perf_counter()
            if hand == "left_hand":
                times, signal_source, emg_source, imu_source = (
                    state.left_times, state.left_signal, state.left_emg, state.left_imu
                )
            else:
                times, signal_source, emg_source, imu_source = (
                    state.right_times, state.right_signal, state.right_emg, state.right_imu
                )
            signal_by_hand[hand] = torch.from_numpy(
                self._extract_signal_window(times, signal_source, center_time, signal_window_sec).T.copy()
            )
            emg_window = self._extract_signal_window(times, emg_source, center_time, signal_window_sec).T
            if self.split == "train" and self.emg_augment_enabled and arm_valid[hand]:
                emg_window = augment_emg_arm(emg_window, np.random.default_rng(random.getrandbits(64)),
                                             self.emg_augment, self.fs)
            emg_by_hand[hand] = torch.from_numpy(emg_window.copy())
            imu_window = self._extract_signal_window(times, imu_source, center_time, signal_window_sec).T
            if self.split == "train" and self.imu_augment_enabled and arm_valid[hand]:
                imu_window = augment_imu_arm(imu_window, np.random.default_rng(random.getrandbits(64)),
                                             self.imu_augment)
            imu_by_hand[hand] = torch.from_numpy(imu_window.copy())
            if not arm_valid[hand]:
                for tensors in (signal_by_hand, emg_by_hand, imu_by_hand):
                    tensors[hand] = torch.zeros_like(tensors[hand])
            if timing is not None:
                key = f"emg_extract_{hand}"
                timing[key] = timing.get(key, 0.0) + time.perf_counter() - start

        start = time.perf_counter()
        if self.combine_hands and len(emg_by_hand) > 1:
            emg = torch.cat([signal_by_hand[hand] for hand in self._hands()], dim=0)
            emg_separate = torch.cat([emg_by_hand[hand] for hand in self._hands()], dim=0)
            imu = torch.cat([imu_by_hand[hand] for hand in self._hands()], dim=0)
        else:
            emg = next(iter(signal_by_hand.values()))
            emg_separate = next(iter(emg_by_hand.values()))
            imu = next(iter(imu_by_hand.values()))
        if timing is not None:
            timing["emg_combine"] = time.perf_counter() - start
            timing["sample_total"] = time.perf_counter() - sample_start

        item = {
            "video": video,
            "emg": emg,
            "emg_separate": emg_separate,
            "imu": imu,
            # "emg" is the fused per-hand layout [left EMG, left IMU, right EMG, right IMU];
            # "emg_separate" and "imu" feed the separate EMG and IMU towers.
            "emg_by_hand": signal_by_hand,
            "emg_separate_by_hand": emg_by_hand,
            "imu_by_hand": imu_by_hand,
            "recording": state.recording.name,
            "participant": state.recording.participant,
            "center_time": torch.tensor(center_time, dtype=torch.float32),
            "frame_ids": torch.tensor(frame_ids, dtype=torch.long),
            "window_sec": torch.tensor(window_sec, dtype=torch.float32),
            "signal_window_sec": torch.tensor(signal_window_sec, dtype=torch.float32),
            # [left, right]: 1 if that arm's EMG/IMU is real, 0 if zero-filled (or not used).
            "arm_valid": torch.tensor([float(arm_valid.get(h, False)) for h in ("left_hand", "right_hand")]),
        }
        if timing is not None:
            item["data_timing"] = {key: torch.tensor(value, dtype=torch.float32) for key, value in timing.items()}
        return item


class WindowBatchSampler(Sampler[list[tuple[int, float, int]]]):
    def __init__(
        self,
        dataset_len: int,
        batch_size: int,
        min_window_sec: float,
        max_window_sec: float,
        shuffle: bool,
        drop_last: bool,
        num_recordings: int = 1,
        same_recording_per_batch: bool = True,
        seed: int = 0,
        window_grid: Sequence[float] | None = None,
        recording_weights: np.ndarray | None = None,
        fill_nonoverlap: dict | None = None,
    ):
        """window_grid: draw window lengths from these values instead of uniformly.
        recording_weights: (num_recordings, len(window_grid)) sampling weights per
        window length, e.g. eligible-window counts; zero means never sampled.
        fill_nonoverlap (data.same_recording_fill_nonoverlap): build each GLOBAL batch
        (batch_size x world_size) from one recording with non-overlapping windows, topping it up from further
        recordings when it runs out; every rank builds the same global batch (shared seed) and yields its slice.
        Keys: eligible (per recording: {window_sec: centre frame positions}), frame_times (per recording),
        context_sec, rank, world_size."""
        self.fill = fill_nonoverlap
        self.dataset_len = int(dataset_len)
        self.batch_size = int(batch_size)
        self.min_window_sec = float(min_window_sec)
        self.max_window_sec = float(max_window_sec)
        self.shuffle = bool(shuffle)
        self.drop_last = bool(drop_last)
        self.num_recordings = int(num_recordings)
        self.same_recording_per_batch = bool(same_recording_per_batch)
        self.seed = int(seed)
        self.epoch = 0
        if self.batch_size <= 0:
            raise ValueError("batch_size must be positive")
        if self.min_window_sec <= 0 or self.max_window_sec <= 0:
            raise ValueError("window_sec values must be positive")
        if self.min_window_sec > self.max_window_sec:
            raise ValueError("train_window_sec range min must be <= max")
        if self.num_recordings <= 0:
            raise ValueError("num_recordings must be positive")
        self.window_grid = None if window_grid is None else [float(w) for w in window_grid]
        self.recording_weights = None
        if recording_weights is not None:
            weights = np.asarray(recording_weights, dtype=np.float64)
            if self.window_grid is None or weights.shape != (self.num_recordings, len(self.window_grid)):
                raise ValueError("recording_weights must be (num_recordings, len(window_grid))")
            if (weights < 0).any():
                raise ValueError("recording_weights must be non-negative")
            usable = weights.sum(axis=0) > 0
            if not usable.any():
                raise ValueError("No window length has any eligible recording")
            # Lengths no recording can supply are never drawn.
            self.window_grid = [w for w, keep in zip(self.window_grid, usable) if keep]
            self.recording_weights = [weights[:, i].tolist() for i in np.flatnonzero(usable)]

    def _recordings_for_batch(self, rng: random.Random, window_index: int | None, count: int,
                              start: int, batch_number: int) -> list[int]:
        population = range(self.num_recordings)
        if self.recording_weights is not None and window_index is not None and self.shuffle:
            weights = self.recording_weights[window_index]
            draws = 1 if self.same_recording_per_batch else count
            chosen = rng.choices(population, weights=weights, k=draws)
            return chosen * count if self.same_recording_per_batch else chosen
        if self.same_recording_per_batch:
            recording_index = (
                rng.randrange(self.num_recordings) if self.shuffle else batch_number % self.num_recordings
            )
            return [recording_index] * count
        if self.shuffle:
            return [rng.randrange(self.num_recordings) for _ in range(count)]
        # Keep non-shuffled iteration deterministic and balanced while
        # allowing a validation batch to contain multiple recordings.
        return [(start + offset) % self.num_recordings for offset in range(count)]

    def _fill_global_batch(self, rng: random.Random, window_index: int, window_sec: float) -> list[tuple[int, int]]:
        """(recording, centre position) pairs for one global batch: recordings drawn in proportion to their
        eligible time (recording_weights), windows placed uniformly at random within a recording and accepted only
        if their full signal span (window + 2 x context) does not overlap an already chosen one; a recording is
        used until no further non-overlapping window fits (or the batch is full), then the next one is drawn."""
        need = self.batch_size * int(self.fill["world_size"])
        span = float(window_sec) + 2.0 * float(self.fill["context_sec"])
        weights = list(self.recording_weights[window_index])
        picks: list[tuple[int, int]] = []
        while len(picks) < need:
            if sum(weights) <= 0:
                raise RuntimeError(f"Not enough non-overlapping {window_sec:g} s windows for a global batch of {need}")
            rec = rng.choices(range(self.num_recordings), weights=weights, k=1)[0]
            weights[rec] = 0.0  # each recording is used at most once per batch
            positions = self.fill["eligible"][rec][float(window_sec)]
            times = self.fill["frame_times"][rec]
            chosen: list[float] = []
            failures = 0
            while len(picks) < need and failures < 64 and len(positions):
                pos = int(positions[rng.randrange(len(positions))])
                t = float(times[pos])
                k = bisect.bisect_left(chosen, t)
                if (k > 0 and t - chosen[k - 1] < span) or (k < len(chosen) and chosen[k] - t < span):
                    failures += 1
                    continue
                failures = 0
                chosen.insert(k, t)
                picks.append((rec, pos))
        rng.shuffle(picks)
        return picks

    def __iter__(self):
        # Use a sampler-local RNG so every distributed rank chooses the same
        # recording for the effective global contrastive batch.
        rng = random.Random(self.seed + self.epoch)
        self.epoch += 1
        if self.fill is not None:
            rank = int(self.fill["rank"])
            for batch_number in range(len(self)):
                window_index = rng.randrange(len(self.window_grid))
                window_sec = self.window_grid[window_index]
                picks = self._fill_global_batch(rng, window_index, window_sec)
                mine = picks[rank * self.batch_size:(rank + 1) * self.batch_size]
                yield [(batch_number * self.batch_size + i, window_sec, rec, pos) for i, (rec, pos) in enumerate(mine)]
            return
        indices = list(range(self.dataset_len))
        if self.shuffle:
            rng.shuffle(indices)
        batch_number = 0
        for start in range(0, self.dataset_len, self.batch_size):
            batch = indices[start : start + self.batch_size]
            if self.drop_last and len(batch) < self.batch_size:
                continue
            window_index = None
            if self.window_grid is not None:
                window_index = rng.randrange(len(self.window_grid))
                window_sec = self.window_grid[window_index]
            else:
                window_sec = rng.uniform(self.min_window_sec, self.max_window_sec)
            recording_indices = self._recordings_for_batch(rng, window_index, len(batch), start, batch_number)
            yield [
                (idx, window_sec, recording_index)
                for idx, recording_index in zip(batch, recording_indices)
            ]
            batch_number += 1

    def __len__(self) -> int:
        if self.drop_last:
            return self.dataset_len // self.batch_size
        return int(math.ceil(self.dataset_len / self.batch_size))


def _eligible_center_indices(
    state: RecordingState,
    split_indices: np.ndarray,
    hand_mode: str,
    num_frames: int,
    window_sec: float | None = None,
    require_visible_hands: bool = True,
    qa_rejected: list[int] | None = None,
    arm_requirement: str = "both",
) -> np.ndarray:
    """qa_rejected, if given, is a one-element counter of windows dropped by EMG QA.
    arm_requirement "either" (hand_mode both) accepts a window if one arm passes."""
    out = []
    use_window_sec = float(state.window_sec if window_sec is None else window_sec)
    half = 0.5 * use_window_sec
    for center_idx in split_indices:
        if state.clip_has_duplicate_timestamps(int(center_idx), num_frames=num_frames, window_sec=use_window_sec):
            continue
        center_time = float(state.frame_times[int(center_idx)])
        signal_window_sec = use_window_sec + 2.0 * getattr(state, "signal_context_sec", 0.0)
        if hand_mode == "both" and arm_requirement == "either":
            signal_ok = [state.signal_window_is_valid(center_time, signal_window_sec, h)
                         for h in ("left_hand", "right_hand")]
            if not any(signal_ok):
                continue
            if not any(ok and state.signal_window_passes_qa(center_time, signal_window_sec, h)
                       for ok, h in zip(signal_ok, ("left_hand", "right_hand"))):
                if qa_rejected is not None:
                    qa_rejected[0] += 1
                continue
            qa_check = None
        elif not state.signal_window_is_valid(center_time, signal_window_sec, hand_mode):
            continue
        else:
            qa_check = getattr(state, "signal_window_passes_qa", None)
        if qa_check is not None and not qa_check(center_time, signal_window_sec, hand_mode):
            if qa_rejected is not None:
                qa_rejected[0] += 1
            continue
        target_times = np.linspace(center_time - half, center_time + half, int(num_frames))
        frame_ids = [int(state.frame_indices[_nearest_index(state.frame_times, float(t))]) for t in target_times]
        if not require_visible_hands:
            out.append(int(center_idx))
            continue

        visible = False
        for frame_idx in frame_ids:
            row = state.row_for_frame(frame_idx)
            if row is None:
                continue
            if hand_mode == "left_hand":
                visible = bool(row["has_left"])
            elif hand_mode == "right_hand":
                visible = bool(row["has_right"])
            else:
                visible = bool(row["has_left"]) or bool(row["has_right"])
            if visible:
                break
        if visible:
            out.append(int(center_idx))
    return np.asarray(out, dtype=np.int64)


def _eligible_center_mask(
    state: RecordingState,
    center_indices: np.ndarray,
    hand_mode: str,
    num_frames: int,
    window_sec: float,
    require_visible_hands: bool = True,
    arm_requirement: str = "both",
) -> tuple[np.ndarray, int]:
    """Vectorized _eligible_center_indices for one window length, plus its bounds.

    Returns (mask over center_indices, number rejected only by EMG QA).
    """
    center_indices = np.asarray(center_indices, dtype=np.int64)
    centers = state.frame_times[center_indices]
    window_sec = float(window_sec)
    half = 0.5 * window_sec
    signal_window_sec = window_sec + 2.0 * float(getattr(state, "signal_context_sec", 0.0))
    signal_half = 0.5 * signal_window_sec
    streams = {"left_hand": ["left"], "right_hand": ["right"], "both": ["left", "right"]}[hand_mode]

    ok = (centers >= state.frame_times.min() + state.skip_initial_sec + half) & (
        centers <= state.frame_times.max() - half)
    for hand in ("left", "right"):  # _center_time_bounds uses both arms regardless of hand_mode
        times = getattr(state, f"{hand}_times")
        ok &= (centers >= times.min() + signal_half) & (centers <= times.max() - signal_half)

    # Same arithmetic as the per-center np.linspace: targets can sit exactly between
    # two frames, so a different rounding would pick a different frame.
    targets = np.linspace(centers - half, centers + half, int(num_frames), axis=1)
    rows = _nearest_indices(state.frame_times, targets)
    duplicate = state.frame_df["has_duplicate_timestamp_neighbor"].to_numpy(dtype=bool)
    ok &= ~duplicate[rows].any(axis=1)

    required = int(math.ceil(signal_window_sec * state.min_signal_rows_per_sec))
    signal_ok, qa_ok = {}, {}
    cumulative = getattr(state, "_emg_qa_cumulative", None)
    for hand in streams:
        times = np.asarray(getattr(state, f"{hand}_times"))
        if len(times) == 0:
            signal_ok[hand] = np.zeros(len(centers), dtype=bool)
        else:
            starts, ends = centers - signal_half, centers + signal_half
            start_error = np.abs(times[_nearest_indices(times, starts)] - starts)
            end_error = np.abs(times[_nearest_indices(times, ends)] - ends)
            count = np.searchsorted(times, ends, side="right") - np.searchsorted(times, starts, side="left")
            signal_ok[hand] = (np.maximum(start_error, end_error) <= state.max_timestamp_error_sec) & (count >= required)
        qa_ok[hand] = np.ones(len(centers), dtype=bool)
        if cumulative:
            first, cum = cumulative[hand]
            lo = np.clip(np.floor(centers - signal_half).astype(np.int64) - first, 0, len(cum) - 2)
            hi = np.clip(np.floor(centers + signal_half).astype(np.int64) - first, 0, len(cum) - 2)
            qa_ok[hand] = (cum[hi + 1] - cum[lo]) == 0
    combine = np.logical_or.reduce if hand_mode == "both" and arm_requirement == "either" else np.logical_and.reduce
    signal_pass = combine([signal_ok[h] for h in streams])
    full_pass = combine([signal_ok[h] & qa_ok[h] for h in streams])
    qa_rejected = int((ok & signal_pass & ~full_pass).sum()) if cumulative else 0
    ok &= full_pass

    if require_visible_hands:
        columns = {"left_hand": ["has_left"], "right_hand": ["has_right"], "both": ["has_left", "has_right"]}
        visible = np.zeros(len(state.frame_df), dtype=bool)
        for column in columns[hand_mode]:
            visible |= state.frame_df[column].to_numpy(dtype=bool)
        ok &= visible[rows].any(axis=1)
    return ok, qa_rejected


def _raise_open_file_limit() -> None:
    """Cached signals are memory-mapped and each map holds a file descriptor
    (about 8 per recording), which exceeds the common soft limit of 1024. Raise
    the soft limit to the hard limit; failing loads would otherwise fall back to
    rebuilding every recording from CSV in RAM."""
    try:
        import resource
        soft, hard = resource.getrlimit(resource.RLIMIT_NOFILE)
        if hard == resource.RLIM_INFINITY or soft < hard:
            target = hard if hard != resource.RLIM_INFINITY else max(soft, 1 << 20)
            resource.setrlimit(resource.RLIMIT_NOFILE, (target, hard))
            soft = target
        if soft < 4096:
            print(f"[contrastive] warning: open-file limit is {soft}; loading the signal cache "
                  "needs about 8 per recording", flush=True)
    except (ImportError, ValueError, OSError) as exc:
        print(f"[contrastive] could not raise the open-file limit: {exc}", flush=True)


def _fill_nonoverlap_config(data_cfg, train_ds, train_indices_by_window, window_grid):
    """WindowBatchSampler fill_nonoverlap settings when data.same_recording_fill_nonoverlap is true (default off)."""
    if not bool(_cfg_get(data_cfg, "same_recording_fill_nonoverlap", False)):
        return None
    if window_grid is None or train_indices_by_window is None:
        raise ValueError("same_recording_fill_nonoverlap needs a train window grid (train_window_sec_step)")
    import torch.distributed as dist

    distributed = dist.is_available() and dist.is_initialized()
    return dict(
        eligible=[{float(w): np.asarray(train_indices_by_window[s.recording.name][float(w)], dtype=np.int64)
                   for w in window_grid} for s in train_ds.recording_states],
        frame_times=[np.asarray(s.frame_times, dtype=np.float64) for s in train_ds.recording_states],
        context_sec=_signal_context_sec(data_cfg),
        rank=dist.get_rank() if distributed else 0,
        world_size=dist.get_world_size() if distributed else 1,
    )


def build_dataloaders(cfg: SimpleNamespace, diagnostic_data: bool = False):
    _raise_open_file_limit()
    data_cfg = cfg.data
    setattr(data_cfg, "diagnostic_data", bool(diagnostic_data))
    seed = int(getattr(getattr(cfg, "experiment", SimpleNamespace(seed=0)), "seed", 0))
    val_recordings = set(_as_list(_cfg_get(data_cfg, "val_recordings", [])))
    # data.allow_no_val: pretrain on every recording (no held-out validation; no val metrics or best.pt).
    allow_no_val = bool(_cfg_get(data_cfg, "allow_no_val", False))
    if not val_recordings and not allow_no_val:
        raise ValueError("data.val_recordings must list at least one held-out recording "
                         "(or set data.allow_no_val: true to pretrain without validation)")

    recordings = discover_recordings(_cfg_get(data_cfg, "emg_root", ""))

    # Recordings held out of both splits, e.g. ones whose metadata has not been
    # verified yet. Unlike a discovery failure this is deliberate, so name an
    # unknown recording loudly rather than silently excluding nothing.
    excluded = set(_as_list(_cfg_get(data_cfg, "exclude_recordings", [])))
    if excluded:
        found = {rec.name for rec in recordings}
        unknown = sorted(excluded - found)
        if unknown:
            raise ValueError(f"data.exclude_recordings names unknown recordings: {unknown}")
        conflict = sorted(excluded & val_recordings)
        if conflict:
            raise ValueError(f"Recordings are both excluded and held out for validation: {conflict}")
        recordings = [rec for rec in recordings if rec.name not in excluded]
        print(
            f"[contrastive] excluding {len(excluded)} recording(s) via "
            f"data.exclude_recordings: {sorted(excluded)}",
            flush=True,
        )

    recordings = limit_participants(recordings, _cfg_get(data_cfg, "max_participants", None), seed=seed)

    available = {rec.name for rec in recordings}
    missing = sorted(val_recordings - available)
    if missing:
        raise ValueError(f"Validation recordings not found under emg_root: {missing}")

    states = []
    for recording in recordings:
        try:
            states.append(RecordingState(recording, data_cfg))
        except NoValidCenterTimesError as exc:
            # Short recordings can legitimately have no frames after a global
            # initial-skip setting. They should not abort every other recording.
            print(f"[contrastive] skipping {recording.name}: {exc}", flush=True)
    if not states:
        raise ValueError("No recordings have valid shared camera/left/right center times")
    signal_cfg = _cfg_get(_cfg_get(cfg, "model", SimpleNamespace()), "emg", SimpleNamespace())
    if str(_cfg_get(signal_cfg, "arch", "")) == "emg_imu_temporal":
        expected_emg = int(_cfg_get(signal_cfg, "emg_channels_per_hand", 8))
        expected_imu = int(_cfg_get(signal_cfg, "imu_channels_per_hand", 6))
        for state in states:
            for hand in ("left", "right"):
                actual = (getattr(state, f"{hand}_emg").shape[1],
                          getattr(state, f"{hand}_imu").shape[1])
                if actual != (expected_emg, expected_imu):
                    raise ValueError(f"{state.recording.name} {hand}: EMG/IMU channels {actual} "
                                     f"do not match {(expected_emg, expected_imu)}")
    hand_mode = str(_cfg_get(data_cfg, "hand_mode", "both"))
    require_visible_hands = bool(_cfg_get(data_cfg, "require_visible_hands", True))
    num_frames = int(_cfg_get(data_cfg, "num_frames", 16))
    default_window_sec = float(_cfg_get(data_cfg, "window_sec", 1.5))
    val_window_sec = float(_cfg_get(data_cfg, "val_window_sec", default_window_sec))
    train_window_sec_min, train_window_sec_max = _train_window_sec_range(data_cfg)

    window_grid = _train_window_grid(data_cfg)
    arm_requirement = _emg_arm_requirement(data_cfg)
    train_indices: dict[str, np.ndarray] = {}
    val_indices: dict[str, np.ndarray] = {}
    # Grid mode: recording -> {window_sec: eligible center indices} for training.
    train_indices_by_window: dict[str, dict[float, np.ndarray]] | None = {} if window_grid is not None else None
    qa_totals = {"train": [0, 0], "val": [0, 0]}  # [kept, rejected by EMG QA]
    for state in states:
        is_val = state.recording.name in val_recordings
        totals = qa_totals["val" if is_val else "train"]
        if window_grid is not None:
            lengths = [val_window_sec] if is_val else [float(w) for w in window_grid]
            by_window = {}
            for length in lengths:
                mask, rejected = _eligible_center_mask(
                    state, state.valid_center_indices, hand_mode, num_frames,
                    window_sec=length, require_visible_hands=require_visible_hands,
                    arm_requirement=arm_requirement,
                )
                by_window[length] = state.valid_center_indices[mask]
                totals[0] += int(mask.sum())
                totals[1] += rejected
            if not any(len(v) for v in by_window.values()):
                print(f"[contrastive] no eligible windows in {state.recording.name}", flush=True)
                continue
            if is_val:
                val_indices[state.recording.name] = by_window[val_window_sec]
            else:
                # Any center usable at some length; per-length sets drive sampling.
                train_indices[state.recording.name] = np.unique(np.concatenate(list(by_window.values())))
                train_indices_by_window[state.recording.name] = by_window
            continue
        eligible_window_sec = val_window_sec if is_val else train_window_sec_max
        qa_rejected = [0]
        eligible = _eligible_center_indices(
            state,
            state.valid_center_indices,
            hand_mode,
            num_frames,
            window_sec=eligible_window_sec,
            require_visible_hands=require_visible_hands,
            qa_rejected=qa_rejected,
            arm_requirement=arm_requirement,
        )
        totals[0] += len(eligible)
        totals[1] += qa_rejected[0]
        if len(eligible) == 0:
            if qa_rejected[0]:
                print(f"[contrastive] EMG QA left no windows in {state.recording.name}", flush=True)
            continue
        if is_val:
            val_indices[state.recording.name] = eligible
        else:
            train_indices[state.recording.name] = eligible

    if window_grid is not None:
        for length in window_grid:
            count = sum(len(v[float(length)]) for v in train_indices_by_window.values())
            recordings_with = sum(len(v[float(length)]) > 0 for v in train_indices_by_window.values())
            print(f"[contrastive] train window {length:g} s: {count} eligible centers "
                  f"in {recordings_with} recordings", flush=True)

    if _emg_qa_settings(data_cfg)[0] is not None:
        for split, (kept, rejected) in qa_totals.items():
            share = 100.0 * rejected / max(kept + rejected, 1)
            print(f"[contrastive] EMG QA removed {rejected} of {kept + rejected} {split} window centers "
                  f"({share:.1f}%)", flush=True)

    image_size = int(_cfg_get(data_cfg, "image_size", 224))
    normalize = _cfg_get(data_cfg, "normalize", SimpleNamespace())
    mean = _cfg_get(normalize, "mean", [0.485, 0.456, 0.406])
    std = _cfg_get(normalize, "std", [0.229, 0.224, 0.225])
    transforms_cfg = _cfg_get(data_cfg, "transforms", None)
    if transforms_cfg is None:
        train_transform = SimpleVideoTransform(image_size=image_size, mean=mean, std=std)
        val_transform = SimpleVideoTransform(image_size=image_size, mean=mean, std=std)
    else:
        train_transform = build_video_transforms(_ns_to_builtin(_cfg_get(transforms_cfg, "train", [])))
        val_transform = build_video_transforms(_ns_to_builtin(_cfg_get(transforms_cfg, "val", [])))

    train_ds = ContrastiveWindowDataset(states, train_indices, data_cfg, split="train", transform=train_transform,
                                        center_indices_by_window=train_indices_by_window)
    val_ds = (ContrastiveWindowDataset(states, val_indices, data_cfg, split="val", transform=val_transform)
              if val_recordings else None)
    batch_size = int(_cfg_get(data_cfg, "batch_size", 8))
    recording_window_counts = None
    if window_grid is not None:
        # Rows follow train_ds.recording_states, the order sampler indices refer to.
        recording_window_counts = np.array([
            [len(train_indices_by_window[state.recording.name][float(length)]) for length in window_grid]
            for state in train_ds.recording_states
        ], dtype=np.float64)
        recording_sampling = str(_cfg_get(data_cfg, "recording_sampling", "eligible_windows"))
        if recording_sampling == "uniform":
            recording_window_counts = (recording_window_counts > 0).astype(np.float64)
        elif recording_sampling == "eligible_time":
            # Eligible centres are frames, so divide by each recording's frame rate: recordings are then drawn in
            # proportion to their eligible seconds, not frames (recordings differ in frame rate: 10-30 fps).
            fps = np.array([(len(s.frame_times) - 1) / max(float(s.frame_times[-1] - s.frame_times[0]), 1e-6)
                            for s in train_ds.recording_states])
            recording_window_counts = recording_window_counts / fps[:, None]
        elif recording_sampling != "eligible_windows":
            raise ValueError("data.recording_sampling must be eligible_windows, eligible_time or uniform")
    train_batch_sampler = WindowBatchSampler(
        dataset_len=len(train_ds),
        batch_size=batch_size,
        min_window_sec=train_window_sec_min,
        max_window_sec=train_window_sec_max,
        shuffle=True,
        drop_last=True,
        num_recordings=len(train_ds.recording_states),
        same_recording_per_batch=bool(_cfg_get(data_cfg, "same_recording_per_batch", True)),
        seed=seed,
        window_grid=window_grid,
        recording_weights=recording_window_counts,
        fill_nonoverlap=_fill_nonoverlap_config(data_cfg, train_ds, train_indices_by_window, window_grid),
    )
    train_loader = DataLoader(
        train_ds,
        batch_sampler=train_batch_sampler,
        num_workers=int(_cfg_get(data_cfg, "num_workers", 0)),
        pin_memory=True,
    )
    if val_ds is None:
        return train_loader, None, train_ds, None
    val_batch_sampler = WindowBatchSampler(
        dataset_len=len(val_ds),
        batch_size=int(_cfg_get(data_cfg, "val_batch_size", _cfg_get(data_cfg, "batch_size", 8))),
        min_window_sec=val_window_sec,
        max_window_sec=val_window_sec,
        shuffle=False,
        drop_last=False,
        num_recordings=len(val_ds.recording_states),
        same_recording_per_batch=bool(_cfg_get(data_cfg, "same_recording_per_batch", True)),
        seed=seed,
    )
    val_loader = DataLoader(
        val_ds,
        batch_sampler=val_batch_sampler,
        num_workers=int(_cfg_get(data_cfg, "num_workers", 0)),
        pin_memory=True,
    )
    return train_loader, val_loader, train_ds, val_ds
