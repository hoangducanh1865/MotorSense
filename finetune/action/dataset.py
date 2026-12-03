"""MotorSense action segments (EPIC-KITCHENS-100-format CSVs) -> video clips.

Annotation seconds t are positions in a recording's frame sequence played at its nominal fps (frame index =
round(t * fps)), which matches start_frame / stop_frame. Frames are <recordings_root>/<video_id>/frames/
frame_{idx:06d}.jpg (0-indexed; EPIC's own frames are 1-indexed).

A window of length W = clip(segment duration, min_window_sec, max_window_sec) is placed inside the segment (random
position in training, centred in validation), and num_frames frames are taken at np.linspace over the window.
"""
from __future__ import annotations

import os
import random
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset
from torchvision.io import decode_jpeg, read_file
from torchvision.transforms import v2

MEAN, STD = (0.485, 0.456, 0.406), (0.229, 0.224, 0.225)


class MotorSenseActions(Dataset):
    def __init__(self, csv: str, recordings_root: str, video_info: str, train: bool, num_frames: int = 16,
                 image_size: int = 224, min_window_sec: float = 1.5, max_window_sec: float = 3.5,
                 rand_aug: bool = False, crop_scale_min: float = 0.4, frame_jitter: bool = False,
                 win_jitter: float = 1.0):
        """win_jitter < 1 (train): window length scaled by U(win_jitter, 1). frame_jitter (train): each frame is
        jittered within its linspace bin."""
        self.df = pd.read_csv(csv).reset_index(drop=True)
        self.root = Path(recordings_root)
        info = pd.read_csv(video_info).set_index("video_id")
        self.fps, self.num_video_frames = info.fps.to_dict(), info.num_frames.to_dict()
        self.train, self.num_frames = train, num_frames
        self.min_w, self.max_w = min_window_sec, max_window_sec
        # MS_GPU_DECODE=1: workers only read the JPEG bytes; decode + self.tf run on the GPU (gpu_video), for VMs
        # with few CPUs. Same frames and transforms as the CPU path.
        self.gpu_decode = os.environ.get("MS_GPU_DECODE") == "1"
        self.win_jitter, self.frame_jitter = win_jitter, frame_jitter and train
        if train:
            # One crop / jitter for the whole clip (v2 shares parameters across the T dim). No horizontal flip:
            # it would swap the left and right hands.
            self.tf = v2.Compose([
                v2.RandomResizedCrop(image_size, scale=(crop_scale_min, 1.0), antialias=True),
                v2.RandomApply([v2.ColorJitter(0.4, 0.4, 0.4, 0.1)], p=0.8),
                *([v2.RandAugment(num_ops=2, magnitude=9, fill=128)] if rand_aug else []),
                v2.ToDtype(torch.float32, scale=True), v2.Normalize(MEAN, STD)])
        else:
            self.tf = v2.Compose([v2.Resize((image_size, image_size), antialias=True),
                                  v2.ToDtype(torch.float32, scale=True), v2.Normalize(MEAN, STD)])

    def __len__(self):
        return len(self.df)

    def window(self, s: float, e: float) -> tuple[float, float]:
        d = e - s
        w = min(max(d, self.min_w), self.max_w)
        if self.train and self.win_jitter < 1:
            w = max(self.min_w, w * random.uniform(self.win_jitter, 1.0))
        if d > w and self.train:
            s0 = random.uniform(s, e - w)
        elif d > w:
            s0 = s + 0.5 * (d - w)
        else:
            s0 = 0.5 * (s + e) - 0.5 * w
        return s0, s0 + w

    def frame_index(self, vid: str, t: float) -> int:
        return int(min(max(round(t * self.fps[vid]), 0), self.num_video_frames[vid] - 1))

    def __getitem__(self, i):
        r = self.df.iloc[i]
        t0, t1 = self.window(float(r.start_s), float(r.stop_s))
        ts = np.linspace(t0, t1, self.num_frames)
        if self.frame_jitter:
            ts = np.clip(ts + np.random.uniform(-0.5, 0.5, len(ts)) * (t1 - t0) / (self.num_frames - 1), t0, t1)
        frames_dir = self.root / r.video_id / "frames"
        ids = [self.frame_index(r.video_id, t) for t in ts]
        raw = [read_file(str(frames_dir / f"frame_{f:06d}.jpg")) for f in ids]
        if self.gpu_decode:  # one packed byte tensor per clip (many small tensors exhaust worker file descriptors)
            return {"jpeg": torch.cat(raw), "jpeg_len": torch.tensor([len(x) for x in raw]),
                    "verb": int(r.verb_class), "noun": int(r.noun_class), "index": i}
        video = torch.stack([decode_jpeg(x) for x in raw])
        return {"video": self.tf(video), "verb": int(r.verb_class), "noun": int(r.noun_class), "index": i}


def collate(batch):
    out = {k: torch.tensor([b[k] for b in batch]) for k in ("verb", "noun", "index")}
    if "jpeg" in batch[0]:
        out["jpeg"] = torch.cat([b["jpeg"] for b in batch])
        out["jpeg_len"] = torch.stack([b["jpeg_len"] for b in batch])  # [B, T]
    else:
        out["video"] = torch.stack([b["video"] for b in batch])
    return out


def to_device(batch, device, tf):
    """Move a collated batch to the device; with GPU decoding, decode the JPEGs there and apply tf per clip."""
    out = {k: v.to(device, non_blocking=True) for k, v in batch.items() if not k.startswith("jpeg")}
    if "jpeg" in batch:
        B, T = batch["jpeg_len"].shape
        frames = decode_jpeg(list(torch.split(batch["jpeg"], batch["jpeg_len"].flatten().tolist())), device=device)
        out["video"] = torch.stack([tf(torch.stack(frames[i * T:(i + 1) * T])) for i in range(B)])
    return out
