# data/epic_kitchens_dataset.py
from __future__ import annotations

import os
import random
from dataclasses import dataclass
from typing import Dict, Tuple, List

import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset
from PIL import Image


def _pick_col(df: pd.DataFrame, candidates: List[str]) -> str:
    for c in candidates:
        if c in df.columns:
            return c
    raise KeyError(f"Could not find any of columns: {candidates}. Found: {list(df.columns)}")


def _load_frame(path: str) -> Image.Image:
    return Image.open(path).convert("RGB")


@dataclass
class EPICRow:
    video_id: str
    start_frame: int
    stop_frame: int
    verb: int
    noun: int


class EPICKitchensClips(Dataset):
    """
    ACTION RECOGNITION TASK

    For each annotation row (current action):
      - Input video clip = the action segment itself: [start_frame, stop_frame] (inclusive)
      - Target = current row's (verb, noun)

    Notes:
      - Frame loading is robust to missing frames (nearest-frame snapping).
      - split=train uses jittered temporal sampling inside the action window.
      - split=val uses uniform deterministic sampling inside the action window.
    """

    def __init__(
        self,
        frames_root: str,
        annotation_csv: str,
        split: str = "train",
        transform=None,
        num_frames: int = 16,
        train_jitter: bool = True,
        frame_tmpl: str = "frame_{:010d}.jpg",
        seed: int = 0,
        # Kept for backward config compatibility (unused in recognition)
        context_seconds: float = 2.0,
        fps: float = 30.0,
        min_frame_idx: int = 1,
        # Missing-frame handling
        max_frame_snap: int = 32,
    ):
        super().__init__()
        assert split in ("train", "val"), split

        self.frames_root = str(frames_root)
        self.annotation_csv = str(annotation_csv)
        self.split = str(split)
        self.transform = transform
        self.num_frames = int(num_frames)
        self.train_jitter = bool(train_jitter)
        self.frame_tmpl = str(frame_tmpl)
        self.rng = random.Random(int(seed))

        # Kept for compatibility
        self.context_seconds = float(context_seconds)
        self.fps = float(fps)
        self.context_num_frames = max(1, int(round(self.context_seconds * self.fps)))
        self.min_frame_idx = int(min_frame_idx)
        self.max_frame_snap = int(max_frame_snap)

        # Lazy cache: video_id -> sorted list[int] of available frame indices
        self._frame_index_cache: Dict[str, List[int]] = {}

        df = pd.read_csv(self.annotation_csv)

        video_col = _pick_col(df, ["video_id", "video", "VID", "video_name"])
        start_col = _pick_col(df, ["start_frame", "start", "start_frame_idx", "start_frame_30fps"])
        stop_col = _pick_col(df, ["stop_frame", "end_frame", "stop", "end", "stop_frame_idx", "stop_frame_30fps"])
        verb_col = _pick_col(df, ["verb_class", "verb", "verb_id", "verb_class_id"])
        noun_col = _pick_col(df, ["noun_class", "noun", "noun_id", "noun_class_id"])

        rows: List[EPICRow] = []
        for _, rr in df.iterrows():
            vid = str(rr[video_col])
            s = int(rr[start_col])
            e = int(rr[stop_col])
            v = int(rr[verb_col])
            n = int(rr[noun_col])

            if e < s:
                s, e = e, s
            if e == s:
                e = s + 1

            rows.append(EPICRow(video_id=vid, start_frame=s, stop_frame=e, verb=v, noun=n))

        self.rows = rows

    def __len__(self) -> int:
        return len(self.rows)

    def _frame_path(self, video_id: str, frame_idx: int) -> str:
        return os.path.join(self.frames_root, video_id, self.frame_tmpl.format(int(frame_idx)))

    def _build_frame_index_cache(self, video_id: str) -> List[int]:
        d = os.path.join(self.frames_root, video_id)
        if not os.path.isdir(d):
            self._frame_index_cache[video_id] = []
            return []

        out: List[int] = []
        try:
            for fn in os.listdir(d):
                if not fn.endswith(".jpg"):
                    continue
                if "frame_" not in fn:
                    continue
                stem = fn[:-4]  # drop .jpg
                digits = ""
                i = len(stem) - 1
                while i >= 0 and stem[i].isdigit():
                    digits = stem[i] + digits
                    i -= 1
                if digits:
                    out.append(int(digits))
        except Exception:
            out = []

        out = sorted(set(out))
        self._frame_index_cache[video_id] = out
        return out

    def _video_frame_minmax(self, video_id: str) -> Tuple[int, int]:
        frames = self._frame_index_cache.get(video_id)
        if frames is None:
            frames = self._build_frame_index_cache(video_id)
        if not frames:
            raise FileNotFoundError(
                f"No frames found on disk for video_id={video_id} at {os.path.join(self.frames_root, video_id)}"
            )
        return int(frames[0]), int(frames[-1])

    def _nearest_existing_frame(self, video_id: str, fid: int) -> int:
        fid = int(fid)
        frames = self._frame_index_cache.get(video_id)
        if frames is None:
            frames = self._build_frame_index_cache(video_id)

        if not frames:
            raise FileNotFoundError(
                f"No frames found on disk for video_id={video_id} at {os.path.join(self.frames_root, video_id)}"
            )

        # hard clamp to directory range
        if fid <= frames[0]:
            return frames[0]
        if fid >= frames[-1]:
            return frames[-1]

        import bisect
        j = bisect.bisect_left(frames, fid)
        lo = frames[j - 1]
        hi = frames[j] if j < len(frames) else frames[-1]
        best = lo if abs(fid - lo) <= abs(hi - fid) else hi

        if self.max_frame_snap > 0 and abs(best - fid) > int(self.max_frame_snap):
            return best
        return best

    def _sample_indices_uniform(self, lo: int, hi: int) -> List[int]:
        lo, hi = int(lo), int(hi)
        if hi < lo:
            lo, hi = hi, lo
        if hi == lo:
            return [lo for _ in range(self.num_frames)]
        return np.linspace(lo, hi, self.num_frames, dtype=int).tolist()

    def _sample_indices_train(self, lo: int, hi: int) -> List[int]:
        lo, hi = int(lo), int(hi)
        if hi < lo:
            lo, hi = hi, lo
        if hi == lo:
            return [lo for _ in range(self.num_frames)]

        base = np.linspace(lo, hi, self.num_frames, dtype=float)
        if self.train_jitter:
            if self.num_frames > 1:
                bin_w = float(hi - lo) / float(self.num_frames - 1)
            else:
                bin_w = 1.0
            jitter = np.array(
                [self.rng.uniform(-0.5 * bin_w, 0.5 * bin_w) for _ in range(self.num_frames)],
                dtype=float,
            )
            base = base + jitter

        return np.clip(np.round(base), lo, hi).astype(int).tolist()

    def _action_window_bounds(self, r: EPICRow) -> Tuple[int, int]:
        """
        Action-recognition window:
          clip = [start_frame, stop_frame] (inclusive)
        """
        w0 = int(r.start_frame)
        w1 = int(r.stop_frame)

        # Clamp lower bound to configured minimum first
        w0 = max(int(self.min_frame_idx), w0)

        # Clamp to on-disk available frame range
        vmin, vmax = self._video_frame_minmax(r.video_id)
        w0 = max(w0, int(vmin))
        w1 = min(w1, int(vmax))

        if w1 < w0:
            w1 = w0

        return int(w0), int(w1)

    def __getitem__(self, idx: int):
        r = self.rows[int(idx)]

        # Action clip = current action segment
        w0, w1 = self._action_window_bounds(r)

        if self.split == "train":
            frame_ids = self._sample_indices_train(w0, w1)
        else:
            frame_ids = self._sample_indices_uniform(w0, w1)

        imgs: List[Image.Image] = []
        for fid in frame_ids:
            fid2 = self._nearest_existing_frame(r.video_id, int(fid))
            p = self._frame_path(r.video_id, int(fid2))
            imgs.append(_load_frame(p))

        if self.transform is not None:
            imgs_t = self.transform(imgs)  # expected list[tensor]
            video = torch.stack(imgs_t, dim=0)  # [T,C,H,W]
        else:
            video = imgs

        # Recognize the current action
        target = {
            "verb": torch.tensor(int(r.verb), dtype=torch.long),
            "noun": torch.tensor(int(r.noun), dtype=torch.long),
        }
        return video, target


# -------------------------------------------------------------------
# Loader factory for data/factory.py compatibility
# -------------------------------------------------------------------
import torch.distributed as dist
from torch.utils.data import DataLoader, DistributedSampler, RandomSampler, SequentialSampler


def get_epic_kitchens_loaders(
    cfg,
    distributed: bool,
    rank: int,
    world_size: int,
    train_transform,
    val_transform,
):
    """
    Matches data/factory.py signature.

    Required cfg.data fields:
      - frames_root
      - annotation_csv_train
      - annotation_csv_val
      - batch_size
      - num_workers

    Optional cfg.data fields:
      - num_frames (default 16)
      - frame_tmpl (default frame_{:010d}.jpg)
      - seed (default 0)

      # Legacy options still accepted for compatibility:
      - context_seconds (default 2.0) [unused in recognition]
      - fps (default 30.0) [unused in recognition]
      - min_frame_idx (default 1)
      - max_frame_snap (default 32)
    """
    frames_root = cfg.data.frames_root
    csv_train = cfg.data.annotation_csv_train
    csv_val = cfg.data.annotation_csv_val
    batch_size = int(cfg.data.batch_size)
    num_workers = int(cfg.data.num_workers)

    num_frames = int(getattr(cfg.data, "num_frames", 16))
    frame_tmpl = str(getattr(cfg.data, "frame_tmpl", "frame_{:010d}.jpg"))
    seed = int(getattr(cfg.data, "seed", 0))

    # Kept for config compatibility, but not used by recognition windowing
    context_seconds = float(getattr(cfg.data, "context_seconds", 2.0))
    fps = float(getattr(cfg.data, "fps", 30.0))
    min_frame_idx = int(getattr(cfg.data, "min_frame_idx", 1))
    max_frame_snap = int(getattr(cfg.data, "max_frame_snap", 32))

    train_ds = EPICKitchensClips(
        frames_root=frames_root,
        annotation_csv=csv_train,
        split="train",
        transform=train_transform,
        num_frames=num_frames,
        train_jitter=True,
        frame_tmpl=frame_tmpl,
        seed=seed,
        context_seconds=context_seconds,  # unused but accepted
        fps=fps,                          # unused but accepted
        min_frame_idx=min_frame_idx,
        max_frame_snap=max_frame_snap,
    )

    val_ds = EPICKitchensClips(
        frames_root=frames_root,
        annotation_csv=csv_val,
        split="val",
        transform=val_transform,
        num_frames=num_frames,
        train_jitter=False,
        frame_tmpl=frame_tmpl,
        seed=seed + 1,
        context_seconds=context_seconds,  # unused but accepted
        fps=fps,                          # unused but accepted
        min_frame_idx=min_frame_idx,
        max_frame_snap=max_frame_snap,
    )

    is_dist = bool(distributed and dist.is_available() and dist.is_initialized())
    if is_dist:
        train_sampler = DistributedSampler(
            train_ds,
            num_replicas=world_size,
            rank=rank,
            shuffle=True,
            drop_last=True,
            seed=seed,
        )
        val_sampler = DistributedSampler(
            val_ds,
            num_replicas=world_size,
            rank=rank,
            shuffle=False,
            drop_last=False,
            seed=seed + 1,
        )
    else:
        train_sampler = RandomSampler(train_ds)
        val_sampler = SequentialSampler(val_ds)

    train_loader = DataLoader(
        train_ds,
        batch_size=batch_size,
        sampler=train_sampler,
        num_workers=num_workers,
        pin_memory=True,
        persistent_workers=(num_workers > 0),
        drop_last=True,
    )

    val_loader = DataLoader(
        val_ds,
        batch_size=batch_size,
        sampler=val_sampler,
        num_workers=num_workers,
        pin_memory=True,
        persistent_workers=(num_workers > 0),
        drop_last=False,
    )

    return train_loader, val_loader, train_sampler, val_sampler