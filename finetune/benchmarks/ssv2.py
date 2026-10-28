# data/something_something_v2_dataset.py
from __future__ import annotations

import os
import re
import json
import random
from dataclasses import dataclass
from typing import Dict, Tuple, List

import numpy as np
import torch
import torch.distributed as dist
from torch.utils.data import Dataset, DataLoader, DistributedSampler, RandomSampler, SequentialSampler
from PIL import Image


def _load_json(path: str):
    with open(path, "r") as f:
        return json.load(f)


def _load_frame(path: str) -> Image.Image:
    return Image.open(path).convert("RGB")


@dataclass
class SSV2Row:
    video_id: str          # e.g. "199379"
    class_id: int          # single class id from SSV2
    label_text: str        # normalized template text (debuggable)


class SomethingSomethingV2Clips(Dataset):
    """
    Something-Something V2 action recognition dataset.

    Expected on-disk layout (your format):
      frames_root/
        199379.webm/
          output_0001.jpg
          output_0002.jpg
          ...

    We duplicate the single action class into:
      target["verb"] = class_id
      target["noun"] = class_id
    so existing code that expects EPIC-style {verb, noun} keeps working unchanged.
    """

    def __init__(
        self,
        frames_root: str,
        annotations_dir: str,
        split: str = "train",          # "train" or "val"
        transform=None,
        num_frames: int = 16,
        train_jitter: bool = True,
        frame_prefix: str = "output_",
        frame_ext: str = ".jpg",
        seed: int = 0,
        min_frame_idx: int = 1,
        max_frame_snap: int = 32,
        verbose: bool = False,
    ):
        super().__init__()
        assert split in ("train", "val"), split

        self.frames_root = str(frames_root)
        self.annotations_dir = str(annotations_dir)
        self.split = str(split)
        self.transform = transform
        self.num_frames = int(num_frames)
        self.train_jitter = bool(train_jitter)
        self.frame_prefix = str(frame_prefix)
        self.frame_ext = str(frame_ext)
        self.rng = random.Random(int(seed))
        self.min_frame_idx = int(min_frame_idx)
        self.max_frame_snap = int(max_frame_snap)
        self.verbose = bool(verbose)

        # video_id -> sorted frame indices available
        self._frame_index_cache: Dict[str, List[int]] = {}

        # Load label mapping (template -> integer class)
        labels_json = os.path.join(self.annotations_dir, "something-something-v2-labels.json")
        label_map_raw = _load_json(labels_json)

        # In SSV2 labels.json, values are usually strings ("0", "1", ...)
        self.template_to_class: Dict[str, int] = {str(k): int(v) for k, v in label_map_raw.items()}

        # Also build a lowercase fallback map (robustness)
        self.template_to_class_lower: Dict[str, int] = {
            str(k).lower(): int(v) for k, v in label_map_raw.items()
        }

        # Load split annotations
        if split == "train":
            split_json = os.path.join(self.annotations_dir, "something-something-v2-train.json")
        else:
            split_json = os.path.join(self.annotations_dir, "something-something-v2-validation.json")

        ann_list = _load_json(split_json)

        rows: List[SSV2Row] = []
        n_missing_id = 0
        n_unmatched = 0

        for rr in ann_list:
            # Common keys in SSV2 annotations:
            # rr["id"]        -> video id (string/int)
            # rr["template"]  -> action template string
            # some variants may use rr["label"] or rr["labels"]
            raw_vid = rr.get("id", rr.get("video_id"))
            if raw_vid is None:
                n_missing_id += 1
                continue
            vid = str(raw_vid)

            raw_label = rr.get("template", rr.get("label", rr.get("labels", "")))
            label_text = str(raw_label)

            # Normalize:
            #   "Spinning [something] that quickly stops spinning"
            # -> "Spinning something that quickly stops spinning"
            # labels.json keys are the templates without brackets ("[something else]" -> "something else");
            # replacing each placeholder with "something" dropped ~8% of clips.
            label_text_norm = label_text.replace("[", "").replace("]", "")
            label_text_norm = " ".join(label_text_norm.split())

            # Direct match
            if label_text_norm in self.template_to_class:
                class_id = int(self.template_to_class[label_text_norm])
                matched_label = label_text_norm
            else:
                # Fallback 1: capitalize first char (sometimes source differs in casing)
                alt_cap = (
                    label_text_norm[:1].upper() + label_text_norm[1:]
                    if len(label_text_norm) > 0 else label_text_norm
                )
                # Fallback 2: lowercase match
                alt_low = label_text_norm.lower()

                if alt_cap in self.template_to_class:
                    class_id = int(self.template_to_class[alt_cap])
                    matched_label = alt_cap
                elif alt_low in self.template_to_class_lower:
                    class_id = int(self.template_to_class_lower[alt_low])
                    matched_label = alt_cap  # keep normalized readable form
                else:
                    n_unmatched += 1
                    continue

            rows.append(
                SSV2Row(
                    video_id=vid,
                    class_id=class_id,
                    label_text=matched_label,
                )
            )

        if self.verbose:
            print(f"[SSV2] Split={split}")
            print(f"[SSV2] Loaded raw annotations: {len(ann_list)}")
            print(f"[SSV2] Matched annotations:    {len(rows)}")
            print(f"[SSV2] Missing IDs skipped:    {n_missing_id}")
            print(f"[SSV2] Unmatched labels skip:  {n_unmatched}")

        if len(rows) == 0:
            raise RuntimeError(
                f"No valid {split} rows loaded from {split_json}. "
                f"Check labels/templates and annotation format."
            )

        self.rows = rows

    def __len__(self) -> int:
        return len(self.rows)

    def _video_dir(self, video_id: str) -> str:
        # Your frame folders are like "199379.webm"
        return os.path.join(self.frames_root, f"{video_id}.webm")

    def _frame_path(self, video_id: str, frame_idx: int) -> str:
        return os.path.join(self._video_dir(video_id), f"{self.frame_prefix}{int(frame_idx):04d}{self.frame_ext}")

    def _build_frame_index_cache(self, video_id: str) -> List[int]:
        d = self._video_dir(video_id)
        if not os.path.isdir(d):
            self._frame_index_cache[video_id] = []
            return []

        out: List[int] = []
        try:
            for fn in os.listdir(d):
                if not fn.endswith(self.frame_ext):
                    continue
                if not fn.startswith(self.frame_prefix):
                    continue

                stem = fn[: -len(self.frame_ext)]   # drop ".jpg"
                digits = stem[len(self.frame_prefix):]  # after "output_"
                if digits.isdigit():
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
                f"No frames found for video_id={video_id} at {self._video_dir(video_id)}"
            )
        return int(frames[0]), int(frames[-1])

    def _nearest_existing_frame(self, video_id: str, fid: int) -> int:
        fid = int(fid)
        frames = self._frame_index_cache.get(video_id)
        if frames is None:
            frames = self._build_frame_index_cache(video_id)

        if not frames:
            raise FileNotFoundError(
                f"No frames found for video_id={video_id} at {self._video_dir(video_id)}"
            )

        if fid <= frames[0]:
            return frames[0]
        if fid >= frames[-1]:
            return frames[-1]

        import bisect
        j = bisect.bisect_left(frames, fid)
        lo = frames[j - 1]
        hi = frames[j] if j < len(frames) else frames[-1]
        best = lo if abs(fid - lo) <= abs(hi - fid) else hi

        # NOTE:
        # This mirrors your EPIC-style parameter. In this implementation we still return nearest.
        # max_frame_snap is retained for config compatibility and future stricter behavior if desired.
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

    def __getitem__(self, idx: int):
        r = self.rows[int(idx)]

        vmin, vmax = self._video_frame_minmax(r.video_id)
        lo = max(int(vmin), self.min_frame_idx)
        hi = int(vmax)
        if hi < lo:
            hi = lo

        if self.split == "train":
            frame_ids = self._sample_indices_train(lo, hi)
        else:
            frame_ids = self._sample_indices_uniform(lo, hi)

        imgs: List[Image.Image] = []
        for fid in frame_ids:
            fid2 = self._nearest_existing_frame(r.video_id, int(fid))
            p = self._frame_path(r.video_id, int(fid2))
            imgs.append(_load_frame(p))

        if self.transform is not None:
            imgs_t = self.transform(imgs)       # expected list[tensor]
            video = torch.stack(imgs_t, dim=0)  # [T,C,H,W]
        else:
            video = imgs

        # Duplicate class into verb/noun for compatibility with existing code
        cls = int(r.class_id)
        target = {
            "verb": torch.tensor(cls, dtype=torch.long),
            "noun": torch.tensor(cls, dtype=torch.long),
            # Uncomment if you want extra debugging metadata:
            # "label_text": r.label_text,
            # "video_id": r.video_id,
        }
        return video, target


# -------------------------------------------------------------------
# Loader factory for data/factory.py compatibility
# -------------------------------------------------------------------
def get_something_something_v2_loaders(
    cfg,
    distributed: bool,
    rank: int,
    world_size: int,
    train_transform,
    val_transform,
):
    """
    Required cfg.data fields:
      - frames_root         (e.g. <datasets>/SomethingV2/frames)
      - annotations_dir     (e.g. <datasets>/SomethingV2/annotations)
      - batch_size
      - num_workers

    Optional cfg.data fields:
      - num_frames (default 16)
      - seed (default 0)
      - min_frame_idx (default 1)
      - max_frame_snap (default 32)
      - frame_prefix (default "output_")
      - frame_ext (default ".jpg")
      - verbose (default False)
    """
    frames_root = cfg.data.frames_root
    annotations_dir = cfg.data.annotations_dir
    batch_size = int(cfg.data.batch_size)
    num_workers = int(cfg.data.num_workers)

    num_frames = int(getattr(cfg.data, "num_frames", 16))
    seed = int(getattr(cfg.data, "seed", 0))
    min_frame_idx = int(getattr(cfg.data, "min_frame_idx", 1))
    max_frame_snap = int(getattr(cfg.data, "max_frame_snap", 32))
    frame_prefix = str(getattr(cfg.data, "frame_prefix", "output_"))
    frame_ext = str(getattr(cfg.data, "frame_ext", ".jpg"))
    verbose = bool(getattr(cfg.data, "verbose", False))

    train_ds = SomethingSomethingV2Clips(
        frames_root=frames_root,
        annotations_dir=annotations_dir,
        split="train",
        transform=train_transform,
        num_frames=num_frames,
        train_jitter=True,
        frame_prefix=frame_prefix,
        frame_ext=frame_ext,
        seed=seed,
        min_frame_idx=min_frame_idx,
        max_frame_snap=max_frame_snap,
        verbose=verbose and (rank == 0),
    )

    val_ds = SomethingSomethingV2Clips(
        frames_root=frames_root,
        annotations_dir=annotations_dir,
        split="val",
        transform=val_transform,
        num_frames=num_frames,
        train_jitter=False,
        frame_prefix=frame_prefix,
        frame_ext=frame_ext,
        seed=seed + 1,
        min_frame_idx=min_frame_idx,
        max_frame_snap=max_frame_snap,
        verbose=verbose and (rank == 0),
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