# data/ego_exo4d_keystep_dataset.py
from __future__ import annotations

import os
import json
import math
import random
from dataclasses import dataclass
from typing import Dict, Tuple, List, Any

import numpy as np
import torch
import torch.distributed as dist
from torch.utils.data import Dataset, DataLoader, DistributedSampler, RandomSampler, SequentialSampler
from PIL import Image

# OpenCV is the simplest reliable way to sample arbitrary frames from mp4s
try:
    import cv2
except ImportError as e:
    cv2 = None
    _CV2_IMPORT_ERROR = e
else:
    _CV2_IMPORT_ERROR = None


def _load_json(path: str):
    with open(path, "r") as f:
        return json.load(f)


@dataclass
class EgoExo4DRow:
    take_uid: str
    take_name: str
    scenario: str
    start_time_s: float
    end_time_s: float
    step_unique_id: int
    class_id: int
    step_name: str


class EgoExo4DKeystepClips(Dataset):
    """
    Ego-Exo4D Keystep dataset (MP4-backed).

    Reads:
      annotations/keystep_{train,val}.json

    Reads video from:
      takes_root/<take_name>/frame_aligned_videos/<camera_video>

    Example:
      <datasets>/Ego-Exo4D/takes/uniandes_dance_017_21/frame_aligned_videos/cam01.mp4

    Output (EPIC-compatible):
      target["verb"] = class_id
      target["noun"] = class_id

    Class id mapping:
      - default: contiguous [0..K-1] from vocabulary step_unique_id
      - optional raw_step_unique_id mode

    Notes on speed:
      - This version does NOT cache VideoCapture handles or precompute frames.
      - It speeds up decoding by reading requested frame indices in ascending order
        and only seeking when necessary, then restoring original sample order.
    """

    def __init__(
        self,
        takes_root: str,
        annotations_dir: str,
        split: str = "train",                    # "train" or "val"
        transform=None,
        num_frames: int = 16,
        train_jitter: bool = True,
        seed: int = 0,
        min_duration_s: float = 1e-3,
        camera_video: str = "aria01_214-1.mp4",  # which aligned stream to use
        allow_camera_fallback: bool = True,      # if camera_video missing, choose first .mp4
        aligned_subdir: str = "frame_aligned_videos",
        class_id_mode: str = "contiguous",       # "contiguous" or "raw_step_unique_id"
        max_seek_retry: int = 2,                 # retry when random access decode fails
        verbose: bool = False,
        frames_root: str = "",                   # pre-extracted JPEG grid (action_bench/extract_egoexo_frames.py)
        frames_fps: float = 8.0,
    ):
        super().__init__()
        assert split in ("train", "val"), split
        assert class_id_mode in ("contiguous", "raw_step_unique_id"), class_id_mode

        if cv2 is None:
            raise ImportError(
                "OpenCV (cv2) is required for Ego-Exo4D mp4 loading but is not installed."
            ) from _CV2_IMPORT_ERROR

        self.takes_root = str(takes_root)
        self.annotations_dir = str(annotations_dir)
        self.split = str(split)
        self.transform = transform
        self.num_frames = int(num_frames)
        self.train_jitter = bool(train_jitter)
        self.rng = random.Random(int(seed))
        self.min_duration_s = float(min_duration_s)
        self.camera_video = str(camera_video)
        self.allow_camera_fallback = bool(allow_camera_fallback)
        self.aligned_subdir = str(aligned_subdir)
        self.class_id_mode = str(class_id_mode)
        self.max_seek_retry = int(max_seek_retry)
        self.verbose = bool(verbose)
        self.frames_root = str(frames_root or "")
        self.frames_fps = float(frames_fps)

        # caches
        self._video_path_cache: Dict[str, str] = {}                # take_name -> resolved mp4 path
        self._video_meta_cache: Dict[str, Tuple[float, int]] = {}  # video_path -> (fps, frame_count)

        ann_path = os.path.join(self.annotations_dir, f"keystep_{'train' if split == 'train' else 'val'}.json")
        blob = _load_json(ann_path)

        vocab = blob.get("vocabulary", {})
        if not isinstance(vocab, dict):
            vocab = {}

        # vocabulary is { "<step_unique_id>": "<step_name>" }
        self.step_uid_to_name: Dict[int, str] = {}
        for k, v in vocab.items():
            try:
                sid = int(k)
            except Exception:
                continue
            self.step_uid_to_name[sid] = str(v)

        sorted_step_uids = sorted(self.step_uid_to_name.keys())
        if self.class_id_mode == "contiguous":
            self.step_uid_to_class = {sid: i for i, sid in enumerate(sorted_step_uids)}
        else:
            self.step_uid_to_class = {sid: sid for sid in sorted_step_uids}

        ann_obj = blob.get("annotations", {})
        if isinstance(ann_obj, dict):
            takes_list = list(ann_obj.values())
        elif isinstance(ann_obj, list):
            takes_list = ann_obj
        else:
            takes_list = []

        rows_all: List[EgoExo4DRow] = []
        n_no_segments = 0
        n_bad_segments = 0
        n_missing_step_uid = 0
        n_unmapped_step_uid = 0

        for take in takes_list:
            if not isinstance(take, dict):
                continue

            take_uid = str(take.get("take_uid", ""))
            take_name = str(take.get("take_name", ""))
            scenario = str(take.get("scenario", ""))

            segments = take.get("segments", [])
            if not isinstance(segments, list) or len(segments) == 0:
                n_no_segments += 1
                continue

            for seg in segments:
                if not isinstance(seg, dict):
                    n_bad_segments += 1
                    continue

                try:
                    t0 = float(seg.get("start_time"))
                    t1 = float(seg.get("end_time"))
                except Exception:
                    n_bad_segments += 1
                    continue

                if not (math.isfinite(t0) and math.isfinite(t1)):
                    n_bad_segments += 1
                    continue

                if t1 < t0:
                    t0, t1 = t1, t0
                if (t1 - t0) < self.min_duration_s:
                    t1 = t0 + self.min_duration_s

                raw_step_uid = seg.get("step_unique_id", None)
                if raw_step_uid is None:
                    n_missing_step_uid += 1
                    continue

                try:
                    step_uid = int(raw_step_uid)
                except Exception:
                    n_missing_step_uid += 1
                    continue

                if step_uid not in self.step_uid_to_class:
                    n_unmapped_step_uid += 1
                    continue

                class_id = int(self.step_uid_to_class[step_uid])
                step_name = str(seg.get("step_name", self.step_uid_to_name.get(step_uid, "")))

                rows_all.append(
                    EgoExo4DRow(
                        take_uid=take_uid,
                        take_name=take_name,
                        scenario=scenario,
                        start_time_s=float(t0),
                        end_time_s=float(t1),
                        step_unique_id=int(step_uid),
                        class_id=class_id,
                        step_name=step_name,
                    )
                )

        # Filter out rows whose local take/video is missing, so workers never crash later
        rows: List[EgoExo4DRow] = []
        n_missing_local_video = 0
        for r in rows_all:
            if self._has_local_video_for_take(r.take_name):
                rows.append(r)
            else:
                n_missing_local_video += 1

        if self.verbose:
            print(f"[EgoExo4D] Split={split}")
            print(f"[EgoExo4D] ann_path={ann_path}")
            print(f"[EgoExo4D] takes parsed={len(takes_list)}")
            print(f"[EgoExo4D] segments parsed={len(rows_all)}")
            print(f"[EgoExo4D] segments kept (local videos present)={len(rows)}")
            print(f"[EgoExo4D] segments dropped missing local take/video={n_missing_local_video}")
            print(f"[EgoExo4D] takes w/o segments={n_no_segments}")
            print(f"[EgoExo4D] bad segments={n_bad_segments}")
            print(f"[EgoExo4D] missing step_unique_id={n_missing_step_uid}")
            print(f"[EgoExo4D] unmapped step_unique_id={n_unmapped_step_uid}")
            print(f"[EgoExo4D] classes={len(set(r.class_id for r in rows)) if rows else 0}")

        if len(rows) == 0:
            raise RuntimeError(
                f"No valid {split} keystep segments with local videos loaded from {ann_path}. "
                f"Check JSON format / split file / vocabulary / local takes directory."
            )

        self.rows = rows

    def __len__(self) -> int:
        return len(self.rows)

    # ----------------------------
    # Video path and metadata utils
    # ----------------------------
    def _aligned_dir(self, take_name: str) -> str:
        return os.path.join(self.takes_root, take_name, self.aligned_subdir)

    def _preferred_path(self, d: str) -> str:
        """camera_video may be a filename or a glob (e.g. 'aria*_214-1.mp4' for the ego RGB stream)."""
        if any(c in self.camera_video for c in "*?["):
            import fnmatch
            try:
                hits = sorted(fn for fn in os.listdir(d) if fnmatch.fnmatch(fn, self.camera_video))
            except Exception:
                hits = []
            return os.path.join(d, hits[0]) if hits else ""
        return os.path.join(d, self.camera_video)

    def _has_local_video_for_take(self, take_name: str) -> bool:
        if self.frames_root:
            return os.path.isfile(os.path.join(self.frames_root, take_name, ".done"))
        d = self._aligned_dir(take_name)
        if not os.path.isdir(d):
            return False

        preferred = self._preferred_path(d)
        if preferred and os.path.isfile(preferred):
            return True

        if self.allow_camera_fallback:
            try:
                for fn in os.listdir(d):
                    if fn.lower().endswith(".mp4"):
                        return True
            except Exception:
                return False

        return False

    def _resolve_video_path(self, take_name: str) -> str:
        if take_name in self._video_path_cache:
            return self._video_path_cache[take_name]

        d = self._aligned_dir(take_name)
        if not os.path.isdir(d):
            self._video_path_cache[take_name] = ""
            return ""

        preferred = self._preferred_path(d)
        if preferred and os.path.isfile(preferred):
            self._video_path_cache[take_name] = preferred
            return preferred

        if self.allow_camera_fallback:
            try:
                mp4s = sorted([fn for fn in os.listdir(d) if fn.lower().endswith(".mp4")])
            except Exception:
                mp4s = []
            if mp4s:
                p = os.path.join(d, mp4s[0])
                self._video_path_cache[take_name] = p
                return p

        self._video_path_cache[take_name] = ""
        return ""

    def _get_video_meta(self, take_name: str) -> Tuple[str, float, int]:
        video_path = self._resolve_video_path(take_name)
        if not video_path:
            raise FileNotFoundError(
                f"No video found for take_name={take_name} under {self._aligned_dir(take_name)} "
                f"(wanted {self.camera_video})"
            )

        if video_path in self._video_meta_cache:
            fps, nframes = self._video_meta_cache[video_path]
            return video_path, fps, nframes

        cap = cv2.VideoCapture(video_path)
        if not cap.isOpened():
            cap.release()
            raise RuntimeError(f"Failed to open video: {video_path}")

        fps = float(cap.get(cv2.CAP_PROP_FPS))
        nframes = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        cap.release()

        if not math.isfinite(fps) or fps <= 0:
            fps = 30.0  # fallback
        if nframes <= 0:
            raise RuntimeError(f"Video reports zero frames: {video_path}")

        self._video_meta_cache[video_path] = (fps, nframes)
        return video_path, fps, nframes

    # ----------------------------
    # Sampling utilities
    # ----------------------------
    def _sample_times_uniform(self, t0: float, t1: float) -> np.ndarray:
        if t1 <= t0:
            return np.full((self.num_frames,), float(t0), dtype=np.float64)
        return np.linspace(t0, t1, self.num_frames, dtype=np.float64)

    def _sample_times_train(self, t0: float, t1: float) -> np.ndarray:
        if t1 <= t0:
            return np.full((self.num_frames,), float(t0), dtype=np.float64)

        base = np.linspace(t0, t1, self.num_frames, dtype=np.float64)
        if self.train_jitter:
            bin_w = float(t1 - t0) / float(max(self.num_frames - 1, 1))
            jitter = np.array(
                [self.rng.uniform(-0.5 * bin_w, 0.5 * bin_w) for _ in range(self.num_frames)],
                dtype=np.float64,
            )
            base = base + jitter
        return np.clip(base, t0, t1)

    def _times_to_frame_indices(self, times_s: np.ndarray, fps: float, nframes: int) -> List[int]:
        # OpenCV frame indexing is 0-based for CAP_PROP_POS_FRAMES
        out: List[int] = []
        max_idx = max(0, int(nframes) - 1)
        for t in times_s.tolist():
            idx = int(round(float(t) * float(fps)))
            idx = min(max(idx, 0), max_idx)
            out.append(idx)
        return out

    # ----------------------------
    # Video frame reading (ascending-order decode)
    # ----------------------------
    def _read_frame_at_idx(self, cap: Any, frame_idx: int) -> Image.Image:
        # Random seek + read; retry a few times if decoder hiccups.
        for _ in range(max(1, self.max_seek_retry)):
            cap.set(cv2.CAP_PROP_POS_FRAMES, int(frame_idx))
            ok, frame_bgr = cap.read()
            if ok and frame_bgr is not None:
                frame_rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
                return Image.fromarray(frame_rgb)

        # Last attempt: try nearby frame
        for delta in (1, -1, 2, -2):
            try_idx = max(0, int(frame_idx) + delta)
            cap.set(cv2.CAP_PROP_POS_FRAMES, int(try_idx))
            ok, frame_bgr = cap.read()
            if ok and frame_bgr is not None:
                frame_rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
                return Image.fromarray(frame_rgb)

        raise RuntimeError(f"Failed to decode frame at index {frame_idx}")

    def _read_frames_ascending(self, video_path: str, frame_ids: List[int]) -> List[Image.Image]:
        """
        Read requested frames in ascending order to reduce seek overhead,
        then return images in the original requested order.
        """
        if len(frame_ids) == 0:
            return []

        # Pair each requested frame with its original position
        req = [(int(fid), i) for i, fid in enumerate(frame_ids)]
        req_sorted = sorted(req, key=lambda x: x[0])

        cap = cv2.VideoCapture(video_path)
        if not cap.isOpened():
            cap.release()
            raise RuntimeError(f"Failed to open video in __getitem__: {video_path}")

        out: List[Any] = [None] * len(frame_ids)
        last_decoded_idx: int = -1

        try:
            for target_idx, orig_pos in req_sorted:
                # If same frame requested multiple times, reuse previous decoded if possible
                if target_idx == last_decoded_idx and out[orig_pos] is None:
                    # Find any already-decoded copy of the same frame
                    reused = False
                    for prev_target, prev_pos in req_sorted:
                        if prev_target == target_idx and out[prev_pos] is not None:
                            out[orig_pos] = out[prev_pos].copy()
                            reused = True
                            break
                    if reused:
                        continue

                # If target is after the last decoded frame, read sequentially (no seek)
                if last_decoded_idx >= 0 and target_idx > last_decoded_idx:
                    # Advance by reading frames until target
                    ok = True
                    frame_bgr = None
                    steps = target_idx - last_decoded_idx
                    for _ in range(steps):
                        ok, frame_bgr = cap.read()
                        if not ok or frame_bgr is None:
                            ok = False
                            break
                    if ok and frame_bgr is not None:
                        frame_rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
                        out[orig_pos] = Image.fromarray(frame_rgb)
                        last_decoded_idx = target_idx
                        continue

                # Otherwise fallback to explicit seek + read
                img = self._read_frame_at_idx(cap, target_idx)
                out[orig_pos] = img
                last_decoded_idx = target_idx

            # Safety check
            for i, x in enumerate(out):
                if x is None:
                    raise RuntimeError(f"Failed to decode requested frame at output position {i}")
        finally:
            cap.release()

        return out  # original requested order

    def _read_grid_frames(self, take_name: str, times_s: np.ndarray) -> List[Image.Image]:
        d = os.path.join(self.frames_root, take_name)
        out = []
        for t in times_s.tolist():
            k = max(0, int(round(float(t) * self.frames_fps)))
            for kk in (k, k - 1, k + 1, k - 2, k + 2):
                p = os.path.join(d, f"{kk:06d}.jpg")
                if kk >= 0 and os.path.isfile(p):
                    out.append(Image.open(p).convert("RGB"))
                    break
            else:
                raise FileNotFoundError(f"No extracted frame near t={t:.2f}s in {d}")
        return out

    def __getitem__(self, idx: int):
        r = self.rows[int(idx)]

        if self.frames_root:
            t0 = max(0.0, float(r.start_time_s))
            t1 = max(t0, float(r.end_time_s))
            times_s = self._sample_times_train(t0, t1) if self.split == "train" else self._sample_times_uniform(t0, t1)
            imgs = self._read_grid_frames(r.take_name, times_s)
            video = torch.stack(self.transform(imgs), dim=0) if self.transform is not None else imgs
            cls = int(r.class_id)
            return video, {"verb": torch.tensor(cls, dtype=torch.long), "noun": torch.tensor(cls, dtype=torch.long)}

        video_path, fps, nframes = self._get_video_meta(r.take_name)

        t0 = max(0.0, float(r.start_time_s))
        duration_s = (max(nframes - 1, 0)) / float(fps)  # clamp end time to video duration
        t1 = min(float(r.end_time_s), duration_s)
        if t1 < t0:
            t1 = t0

        if self.split == "train":
            times_s = self._sample_times_train(t0, t1)
        else:
            times_s = self._sample_times_uniform(t0, t1)

        frame_ids = self._times_to_frame_indices(times_s, fps=fps, nframes=nframes)

        # Read in ascending decode order internally, but returned in original sample order
        imgs = self._read_frames_ascending(video_path, frame_ids)

        if self.transform is not None:
            imgs_t = self.transform(imgs)        # expected list[tensor]
            video = torch.stack(imgs_t, dim=0)   # [T,C,H,W]
        else:
            video = imgs

        cls = int(r.class_id)
        target = {
            "verb": torch.tensor(cls, dtype=torch.long),
            "noun": torch.tensor(cls, dtype=torch.long),
        }
        return video, target


# -------------------------------------------------------------------
# Loader factory for data/factory.py compatibility
# -------------------------------------------------------------------
def get_ego_exo4d_keystep_loaders(
    cfg,
    distributed: bool,
    rank: int,
    world_size: int,
    train_transform,
    val_transform,
):
    """
    Required cfg.data fields:
      - takes_root        (e.g. <datasets>/Ego-Exo4D/takes)
      - annotations_dir   (e.g. <datasets>/Ego-Exo4D/annotations)
      - batch_size
      - num_workers

    Optional cfg.data fields:
      - num_frames (default 16)
      - seed (default 0)
      - camera_video (default "cam01.mp4")
      - allow_camera_fallback (default True)
      - aligned_subdir (default "frame_aligned_videos")
      - class_id_mode ("contiguous" or "raw_step_unique_id", default "contiguous")
      - verbose (default False)

    Backward-compatible aliases also accepted:
      - root -> takes_root
      - frames_root -> takes_root
    """
    takes_root = getattr(cfg.data, "takes_root", None)
    if takes_root is None:
        takes_root = getattr(cfg.data, "root", None)
    if takes_root is None:
        takes_root = getattr(cfg.data, "frames_root", None)
    if takes_root is None:
        raise AttributeError("cfg.data must provide takes_root (or root / frames_root alias) for Ego-Exo4D")

    annotations_dir = cfg.data.annotations_dir
    batch_size = int(cfg.data.batch_size)
    num_workers = int(cfg.data.num_workers)

    num_frames = int(getattr(cfg.data, "num_frames", 16))
    seed = int(getattr(cfg.data, "seed", 0))
    camera_video = str(getattr(cfg.data, "camera_video", "cam01.mp4"))
    allow_camera_fallback = bool(getattr(cfg.data, "allow_camera_fallback", True))
    aligned_subdir = str(getattr(cfg.data, "aligned_subdir", "frame_aligned_videos"))
    class_id_mode = str(getattr(cfg.data, "class_id_mode", "contiguous"))
    verbose = bool(getattr(cfg.data, "verbose", False))
    grid = dict(frames_root=str(getattr(cfg.data, "frames_root_grid", "") or ""),
                frames_fps=float(getattr(cfg.data, "frames_fps", 8.0)))

    train_ds = EgoExo4DKeystepClips(
        takes_root=takes_root,
        annotations_dir=annotations_dir,
        split="train",
        transform=train_transform,
        num_frames=num_frames,
        train_jitter=True,
        seed=seed,
        camera_video=camera_video,
        allow_camera_fallback=allow_camera_fallback,
        aligned_subdir=aligned_subdir,
        class_id_mode=class_id_mode,
        verbose=verbose and (rank == 0),
        **grid,
    )

    val_ds = EgoExo4DKeystepClips(
        takes_root=takes_root,
        annotations_dir=annotations_dir,
        split="val",
        transform=val_transform,
        num_frames=num_frames,
        train_jitter=False,
        seed=seed + 1,
        camera_video=camera_video,
        allow_camera_fallback=allow_camera_fallback,
        aligned_subdir=aligned_subdir,
        class_id_mode=class_id_mode,
        verbose=verbose and (rank == 0),
        **grid,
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