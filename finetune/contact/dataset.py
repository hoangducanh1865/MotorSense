"""Single-hand contact dataset over annotations/contacts/contact_segments.csv.

A sample is one labelled hand: a square crop around that hand (one frame, or T frames of the same interval for the
temporal model) and its 6173-d binary vertex target (the union of the vertex sets of that hand's intervals covering
the (middle) frame). A hand side with no covering interval is never sampled, so unlabelled sides are ignored.
No-contact intervals (contact = 0 in the segment table) give samples with an all-zero target; their frames that a
same-hand contact interval also covers (shared boundary frames) are not used, so labels never conflict.
negatives=False keeps the contact intervals only.

Exactly one hand is visible: the crop must not contain the other hand's box (padded by OTHER_MARGIN) when the other
hand has one in that frame; the crop shrinks from expand towards MIN_EXPAND to achieve this, and hand-frames where
even MIN_EXPAND shows the other hand (or the labelled hand has no box) are dropped.

Hand side follows HaMeR / WiLoR / HACO: the network only ever sees right hands. Left-hand crops are mirrored
horizontally; the target is unchanged because the reference mesh's right hand is the left one mirrored with the same
vertex IDs (vertex i is the same anatomical point on both hands), as MANO's left and right meshes share indexing.

Crop (as in HACO's augmentation_contact): the hand box from recordings/<rec>/hand_bboxes.csv defines a square of side
expand x max(w, h) centred on the box, warped to image_size x image_size (no aspect distortion; outside the frame is black). Train adds HACO's geometric
augmentation (scale x (1 + 0.25 N), rotation 30 N degrees with probability 0.6, shift 0.1 N of the crop side; N
clipped to +-1, rotation to +-2) and the pretraining colour jitter, shared by all frames of a sample.
"""
from __future__ import annotations

import random
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset
from torchvision.transforms import v2

HANDS = ("left", "right")
NUM_VERTICES = 6173
MEAN, STD = (0.485, 0.456, 0.406), (0.229, 0.224, 0.225)
OTHER = {"left": "right", "right": "left"}
MIN_EXPAND = 1.2    # smallest crop (x the hand box) tried to keep the other hand out
OTHER_MARGIN = 0.1  # the other hand's box is padded by this fraction of its size (landmark boxes are tight)


class HandBoxes:
    """Per-recording hand boxes from recordings/<rec>/hand_bboxes.csv as dense float32 arrays {hand: [n_frames, 4]}
    (x1, y1, x2, y2; NaN = no box). Numpy arrays rather than per-frame Python objects so DataLoader workers share
    them copy-on-write instead of each duplicating hundreds of thousands of small objects."""

    def __init__(self, rec_dir: Path):
        df = pd.read_csv(rec_dir / "hand_bboxes.csv")
        n = int(df.frame_idx.max()) + 1
        self.arr = {}
        for h in HANDS:
            cols = [f"{h}_xmin", f"{h}_ymin", f"{h}_xmax", f"{h}_ymax"]
            sub = df[df[f"has_{h}"].astype(bool) & df[cols].notna().all(1)]
            a = np.full((n, 4), np.nan, np.float32)
            a[sub.frame_idx.astype(int).to_numpy()] = sub[cols].to_numpy(np.float32)
            self.arr[h] = a

    def get(self, hand: str, frame: int):
        """(x1, y1, x2, y2) as float64, or None when the hand has no box in this frame."""
        a = self.arr[hand]
        if frame >= len(a) or np.isnan(a[frame, 0]):
            return None
        return a[frame].astype(np.float64)


def sample_aug(train: bool):
    """HACO get_aug_config_contact geometry: (scale, rotation degrees, shift x, shift y as fractions of the side)."""
    if not train:
        return 1.0, 0.0, 0.0, 0.0
    scale = 1.0 + 0.25 * float(np.clip(np.random.randn(), -1, 1))
    rot = 30.0 * float(np.clip(np.random.randn(), -2, 2)) if random.random() <= 0.6 else 0.0
    tx, ty = (0.1 * float(np.clip(np.random.randn(), -1, 1)) for _ in range(2))
    return scale, rot, tx, ty


def crop_matrix(box, size: int, expand: float, aug=(1.0, 0.0, 0.0, 0.0)) -> np.ndarray:
    """2x3 image -> crop matrix: a square of side expand * max(w, h) * scale around the box centre (shifted by
    tx, ty of the side), rotated by rot degrees, mapped to size x size."""
    scale, rot, tx, ty = aug
    x1, y1, x2, y2 = box
    side = max(x2 - x1, y2 - y1, 16.0) * expand * scale
    cx, cy = (x1 + x2) / 2 + tx * side, (y1 + y2) / 2 + ty * side
    m = cv2.getRotationMatrix2D((cx, cy), rot, size / side)
    m[:, 2] += (size / 2 - cx, size / 2 - cy)
    return m


def shows_box(m: np.ndarray, size: int, box, margin: float = OTHER_MARGIN) -> bool:
    """Whether any part of `box` (padded by `margin` of its size; landmark boxes are tight) lands inside the crop."""
    x1, y1, x2, y2 = box
    px, py = margin * (x2 - x1), margin * (y2 - y1)
    gx, gy = np.meshgrid(np.linspace(x1 - px, x2 + px, 7), np.linspace(y1 - py, y2 + py, 7))
    pts = np.stack([gx.ravel(), gy.ravel(), np.ones(gx.size)], 1) @ m.T
    return bool(((pts >= 0) & (pts < size)).all(1).any())


def warp(img: np.ndarray, m: np.ndarray, size: int, mirror: bool) -> np.ndarray:
    crop = cv2.warpAffine(img, m, (size, size), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT,
                          borderValue=(0, 0, 0))
    return crop[:, ::-1].copy() if mirror else crop


def crop_hand(img: np.ndarray, box, size: int, expand: float, aug=(1.0, 0.0, 0.0, 0.0), mirror=False):
    """Crop around `box` (see crop_matrix), mirrored horizontally if `mirror`. Returns the crop and the matrix."""
    m = crop_matrix(box, size, expand, aug)
    return warp(img, m, size, mirror), m


class HandCrops(Dataset):
    """Hand crops showing exactly one hand. A hand-frame is usable if the labelled hand has a box and the
    unaugmented crop at min_expand does not show the other hand's box (when the other hand has one); every crop
    uses the largest expand in [expand .. min_expand] that keeps the other hand out (augmented crops that cannot
    fall back to the unaugmented one). Intervals without a usable frame are dropped.

    num_frames = 1: a sample is one hand-frame. train: `samples_per_epoch` draws of (interval uniformly, then a
      usable frame uniformly); target = union of that hand's intervals covering the frame. val (or fixed=True): the
      frames at 1/4, 1/2, 3/4 of every interval, snapped to the nearest usable frame, deduplicated per (frame, hand).
    num_frames = T > 1: a sample is one hand in one interval and T of its usable frames, each cropped around its own
      box, sharing one random augmentation; target = union at the middle frame. train: T random frames (sorted, with
      replacement only if the interval has fewer than T); val / fixed: T equidistant positions (1/4, 1/2, 3/4 for
      T = 3) snapped to usable frames. image is [T, 3, H, W] (or [3, H, W] for T = 1).
    """

    def __init__(self, segments_csv, recordings_root, split, samples_per_epoch=20000, image_size=224, expand=1.8,
                 augment=True, fixed=False, num_frames=1, min_expand=MIN_EXPAND, negatives=True, neg_frac=None):
        seg = pd.read_csv(segments_csv)
        if not negatives:
            seg = seg[seg.contact == 1]
        seg = seg[seg.split == split].reset_index(drop=True)
        self.root = Path(recordings_root)
        self.split, self.train = split, split == "train" and not fixed
        self.samples_per_epoch, self.image_size, self.expand = int(samples_per_epoch), image_size, expand
        self.num_frames, self.min_expand = int(num_frames), min_expand
        self.expands = sorted({*np.round(np.arange(expand, min_expand, -0.2), 3).tolist(), min_expand}, reverse=True)
        self.augment = augment and self.train
        self.boxes = {rec: HandBoxes(self.root / rec) for rec in seg.recording.unique()}
        self.n_intervals_total, self.n_frames_total = len(seg), int((seg.end_frame - seg.start_frame + 1).sum())
        pos_iv = {k: (g.start_frame.to_numpy(), g.end_frame.to_numpy())
                  for k, g in seg[seg.contact == 1].groupby(["recording", "hand"])}
        n_boxed, usable = 0, []
        for r in seg.itertuples():
            hb = self.boxes[r.recording]
            ps, pe = pos_iv.get((r.recording, r.hand), (np.zeros(0, int), np.zeros(0, int)))
            ok = []
            for f in range(int(r.start_frame), int(r.end_frame) + 1):
                if not r.contact and ((ps <= f) & (pe >= f)).any():
                    continue  # no-contact frame also inside a contact interval of this hand
                own = hb.get(r.hand, f)
                if own is None:
                    continue
                n_boxed += 1
                other = hb.get(OTHER[r.hand], f)
                if other is None or not shows_box(crop_matrix(own, image_size, min_expand), image_size, other):
                    ok.append(f)
            usable.append(np.array(ok, dtype=np.int64))
        keep = np.array([len(u) > 0 for u in usable])
        self.n_frames_boxed = n_boxed
        self.seg = seg[keep].reset_index(drop=True)
        self.usable = [u for u, k in zip(usable, keep) if k]
        self.n_frames_usable = int(sum(len(u) for u in self.usable))
        self.verts = [np.fromiter(map(int, s.split()) if isinstance(s, str) else (), dtype=np.int64)
                      for s in self.seg.vertices]
        self.pos = self.seg.contact.to_numpy() == 1
        # training draws: intervals uniformly (contact and no-contact alike); neg_frac fixes the share of no-contact
        # draws instead of their natural share of the intervals
        self.cum_weights = None
        if self.train and neg_frac is not None:
            w = np.ones(len(self.seg))
            if (~self.pos).any():
                w[self.pos] *= (1 - neg_frac) / w[self.pos].sum()
                w[~self.pos] *= neg_frac / w[~self.pos].sum()
            self.cum_weights = np.cumsum(w)
        self.index = {}  # (rec, hand) -> (starts, ends, rows) for the union target
        for (rec, hand), g in self.seg.groupby(["recording", "hand"]):
            self.index[(rec, hand)] = (g.start_frame.to_numpy(), g.end_frame.to_numpy(), g.index.to_numpy())
        if not self.train:
            qs = (0.25, 0.5, 0.75) if self.num_frames in (1, 3) else np.linspace(0, 1, self.num_frames + 2)[1:-1]
            items = []
            for r, u in zip(self.seg.itertuples(), self.usable):
                fr = tuple(int(u[np.argmin(np.abs(u - (r.start_frame + q * (r.end_frame - r.start_frame))))]) for q in qs)
                items += [(r.recording, (f,), r.hand) for f in fr] if self.num_frames == 1 else [(r.recording, fr, r.hand)]
            self.items = sorted(set(items))
        self.color = v2.RandomApply([v2.ColorJitter(0.4, 0.4, 0.4, 0.1)], p=0.8) if self.augment else None
        self.norm = v2.Compose([v2.ToDtype(torch.float32, scale=True), v2.Normalize(MEAN, STD)])

    def summary(self) -> str:
        n_neg = int((~self.pos).sum())
        return (f"{self.split}: {len(self.seg)}/{self.n_intervals_total} intervals ({n_neg} no-contact); hand-frames {self.n_frames_total} "
                f"labelled, {self.n_frames_boxed} with a box, {self.n_frames_usable} single-hand usable"
                + ("" if self.train else f"; {len(self.items)} eval samples of {self.num_frames} frame(s)"))

    def __len__(self):
        return self.samples_per_epoch if self.train else len(self.items)

    def target(self, rec, frame, hand) -> torch.Tensor:
        """Union of the vertex sets of `hand`'s intervals covering `frame`."""
        s, e, rows = self.index[(rec, hand)]
        t = torch.zeros(NUM_VERTICES)
        for row in rows[(s <= frame) & (e >= frame)]:
            t[self.verts[row]] = 1
        return t

    def __getitem__(self, i):
        if self.train:
            j = (random.randrange(len(self.seg)) if self.cum_weights is None else
                 min(int(np.searchsorted(self.cum_weights, random.random() * self.cum_weights[-1], side="right")),
                     len(self.seg) - 1))
            r, u = self.seg.iloc[j], self.usable[j]
            T = self.num_frames
            frames = sorted(np.random.choice(u, T, replace=len(u) < T).tolist()) if T > 1 else [int(u[random.randrange(len(u))])]
            rec, hand = r.recording, r.hand
        else:
            rec, frames, hand = self.items[i]
        return self.load(rec, tuple(int(f) for f in frames), hand)

    def single_hand_matrix(self, rec, frame, hand, aug):
        """Largest expand whose crop keeps the other hand out; the augmented crop falls back to the unaugmented
        one (always clean at min_expand for usable frames)."""
        own, other = self.boxes[rec].get(hand, frame), self.boxes[rec].get(OTHER[hand], frame)
        for a in ((aug, (1.0, 0.0, 0.0, 0.0)) if aug != (1.0, 0.0, 0.0, 0.0) else (aug,)):
            for e in self.expands:
                m = crop_matrix(own, self.image_size, e, a)
                if other is None or not shows_box(m, self.image_size, other):
                    return m
        return crop_matrix(own, self.image_size, self.min_expand)

    def load(self, rec, frames, hand):
        aug = sample_aug(self.augment)
        crops = []
        for f in frames:
            img = cv2.cvtColor(cv2.imread(str(self.root / rec / "frames" / f"frame_{f:06d}.jpg")), cv2.COLOR_BGR2RGB)
            crops.append(warp(img, self.single_hand_matrix(rec, f, hand, aug), self.image_size,
                              mirror=hand == "left"))
        x = torch.from_numpy(np.stack(crops)).permute(0, 3, 1, 2)  # [T, 3, H, W] uint8, one colour jitter for all
        if self.color is not None:
            x = self.color(x)
        x = self.norm(x)
        mid = frames[len(frames) // 2]
        out = {"image": x if self.num_frames > 1 else x[0], "target": self.target(rec, mid, hand),
               "side": HANDS.index(hand), "key": f"{rec}:{'-'.join(map(str, frames))}:{hand}"}
        return out
