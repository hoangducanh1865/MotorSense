"""CPU readiness check for the MotorSense fine-tuning runs (training itself needs CUDA).

Loads train/val samples through the repo's own dataset classes for actions and contacts, and loads both released
checkpoints into the backbones exactly as the fine-tuning scripts do.

Usage: python colab/check_ready.py --data_root /content/data/motorsense --ckpt_dir <dir with the two .pt files>
"""

from __future__ import annotations

import argparse
import random
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data_root", required=True, type=Path)
    ap.add_argument("--ckpt_dir", required=True, type=Path)
    ap.add_argument("--n", type=int, default=8, help="samples to load per split")
    args = ap.parse_args()
    random.seed(0)
    staged = {p.parent.name for p in (args.data_root / "recordings").glob("*/frames")}
    print(f"recordings with frames staged: {len(staged)}", flush=True)

    # actions (samples only from staged recordings)
    sys.path.insert(0, str(REPO / "finetune" / "action"))
    from dataset import MotorSenseActions
    ann = args.data_root / "annotations" / "actions"
    common = dict(recordings_root=str(args.data_root / "recordings"), video_info=str(ann / "MotorSense_video_info.csv"))
    for split, csv, train in [("train", "MotorSense_train.csv", True), ("val", "MotorSense_validation.csv", False)]:
        ds = MotorSenseActions(str(ann / csv), train=train, **common)
        n_all = len(ds)
        ds.df = ds.df[ds.df.video_id.isin(staged)].reset_index(drop=True)
        if not len(ds):
            print(f"[actions] {split}: {n_all} segments, none in staged recordings (skipped)", flush=True)
            continue
        for i in random.sample(range(len(ds)), min(args.n, len(ds))):
            x = ds[i]
        shape = {k: tuple(v.shape) for k, v in x.items() if hasattr(v, "shape")}
        print(f"[actions] {split}: {n_all} segments, {len(ds)} in staged recordings, sample OK {shape}", flush=True)
    sys.path.pop(0)
    del sys.modules["dataset"]

    # contacts (fixed eval samples, restricted to staged recordings)
    sys.path.insert(0, str(REPO / "finetune" / "contact"))
    from dataset import HandCrops
    seg = str(args.data_root / "annotations" / "contacts" / "contact_segments.csv")
    root = args.data_root / "recordings"
    for split in ("train", "val"):
        ds = HandCrops(seg, root, split, 64, augment=False, fixed=True)
        n_all = len(ds.items)
        ds.items = [it for it in ds.items if it[0] in staged]
        if not ds.items:
            print(f"[contacts] {split}: {n_all} eval samples, none in staged recordings (skipped)", flush=True)
            continue
        for i in random.sample(range(len(ds.items)), min(args.n, len(ds.items))):
            x = ds[i]
        print(f"[contacts] {split}: {ds.summary()} | {len(ds.items)} samples in staged recordings, sample OK "
              f"image {tuple(x['image'].shape)} target {tuple(x['target'].shape)}", flush=True)
    sys.path.pop(0)

    # checkpoints -> backbones
    import hiera
    import torch
    from torchvision.models import resnet50

    sys.path.insert(0, str(REPO / "finetune" / "action"))
    from models import load_motorsense_backbone as load_hiera
    bb = hiera.hiera_base_16x224(pretrained=False, num_classes=400)
    load_hiera(bb, str(args.ckpt_dir / "motorsense_hiera_b16_ep150.pt"))
    sys.path.pop(0)

    sys.path.insert(0, str(REPO / "finetune" / "contact"))
    import train_contact
    rn = resnet50(weights=None)
    rn.fc = torch.nn.Identity()
    n = train_contact.load_motorsense_backbone(rn, str(args.ckpt_dir / "motorsense_resnet50_f3_ep140.pt"))
    print(f"[ckpt] ResNet-50 backbone loaded ({n})", flush=True)
    with torch.no_grad():
        print("[ckpt] forward OK:", tuple(rn(torch.zeros(1, 3, 224, 224)).shape),
              tuple(bb(torch.zeros(1, 3, 16, 224, 224)).shape), flush=True)
    print("READY", flush=True)


if __name__ == "__main__":
    main()
