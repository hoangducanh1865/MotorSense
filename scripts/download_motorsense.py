"""Download MotorSense from the Hugging Face Hub (https://huggingface.co/datasets/edessa/motorsense) and unpack it.

  python scripts/download_motorsense.py                              # everything (~0.9 TB) + checkpoints
  python scripts/download_motorsense.py --only metadata              # annotations + metadata only (a few MB)
  python scripts/download_motorsense.py --only checkpoints           # the two pretrained checkpoints
  python scripts/download_motorsense.py --recordings S_144 P02_1     # selected recordings
  python scripts/download_motorsense.py --setup aria_gen1            # one capture setup
  python scripts/download_motorsense.py --subset actions             # recordings with action annotations
  python scripts/download_motorsense.py --subset contacts --no_frames

The Hub stores each recording's frames as an uncompressed `frames.tar`; it is extracted into
`<out>/recordings/<rec>/frames/` and deleted (pass --keep_tar to keep it). Interrupted downloads resume.
"""
from __future__ import annotations

import argparse
import json
import shutil
import tarfile
from pathlib import Path

import pandas as pd
from huggingface_hub import hf_hub_download, snapshot_download

REPO_ID = "edessa/motorsense"
META = ["metadata/*", "annotations/**", "README.md"]
CHECKPOINTS = ("motorsense_hiera_b16_ep150.pt", "motorsense_resnet50_f3_ep140.pt")


def extract(tar_path: Path, keep: bool) -> None:
    dest = tar_path.parent
    with tarfile.open(tar_path) as tar:
        members = [m for m in tar.getmembers() if m.name.startswith("frames/") and ".." not in Path(m.name).parts]
        tar.extractall(dest, members=members)
    if not keep:
        tar_path.unlink()


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", default="data/MotorSense")
    ap.add_argument("--checkpoints_dir", default="checkpoints")
    ap.add_argument("--only", choices=["metadata", "checkpoints"])
    ap.add_argument("--recordings", nargs="*", help="release recording names, e.g. S_144 P02_1 M_3")
    ap.add_argument("--setup", choices=["aria_gen1", "aria_gen2", "smartphone"])
    ap.add_argument("--subset", choices=["actions", "contacts"], help="recordings that carry these annotations")
    ap.add_argument("--no_frames", action="store_true", help="signals, poses and boxes only")
    ap.add_argument("--no_checkpoints", action="store_true")
    ap.add_argument("--keep_tar", action="store_true")
    ap.add_argument("--workers", type=int, default=8)
    args = ap.parse_args()
    out = Path(args.out)

    if args.only != "checkpoints":
        snapshot_download(REPO_ID, repo_type="dataset", local_dir=out, allow_patterns=META)
    if args.only != "metadata" and not args.no_checkpoints:
        ckpt_dir = Path(args.checkpoints_dir)
        ckpt_dir.mkdir(parents=True, exist_ok=True)
        for f in CHECKPOINTS:
            if not (ckpt_dir / f).exists():
                p = hf_hub_download(REPO_ID, f"checkpoints/{f}", repo_type="dataset", local_dir=out)
                shutil.move(p, ckpt_dir / f)
            print(f"checkpoint: {ckpt_dir / f}")
    if args.only:
        return

    meta = pd.read_csv(out / "metadata" / "recordings.csv")
    recs = set(meta.recording)
    if args.recordings:
        unknown = set(args.recordings) - recs
        if unknown:
            raise SystemExit(f"unknown recordings: {sorted(unknown)}")
        recs = set(args.recordings)
    if args.setup:
        recs &= set(meta[meta.camera == args.setup].recording)
    if args.subset == "actions":
        split = json.load(open(out / "annotations" / "actions" / "splits.json"))
        recs &= set(split["train"]) | set(split["validation"])
    elif args.subset == "contacts":
        split = json.load(open(out / "annotations" / "contacts" / "split.json"))
        recs &= set(split["train"]) | set(split["val"])
    recs = sorted(recs)
    files = ["camera_poses.csv", "hand_bboxes.csv", "left.csv", "right.csv"] + ([] if args.no_frames else ["frames.tar"])
    sel = meta[meta.recording.isin(recs)]
    print(f"{len(recs)} recordings, {sel.duration_s.sum() / 3600:.1f} h, {sel.num_frames.sum():,} frames")

    # Recordings already unpacked (frames/manifest.json present) are not downloaded again.
    todo = [r for r in recs if args.no_frames or not (out / "recordings" / r / "frames" / "manifest.json").exists()]
    patterns = [f"recordings/{r}/{f}" for r in todo for f in files]
    for k in range(0, len(patterns), 200):  # keep the allow-list short per call
        snapshot_download(REPO_ID, repo_type="dataset", local_dir=out, allow_patterns=patterns[k:k + 200],
                          max_workers=args.workers)
        for r in sorted({p.split("/")[1] for p in patterns[k:k + 200]}):
            t = out / "recordings" / r / "frames.tar"
            if t.exists():
                extract(t, args.keep_tar)
    print(f"done: {out}")


if __name__ == "__main__":
    main()
