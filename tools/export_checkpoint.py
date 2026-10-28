"""Slim a pretraining checkpoint for release: model weights + epoch + config, no optimizer state.

  python tools/export_checkpoint.py <epoch_XXXX.pt> <out.pt> --release_config configs/pretrain/hiera_b16_emg_imu.yaml

The released file loads with motorsense.pretrain.models.build_model (see docs/CHECKPOINTS.md). --release_config
replaces the stored training config (which holds machine-specific paths) with the released one; the model and
data settings of the two must agree, which is checked.
"""
from __future__ import annotations

import argparse
import hashlib
import sys
from pathlib import Path
from types import SimpleNamespace

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from motorsense.utils import load_config, namespace_to_dict  # noqa: E402

# Settings that may differ between the training run and the released config (paths, checkpoint cadence, and a
# runtime flag the training code stored in the config).
MACHINE_KEYS = {("data", "emg_root"), ("data", "signal_cache_dir"), ("data", "diagnostic_data"),
                ("checkpoint", "dir"), ("checkpoint", "save_every_epochs")}
# Settings of the training code that the released code no longer reads (fixed at their default there).
UNUSED_KEYS = {("model", "video", "unfreeze_last_blocks")}


def flatten(d, prefix=()):
    out = {}
    for k, v in d.items():
        if isinstance(v, dict):
            out.update(flatten(v, prefix + (k,)))
        else:
            out[prefix + (k,)] = v
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("src")
    ap.add_argument("dst")
    ap.add_argument("--release_config", required=True)
    args = ap.parse_args()

    ckpt = torch.load(args.src, map_location="cpu", weights_only=False)
    stored = ckpt.get("config")
    stored = namespace_to_dict(stored) if isinstance(stored, SimpleNamespace) else stored
    release = namespace_to_dict(load_config(args.release_config))
    if stored is not None:
        a, b = flatten(stored), flatten(release)
        diff = sorted(k for k in set(a) | set(b)
                      if a.get(k) != b.get(k) and k[:2] not in MACHINE_KEYS and k not in UNUSED_KEYS)
        if diff:
            raise SystemExit(f"stored and release configs differ in {['.'.join(k) for k in diff]}")
    state = {k[len("module."):] if k.startswith("module.") else k: v for k, v in ckpt["model"].items()}
    out = {"epoch": ckpt.get("epoch"), "model": state, "config": release}
    Path(args.dst).parent.mkdir(parents=True, exist_ok=True)
    torch.save(out, args.dst)
    sha = hashlib.sha256(Path(args.dst).read_bytes()).hexdigest()
    print(f"{args.dst}: epoch {out['epoch']}, {len(state)} tensors, "
          f"{sum(v.numel() for v in state.values()) / 1e6:.1f}M parameters, sha256 {sha}")


if __name__ == "__main__":
    main()
