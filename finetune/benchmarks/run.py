"""Action recognition on EPIC-KITCHENS-100, Something-Something v2 or Ego-Exo4D keystep with a Hiera-B init.

  torchrun --nproc_per_node=<g> finetune/benchmarks/run.py --dataset epic --mode e2e \
      --data_root <EPIC-KITCHENS frames> --annotations <epic-kitchens-100-annotations> \
      --ckpt checkpoints/motorsense_hiera_b16.pt --out runs/bench/epic_e2e_ms

--mode e2e fine-tunes the whole network; --mode frozen trains the heads on a frozen backbone (in eval mode). Without
--ckpt the backbone is Hiera's MAE Kinetics-400 initialisation (the K400-MAE baseline). The global batch is 32 clips
on any number of GPUs (gradient accumulation), with bf16 autocast on Ampere or newer GPUs. Epoch budgets default to
the paper's: EPIC 7, SSv2 4, Ego-Exo4D 12 (e2e) / 8 (frozen).

Writes <out>/{args.json, log.jsonl, best.json, final.json}. best.json holds the epoch with the highest validation
action_top1 (EPIC) or verb_top1 (SSv2 and Ego-Exo4D keystep, which have one label; their loaders copy it into both
the verb and the noun targets). resume.pt (deleted when the run finishes) lets a preempted run continue.
"""
import argparse
import contextlib
import json
import math
import os
import sys
import time
from pathlib import Path

import torch
import torch.distributed as dist
import torch.nn.functional as F
from omegaconf import OmegaConf
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data import DataLoader, Subset

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent.parent))

from egoexo4d import get_ego_exo4d_keystep_loaders  # noqa: E402
from epic_kitchens import get_epic_kitchens_loaders  # noqa: E402
from meter import EPICKitchensMeter  # noqa: E402
from model import HieraVideoClassifier  # noqa: E402
from ssv2 import get_something_something_v2_loaders  # noqa: E402

from motorsense.video_transforms import build_video_transforms  # noqa: E402

VAL_TF = [
    {"type": "resize", "size": 224, "antialias": True},
    {"type": "center_crop", "size": 224},
    {"type": "to_image"},
    {"type": "to_dtype", "dtype": "float32", "scale": True},
    {"type": "normalize", "mean": [0.485, 0.456, 0.406], "std": [0.229, 0.224, 0.225]},
]
TRAIN_TF = [
    # random_resized_crop keeps the aspect ratio it samples, so resize to a square after it
    {"type": "random_resized_crop", "size": 256, "scale": [0.2, 1.0], "ratio": [0.75, 1.3333], "antialias": True},
    {"type": "resize", "size": [224, 224], "antialias": True},
    {"type": "rand_augment", "num_ops": 2, "magnitude": 9, "magnitude_std": 0.5, "interpolation": "bilinear", "fill": 128},
    {"type": "to_image"},
    {"type": "to_dtype", "dtype": "float32", "scale": True},
    {"type": "normalize", "mean": [0.485, 0.456, 0.406], "std": [0.229, 0.224, 0.225]},
]
EPOCHS = {("epic", "e2e"): 7, ("epic", "frozen"): 7, ("ssv2", "e2e"): 4, ("ssv2", "frozen"): 4,
          ("egoexo", "e2e"): 12, ("egoexo", "frozen"): 8}
NUM_CLASSES = {"epic": (97, 300), "ssv2": (174, 174), "egoexo": (700, 700)}  # keystep ids are checked at start


def data_cfg(a):
    """Loader settings. epic: --data_root = frames root (<P01_01>/frame_XXXXXXXXXX.jpg), --annotations = the
    epic-kitchens-100-annotations directory. ssv2: --data_root = frames root (<id>.webm/output_XXXX.jpg),
    --annotations = the directory with the something-something-v2-*.json files. egoexo: --data_root = Ego-Exo4D
    root (takes/, annotations/), --frames_root = frames pre-extracted by extract_egoexo_frames.py."""
    if a.dataset == "epic":
        d = {"frames_root": a.data_root,
             "annotation_csv_train": os.path.join(a.annotations, "EPIC_100_train.csv"),
             "annotation_csv_val": os.path.join(a.annotations, "EPIC_100_validation.csv"),
             "min_frame_idx": 1, "max_frame_snap": 64}
    elif a.dataset == "ssv2":
        d = {"frames_root": a.data_root, "annotations_dir": a.annotations,
             "min_frame_idx": 1, "max_frame_snap": 32, "frame_prefix": "output_", "frame_ext": ".jpg"}
    else:
        d = {"takes_root": os.path.join(a.data_root, "takes"),
             "annotations_dir": a.annotations or os.path.join(a.data_root, "annotations"),
             "camera_video": "aria*_214-1.mp4", "allow_camera_fallback": False}
        if a.frames_root:
            d.update(frames_root_grid=a.frames_root, frames_fps=8.0)
    d.update(batch_size=a.batch_size, num_workers=a.workers, num_frames=16, seed=a.seed, verbose=True)
    return OmegaConf.create({"data": d})


def build_loaders(a, distributed, rank, world):
    cfg = data_cfg(a)
    get = {"epic": get_epic_kitchens_loaders, "ssv2": get_something_something_v2_loaders,
           "egoexo": get_ego_exo4d_keystep_loaders}[a.dataset]
    return get(cfg=cfg, distributed=distributed, rank=rank, world_size=world,
               train_transform=build_video_transforms(TRAIN_TF), val_transform=build_video_transforms(VAL_TF))


def param_groups(model, lr_backbone, lr_head, wd):
    groups = {}
    for n, p in model.named_parameters():
        if not p.requires_grad:
            continue
        bb = n.startswith("backbone.")
        nd = p.ndim <= 1 or "pos_embed" in n
        g = groups.setdefault((bb, nd), {"params": [], "lr": lr_backbone if bb else lr_head,
                                         "weight_decay": 0.0 if nd else wd})
        g["params"].append(p)
    for g in groups.values():
        g["base_lr"] = g["lr"]
    return list(groups.values())


def set_lr(opt, step, total, warmup):
    f = step / max(1, warmup) if step < warmup else 0.5 * (1 + math.cos(math.pi * (step - warmup) / max(1, total - warmup)))
    for g in opt.param_groups:
        g["lr"] = g["base_lr"] * f


def criterion(logits, y, label_smoothing):
    return (F.cross_entropy(logits["verb"], y["verb"], label_smoothing=label_smoothing)
            + F.cross_entropy(logits["noun"], y["noun"], label_smoothing=label_smoothing))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dataset", choices=["epic", "ssv2", "egoexo"], required=True)
    ap.add_argument("--mode", choices=["e2e", "frozen"], required=True)
    ap.add_argument("--data_root", required=True)
    ap.add_argument("--annotations", default=None)
    ap.add_argument("--frames_root", default=None, help="egoexo: pre-extracted keystep frames")
    ap.add_argument("--ckpt", default=None, help="MotorSense checkpoint (default: K400-MAE weights only)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--epochs", type=int, default=None, help="default: the paper's budget for the dataset and mode")
    ap.add_argument("--warmup_epochs", type=float, default=1.0)
    ap.add_argument("--global_batch", type=int, default=32,
                    help="clips per optimizer step, fixed across GPU counts via gradient accumulation")
    ap.add_argument("--max_per_gpu", type=int, default=8)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--lr_backbone", type=float, default=5e-5)
    ap.add_argument("--lr_head", type=float, default=None, help="default 2e-4 (e2e) / 1e-3 (frozen)")
    ap.add_argument("--weight_decay", type=float, default=0.05)
    ap.add_argument("--dropout", type=float, default=0.0)
    ap.add_argument("--drop_path", type=float, default=0.1, help="e2e only (0 when frozen)")
    ap.add_argument("--label_smoothing", type=float, default=0.0)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--max_steps", type=int, default=0, help="debug: stop each epoch after this many steps")
    ap.add_argument("--max_val", type=int, default=0, help="debug: evaluate on the first N validation clips")
    a = ap.parse_args()
    key = "action_top1" if a.dataset == "epic" else "verb_top1"
    if a.lr_head is None:
        a.lr_head = 1e-3 if a.mode == "frozen" else 2e-4
    if a.epochs is None:
        a.epochs = EPOCHS[(a.dataset, a.mode)]
    if a.dataset != "egoexo" and not a.annotations:
        ap.error("--annotations is required for epic and ssv2")

    distributed = int(os.environ.get("WORLD_SIZE", 1)) > 1
    if distributed:
        dist.init_process_group("nccl")
    rank, world = (dist.get_rank(), dist.get_world_size()) if distributed else (0, 1)
    local = int(os.environ.get("LOCAL_RANK", 0))
    torch.cuda.set_device(local)
    dev = torch.device("cuda", local)
    torch.manual_seed(a.seed + rank)
    # micro-batch per GPU and accumulation so that per_gpu * world * accum == global_batch on any GPU count
    per_gpu = min(a.max_per_gpu, max(1, a.global_batch // world))
    accum = max(1, a.global_batch // (per_gpu * world))
    assert per_gpu * world * accum == a.global_batch, (per_gpu, world, accum, a.global_batch)
    a.batch_size = per_gpu
    amp = torch.cuda.get_device_capability(dev)[0] >= 8  # bf16 on Ampere and newer, else fp32
    out = Path(a.out)
    if rank == 0:
        out.mkdir(parents=True, exist_ok=True)
        if (out / "best.json").exists() and not (out / "resume.pt").exists():
            print(f"{out} already finished"); return
        json.dump({**vars(a), "world_size": world, "accum": accum, "bf16": amp,
                   "gpu": torch.cuda.get_device_name(dev)}, open(out / "args.json", "w"), indent=1)

    frozen = a.mode == "frozen"
    nv, nn_ = NUM_CLASSES[a.dataset]
    model = HieraVideoClassifier(nv, nn_, ckpt=a.ckpt, drop_path=0.0 if frozen else a.drop_path,
                                 dropout=a.dropout, freeze_backbone=frozen).to(dev)
    train_meter, val_meter = EPICKitchensMeter(distributed=distributed), EPICKitchensMeter(distributed=distributed)
    train_loader, val_loader, train_sampler, _ = build_loaders(a, distributed, rank, world)
    # exact validation: strided shards, no sampler padding
    full_val = val_loader.dataset
    vds = Subset(full_val, range(min(a.max_val, len(full_val)))) if a.max_val else full_val
    val_loader = DataLoader(Subset(vds, range(rank, len(vds), world)), batch_size=2 * a.batch_size,
                            num_workers=a.workers, pin_memory=True, persistent_workers=a.workers > 0)
    if rank == 0:
        print(f"[data] train={len(train_loader.dataset)} val={len(vds)} steps/epoch={len(train_loader)}", flush=True)
        if a.dataset == "egoexo":
            ids = [r.class_id for r in train_loader.dataset.rows] + [r.class_id for r in full_val.rows]
            assert max(ids) < nv, max(ids)

    if distributed:
        model = DDP(model, device_ids=[local], find_unused_parameters=False)
    core = model.module if distributed else model
    opt = torch.optim.AdamW(param_groups(core, a.lr_backbone, a.lr_head, a.weight_decay), betas=(0.9, 0.999))
    steps_per_epoch = len(train_loader) // accum
    if a.max_steps:
        steps_per_epoch = min(a.max_steps, steps_per_epoch)
    total, warmup = a.epochs * steps_per_epoch, int(a.warmup_epochs * steps_per_epoch)

    start, best = 0, None
    if (out / "resume.pt").exists():
        ck = torch.load(out / "resume.pt", map_location="cpu", weights_only=False)
        core.load_state_dict(ck["model"]); opt.load_state_dict(ck["opt"])
        start, best = ck["epoch"] + 1, ck["best"]
        if rank == 0:
            print(f"[resume] from epoch {ck['epoch']}", flush=True)

    for epoch in range(start, a.epochs):
        t0 = time.time()
        model.train()
        if frozen:
            core.backbone.eval()
        train_meter.reset()
        if train_sampler is not None and hasattr(train_sampler, "set_epoch"):
            train_sampler.set_epoch(epoch)
        opt.zero_grad(set_to_none=True)
        for it, (x, y) in enumerate(train_loader):
            step, micro = divmod(it, accum)
            if step >= steps_per_epoch:
                break
            x = x.to(dev, non_blocking=True)
            y = {k: v.to(dev, non_blocking=True) for k, v in y.items()}
            last = micro == accum - 1
            sync = model.no_sync() if (distributed and not last) else contextlib.nullcontext()
            with sync:
                with torch.autocast("cuda", dtype=torch.bfloat16, enabled=amp):
                    logits = model(x)
                logits = {k: v.float() for k, v in logits.items()}
                loss = criterion(logits, y, a.label_smoothing)
                (loss / accum).backward()
            train_meter.update(loss.detach(), {k: v.detach() for k, v in logits.items()}, y)
            if not last:
                continue
            set_lr(opt, epoch * steps_per_epoch + step, total, warmup)
            torch.nn.utils.clip_grad_norm_(core.parameters(), 1.0)
            opt.step()
            opt.zero_grad(set_to_none=True)
            if rank == 0 and step % 200 == 0:
                print(f"ep {epoch} step {step}/{steps_per_epoch} loss {loss.item():.3f} "
                      f"{(time.time() - t0) / (step + 1):.2f}s/it", flush=True)
        tr = train_meter.compute()

        model.eval()
        val_meter.reset()
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16, enabled=amp):
            for x, y in val_loader:
                x = x.to(dev, non_blocking=True)
                y = {k: v.to(dev, non_blocking=True) for k, v in y.items()}
                logits = {k: v.float() for k, v in model(x).items()}
                val_meter.update(criterion(logits, y, a.label_smoothing).detach(), logits, y)
        va = val_meter.compute()

        if rank == 0:
            rec = {"epoch": epoch, "sec": round(time.time() - t0), "train_loss": float(tr.get("loss", float("nan"))),
                   **{k: float(v) for k, v in va.items()}}
            with open(out / "log.jsonl", "a") as f:
                f.write(json.dumps(rec) + "\n")
            print(json.dumps(rec), flush=True)
            if best is None or rec[key] > best[key]:
                best = rec
            torch.save({"model": core.state_dict(), "opt": opt.state_dict(), "epoch": epoch, "best": best},
                       out / "resume.tmp")
            os.replace(out / "resume.tmp", out / "resume.pt")
        if distributed:
            obj = [best]
            dist.broadcast_object_list(obj, src=0)
            best = obj[0]

    if rank == 0:
        json.dump({**best, "select_key": key}, open(out / "best.json", "w"), indent=1)
        last = [json.loads(line) for line in open(out / "log.jsonl")][-1]
        json.dump(last, open(out / "final.json", "w"), indent=1)
        (out / "resume.pt").unlink(missing_ok=True)
        print("[done]", json.dumps(best), flush=True)
    if distributed:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
