"""Fine-tune (or linearly probe) Hiera-B for MotorSense verb + noun action recognition.

  # end-to-end fine-tuning from a MotorSense checkpoint
  python finetune/action/train.py --init motorsense --ckpt checkpoints/motorsense_hiera_b16.pt --run_name v_ms
  # baseline: Kinetics-400 MAE
  python finetune/action/train.py --init k400_mae --run_name v_k400mae
  # frozen encoder + linear heads
  python finetune/action/train.py --init motorsense --ckpt ... --freeze_backbone --run_name vfz_ms

Defaults are the paper recipe. Writes <out_root>/<run_name>/{args.json, log.jsonl, best.json, best_preds.npz};
--save_ckpt also writes best.pt and last.pt (and resumes from last.pt). Model selection: best validation action
top-1 (EPIC-100 convention: verb AND noun correct).
"""
from __future__ import annotations

import argparse
import json
import math
import os
import random
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

from dataset import MotorSenseActions, collate, to_device
from models import ActionClassifier

# Mixed precision: bf16 as in the paper (Ampere+). MS_AMP=fp16 for GPUs without bf16 (T4/P100; adds a GradScaler),
# MS_AMP=fp32 to disable autocast.
AMP = os.environ.get("MS_AMP", "bf16")
AMP_DTYPE = {"bf16": torch.bfloat16, "fp16": torch.float16, "fp32": torch.float32}[AMP]


def autocast():
    return torch.autocast("cuda", dtype=AMP_DTYPE, enabled=AMP != "fp32")


def parse():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run_name", required=True)
    ap.add_argument("--out_root", default="runs/action")
    ap.add_argument("--data_root", default="data/MotorSense", help="released dataset root (recordings/, annotations/)")
    ap.add_argument("--ann_dir", default=None, help="default: <data_root>/annotations/actions")
    ap.add_argument("--init", default="k400_mae", choices=["scratch", "k400_mae", "k400_ft", "motorsense"])
    ap.add_argument("--ckpt", default=None, help="MotorSense pretraining checkpoint for --init motorsense")
    ap.add_argument("--num_frames", type=int, default=16)
    ap.add_argument("--min_window_sec", type=float, default=1.5)
    ap.add_argument("--max_window_sec", type=float, default=3.5)
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--warmup_epochs", type=float, default=2)
    ap.add_argument("--batch_size", type=int, default=8)
    ap.add_argument("--accum", type=int, default=1, help="gradient accumulation: optimizer step every N batches")
    ap.add_argument("--num_workers", type=int, default=4)
    ap.add_argument("--lr_video", type=float, default=2e-4)
    ap.add_argument("--lr_head", type=float, default=1e-3)
    ap.add_argument("--layer_decay", type=float, default=0.8, help="layer-wise LR decay for Hiera (1 = off)")
    ap.add_argument("--weight_decay", type=float, default=0.05)
    ap.add_argument("--beta2", type=float, default=0.999, help="AdamW beta2")
    ap.add_argument("--clip", type=float, default=1.0, help="gradient-norm clipping threshold")
    ap.add_argument("--freeze_backbone", action="store_true", help="linear probe: train only the verb/noun heads")
    ap.add_argument("--video_pool", default="spacetime", choices=["space", "spacetime"])
    ap.add_argument("--drop_path", type=float, default=0.1)
    ap.add_argument("--head_dropout", type=float, default=0.5)
    ap.add_argument("--label_smoothing", type=float, default=0.2)
    ap.add_argument("--crop_scale_min", type=float, default=0.4, help="RandomResizedCrop minimum area scale")
    ap.add_argument("--rand_aug", action="store_true", help="RandAugment(2, 9) on the training clips")
    ap.add_argument("--frame_jitter", action="store_true", help="train: jitter each sampled frame within its bin")
    ap.add_argument("--win_jitter", type=float, default=1.0, help="train: window length x U(this, 1) (1 = off)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--max_steps", type=int, default=0, help="debug: stop each epoch after this many steps")
    ap.add_argument("--max_val", type=int, default=0, help="debug: evaluate on the first N validation segments")
    ap.add_argument("--eval_only", default="", help="path to a best.pt to evaluate")
    ap.add_argument("--save_ckpt", action="store_true", help="write best.pt and last.pt (off by default)")
    args = ap.parse_args()
    if args.ann_dir is None:
        args.ann_dir = str(Path(args.data_root) / "annotations" / "actions")
    return args


def topk_correct(logits, target, k):
    return (logits.topk(k, 1).indices == target[:, None]).any(1)


def metrics(verb_logits, noun_logits, verb, noun, num_nouns):
    """EPIC-100 style accuracies. Action top-5 ranks (verb, noun) pairs by p(v) * p(n)."""
    v1, n1 = topk_correct(verb_logits, verb, 1), topk_correct(noun_logits, noun, 1)
    pv, pn = verb_logits.softmax(1), noun_logits.softmax(1)
    joint = (pv[:, :, None] * pn[:, None, :]).flatten(1)
    a5 = topk_correct(joint, verb * num_nouns + noun, 5)

    def mean_class_acc(correct, target):
        return float(np.mean([correct[target == c].float().mean().item() for c in target.unique()]))

    return {
        "verb_top1": v1.float().mean().item() * 100, "verb_top5": topk_correct(verb_logits, verb, 5).float().mean().item() * 100,
        "noun_top1": n1.float().mean().item() * 100, "noun_top5": topk_correct(noun_logits, noun, 5).float().mean().item() * 100,
        "action_top1": (v1 & n1).float().mean().item() * 100, "action_top5": a5.float().mean().item() * 100,
        "verb_mean_class_acc": mean_class_acc(v1, verb) * 100, "noun_mean_class_acc": mean_class_acc(n1, noun) * 100,
    }


@torch.no_grad()
def evaluate(model, loader, device, num_nouns):
    model.eval()
    vl, nl, vt, nt, idx = [], [], [], [], []
    for batch in loader:
        batch = to_device(batch, device, loader.dataset.tf)
        with autocast():
            v, n = model(batch["video"])
        vl.append(v.float().cpu()); nl.append(n.float().cpu())
        vt.append(batch["verb"].cpu()); nt.append(batch["noun"].cpu()); idx.append(batch["index"].cpu())
    vl, nl, vt, nt, idx = map(torch.cat, (vl, nl, vt, nt, idx))
    return metrics(vl, nl, vt, nt, num_nouns), dict(verb_logits=vl.numpy(), noun_logits=nl.numpy(),
                                                    verb=vt.numpy(), noun=nt.numpy(), index=idx.numpy())


def main():
    args = parse()
    random.seed(args.seed); np.random.seed(args.seed); torch.manual_seed(args.seed)
    out = Path(args.out_root) / args.run_name
    out.mkdir(parents=True, exist_ok=True)
    json.dump(vars(args), open(out / "args.json", "w"), indent=1)
    device = torch.device("cuda")

    ann = Path(args.ann_dir)
    num_verbs = len(pd.read_csv(ann / "MotorSense_verb_classes.csv"))
    num_nouns = len(pd.read_csv(ann / "MotorSense_noun_classes.csv"))
    common = dict(recordings_root=str(Path(args.data_root) / "recordings"),
                  video_info=str(ann / "MotorSense_video_info.csv"), num_frames=args.num_frames,
                  min_window_sec=args.min_window_sec, max_window_sec=args.max_window_sec)
    train_ds = MotorSenseActions(str(ann / "MotorSense_train.csv"), train=True, rand_aug=args.rand_aug,
                                 crop_scale_min=args.crop_scale_min, frame_jitter=args.frame_jitter,
                                 win_jitter=args.win_jitter, **common)
    val_ds = MotorSenseActions(str(ann / "MotorSense_validation.csv"), train=False, **common)
    if args.max_val:
        val_ds.df = val_ds.df.iloc[:args.max_val]
    loader_kw = dict(num_workers=args.num_workers, collate_fn=collate, pin_memory=True,
                     persistent_workers=args.num_workers > 0)
    train_dl = DataLoader(train_ds, args.batch_size, shuffle=True, drop_last=True, **loader_kw)
    val_dl = DataLoader(val_ds, args.batch_size * 2, shuffle=False, **loader_kw)
    print(f"[data] train {len(train_ds)} val {len(val_ds)} | {num_verbs} verbs {num_nouns} nouns", flush=True)

    model = ActionClassifier(num_verbs, num_nouns, init=args.init, ckpt=args.ckpt, drop_path=args.drop_path,
                             head_dropout=args.head_dropout, freeze_backbone=args.freeze_backbone,
                             video_pool=args.video_pool).to(device)
    if args.eval_only:
        model.load_state_dict(torch.load(args.eval_only, map_location="cpu", weights_only=False)["model"])
        m, _ = evaluate(model, val_dl, device, num_nouns)
        print(json.dumps(m, indent=1))
        return

    opt = torch.optim.AdamW(model.param_groups(args.lr_video, args.lr_head, args.weight_decay, args.layer_decay),
                            betas=(0.9, args.beta2))
    scaler = torch.amp.GradScaler("cuda", enabled=AMP == "fp16")
    for g in opt.param_groups:
        g["base_lr"] = g["lr"]
    batches_per_epoch = len(train_dl) if not args.max_steps else min(args.max_steps, len(train_dl))
    steps_per_epoch = batches_per_epoch // args.accum  # optimizer steps
    total, warm = args.epochs * steps_per_epoch, int(args.warmup_epochs * steps_per_epoch)

    def set_lr(step):
        # linear warm-up, then cosine decay to 1% of the base learning rate
        f = (step + 1) / max(1, warm) if step < warm else \
            0.01 + 0.99 * 0.5 * (1 + math.cos(math.pi * (step - warm) / max(1, total - warm)))
        for g in opt.param_groups:
            g["lr"] = g["base_lr"] * f

    best, step, start_epoch = -1.0, 0, 0
    if args.save_ckpt and (out / "last.pt").exists():
        ck = torch.load(out / "last.pt", map_location="cpu", weights_only=False)
        model.load_state_dict(ck["model"]); opt.load_state_dict(ck["optimizer"])
        best, step, start_epoch = ck["best"], ck["step"], ck["epoch"] + 1
        random.setstate(ck["py_rng"]); torch.set_rng_state(ck["torch_rng"])
        print(f"[resume] from epoch {ck['epoch']} (best action top-1 {best:.2f})", flush=True)
    log = open(out / "log.jsonl", "a" if start_epoch else "w")
    for epoch in range(start_epoch, args.epochs):
        model.train()
        t0, run_loss = time.time(), 0.0
        for i, batch in enumerate(train_dl):
            if args.max_steps and i >= args.max_steps:
                break
            first, last = i % args.accum == 0, (i + 1) % args.accum == 0
            if not last and i + 1 >= (batches_per_epoch // args.accum) * args.accum:
                break  # drop an incomplete accumulation group at the end of the epoch
            set_lr(step)
            batch = to_device(batch, device, train_dl.dataset.tf)
            with autocast():
                v, n = model(batch["video"])
            loss = (F.cross_entropy(v.float(), batch["verb"], label_smoothing=args.label_smoothing)
                    + F.cross_entropy(n.float(), batch["noun"], label_smoothing=args.label_smoothing))
            if first:
                opt.zero_grad(set_to_none=True)
                skip_group = False
            if not torch.isfinite(loss):  # bad clip: drop this accumulation group instead of poisoning the weights
                print(f"[nan] ep {epoch} it {i}: non-finite loss, skipping step", flush=True)
                skip_group = True
            else:
                scaler.scale(loss / args.accum).backward()
                run_loss += loss.item() / args.accum
            if not last:
                continue
            scaler.unscale_(opt)
            bad = [n for n, p in model.named_parameters() if p.grad is not None and not torch.isfinite(p.grad).all()]
            if bad and AMP != "fp16":  # fp16: GradScaler skips the step itself
                print(f"[nan] ep {epoch} it {i}: non-finite grads in {len(bad)} tensors, e.g. {bad[:3]}; skipping step", flush=True)
                skip_group = True
            if skip_group:
                opt.zero_grad(set_to_none=True)
                scaler.update()
                step += 1
                continue
            torch.nn.utils.clip_grad_norm_([p for p in model.parameters() if p.requires_grad], args.clip)
            scaler.step(opt)
            scaler.update()
            step += 1
            bad = [n for n, p in model.named_parameters() if p.requires_grad and not torch.isfinite(p).all()]
            if bad:
                raise RuntimeError(f"ep {epoch} it {i}: parameters became non-finite after the step: {bad[:5]}")
            if i % 50 < args.accum:
                print(f"ep {epoch} it {i}/{batches_per_epoch} loss {loss.item():.3f}", flush=True)
        m, preds = evaluate(model, val_dl, device, num_nouns)
        rec = dict(epoch=epoch, train_loss=run_loss / max(1, steps_per_epoch), sec=round(time.time() - t0), **m)
        log.write(json.dumps(rec) + "\n"); log.flush()
        print(json.dumps(rec), flush=True)
        if m["action_top1"] > best:
            best = m["action_top1"]
            json.dump(rec, open(out / "best.json", "w"), indent=1)
            np.savez_compressed(out / "best_preds.npz", **preds)
            if args.save_ckpt:
                torch.save({"model": model.state_dict(), "args": vars(args), "epoch": epoch, "metrics": m},
                           out / "best.pt")
        if args.save_ckpt:
            tmp = out / "last.pt.tmp"
            torch.save({"model": model.state_dict(), "optimizer": opt.state_dict(), "epoch": epoch, "step": step,
                        "best": best, "py_rng": random.getstate(), "torch_rng": torch.get_rng_state()}, tmp)
            os.replace(tmp, out / "last.pt")
    print(f"[done] best action top-1 {best:.2f}", flush=True)


if __name__ == "__main__":
    main()
