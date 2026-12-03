"""Fine-tune a ResNet-50 to predict per-vertex contact of one hand from crops of that hand (see dataset.py).

  # MotorSense init (ResNet-50 pretraining checkpoint)
  python finetune/contact/train_contact.py --init motorsense --ckpt checkpoints/motorsense_resnet50_f3.pt --run_name ms_s0
  # baselines
  python finetune/contact/train_contact.py --init imagenet --run_name imnet_s0
  python finetune/contact/train_contact.py --init scratch --run_name scr_s0

Inits: imagenet (torchvision IMAGENET1K_V2, the starting point of the ResNet-50 contrastive pretraining), motorsense
(video_tower.backbone of a MotorSense ResNet-50 checkpoint; its frame-wise tower is the same torchvision ResNet-50) or
scratch. One sample is one labelled hand, cropped so that only that hand is visible; left hands are mirrored to look
like right hands (HaMeR / WiLoR / HACO convention) and share the head, since vertex i is the same point on both
reference hands. Default (paper): 3 crops of the same hand from one interval (3 random frames in training, at 1/4, 1/2
and 3/4 of the interval in evaluation), the ResNet-50 applied to each, the 3 pooled 2048-d features concatenated ->
MLP -> 6173 vertex logits, per-vertex BCE. No-contact intervals are samples with an all-zero target (--no_contact off:
contact intervals only).

Metrics: iou / f1 / precision / recall / iou@t / prior_iou are over contact samples only. With no-contact samples
also: iou_all (every sample; a no-contact sample scores 1 if no vertex is predicted, else 0; the model-selection
metric), neg_empty (% of no-contact samples with no vertex predicted), neg_fp (% of vertices predicted on them), and
hand-level contact detection (contact = any vertex above 0.5: det_acc, det_f1; det_ap from the max vertex
probability). prior_iou is a constant predictor (vertices touched in more than half of the training contact
intervals of that hand).
--task binary: hand-level contact / no contact instead of vertices: one logit per sample, target = any contact vertex,
BCE; metrics auroc, ap, ap_no_contact, acc, balanced_acc, f1 / f1_no_contact; best epoch by auroc.

Writes <out_root>/<run_name>/{args.json, log.jsonl, best.json}; --save_preds adds best_preds.npz, --save_ckpt adds
best.pt and last.pt (and resumes from last.pt).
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
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader
from torchvision.models import ResNet50_Weights, resnet50

from dataset import HANDS, NUM_VERTICES, HandCrops

# Mixed precision: bf16 as in the paper (Ampere+). MS_AMP=fp16 for GPUs without bf16 (T4/P100; adds a GradScaler),
# MS_AMP=fp32 to disable autocast.
AMP = os.environ.get("MS_AMP", "bf16")
AMP_DTYPE = {"bf16": torch.bfloat16, "fp16": torch.float16, "fp32": torch.float32}[AMP]


def autocast():
    return torch.autocast("cuda", dtype=AMP_DTYPE, enabled=AMP != "fp32")

THRESHOLDS = (0.3, 0.4, 0.5, 0.6, 0.7)


def parse_args():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run_name", required=True)
    ap.add_argument("--out_root", default="runs/contact")
    ap.add_argument("--data_root", default="data/MotorSense", help="released dataset root (recordings/, annotations/)")
    ap.add_argument("--segments", default=None, help="default: <data_root>/annotations/contacts/contact_segments.csv")
    ap.add_argument("--init", default="imagenet", choices=["imagenet", "motorsense", "scratch"])
    ap.add_argument("--ckpt", default="", help="MotorSense ResNet-50 pretraining checkpoint for --init motorsense")
    ap.add_argument("--freeze_backbone", action="store_true", help="linear/MLP probe: backbone frozen, BN in eval mode")
    ap.add_argument("--epochs", type=int, default=20)
    ap.add_argument("--samples_per_epoch", type=int, default=20000)
    ap.add_argument("--batch_size", type=int, default=64)
    ap.add_argument("--lr_backbone", type=float, default=1e-5)
    ap.add_argument("--lr_head", type=float, default=3e-4)
    ap.add_argument("--weight_decay", type=float, default=0.05)
    ap.add_argument("--warmup_epochs", type=float, default=1.0)
    ap.add_argument("--head_hidden", type=int, default=1024, help="0 = linear head")
    ap.add_argument("--dropout", type=float, default=0.2)
    ap.add_argument("--image_size", type=int, default=224)
    ap.add_argument("--expand", type=float, default=1.8, help="crop side = expand x max(hand box w, h)")
    ap.add_argument("--num_frames", type=int, default=3,
                    help="frames per sample (T > 1: temporal model; train draws T random frames of the interval, "
                         "eval T equidistant ones)")
    ap.add_argument("--task", default="vertex", choices=["vertex", "binary"],
                    help="vertex: per-vertex contact map; binary: is this hand in contact (one logit)")
    ap.add_argument("--no_aug", action="store_true", help="no geometric / colour augmentation in training")
    ap.add_argument("--no_contact", default="on", choices=["on", "off"],
                    help="on: no-contact intervals as all-zero targets (default); off: contact intervals only")
    ap.add_argument("--neg_frac", type=float, default=None,
                    help="share of no-contact training draws (default: their share of the training intervals)")
    ap.add_argument("--num_workers", type=int, default=8)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--max_steps", type=int, default=0, help="debug: stop each epoch after this many steps")
    ap.add_argument("--max_val", type=int, default=0, help="debug: evaluate on the first N validation frames")
    ap.add_argument("--train_eval_n", type=int, default=2000,
                    help="train IoU each epoch on N fixed, unaugmented training hand-frames scored like val (0 = off)")
    ap.add_argument("--save_preds", action="store_true", help="write best_preds.npz (uint8 probabilities)")
    ap.add_argument("--save_ckpt", action="store_true", help="write best.pt and last.pt (off by default)")
    args = ap.parse_args()
    if args.segments is None:
        args.segments = str(Path(args.data_root) / "annotations" / "contacts" / "contact_segments.csv")
    return args


def load_motorsense_backbone(backbone: nn.Module, path: str) -> int:
    ck = torch.load(path, map_location="cpu", weights_only=False)
    sd = ck
    for k in ("model", "model_state_dict", "state_dict"):
        if isinstance(sd, dict) and k in sd and isinstance(sd[k], dict):
            sd = sd[k]
            break
    prefix = "video_tower.backbone."
    sub = {}
    for k, v in sd.items():
        k = k[len("module."):] if k.startswith("module.") else k
        if k.startswith(prefix):
            sub[k[len(prefix):]] = v
    if not sub:
        raise ValueError(f"{path} has no {prefix}* weights (is it a ResNet50 contrastive checkpoint?)")
    missing, unexpected = backbone.load_state_dict(sub, strict=False)
    missing = [k for k in missing if not k.startswith("fc.")]
    if missing or unexpected:
        raise ValueError(f"backbone load mismatch: missing {missing[:5]} unexpected {unexpected[:5]}")
    return len(sub)


class ContactNet(nn.Module):
    """ResNet-50 per frame; with T > 1 frames ([B, T, 3, H, W]) the T pooled 2048-d features are concatenated in
    time order before the MLP head."""

    def __init__(self, init="imagenet", ckpt="", head_hidden=1024, dropout=0.2, num_frames=1, n_out=NUM_VERTICES):
        super().__init__()
        self.backbone = resnet50(weights=ResNet50_Weights.IMAGENET1K_V2 if init == "imagenet" else None)
        self.backbone.fc = nn.Identity()
        if init == "motorsense":
            n = load_motorsense_backbone(self.backbone, ckpt)
            print(f"[init] loaded {n} MotorSense backbone tensors from {ckpt}", flush=True)
        d = 2048 * num_frames
        if head_hidden:
            self.head = nn.Sequential(nn.Dropout(dropout), nn.Linear(d, head_hidden), nn.GELU(),
                                      nn.Dropout(dropout), nn.Linear(head_hidden, n_out))
        else:
            self.head = nn.Sequential(nn.Dropout(dropout), nn.Linear(d, n_out))

    def forward(self, x):
        if x.dim() == 4:
            x = x[:, None]
        b, t = x.shape[:2]
        return self.head(self.backbone(x.flatten(0, 1)).view(b, t, 2048).flatten(1))


def bce(logits, target):
    return F.binary_cross_entropy_with_logits(logits.float(), target)


def vertex_stats(pred: torch.Tensor, target: torch.Tensor):
    """pred/target bool [N, V] -> per-row tp, fp, fn."""
    tp = (pred & target).sum(-1)
    fp = (pred & ~target).sum(-1)
    fn = (~pred & target).sum(-1)
    return tp, fp, fn


def average_precision(score: torch.Tensor, label: torch.Tensor) -> float:
    score, label = score.double(), label.bool()
    order = torch.argsort(score, descending=True)
    hit = label[order].double()
    prec = hit.cumsum(0) / torch.arange(1, len(hit) + 1, dtype=torch.double)
    return (prec * hit).sum().item() / max(1.0, hit.sum().item())


def auroc(score: torch.Tensor, label: torch.Tensor) -> float:
    """Probability that a random positive scores above a random negative (ties count half)."""
    score, label = score.double(), label.bool()
    r = torch.from_numpy(__import__("scipy.stats", fromlist=["rankdata"]).rankdata(score.numpy())).double()
    n1, n0 = label.sum().item(), (~label).sum().item()
    return ((r[label].sum().item() - n1 * (n1 + 1) / 2) / max(1, n1 * n0))


def binary_metrics(score: torch.Tensor, label: torch.Tensor, prefix=""):
    """score: contact probability [N], label: bool [N] (True = contact)."""
    pred, label = score > 0.5, label.bool()
    tp, tn = (pred & label).sum().item(), (~pred & ~label).sum().item()
    n1, n0 = label.sum().item(), (~label).sum().item()
    m = dict(auroc=auroc(score, label), ap=average_precision(score, label),
             ap_no_contact=average_precision(-score, ~label), acc=(tp + tn) / max(1, n1 + n0),
             balanced_acc=0.5 * (tp / max(1, n1) + tn / max(1, n0)),
             f1=2 * tp / max(1, pred.sum().item() + n1), f1_no_contact=2 * tn / max(1, (~pred).sum().item() + n0))
    return {prefix + k: v * 100 for k, v in m.items()}


def summarize_all(tp, fp, fn, pos, score=None):
    """Metrics over contact and no-contact samples (pos: bool [N], score: max vertex probability [N])."""
    tp, fp, fn = tp.double(), fp.double(), fn.double()
    iou = torch.where(pos, tp / (tp + fp + fn).clamp(min=1), (fp == 0).double())
    m = dict(iou_all=iou.mean().item() * 100)
    neg = ~pos
    if neg.any():
        pred = (tp + fp) > 0
        m.update(neg_empty=(fp[neg] == 0).double().mean().item() * 100,
                 neg_fp=(fp[neg] / NUM_VERTICES).mean().item() * 100,
                 det_acc=(pred == pos).double().mean().item() * 100,
                 det_f1=200 * (pred & pos).sum().item() / max(1, pred.sum().item() + pos.sum().item()))
        if score is not None:
            m["det_ap"] = average_precision(score, pos) * 100
            m["det_ap_neg"] = average_precision(-score, ~pos) * 100
            m["det_auroc"] = auroc(score, pos) * 100
    return m


def summarize(tp, fp, fn, hand_idx):
    tp, fp, fn = tp.double(), fp.double(), fn.double()
    iou = tp / (tp + fp + fn).clamp(min=1)
    prec = tp / (tp + fp).clamp(min=1)
    rec = tp / (tp + fn).clamp(min=1)
    f1 = 2 * tp / (2 * tp + fp + fn).clamp(min=1)
    m = dict(iou=iou.mean().item() * 100, f1=f1.mean().item() * 100, precision=prec.mean().item() * 100,
             recall=rec.mean().item() * 100, micro_f1=(2 * tp.sum() / (2 * tp.sum() + fp.sum() + fn.sum())).item() * 100)
    for k, h in enumerate(HANDS):
        sel = hand_idx == k
        if sel.any():
            m[f"iou_{h}"] = iou[sel].mean().item() * 100
    return m


@torch.no_grad()
def evaluate_binary(model, dl, device):
    model.eval()
    scores, labels, keys, loss_sum, n = [], [], [], 0.0, 0
    for b in dl:
        x, y = b["image"].to(device, non_blocking=True), contact_label(b["target"].to(device))
        with autocast():
            logits = model(x)
        loss_sum += bce(logits, y).item() * x.size(0); n += x.size(0)
        scores.append(torch.sigmoid(logits.float())[:, 0].cpu()); labels.append(y[:, 0].bool().cpu()); keys += list(b["key"])
    s, y = torch.cat(scores), torch.cat(labels)
    out = {"val_loss": loss_sum / max(1, n), "val_hands": n, "val_contact": int(y.sum()), "val_no_contact": int((~y).sum()),
           "majority_acc": 100 * max(y.double().mean().item(), 1 - y.double().mean().item())}
    out.update(binary_metrics(s, y))
    return out, {"keys": np.array(keys), "probs": (s * 255).round().to(torch.uint8).numpy()}


def contact_label(target):
    """[B, V] vertex target -> [B, 1] hand-level contact label."""
    return (target.sum(-1, keepdim=True) > 0).float()


@torch.no_grad()
def evaluate(model, dl, device, prior=None):
    model.eval()
    acc = {t: [] for t in THRESHOLDS}
    prior_acc, hands, pos, scores, loss_sum, n = [], [], [], [], 0.0, 0
    keys, probs_out = [], []
    for b in dl:
        x, y, side = b["image"].to(device, non_blocking=True), b["target"].to(device), b["side"].to(device)
        with autocast():
            logits = model(x)
        loss_sum += bce(logits, y).item() * x.size(0); n += x.size(0)
        ps, ys = torch.sigmoid(logits.float()), y.bool()
        hands.append(side.cpu()); pos.append(ys.any(-1).cpu()); scores.append(ps.amax(-1).cpu())
        for t in THRESHOLDS:
            acc[t].append(torch.stack(vertex_stats(ps > t, ys)).cpu())
        if prior is not None:
            prior_acc.append(torch.stack(vertex_stats(prior[side], ys)).cpu())
        keys += list(b["key"])
        probs_out.append((ps * 255).round().to(torch.uint8).cpu())
    hand_idx, pos = torch.cat(hands), torch.cat(pos)
    out = {"val_loss": loss_sum / max(1, n), "val_hands": n, "val_contact": int(pos.sum()), "val_no_contact": int((~pos).sum())}
    for t in THRESHOLDS:  # the positive-only metrics (iou, f1, ...) are over contact samples, as before
        tp, fp, fn = torch.cat(acc[t], 1)
        s = summarize(tp[pos], fp[pos], fn[pos], hand_idx[pos])
        if t == 0.5:
            out.update(s)
            out.update(summarize_all(tp, fp, fn, pos, torch.cat(scores)))
        out[f"iou@{t}"] = s["iou"]
    if prior is not None:
        tp, fp, fn = torch.cat(prior_acc, 1)
        out["prior_iou"] = summarize(tp[pos], fp[pos], fn[pos], hand_idx[pos])["iou"]
        out["prior_iou_all"] = summarize_all(tp, fp, fn, pos)["iou_all"]
    return out, {"keys": np.array(keys), "probs": torch.cat(probs_out).numpy()}


def train_prior(ds: HandCrops, device):
    """Constant predictor: per hand, vertices touched in more than half of the training contact intervals."""
    freq = torch.zeros(2, NUM_VERTICES)
    count = torch.zeros(2)
    for r, v, p in zip(ds.seg.itertuples(), ds.verts, ds.pos):
        if not p:
            continue
        k = HANDS.index(r.hand)
        freq[k, v] += 1; count[k] += 1
    return (freq / count[:, None].clamp(min=1) > 0.5).to(device)


def main():
    args = parse_args()
    binary = args.task == "binary"
    if binary and args.no_contact != "on":
        raise SystemExit("--task binary needs --no_contact on")
    if args.init == "motorsense" and not args.ckpt:
        raise SystemExit("--init motorsense needs --ckpt")
    random.seed(args.seed); np.random.seed(args.seed); torch.manual_seed(args.seed)
    out = Path(args.out_root) / args.run_name
    out.mkdir(parents=True, exist_ok=True)
    json.dump(vars(args), open(out / "args.json", "w"), indent=1)
    device = torch.device("cuda")
    torch.backends.cudnn.benchmark = True

    root = Path(args.data_root) / "recordings"
    negatives = args.no_contact == "on"
    common = dict(image_size=args.image_size, expand=args.expand, num_frames=args.num_frames, negatives=negatives)
    train_ds = HandCrops(args.segments, root, "train", args.samples_per_epoch, augment=not args.no_aug,
                         neg_frac=args.neg_frac, **common)
    val_ds = HandCrops(args.segments, root, "val", **common)
    if args.max_val:
        val_ds.items = val_ds.items[:args.max_val]
    train_eval_dl = None
    if args.train_eval_n:
        train_eval_ds = HandCrops(args.segments, root, "train", fixed=True, **common)
        idx = np.linspace(0, len(train_eval_ds.items) - 1, min(args.train_eval_n, len(train_eval_ds.items)))
        train_eval_ds.items = [train_eval_ds.items[int(i)] for i in idx.round()]
    kw = dict(num_workers=args.num_workers, pin_memory=True, persistent_workers=args.num_workers > 0)
    train_dl = DataLoader(train_ds, args.batch_size, shuffle=True, drop_last=True, **kw)
    # evaluation loaders: workers live only during evaluation
    ekw = dict(num_workers=args.num_workers, pin_memory=True, persistent_workers=False)
    val_dl = DataLoader(val_ds, args.batch_size * 2, shuffle=False, **ekw)
    if args.train_eval_n:
        train_eval_dl = DataLoader(train_eval_ds, args.batch_size * 2, shuffle=False, **ekw)
    print(f"[data] {train_ds.summary()} ({train_ds.seg.recording.nunique()} recordings, {len(train_ds)} "
          f"hand crops/epoch) | {val_ds.summary()} ({val_ds.seg.recording.nunique()} recordings)", flush=True)

    model = ContactNet(args.init, args.ckpt, args.head_hidden, args.dropout, args.num_frames,
                       n_out=1 if binary else NUM_VERTICES).to(device)
    if args.freeze_backbone:
        model.backbone.requires_grad_(False)
        groups = [{"params": list(model.head.parameters()), "lr": args.lr_head}]
    else:
        groups = [{"params": list(model.backbone.parameters()), "lr": args.lr_backbone},
                  {"params": list(model.head.parameters()), "lr": args.lr_head}]
    opt = torch.optim.AdamW(groups, weight_decay=args.weight_decay)
    scaler = torch.amp.GradScaler("cuda", enabled=AMP == "fp16")
    for g in opt.param_groups:
        g["base_lr"] = g["lr"]
    steps_per_epoch = len(train_dl) if not args.max_steps else min(args.max_steps, len(train_dl))
    total, warm = args.epochs * steps_per_epoch, int(args.warmup_epochs * steps_per_epoch)

    def set_lr(step):
        # linear warm-up, then cosine decay to 1% of the base learning rate
        f = (step + 1) / max(1, warm) if step < warm else \
            0.01 + 0.99 * 0.5 * (1 + math.cos(math.pi * (step - warm) / max(1, total - warm)))
        for g in opt.param_groups:
            g["lr"] = g["base_lr"] * f

    prior = train_prior(train_ds, device)
    best, step, start_epoch = -1.0, 0, 0
    if args.save_ckpt and (out / "last.pt").exists():  # resume after scavenger preemption / requeue
        ck = torch.load(out / "last.pt", map_location="cpu", weights_only=False)
        model.load_state_dict(ck["model"]); opt.load_state_dict(ck["optimizer"])
        best, step, start_epoch = ck["best"], ck["step"], ck["epoch"] + 1
        random.setstate(ck["py_rng"]); torch.set_rng_state(ck["torch_rng"])
        print(f"[resume] from epoch {ck['epoch']} (best IoU {best:.2f})", flush=True)
    log = open(out / "log.jsonl", "a" if start_epoch else "w")
    for epoch in range(start_epoch, args.epochs):
        model.train()
        if args.freeze_backbone:  # MLP probe: backbone frozen, batch norm in eval mode
            model.backbone.eval()
        t0, run_loss, run_stats = time.time(), 0.0, []
        for i, b in enumerate(train_dl):
            if i >= steps_per_epoch:
                break
            set_lr(step)
            x, y = b["image"].to(device, non_blocking=True), b["target"].to(device)
            if binary:
                y = contact_label(y)
            with autocast():
                logits = model(x)
                loss = bce(logits, y)
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(opt)
            scaler.update()
            run_loss += loss.item(); step += 1
            with torch.no_grad():  # running IoU (binary: accuracy) on the augmented training batches, threshold 0.5
                yb = y.bool(); keep = yb.any(-1) if not binary else torch.ones_like(yb[:, 0])
                run_stats.append(torch.stack(vertex_stats(logits.float()[keep] > 0, yb[keep])).cpu())
            if i % 50 == 0:
                print(f"ep {epoch} it {i}/{steps_per_epoch} loss {loss.item():.4f}", flush=True)
        m, preds = evaluate_binary(model, val_dl, device) if binary else evaluate(model, val_dl, device, prior)
        tp, fp, fn = torch.cat(run_stats, 1).double()
        rec = dict(epoch=epoch, train_loss=run_loss / max(1, steps_per_epoch), sec=round(time.time() - t0))
        if binary:  # per-sample correctness: one "vertex", so tp + fp + fn = 0 means a correct no-contact call
            rec["train_acc_aug"] = ((fp + fn) == 0).double().mean().item() * 100
        else:
            rec["train_iou_aug"] = (tp / (tp + fp + fn).clamp(min=1)).mean().item() * 100
        if train_eval_dl is not None and binary:
            te, _ = evaluate_binary(model, train_eval_dl, device)
            rec.update(train_eval_loss=te["val_loss"], train_auroc=te["auroc"], train_acc=te["acc"])
        elif train_eval_dl is not None:
            te, _ = evaluate(model, train_eval_dl, device)
            rec.update(train_eval_loss=te["val_loss"], train_iou=te["iou"], train_iou_left=te.get("iou_left"),
                       train_iou_right=te.get("iou_right"), train_iou_all=te["iou_all"])
        rec.update(m)
        log.write(json.dumps(rec) + "\n"); log.flush()
        print(json.dumps(rec), flush=True)
        score = m["auroc"] if binary else m["iou_all"] if m["val_no_contact"] else m["iou"]
        if score > best:
            best = score
            json.dump(rec, open(out / "best.json", "w"), indent=1)
            if args.save_preds:
                np.savez_compressed(out / "best_preds.npz", **preds)
            if args.save_ckpt:
                torch.save({"model": model.state_dict(), "args": vars(args), "epoch": epoch, "metrics": m},
                           out / "best.pt")
        if not args.save_ckpt:
            continue
        tmp = out / "last.pt.tmp"
        torch.save({"model": model.state_dict(), "optimizer": opt.state_dict(), "epoch": epoch, "step": step,
                    "best": best, "py_rng": random.getstate(), "torch_rng": torch.get_rng_state()}, tmp)
        os.replace(tmp, out / "last.pt")
    print(f"[done] best {'AUROC' if binary else 'vertex IoU' + ('_all' if args.no_contact == 'on' else '')} {best:.2f}", flush=True)


if __name__ == "__main__":
    main()
