"""MotorSense contrastive pretraining: video <-> bilateral forearm EMG (and IMU).

Single GPU:
    python -m motorsense.pretrain.train --config configs/pretrain/hiera_b16_emg_imu.yaml
Multi-GPU (features are all-gathered, so the contrastive batch is batch_size x world_size):
    torchrun --nproc_per_node=4 -m motorsense.pretrain.train --config configs/pretrain/hiera_b16_emg_imu.yaml
Resume from checkpoint.dir/last.pt with --resume.
"""
from __future__ import annotations

import argparse
import math
import os
import sys
from contextlib import nullcontext
from pathlib import Path
from types import SimpleNamespace

from tqdm import tqdm

import torch
import torch.distributed as dist
import torch.nn.functional as F
from torch.distributed.nn.functional import all_gather

from .data import build_dataloaders
from .models import build_model
from ..utils import load_config, namespace_to_dict, set_seed


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", type=str, required=True)
    parser.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument(
        "--resume",
        nargs="?",
        const="auto",
        default=None,
        metavar="CHECKPOINT",
        help=(
            "Resume training from CHECKPOINT. With --resume or --resume auto, "
            "use checkpoint.dir/last.pt when it exists and otherwise start fresh."
        ),
    )
    parser.add_argument("--max_steps", type=int, default=0, help="debug: stop each epoch after this many steps")
    return parser.parse_args()


def print_if_main(*args, is_main: bool = True, **kwargs) -> None:
    if is_main:
        print(*args, **kwargs)


def init_distributed():
    if "RANK" not in os.environ:
        return False, 0, 0, 1
    dist.init_process_group(backend="nccl")
    rank = dist.get_rank()
    world_size = dist.get_world_size()
    local_rank = int(os.environ["LOCAL_RANK"])
    torch.cuda.set_device(local_rank)
    return True, rank, local_rank, world_size


def gather_with_grad(x):
    if not dist.is_available() or not dist.is_initialized():
        return x
    return torch.cat(all_gather(x), dim=0)


def mean_across_ranks(value: float, device: torch.device) -> float:
    if not dist.is_available() or not dist.is_initialized():
        return float(value)
    tensor = torch.tensor(float(value), device=device)
    dist.all_reduce(tensor, op=dist.ReduceOp.AVG)
    return float(tensor.detach().cpu())


def choose_amp_dtype(device: torch.device) -> torch.dtype | None:
    if device.type != "cuda":
        return None
    if torch.cuda.is_bf16_supported():
        return torch.bfloat16
    return torch.float16


def autocast_context(device: torch.device, amp_dtype: torch.dtype | None):
    if amp_dtype is None:
        return nullcontext()
    return torch.amp.autocast(device_type=device.type, dtype=amp_dtype)


def _cfg_get(cfg, name: str, default):
    return getattr(cfg, name, default)


def _objective_weights(train_cfg) -> tuple[float, float]:
    weights_cfg = _cfg_get(train_cfg, "objective_weights", SimpleNamespace())
    video_emg = float(_cfg_get(weights_cfg, "video_emg", 1.0))
    video_imu = float(_cfg_get(weights_cfg, "video_imu", 1.0))
    if video_emg < 0.0 or video_imu < 0.0:
        raise ValueError("train.objective_weights values must be non-negative")
    if video_emg + video_imu <= 0.0:
        raise ValueError("At least one train.objective_weights value must be positive")
    return video_emg, video_imu


def _group_cfg_get(train_cfg, group_name: str, key: str, default):
    groups_cfg = _cfg_get(train_cfg, "groups", None)
    if groups_cfg is not None:
        group_cfg = _cfg_get(groups_cfg, group_name, None)
        if group_cfg is not None and hasattr(group_cfg, key):
            return getattr(group_cfg, key)
    return _cfg_get(train_cfg, f"{group_name}_{key}", default)


def build_optimizer(model, train_cfg, is_main: bool):
    """AdamW with one parameter group per component; train.groups.<name> overrides lr / weight_decay /
    scheduler / warmup_epochs / min_lr for that group."""
    base_lr = float(_cfg_get(train_cfg, "lr", 1.0e-4))
    lr_backbone = float(_cfg_get(train_cfg, "lr_backbone", base_lr))
    lr_head = float(_cfg_get(train_cfg, "lr_head", base_lr))
    weight_decay = float(_cfg_get(train_cfg, "weight_decay", 0.0))
    default_scheduler = str(_cfg_get(train_cfg, "scheduler", "cosine")).lower()
    default_warmup_epochs = int(_cfg_get(train_cfg, "warmup_epochs", 0))
    default_min_lr = float(_cfg_get(train_cfg, "min_lr", 0.0))

    group_specs = [
        ("video_backbone", model.video_tower.backbone.parameters(), lr_backbone, weight_decay),
        ("video_projection", model.video_tower.proj.parameters(), lr_head, weight_decay),
        # The EMG and IMU towers are trained from scratch at the head learning rate.
        ("emg_tower", model.emg_tower.parameters(), float(_cfg_get(train_cfg, "emg_lr", lr_head)), weight_decay),
        ("logit_scale", [model.logit_scale], float(_cfg_get(train_cfg, "logit_scale_lr", lr_head)), 0.0),
    ]

    seen = set()
    param_groups = []

    def add_group(name, params, default_lr, default_wd):
        trainable = [p for p in params if p.requires_grad and id(p) not in seen]
        if not trainable:
            return
        seen.update(id(p) for p in trainable)
        lr = float(_group_cfg_get(train_cfg, name, "lr", default_lr))
        param_groups.append({
            "name": name,
            "params": trainable,
            "lr": lr,
            "initial_lr": lr,
            "weight_decay": float(_group_cfg_get(train_cfg, name, "weight_decay", default_wd)),
            "scheduler": str(_group_cfg_get(train_cfg, name, "scheduler", default_scheduler)).lower(),
            "warmup_epochs": int(_group_cfg_get(train_cfg, name, "warmup_epochs", default_warmup_epochs)),
            "min_lr": float(_group_cfg_get(train_cfg, name, "min_lr", default_min_lr)),
        })

    for spec in group_specs:
        add_group(*spec)
    # Remaining parameters (the IMU tower in separate_retrieval mode) use train.groups.other or the base lr.
    add_group("other", model.parameters(), base_lr, weight_decay)
    if not param_groups:
        raise ValueError("No trainable parameters found")

    print_if_main("[pretrain] optimizer parameter groups", is_main=is_main, flush=True)
    for group in param_groups:
        print_if_main(
            f"  {group['name']}: params={sum(p.numel() for p in group['params'])} "
            f"lr={group['lr']} weight_decay={group['weight_decay']} "
            f"scheduler={group['scheduler']} warmup_epochs={group['warmup_epochs']} min_lr={group['min_lr']}",
            is_main=is_main,
            flush=True,
        )
    return torch.optim.AdamW(param_groups)


class GroupWarmupLR(torch.optim.lr_scheduler._LRScheduler):
    """Per-group linear warmup (from min_lr) then cosine decay to min_lr, stepped once per epoch."""

    def __init__(self, optimizer: torch.optim.Optimizer, max_epochs: int, last_epoch: int = -1):
        self.max_epochs = int(max_epochs)
        super().__init__(optimizer, last_epoch=last_epoch)

    def get_lr(self):
        e = self.last_epoch
        if self.max_epochs <= 0:
            return self.base_lrs
        lrs = []
        for group, base_lr in zip(self.optimizer.param_groups, self.base_lrs):
            scheduler = str(group.get("scheduler", "cosine")).lower()
            if scheduler in {"none", "constant"}:
                lrs.append(base_lr)
                continue
            if scheduler != "cosine":
                raise ValueError(f"Unknown scheduler for group {group.get('name', '<unnamed>')}: {scheduler}")
            warmup_epochs = int(group.get("warmup_epochs", 0))
            min_lr = float(group.get("min_lr", 0.0))
            if warmup_epochs > 0 and e < warmup_epochs:
                lrs.append(min_lr + (base_lr - min_lr) * float(e + 1) / float(warmup_epochs))
                continue
            if self.max_epochs <= warmup_epochs:
                lrs.append(min_lr)
                continue
            t = float(e - warmup_epochs) / float(max(1, self.max_epochs - warmup_epochs))
            t = min(max(t, 0.0), 1.0)
            lrs.append(min_lr + (base_lr - min_lr) * 0.5 * (1.0 + math.cos(math.pi * t)))
        return lrs


def bidirectional_retrieval_loss(query, target, all_query, all_target, labels, logit_scale) -> torch.Tensor:
    """Symmetric InfoNCE of this rank's queries/targets against the gathered global batch."""
    query_loss = F.cross_entropy((query @ all_target.T * logit_scale).float(), labels)
    target_loss = F.cross_entropy((target @ all_query.T * logit_scale).float(), labels)
    return 0.5 * (query_loss + target_loss)


def batch_inputs(batch, device, separate: bool):
    video = batch["video"].to(device, non_blocking=True)
    emg = batch["emg_separate" if separate else "emg"].to(device, non_blocking=True)
    imu = batch["imu"].to(device, non_blocking=True) if separate else None
    return video, emg, imu


def train_one_epoch(dataloader, model, optimizer, device, amp_dtype, rank: int, is_main: bool,
                    separate: bool, objective_weights: tuple[float, float], max_steps: int = 0) -> dict[str, float]:
    loss_sums = {"loss": 0.0, "video_emg_loss": 0.0, "video_imu_loss": 0.0}
    example_count = 0
    model.train()
    steps = len(dataloader) if not max_steps else min(max_steps, len(dataloader))
    iterator = iter(dataloader)
    for _ in tqdm(range(steps), total=steps, file=sys.stdout, disable=not is_main):
        video, emg, imu = batch_inputs(next(iterator), device, separate)
        optimizer.zero_grad(set_to_none=True)
        with autocast_context(device, amp_dtype):
            out = model(video, emg, imu=imu)
            video_features = out["video_features"]
            all_video = gather_with_grad(video_features)
            labels = torch.arange(video_features.size(0), device=device) + rank * video_features.size(0)
            logit_scale = out["logit_scale"]
            video_emg_loss = bidirectional_retrieval_loss(
                video_features, out["emg_features"], all_video, gather_with_grad(out["emg_features"]),
                labels, logit_scale,
            )
            if separate:
                video_imu_loss = bidirectional_retrieval_loss(
                    video_features, out["imu_features"], all_video, gather_with_grad(out["imu_features"]),
                    labels, logit_scale,
                )
                w_emg, w_imu = objective_weights
                loss = (w_emg * video_emg_loss + w_imu * video_imu_loss) / (w_emg + w_imu)
            else:
                video_imu_loss = torch.zeros_like(video_emg_loss)
                loss = video_emg_loss
        loss.backward()
        optimizer.step()

        batch_size = int(video.shape[0])
        loss_sums["loss"] += float(loss.detach().cpu()) * batch_size
        loss_sums["video_emg_loss"] += float(video_emg_loss.detach().cpu()) * batch_size
        loss_sums["video_imu_loss"] += float(video_imu_loss.detach().cpu()) * batch_size
        example_count += batch_size
    return {key: value / max(example_count, 1) for key, value in loss_sums.items()}


def _ranks(logits: torch.Tensor) -> torch.Tensor:
    """1-based rank of the matching item (the diagonal) in each row."""
    order = torch.argsort(logits, descending=True)
    ground_truth = torch.arange(logits.size(0), device=logits.device).view(-1, 1)
    return torch.where(order == ground_truth)[1].float().cpu() + 1


@torch.inference_mode()
def evaluate(dataloader, model, device, amp_dtype, separate: bool, objective_weights: tuple[float, float]):
    """Validation retrieval within each batch of held-out windows (mean / median rank of the true pair)."""
    model.eval()
    loss_sums = {"loss": 0.0, "video_emg_loss": 0.0, "video_imu_loss": 0.0}
    ranks = {"video_to_emg": [], "emg_to_video": [], "video_to_imu": [], "imu_to_video": []}
    example_count = 0
    for batch in dataloader:
        video, emg, imu = batch_inputs(batch, device, separate)
        with autocast_context(device, amp_dtype):
            out = model(video, emg, imu=imu)
            logits = (out["video_features"] @ out["emg_features"].T * out["logit_scale"]).float()
            imu_logits = (out["video_features"] @ out["imu_features"].T * out["logit_scale"]).float() if separate else None
        labels = torch.arange(logits.size(0), device=device)
        video_emg_loss = 0.5 * (F.cross_entropy(logits, labels) + F.cross_entropy(logits.T, labels))
        ranks["video_to_emg"].append(_ranks(logits))
        ranks["emg_to_video"].append(_ranks(logits.T))
        if imu_logits is not None:
            video_imu_loss = 0.5 * (F.cross_entropy(imu_logits, labels) + F.cross_entropy(imu_logits.T, labels))
            w_emg, w_imu = objective_weights
            loss = (w_emg * video_emg_loss + w_imu * video_imu_loss) / (w_emg + w_imu)
            ranks["video_to_imu"].append(_ranks(imu_logits))
            ranks["imu_to_video"].append(_ranks(imu_logits.T))
        else:
            video_imu_loss = torch.zeros_like(video_emg_loss)
            loss = video_emg_loss
        batch_size = int(video.shape[0])
        loss_sums["loss"] += float(loss) * batch_size
        loss_sums["video_emg_loss"] += float(video_emg_loss) * batch_size
        loss_sums["video_imu_loss"] += float(video_imu_loss) * batch_size
        example_count += batch_size
    metrics = {key: value / max(example_count, 1) for key, value in loss_sums.items()}
    for name, values in ranks.items():
        if values:
            values = torch.cat(values)
            metrics[f"{name}_mean_rank"] = float(values.mean())
            metrics[f"{name}_median_rank"] = float(values.median())
    return metrics


def maybe_evaluate(dataloader, model, device, amp_dtype, distributed: bool, rank: int, separate: bool,
                   objective_weights: tuple[float, float]):
    if not distributed:
        return evaluate(dataloader, model, device, amp_dtype, separate, objective_weights)
    # Only rank 0 validates; the barriers keep the other ranks from starting the next DDP step meanwhile.
    dist.barrier()
    metrics = None
    if rank == 0:
        metrics = evaluate(dataloader, model.module, device, amp_dtype, separate, objective_weights)
    dist.barrier()
    return metrics


def save_checkpoint(path: Path, model, optimizer, epoch: int, cfg, metrics=None, best_metric=None,
                    include_optimizer: bool = True) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    raw_model = model.module if hasattr(model, "module") else model
    temporary_path = path.with_name(f".{path.name}.tmp")
    torch.save(
        {
            "epoch": epoch,
            "model": raw_model.state_dict(),
            "optimizer": optimizer.state_dict() if include_optimizer else None,
            "config": namespace_to_dict(cfg),
            "metrics": metrics,
            "best_metric": best_metric,
        },
        temporary_path,
    )
    os.replace(temporary_path, path)


def resolve_resume_path(resume_arg: str | None, ckpt_cfg) -> Path | None:
    if resume_arg is None:
        return None
    if resume_arg == "auto":
        path = Path(getattr(ckpt_cfg, "dir", "checkpoints")) / "last.pt"
        return path if path.is_file() else None
    path = Path(resume_arg).expanduser()
    if not path.is_file():
        raise FileNotFoundError(f"resume checkpoint does not exist: {path}")
    return path


def main() -> None:
    args = parse_args()
    cfg = load_config(args.config)
    ckpt_cfg = getattr(cfg, "checkpoint", None)

    distributed, rank, local_rank, world_size = init_distributed()
    set_seed(int(getattr(getattr(cfg, "experiment", object()), "seed", 0)) + rank)
    device = torch.device(f"cuda:{local_rank}" if distributed else args.device)
    is_main = rank == 0
    amp_dtype = choose_amp_dtype(device)
    if amp_dtype == torch.float16:
        raise RuntimeError("This trainer expects bf16 autocast (Ampere or newer GPUs) or fp32 on CPU")
    print_if_main(f"[pretrain] device {device}, world size {world_size}, AMP {amp_dtype}", is_main=is_main, flush=True)

    train_loader, val_loader, train_ds, val_ds = build_dataloaders(cfg)
    print_if_main(
        f"[pretrain] train recordings={len(train_ds.recording_states)} batches/epoch={len(train_loader)} "
        f"(global batch {int(cfg.data.batch_size) * world_size}); "
        f"val recordings={len(val_ds.recording_states) if val_ds is not None else 0}",
        is_main=is_main,
        flush=True,
    )

    objective_mode = str(_cfg_get(cfg.train, "objective_mode", "separate_retrieval")).lower()
    separate = objective_mode == "separate_retrieval"
    objective_weights = _objective_weights(cfg.train)
    batch = next(iter(train_loader))
    print_if_main(
        f"[pretrain] first batch: video {tuple(batch['video'].shape)} emg {tuple(batch['emg_separate'].shape)} "
        f"imu {tuple(batch['imu'].shape)} fused {tuple(batch['emg'].shape)}",
        is_main=is_main,
        flush=True,
    )
    if separate and (batch["emg_separate"].shape[1] == 0 or batch["imu"].shape[1] == 0):
        raise ValueError("separate_retrieval requires both EMG and IMU channels; enable data.include_imu")
    emg_channels = int(batch["emg_separate" if separate else "emg"].shape[1])
    imu_channels = int(batch["imu"].shape[1]) if separate else None
    model = build_model(cfg, emg_channels=emg_channels, imu_channels=imu_channels).to(device)
    optimizer = build_optimizer(model, cfg.train, is_main=is_main)
    scheduler = GroupWarmupLR(optimizer, max_epochs=int(_cfg_get(cfg.train, "epochs", 0)))
    if distributed:
        model = torch.nn.parallel.DistributedDataParallel(
            model, device_ids=[local_rank], output_device=local_rank, find_unused_parameters=True,
        )

    start_epoch = 1
    best_metric_value = None
    best_metric_name = str(getattr(ckpt_cfg, "best_metric", "video_to_emg_mean_rank"))
    best_metric_mode = str(getattr(ckpt_cfg, "best_metric_mode", "min")).lower()
    resume_path = resolve_resume_path(args.resume, ckpt_cfg)
    if resume_path is not None:
        checkpoint = torch.load(resume_path, map_location=device, weights_only=False)
        (model.module if distributed else model).load_state_dict(checkpoint["model"])
        if checkpoint.get("optimizer") is not None:
            optimizer.load_state_dict(checkpoint["optimizer"])
        start_epoch = int(checkpoint.get("epoch", 0)) + 1
        resumed = checkpoint.get("best_metric")
        if isinstance(resumed, dict) and resumed.get("name") == best_metric_name:
            best_metric_value = float(resumed["value"])
        print_if_main(f"[pretrain] resumed from {resume_path} at epoch {start_epoch}", is_main=is_main, flush=True)

    num_epochs = int(cfg.train.epochs)
    for epoch in range(start_epoch, num_epochs + 1):
        print_if_main(f"[pretrain] epoch {epoch}/{num_epochs}", is_main=is_main, flush=True)
        train_metrics = train_one_epoch(
            train_loader, model, optimizer, device, amp_dtype, rank=rank, is_main=is_main,
            separate=separate, objective_weights=objective_weights, max_steps=args.max_steps,
        )
        scheduler.step(epoch - 1)
        train_metrics = {key: mean_across_ranks(value, device) for key, value in train_metrics.items()}
        print_if_main(
            f"[pretrain] train loss {train_metrics['loss']:.4f} (video<->emg {train_metrics['video_emg_loss']:.4f}"
            + (f", video<->imu {train_metrics['video_imu_loss']:.4f}" if separate else "") + ")",
            is_main=is_main,
            flush=True,
        )
        val_metrics = None if val_loader is None else maybe_evaluate(
            val_loader, model, device, amp_dtype, distributed, rank, separate, objective_weights,
        )
        if val_metrics is not None:
            print_if_main("[pretrain] val " + " ".join(f"{k}={v:.4f}" for k, v in val_metrics.items()),
                          is_main=is_main, flush=True)

        if not is_main or ckpt_cfg is None:
            continue
        ckpt_dir = Path(getattr(ckpt_cfg, "dir", "checkpoints"))
        best_metric = None
        if bool(getattr(ckpt_cfg, "save_best", False)) and val_metrics is not None:
            current = float(val_metrics[best_metric_name])
            improved = best_metric_value is None or (
                current < best_metric_value if best_metric_mode == "min" else current > best_metric_value)
            if math.isfinite(current) and improved:
                best_metric_value = current
                save_checkpoint(ckpt_dir / "best.pt", model, optimizer, epoch, cfg, metrics=val_metrics,
                                best_metric={"name": best_metric_name, "mode": best_metric_mode, "value": current})
                print(f"[pretrain] saved best checkpoint: {best_metric_name}={current} at epoch {epoch}", flush=True)
        if best_metric_value is not None:
            best_metric = {"name": best_metric_name, "mode": best_metric_mode, "value": best_metric_value}
        save_every = int(getattr(ckpt_cfg, "save_every_epochs", 1))
        if save_every > 0 and epoch % save_every == 0:
            # epoch_XXXX.pt keeps the weights (and metrics) only when epoch_weights_only is set; last.pt always
            # carries the optimizer state for --resume.
            save_checkpoint(ckpt_dir / f"epoch_{epoch:04d}.pt", model, optimizer, epoch, cfg, metrics=val_metrics,
                            include_optimizer=not bool(getattr(ckpt_cfg, "epoch_weights_only", False)))
        if bool(getattr(ckpt_cfg, "save_last", True)):
            save_checkpoint(ckpt_dir / "last.pt", model, optimizer, epoch, cfg, metrics=val_metrics,
                            best_metric=best_metric)

    print_if_main("[pretrain] training complete", is_main=is_main, flush=True)
    if distributed:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
