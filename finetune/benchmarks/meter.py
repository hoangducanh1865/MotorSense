# metrics/epic_kitchens.py
from __future__ import annotations

from typing import Dict
import torch
import torch.distributed as dist


def _topk_correct(logits: torch.Tensor, target: torch.Tensor, k: int) -> torch.Tensor:
    # logits: [B,C], target: [B]
    k = min(int(k), int(logits.size(1)))
    _, pred = logits.topk(k, dim=1, largest=True, sorted=True)  # [B,k]
    correct = pred.eq(target.view(-1, 1).expand_as(pred))        # [B,k]
    return correct.any(dim=1).to(torch.float32)                  # [B]


class EPICKitchensMeter:
    """
    Computes:
      - verb_top1, verb_top5
      - noun_top1, noun_top5
      - action_top1: (verb correct @1) AND (noun correct @1)
      - avg_loss (weighted by batch size)
    DDP: sums reduced across ranks.
    """

    def __init__(self, distributed: bool):
        self.distributed = bool(distributed)
        self.reset()

    def reset(self):
        self.loss_sum = 0.0
        self.count = 0

        self.verb_top1_sum = 0.0
        self.verb_top5_sum = 0.0
        self.noun_top1_sum = 0.0
        self.noun_top5_sum = 0.0
        self.action_top1_sum = 0.0

    @torch.no_grad()
    def update(self, loss: torch.Tensor, outputs: Dict[str, torch.Tensor], targets: Dict[str, torch.Tensor]):
        verb_logits = outputs["verb"]
        noun_logits = outputs["noun"]
        verb_t = targets["verb"].long().view(-1)
        noun_t = targets["noun"].long().view(-1)

        B = int(verb_t.numel())
        if B == 0:
            return

        # correctness
        v1 = _topk_correct(verb_logits, verb_t, k=1)
        v5 = _topk_correct(verb_logits, verb_t, k=5)
        n1 = _topk_correct(noun_logits, noun_t, k=1)
        n5 = _topk_correct(noun_logits, noun_t, k=5)
        a1 = (v1 * n1)  # both correct

        self.loss_sum += float(loss.item()) * B
        self.count += B

        self.verb_top1_sum += float(v1.sum().item())
        self.verb_top5_sum += float(v5.sum().item())
        self.noun_top1_sum += float(n1.sum().item())
        self.noun_top5_sum += float(n5.sum().item())
        self.action_top1_sum += float(a1.sum().item())

    def _reduce_ddp(self):
        if not self.distributed:
            return
        device = torch.device("cuda") if torch.cuda.is_available() else torch.device("cpu")
        t = torch.tensor(
            [
                self.loss_sum,
                self.count,
                self.verb_top1_sum,
                self.verb_top5_sum,
                self.noun_top1_sum,
                self.noun_top5_sum,
                self.action_top1_sum,
            ],
            dtype=torch.float64,
            device=device,
        )
        dist.all_reduce(t, op=dist.ReduceOp.SUM)
        (
            self.loss_sum,
            self.count,
            self.verb_top1_sum,
            self.verb_top5_sum,
            self.noun_top1_sum,
            self.noun_top5_sum,
            self.action_top1_sum,
        ) = t.tolist()
        self.count = int(self.count)

    def compute(self) -> Dict[str, float]:
        self._reduce_ddp()
        denom = max(self.count, 1)
        return {
            "loss": self.loss_sum / denom,
            "verb_top1": self.verb_top1_sum / denom,
            "verb_top5": self.verb_top5_sum / denom,
            "noun_top1": self.noun_top1_sum / denom,
            "noun_top5": self.noun_top5_sum / denom,
            "action_top1": self.action_top1_sum / denom,
            "count": float(self.count),
        }
