# Contrastive pretraining

MotorSense pretrains a video encoder by aligning short egocentric clips with the EMG and IMU of both forearms over
the same time span. No labels are used.

```text
video clip (T frames) ── video tower ──► T' tokens ─┐
                                                    ├─ InfoNCE (video ↔ EMG)
EMG, both arms, window + 1 s context ── EMG tower ──► T' tokens ─┘
                                                    ┌─ InfoNCE (video ↔ IMU)
IMU, both arms, window + 1 s context ── IMU tower ──► T' tokens ─┘
```

* **Video tower.** Hiera-B 16×224 initialised from MAE on Kinetics-400 (`hiera_b16_emg_imu.yaml`), or a frame-wise
  ResNet-50 initialised from ImageNet (`resnet50_f3_emg_imu.yaml`). There is no temporal pooling: Hiera keeps its 8
  temporal tokens (16 frames, tubelet 2), averaged over space only; ResNet-50 keeps one token per frame. Each token
  is linearly projected to 1024-d.
* **EMG and IMU towers** (`motorsense/pretrain/signal_temporal.py`), trained from scratch. Each is two strided 1-D
  convolutions from 500 Hz down to 50 Hz, residual depthwise temporal blocks, a 2-layer bidirectional LSTM over the
  window plus 1 s of context on each side, and a linear readout at the time of each video token, projected to
  1024-d. The EMG tower takes the 16 EMG channels of both arms, the IMU tower the 12 IMU channels.
* **Loss.** The tokens of a clip are L2-normalised and concatenated (so a clip is matched as a whole sequence,
  not a pooled vector) and compared with a fixed temperature τ = 0.01. The loss is the mean of the symmetric
  video↔EMG and video↔IMU InfoNCE losses over the global batch (features are all-gathered across GPUs).
* **Sampling.** Window lengths are drawn from 1–4.5 s (0.25 s grid), 16 or 3 frames spread over the window. Each
  global batch is filled from one recording with non-overlapping windows, topped up from further recordings drawn in
  proportion to their usable signal time. Windows are kept only if the EMG of at least one arm passes the timing,
  density and quality checks; a failing arm is zero-filled. One random crop per clip contains a visible hand when
  there is one, followed by colour jitter and RandAugment.

| | Hiera-B (`hiera_b16_emg_imu.yaml`) | ResNet-50 (`resnet50_f3_emg_imu.yaml`) |
|---|---|---|
| Frames per clip | 16 | 3 |
| Global batch | 328 (82 × 4 GPUs) | 512 (256 × 2 GPUs) |
| Steps per epoch | 157 | 101 |
| Epochs | 180 (3 warm-up, cosine) | 180 (3 warm-up, cosine) |
| LR: video backbone / video projection / EMG, IMU towers | 5e-5 / 3e-4 / 3e-4 | 5e-5 / 3e-4 / 3e-4 |
| Weight decay | 0.01 | 0.01 |
| Hardware used | 4 × H200 (141 GB), bf16 | 2 × H200, bf16 |
| Released checkpoint | epoch 150 | epoch 140 |

## Running

```bash
# 1. data at data/MotorSense (docs/DATA.md), or edit data.emg_root
# 2. Hiera-B, 4 GPUs
torchrun --nproc_per_node=4 -m motorsense.pretrain.train --config configs/pretrain/hiera_b16_emg_imu.yaml
# ResNet-50, 2 GPUs
torchrun --nproc_per_node=2 -m motorsense.pretrain.train --config configs/pretrain/resnet50_f3_emg_imu.yaml
# resume after preemption from checkpoint.dir/last.pt
torchrun --nproc_per_node=4 -m motorsense.pretrain.train --config configs/pretrain/hiera_b16_emg_imu.yaml --resume
```

`scripts/pretrain_hiera.sbatch` is a Slurm example. On the first run every recording's EMG/IMU is filtered,
standardised and QA-flagged once and cached under `cache/signals/` (memory-mapped afterwards; tens of GB for the full
dataset). The loader opens about 8 files per recording, so it raises the open-file soft limit itself.

**Batch size matters.** The contrastive batch is `data.batch_size × world size`. With fewer or smaller GPUs, lower
the per-GPU batch but keep the global batch (and `train_samples_per_epoch × world size`) as above. In our runs a
much smaller contrastive batch (24) gave no downstream gain over the Kinetics-400 initialisation.

Checkpoints go to `checkpoint.dir`: `epoch_XXXX.pt` every 5 epochs (weights only) and `last.pt` (with optimizer
state). There is no held-out validation by default (`val_recordings: []`). To monitor retrieval, list some
recordings in `data.val_recordings` and set `allow_no_val: false`: each epoch then reports the mean and median rank of
the true video↔EMG and video↔IMU pair within batches of held-out windows. `--max_steps N` stops each epoch after N
steps (debugging).

## Using a checkpoint

```python
import torch
from motorsense.pretrain.models import build_model
from motorsense.utils import load_config

cfg = load_config("configs/pretrain/hiera_b16_emg_imu.yaml")
model = build_model(cfg, emg_channels=16, imu_channels=12)
model.load_state_dict(torch.load("checkpoints/motorsense_hiera_b16_ep150.pt", weights_only=False)["model"])
model.eval()

video = torch.randn(1, 16, 3, 224, 224)               # [B, T, C, H, W], ImageNet-normalised
tokens = model.video_tower(video)                      # [B, 8, 1024] per-time-step embeddings
features = model.video_tower.temporal_features(video)  # [B, 8, 768] Hiera features before the projection
```

For downstream tasks only `video_tower.backbone.*` is used (a plain `hiera_base_16x224` or torchvision `resnet50`);
see [FINETUNING.md](FINETUNING.md).
