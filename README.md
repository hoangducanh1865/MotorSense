# MotorSense

**<PAPER TITLE>**
<AUTHORS> · NeurIPS 2026 · [Paper](<LINK>) · [Project page](<LINK>) · [Data](<LINK>)

MotorSense is a dataset of egocentric video paired with bimanual forearm surface EMG and IMU, and a recipe for
pretraining video encoders by aligning what the camera sees with what the forearm muscles do. This repository
contains the data loaders, the contrastive video↔EMG/IMU pretraining, the released checkpoints, and the fine-tuning
code for every downstream result in the paper.

* **Data:** 370 recordings, 70.4 hours of video with synchronised 8-channel EMG + 6-axis IMU on both forearms
  (Project Aria glasses and a head-mounted smartphone), with 5,209 annotated action segments and 4,700 per-hand
  contact intervals. See [docs/DATA.md](docs/DATA.md).
* **Pretraining:** Hiera-B or ResNet-50 video tower, temporal conv + BiLSTM EMG and IMU towers, symmetric InfoNCE
  between per-time-step tokens, no labels. See [docs/PRETRAINING.md](docs/PRETRAINING.md).
* **Downstream:** MotorSense action recognition and hand contact, EPIC-KITCHENS-100, Something-Something v2 and
  Ego-Exo4D keystep recognition. See [docs/FINETUNING.md](docs/FINETUNING.md).

## Installation

```bash
git clone https://github.com/edess442/MotorSense.git && cd MotorSense
conda create -n motorsense python=3.11 -y && conda activate motorsense
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu128   # or the build for your CUDA
pip install -r requirements.txt && pip install -e .
```

Hiera and torchvision download their Kinetics-400 / ImageNet weights on first use. Training uses bf16 autocast, so
an Ampere or newer GPU is expected.

## Data and checkpoints

```text
data/MotorSense/                         dataset release (docs/DATA.md)
checkpoints/motorsense_hiera_b16_ep150.pt     Hiera-B, for action recognition
checkpoints/motorsense_resnet50_f3_ep140.pt   ResNet-50, for hand contact
```

Download links: `<DATA LINK>`, `<CHECKPOINT LINK>`. Details in [docs/CHECKPOINTS.md](docs/CHECKPOINTS.md).

## Quick start

```bash
# Pretraining (4 GPUs for Hiera-B, 2 for ResNet-50; keep the global batch when changing the GPU count)
torchrun --nproc_per_node=4 -m motorsense.pretrain.train --config configs/pretrain/hiera_b16_emg_imu.yaml

# MotorSense action recognition from the released checkpoint, and the K400-MAE baseline
python finetune/action/train.py --init motorsense --ckpt checkpoints/motorsense_hiera_b16_ep150.pt --run_name v_ms
python finetune/action/train.py --init k400_mae --run_name v_k400mae

# MotorSense hand contact
python finetune/contact/train_contact.py --init motorsense --ckpt checkpoints/motorsense_resnet50_f3_ep140.pt --run_name ms_s0

# EPIC-KITCHENS-100 (also --dataset ssv2 | egoexo; --mode e2e | frozen)
torchrun --nproc_per_node=4 finetune/benchmarks/run.py --dataset epic --mode frozen \
    --data_root <EPIC frames> --annotations <epic-kitchens-100-annotations> \
    --ckpt checkpoints/motorsense_hiera_b16_ep150.pt --out runs/bench/epic_frozen_ms
```

`scripts/reproduce_finetuning.sh` lists every run behind the reference results in
[docs/FINETUNING.md](docs/FINETUNING.md); `scripts/*.sbatch` are Slurm examples for pretraining.

## Repository layout

```text
motorsense/
  pretrain/data.py             recordings, window sampling, EMG QA, same-recording batch sampler
  pretrain/models.py           Hiera-B / ResNet-50 video towers, contrastive model
  pretrain/signal_temporal.py  EMG and IMU towers
  pretrain/train.py            DDP training loop
  video_transforms.py, utils.py
configs/pretrain/              the two pretraining configurations
finetune/action/               MotorSense verb/noun recognition (Hiera-B)
finetune/contact/              MotorSense per-vertex hand contact (ResNet-50) + reference hand mesh
finetune/benchmarks/           EPIC-KITCHENS-100, SSv2, Ego-Exo4D keystep (Hiera-B)
tools/                         checkpoint export
docs/                          data, pretraining, fine-tuning, checkpoints
```

## License

Code: see [LICENSE](LICENSE). Dataset: `<DATA LICENSE>`. The Hiera-B checkpoint is fine-tuned from Meta's Hiera MAE
Kinetics-400 weights (CC BY-NC 4.0), and the ResNet-50 checkpoint from torchvision's ImageNet weights; their terms
apply to the derived checkpoints.

## Citation

```bibtex
@inproceedings{motorsense2026,
  title     = {<PAPER TITLE>},
  author    = {<AUTHORS>},
  booktitle = {Advances in Neural Information Processing Systems (NeurIPS)},
  year      = {2026}
}
```

## Acknowledgements

The video backbones and fine-tuning recipes build on [Hiera](https://github.com/facebookresearch/hiera) and
torchvision; the EMG/IMU towers follow the temporal-conv + recurrent design of
[emg2pose](https://github.com/facebookresearch/emg2pose); the contact crops follow HACO.
