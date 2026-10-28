#!/bin/bash
# Slurm example: ResNet-50 (3-frame) MotorSense pretraining on 2 GPUs (global batch 256 x 2 = 512).
#SBATCH --job-name=motorsense_pretrain_resnet50
#SBATCH --gres=gpu:2
#SBATCH --cpus-per-task=48
#SBATCH --mem=400G
#SBATCH --time=36:00:00
#SBATCH --output=logs/%x_%j.log
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-.}"
torchrun --standalone --nproc_per_node=2 -m motorsense.pretrain.train \
    --config configs/pretrain/resnet50_f3_emg_imu.yaml --resume
