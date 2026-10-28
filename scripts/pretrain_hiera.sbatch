#!/bin/bash
# Slurm example: Hiera-B MotorSense pretraining on 4 GPUs (global batch 82 x 4 = 328). Adjust the partition/account
# lines for your cluster. Resubmitting resumes from checkpoint.dir/last.pt.
#SBATCH --job-name=motorsense_pretrain_hiera
#SBATCH --gres=gpu:4
#SBATCH --cpus-per-task=48
#SBATCH --mem=400G
#SBATCH --time=36:00:00
#SBATCH --output=logs/%x_%j.log
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-.}"
torchrun --standalone --nproc_per_node=4 -m motorsense.pretrain.train \
    --config configs/pretrain/hiera_b16_emg_imu.yaml --resume
