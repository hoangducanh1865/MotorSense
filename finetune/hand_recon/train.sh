#!/usr/bin/env bash
# Fine-tune hand-only ArcticNet-SF from an ImageNet or MotorSense ResNet-50 on one dataset.
#   bash finetune/hand_recon/train.sh h2o motorsense [extra train.py args]
#   bash finetune/hand_recon/train.sh h2o imagenet
# Global batch 64 (ARCTIC's), split over GPUS. Multi-GPU: GPUS=4 bash finetune/hand_recon/train.sh arctic motorsense
# (Lightning starts one process per GPU; under Slurm, launch with srun --ntasks-per-node=4 instead).
set -euo pipefail
DS=${1:?arctic|h2o|hot3d}; INIT=${2:-motorsense}; shift 2 || true
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO="$(cd "$HERE/../.." && pwd)"
CKPT=${CKPT:-$REPO/checkpoints/motorsense_resnet50_f3_ep140.pt}
GPUS=${GPUS:-1}
export EGOFORCE_CODE=${EGOFORCE_CODE:-$HERE/third_party/EgoForce_code}
export EGOFORCE_DATA=${EGOFORCE_DATA:-$HERE/third_party/EgoForce}
export COMET_API_KEY=${COMET_API_KEY:-disabled} COMET_WORKSPACE=${COMET_WORKSPACE:-disabled}
EXTRA=()
[ "$INIT" = motorsense ] && EXTRA+=(--backbone_ckpt "$CKPT")
cd "$HERE/third_party/arctic"
python scripts_method/train.py --method arctic_sf_hands --setup p2 --ego_dataset "$DS" --backbone_init "$INIT" \
    --gpus "$GPUS" --batch_size $((64 / GPUS)) --exp_key "hands_${DS}_${INIT}" --mute --no_vis "${EXTRA[@]}" "$@"
