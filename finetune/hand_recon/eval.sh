#!/usr/bin/env bash
# Evaluate a fine-tuned run on EgoForce's evaluation split (ARCTIC val, H2O test cam4, HOT3D val).
#   bash finetune/hand_recon/eval.sh h2o motorsense [last|epoch=NN-step=MMMM]
set -euo pipefail
DS=${1:?arctic|h2o|hot3d}; INIT=${2:-motorsense}; CK=${3:-last}
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
export EGOFORCE_CODE=${EGOFORCE_CODE:-$HERE/third_party/EgoForce_code}
export EGOFORCE_DATA=${EGOFORCE_DATA:-$HERE/third_party/EgoForce}
export COMET_API_KEY=${COMET_API_KEY:-disabled} COMET_WORKSPACE=${COMET_WORKSPACE:-disabled}
EXP=hands_${DS}_${INIT}
cd "$HERE/third_party/arctic"
python scripts_method/evaluate_hands.py --method arctic_sf_hands --setup p2 --ego_dataset "$DS" --backbone_init scratch \
    --exp_key "${EXP}_eval" --mute --no_vis --load_ckpt "logs/$EXP/checkpoints/$CK.ckpt"
