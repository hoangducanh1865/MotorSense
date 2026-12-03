#!/usr/bin/env bash
# The fine-tuning runs behind the MotorSense rows of docs/FINETUNING.md (same as scripts/reproduce_finetuning.sh),
# with Colab paths. Results (args.json, log.jsonl, best.json) go to Drive; --save_ckpt keeps last.pt there too,
# so a run resumes after a Colab disconnect when the same command is run again.
#
# Usage: bash colab/run_motorsense.sh <group> [extra args passed to every run]
#   group: actions | actions_e2e | actions_frozen | contact | contact_s0 | smoke
# Expected (paper / docs, best val epoch):
#   actions  e2e    : K400-MAE 42.22 | MotorSense 47.51   (action top-1)
#   actions  frozen : K400-MAE 16.86 | MotorSense 34.89
#   contact  iou_all: scratch 23.43 | ImageNet 59.80 | MotorSense 64.76 (mean of seeds 0,1,2)
set -euo pipefail
# Paths default to the Colab/Drive layout; override with env vars elsewhere (VM without our Drive, Kaggle):
#   CODE (repo checkout), DATA (staged dataset root), CK (checkpoint dir), OUT (runs dir).
#   MS_AMP=fp16 for GPUs without bf16 (T4, P100).
cd "${CODE:-/content/drive/MyDrive/it/fpt/work/code/MotorSense}"
DATA=${DATA:-/content/data/motorsense}
CK=${CK:-/content/drive/MyDrive/it/fpt/work/data/motorsense/checkpoints}
OUT=${OUT:-/content/drive/MyDrive/it/fpt/work/data/motorsense/runs}
MS_HIERA=$CK/motorsense_hiera_b16_ep150.pt
MS_RN50=$CK/motorsense_resnet50_f3_ep140.pt
NW=${NUM_WORKERS:-$(( $(nproc) > 8 ? 8 : $(nproc) ))}
group=${1:?group}; shift || true

act()  { python finetune/action/train.py --data_root "$DATA" --out_root "$OUT/action" --num_workers "$NW" --save_ckpt "$@"; }
cont() { python finetune/contact/train_contact.py --data_root "$DATA" --out_root "$OUT/contact" --num_workers "$NW" --save_ckpt "$@"; }

case $group in
  actions_e2e)
    act --init k400_mae --run_name v_k400mae "$@"
    act --init motorsense --ckpt $MS_HIERA --run_name v_ms "$@" ;;
  actions_frozen)
    act --init k400_mae --freeze_backbone --run_name vfz_k400mae "$@"
    act --init motorsense --ckpt $MS_HIERA --freeze_backbone --run_name vfz_ms "$@" ;;
  actions)
    bash "$0" actions_frozen "$@"; bash "$0" actions_e2e "$@" ;;
  contact_s0)
    cont --init motorsense --ckpt $MS_RN50 --seed 0 --run_name ms_s0 "$@"
    cont --init imagenet --seed 0 --run_name imnet_s0 "$@"
    cont --init scratch --seed 0 --run_name scr_s0 "$@" ;;
  contact)
    for s in 0 1 2; do
      cont --init motorsense --ckpt $MS_RN50 --seed $s --run_name ms_s$s "$@"
      cont --init imagenet --seed $s --run_name imnet_s$s "$@"
      cont --init scratch --seed $s --run_name scr_s$s "$@"
    done ;;
  smoke)  # a few steps of each script on the GPU, results under runs/smoke
    OUT=$OUT/smoke
    act --init motorsense --ckpt $MS_HIERA --run_name smoke_action --epochs 1 --max_steps 5 --max_val 32 "$@"
    cont --init motorsense --ckpt $MS_RN50 --run_name smoke_contact --epochs 1 --max_steps 5 --max_val 64 "$@" ;;
  *) echo "unknown group $group" >&2; exit 2 ;;
esac
