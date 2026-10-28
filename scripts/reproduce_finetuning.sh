#!/bin/bash
# Every fine-tuning run behind the reference results in docs/FINETUNING.md, one after another. In practice, submit
# each line as its own job. Set the dataset paths below first.
set -euo pipefail
MS_HIERA=checkpoints/motorsense_hiera_b16_ep150.pt
MS_RN50=checkpoints/motorsense_resnet50_f3_ep140.pt
EPIC_FRAMES=${EPIC_FRAMES:?}; EPIC_ANN=${EPIC_ANN:?}
SSV2_FRAMES=${SSV2_FRAMES:?}; SSV2_ANN=${SSV2_ANN:?}
EGOEXO=${EGOEXO:?}; EGOEXO_FRAMES=${EGOEXO_FRAMES:?}
GPUS=${GPUS:-4}

# MotorSense actions (1 GPU each)
python finetune/action/train.py --init k400_mae --run_name v_k400mae
python finetune/action/train.py --init motorsense --ckpt $MS_HIERA --run_name v_ms
python finetune/action/train.py --init k400_mae --freeze_backbone --run_name vfz_k400mae
python finetune/action/train.py --init motorsense --ckpt $MS_HIERA --freeze_backbone --run_name vfz_ms

# MotorSense hand contact (1 GPU each, 3 seeds)
for s in 0 1 2; do
    python finetune/contact/train_contact.py --init scratch --seed $s --run_name scr_s$s
    python finetune/contact/train_contact.py --init imagenet --seed $s --run_name imnet_s$s
    python finetune/contact/train_contact.py --init motorsense --ckpt $MS_RN50 --seed $s --run_name ms_s$s
done

# Public benchmarks
for mode in e2e frozen; do
    for init in k400mae ms; do
        ck=(); [[ $init == ms ]] && ck=(--ckpt $MS_HIERA)
        torchrun --nproc_per_node=$GPUS finetune/benchmarks/run.py --dataset epic --mode $mode \
            --data_root $EPIC_FRAMES --annotations $EPIC_ANN "${ck[@]}" --out runs/bench/epic_${mode}_${init}
        torchrun --nproc_per_node=$GPUS finetune/benchmarks/run.py --dataset ssv2 --mode $mode \
            --data_root $SSV2_FRAMES --annotations $SSV2_ANN "${ck[@]}" --out runs/bench/ssv2_${mode}_${init}
        torchrun --nproc_per_node=$GPUS finetune/benchmarks/run.py --dataset egoexo --mode $mode \
            --data_root $EGOEXO --frames_root $EGOEXO_FRAMES "${ck[@]}" --out runs/bench/egoexo_${mode}_${init}
    done
done
