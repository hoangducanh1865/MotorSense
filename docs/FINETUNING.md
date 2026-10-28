# Fine-tuning and evaluation

All downstream tasks use only the pretrained **video backbone** (`video_tower.backbone.*` of a checkpoint). Every
script has the paper's settings as defaults, takes `--ckpt` for the MotorSense initialisation, and has the
baselines built in. No fine-tuned weights are saved unless `--save_ckpt` is passed; results go to
`<out>/<run>/{args.json, log.jsonl, best.json}`. `--max_steps` / `--max_val` shorten a run for debugging.

| Task | Script | Backbone | Data |
|---|---|---|---|
| MotorSense action recognition | `finetune/action/train.py` | Hiera-B | MotorSense actions |
| MotorSense hand contact | `finetune/contact/train_contact.py` | ResNet-50 | MotorSense contacts |
| EPIC-KITCHENS-100, Something-Something v2, Ego-Exo4D keystep | `finetune/benchmarks/run.py` | Hiera-B | public datasets |

## MotorSense action recognition

Verb and noun classification of trimmed segments (`annotations/actions`). A window of 1.5–3.5 s is placed in the
segment (random in training, centred in validation) and 16 frames are taken across it. Hiera-B features are
mean-pooled over space and time and fed to linear verb and noun heads. Selection metric: action top-1 (verb and
noun both correct).

```bash
# MotorSense init, end-to-end
python finetune/action/train.py --init motorsense --ckpt checkpoints/motorsense_hiera_b16_ep150.pt --run_name v_ms
# frozen encoder + linear heads (parameter-free BatchNorm on the features)
python finetune/action/train.py --init motorsense --ckpt checkpoints/motorsense_hiera_b16_ep150.pt --freeze_backbone --run_name vfz_ms
# baselines: --init k400_mae (MAE on Kinetics-400, the start of MotorSense pretraining), k400_ft, scratch
python finetune/action/train.py --init k400_mae --run_name v_k400mae
```

Recipe: 30 epochs, batch 8, AdamW (backbone 2e-4 with layer-wise decay 0.8, heads 1e-3, weight decay 0.05),
2 warm-up epochs then cosine to 1%, label smoothing 0.2, drop path 0.1, head dropout 0.5, bf16, one GPU with 24 GB.
Training augmentation: one RandomResizedCrop (scale 0.4–1) and colour jitter per clip; no horizontal flip.

## MotorSense hand contact

For one hand, predict which of the 6,173 vertices of the reference hand are in contact (`annotations/contacts`).
A sample is three crops of the same hand from one interval (random frames in training; 1/4, 1/2 and 3/4 of the
interval in validation), each a square around the hand box that excludes the other hand. Left hands are mirrored so
the model only sees right hands. The ResNet-50 features of the three crops are concatenated and an MLP predicts the
vertex logits (per-vertex BCE). No-contact intervals are samples with an all-zero target.

```bash
python finetune/contact/train_contact.py --init motorsense --ckpt checkpoints/motorsense_resnet50_f3_ep140.pt --run_name ms_s0
python finetune/contact/train_contact.py --init imagenet --run_name imnet_s0   # also: --init scratch
python finetune/contact/train_contact.py ... --task binary                     # hand-level contact / no contact
```

Recipe: 20 epochs of 20,000 samples, batch 64, AdamW (backbone 1e-5, head 3e-4, weight decay 0.05), 1 warm-up epoch
then cosine to 1%, MLP 1024 hidden with dropout 0.2, HACO-style crop augmentation (scale, rotation, shift) and colour
jitter, bf16, one GPU. Selection metric: `iou_all`, the mean vertex IoU at threshold 0.5 over all samples, where a
no-contact sample scores 1 if no vertex is predicted and 0 otherwise. `log.jsonl` also reports contact-only IoU /
F1 and a constant-prior baseline (`prior_iou`).

## EPIC-KITCHENS-100, Something-Something v2, Ego-Exo4D keystep

Hiera-B with linear heads on its pooled features, fine-tuned end to end (`--mode e2e`) or with a frozen backbone
(`--mode frozen`). Without `--ckpt` the backbone is the Kinetics-400 MAE initialisation (baseline). Global batch 32
on any number of GPUs (gradient accumulation), AdamW (backbone 5e-5, heads 2e-4 e2e / 1e-3 frozen, weight decay
0.05), 1 warm-up epoch then cosine, drop path 0.1 (e2e), bf16. Epochs: EPIC 7, SSv2 4, Ego-Exo4D 12 (e2e) / 8
(frozen). 16 frames per clip; RandomResizedCrop + RandAugment in training, centre crop in validation.

```bash
# EPIC-KITCHENS-100: RGB frames as <frames>/P01_01/frame_0000000001.jpg, and the epic-kitchens-100-annotations repo
torchrun --nproc_per_node=4 finetune/benchmarks/run.py --dataset epic --mode e2e \
    --data_root <EPIC-KITCHENS>/frames --annotations <epic-kitchens-100-annotations> \
    --ckpt checkpoints/motorsense_hiera_b16_ep150.pt --out runs/bench/epic_e2e_ms

# Something-Something v2: frames as <frames>/<id>.webm/output_0001.jpg, and the label JSONs (something-something-v2-*.json)
torchrun --nproc_per_node=4 finetune/benchmarks/run.py --dataset ssv2 --mode frozen \
    --data_root <SSv2>/frames --annotations <SSv2>/annotations --ckpt ... --out runs/bench/ssv2_frozen_ms

# Ego-Exo4D keystep: ego Aria RGB stream; pre-extract the keystep segments at 8 fps first (CPU, parallelisable)
python finetune/benchmarks/extract_egoexo_frames.py --egoexo_root <Ego-Exo4D> --out <keystep_frames> --task 0 --ntasks 1
torchrun --nproc_per_node=4 finetune/benchmarks/run.py --dataset egoexo --mode e2e \
    --data_root <Ego-Exo4D> --frames_root <keystep_frames> --ckpt ... --out runs/bench/egoexo_e2e_ms
```

Selection metric: action top-1 for EPIC; top-1 for SSv2 and Ego-Exo4D keystep (single-label; the loaders copy the
label into both heads, so these are reported as `verb_top1`). A preempted run resumes from `<out>/resume.pt`.

## Reference results

Produced with this code and the released checkpoints (MotorSense rows) or the K400-MAE initialisation, best
validation epoch, top-1 %. Action and benchmark rows are single runs; contact is the mean of 3 seeds.

| Task | Metric | Mode | K400-MAE | MotorSense |
|---|---|---|---:|---:|
| MotorSense actions | action top-1 | end-to-end | 42.22 | 47.51 |
| MotorSense actions | action top-1 | frozen | 16.86 | 34.89 |
| EPIC-KITCHENS-100 | action top-1 | end-to-end | 40.06 | 42.68 |
| EPIC-KITCHENS-100 | action top-1 | frozen | 9.93 | 20.75 |
| Something-Something v2 | top-1 | end-to-end | 67.57 | 67.76 |
| Something-Something v2 | top-1 | frozen | 29.17 | 33.31 |
| Ego-Exo4D keystep | top-1 | end-to-end | 45.82 | 50.85 |
| Ego-Exo4D keystep | top-1 | frozen | 17.72 | 35.62 |

| Task | Metric | Scratch | ImageNet | MotorSense |
|---|---|---:|---:|---:|
| MotorSense hand contact (vertex) | `iou_all` | 23.43 | 59.80 | 64.76 |

The MotorSense pretraining saw the video and EMG (not the labels) of every MotorSense recording, including the
validation recordings of the action and contact tasks.
