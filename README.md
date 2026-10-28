<div align="center">

# MotorSense

**MotorSense: A Video-EMG Dataset of Motoric Representations for Action Understanding**

Eadom Dessalene<sup>1</sup>, Michael Maynord<sup>1</sup>, Amir-Hossein Shahidzadeh<sup>1</sup>, Botao He<sup>1</sup>, Yasamin Tabatabaee<sup>2</sup>, Ruoshi Liu<sup>1</sup>, Ruohan Gao<sup>1</sup>, Paul Pu Liang<sup>3</sup>, Yiannis Aloimonos<sup>1</sup>

<sup>1</sup>University of Maryland, College Park · <sup>2</sup>Carnegie Mellon University · <sup>3</sup>Massachusetts Institute of Technology

NeurIPS 2026

[Paper](<LINK>) · [Project page](<LINK>) · [Dataset 🤗](https://huggingface.co/datasets/edessa/motorsense) · [Checkpoints](#checkpoints)

</div>

<table>
<tr><td colspan="4" align="center"><b>Project Aria Gen 1</b></td></tr>
<tr><td width="25%"><img src="assets/clips/g1_cut_bread.gif" width="100%"></td><td width="25%"><img src="assets/clips/g1_cut_cucumber.gif" width="100%"></td><td width="25%"><img src="assets/clips/g1_open_can.gif" width="100%"></td><td width="25%"><img src="assets/clips/g1_wash_ladle.gif" width="100%"></td></tr>
<tr><td colspan="4" align="center"><b>Project Aria Gen 2</b></td></tr>
<tr><td width="25%"><img src="assets/clips/g2_mix_pasta.gif" width="100%"></td><td width="25%"><img src="assets/clips/g2_open_package.gif" width="100%"></td><td width="25%"><img src="assets/clips/g2_pour_mixture.gif" width="100%"></td><td width="25%"><img src="assets/clips/g2_remove_skin.gif" width="100%"></td></tr>
<tr><td colspan="4" align="center"><b>Head-mounted smartphone</b></td></tr>
<tr><td width="25%"><img src="assets/clips/sp_cut_pepper.gif" width="100%"></td><td width="25%"><img src="assets/clips/sp_mix_dough.gif" width="100%"></td><td width="25%"><img src="assets/clips/sp_close_container.gif" width="100%"></td><td width="25%"><img src="assets/clips/sp_rip_tape.gif" width="100%"></td></tr>
</table>
<p align="center"><sub>Egocentric video with the 8-channel surface EMG of the left and right forearm (channels 1–8 around the armband), on one shared clock; the EMG scrolls with the video and ends at the current frame.</sub></p>

MotorSense is a dataset of **egocentric video paired with bimanual forearm surface EMG and IMU**, and a recipe for
pretraining video encoders by aligning what the camera sees with what the forearm muscles do. This repository
contains the dataset download, the data loaders, the contrastive video↔EMG/IMU pretraining, the released
checkpoints, and the fine-tuning code for every downstream result in the paper.

* **Data:** 370 recordings, 70.4 hours of video with synchronised 8-channel EMG + 6-axis IMU on both forearms,
  5,209 annotated action segments and 4,700 per-hand contact intervals. [Details](#the-motorsense-dataset).
* **Pretraining:** Hiera-B or ResNet-50 video tower, temporal conv + BiLSTM EMG and IMU towers, symmetric InfoNCE
  between per-time-step tokens, no labels. See [docs/PRETRAINING.md](docs/PRETRAINING.md).
* **Downstream:** action recognition (MotorSense, EPIC-KITCHENS-100, Something-Something v2, Ego-Exo4D keystep),
  3D hand reconstruction (ARCTIC, H2O, HOT3D) and MotorSense hand contact. See [docs/FINETUNING.md](docs/FINETUNING.md).

## The MotorSense dataset

Participants wear an 8-channel EMG armband with a 6-axis IMU on each forearm while doing unscripted kitchen and
household activities, filmed by a head-mounted camera. Video and EMG share one clock, so every frame is matched to
the muscle activity of both arms.

<p align="center"><img src="assets/frames_mosaic.jpg" width="100%"></p>

| | |
|---|---|
| Recordings | **370** (18 Aria Gen 1, 19 Aria Gen 2, 333 smartphone) |
| Video | **70.4 h**, **5.97 M** JPEG frames |
| Signals per arm | 8-ch surface EMG, 3-axis accelerometer, 3-axis gyroscope, **500 Hz** |
| Action annotations | **5,209** verb/noun segments on 85 recordings, 57 verbs × 180 nouns, EPIC-KITCHENS-100 format |
| Contact annotations | **4,700** per-hand intervals on 57 recordings, touched vertices on a 6,173-vertex hand |
| Download size | **≈ 0.9 TB** (frames ≈ 840 GB, signals ≈ 70 GB; annotations + metadata a few MB) |

| Capture setup | Recordings | Hours | Frames | Frame rate | Resolution on disk |
|---|---:|---:|---:|---|---|
| Project Aria Gen 1 glasses (rectified) | 18 | 22.0 | 1.19 M | 15 fps | 704 × 704 |
| Project Aria Gen 2 glasses (rectified) | 19 | 10.0 | 0.63 M | 10 / 30 fps | 1280 × 960 / 1008 × 756 |
| Head-mounted smartphone (ultra-wide) | 333 | 38.4 | 4.15 M | 30 fps | 896 × 504 |
| **Total** | **370** | **70.4** | **5.97 M** | | |

<p align="center"><img src="assets/dataset_overview.png" width="100%"></p>

**Annotations.** Action segments carry a verb, a noun and the acting hand (left / right / both), with labels mapped
onto EPIC-KITCHENS-100 classes where one exists (3,584 train / 1,625 validation segments). Contact intervals mark,
per hand, which vertices of a reference hand touch an object, or that the hand touches nothing:

<p align="center"><img src="assets/contact_examples.png" width="100%"></p>

### Download

The dataset is hosted on the Hugging Face Hub at
[**edessa/motorsense**](https://huggingface.co/datasets/edessa/motorsense). Each recording's frames are one
uncompressed `frames.tar`; `scripts/download_motorsense.py` downloads, filters and unpacks them into the layout the
code expects (`data/MotorSense`), and also fetches the checkpoints into `checkpoints/`.

```bash
pip install -U huggingface_hub pandas
python scripts/download_motorsense.py --only metadata           # annotations + metadata (a few MB)
python scripts/download_motorsense.py --recordings S_144        # one recording to try things out
python scripts/download_motorsense.py --subset actions          # the 85 action-annotated recordings
python scripts/download_motorsense.py --subset contacts         # the 57 contact-annotated recordings
python scripts/download_motorsense.py --setup aria_gen1         # one capture setup
python scripts/download_motorsense.py                           # everything (≈ 0.9 TB) + checkpoints
python scripts/download_motorsense.py --only checkpoints        # just the two checkpoints
```

Interrupted downloads resume; recordings that are already unpacked are skipped. Without the script:

```bash
hf download edessa/motorsense --repo-type dataset --local-dir data/MotorSense --include "recordings/S_144/*"
tar -xf data/MotorSense/recordings/S_144/frames.tar -C data/MotorSense/recordings/S_144
```

### Layout

```text
data/MotorSense/
├── recordings/<recording>/        P01_2 … (Aria participants P01–P08), M_3 … (Aria Gen 2), S_042 … (smartphone)
│   ├── frames/frame_000000.jpg …  0-indexed, contiguous; frames/manifest.json = size and processing
│   ├── camera_poses.csv           per-frame time on the EMG clock (utc_timestamp_ns) + 6-DoF pose (Aria)
│   ├── hand_bboxes.csv            per-frame left / right hand boxes
│   └── left.csv, right.csv        unix_time_s, EMG1–8, Accel1–3, Gyro1–3 (500 Hz)
├── annotations/actions/           MotorSense_{train,validation,all}.csv, verb / noun classes, splits.json
├── annotations/contacts/          contact_segments.csv, split.json
└── metadata/recordings.csv        capture setup, frames, fps, duration, resolution of every recording
```

Every column is described in [docs/DATA.md](docs/DATA.md).

## Checkpoints

Both checkpoints are the video↔EMG/IMU contrastive pretraining on all 370 MotorSense recordings (video and
signals only, no labels). Each file holds the full model (video tower, EMG tower, IMU tower), the epoch and the
released config; the fine-tuning scripts use only the video backbone.

| | `motorsense_hiera_b16_ep150.pt` | `motorsense_resnet50_f3_ep140.pt` |
|---|---|---|
| Download | [🤗 link](https://huggingface.co/datasets/edessa/motorsense/resolve/main/checkpoints/motorsense_hiera_b16_ep150.pt) (216 MB) | [🤗 link](https://huggingface.co/datasets/edessa/motorsense/resolve/main/checkpoints/motorsense_resnet50_f3_ep140.pt) (113 MB) |
| Video backbone | Hiera-B 16×224, 50.8 M params | ResNet-50, frame-wise, 23.6 M params |
| Initialisation | Hiera MAE, Kinetics-400 | torchvision `IMAGENET1K_V2` |
| Video input | 16 frames, 224², over a 1–4.5 s window | 3 frames, 224², over a 1–4.5 s window |
| Video tokens | 8 temporal tokens (space-pooled) | 1 token per frame |
| Signal towers (included) | temporal conv + BiLSTM: EMG 1.34 M, IMU 1.14 M params; both arms | same |
| Projection / embedding | linear to 1024-d (video tower total 51.6 M) | linear to 1024-d (video tower total 25.7 M) |
| Objective | symmetric InfoNCE video↔EMG + video↔IMU, τ = 0.01 | same |
| Global contrastive batch | 328 (4 × H200) | 512 (2 × H200) |
| Epoch | 150 of 180 | 140 of 180 |
| Config | [`hiera_b16_emg_imu.yaml`](configs/pretrain/hiera_b16_emg_imu.yaml) | [`resnet50_f3_emg_imu.yaml`](configs/pretrain/resnet50_f3_emg_imu.yaml) |
| Use it for | action recognition (MotorSense, EPIC-KITCHENS-100, SSv2, Ego-Exo4D) | 3D hand reconstruction (ARCTIC, H2O, HOT3D), hand contact |

Reference results with these checkpoints vs. their starting weights (top-1 %, best validation epoch; full table and
recipes in [docs/FINETUNING.md](docs/FINETUNING.md)):

| Task | Metric | Start weights (e2e / frozen) | MotorSense (e2e / frozen) |
|---|---|---:|---:|
| MotorSense actions | action top-1 | 42.22 / 16.86 | **47.51 / 34.89** |
| EPIC-KITCHENS-100 | action top-1 | 40.06 / 9.93 | **42.68 / 20.75** |
| Something-Something v2 | top-1 | 67.57 / 29.17 | **67.76 / 33.31** |
| Ego-Exo4D keystep | top-1 | 45.82 / 17.72 | **50.85 / 35.62** |
| MotorSense hand contact | vertex IoU (`iou_all`) | 59.80 (ImageNet) | **64.76** |
| H2O 3D hands | MPJPE / A-MPJPE (mm ↓) | 24.28 / 51.20 (ImageNet) | **20.01 / 43.41** |

Loading a checkpoint and the state-dict layout: [docs/CHECKPOINTS.md](docs/CHECKPOINTS.md).

## Installation

```bash
git clone https://github.com/edess442/MotorSense.git && cd MotorSense
conda create -n motorsense python=3.11 -y && conda activate motorsense
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu128   # or the build for your CUDA
pip install -r requirements.txt && pip install -e .
```

Hiera and torchvision download their Kinetics-400 / ImageNet weights on first use. Training uses bf16 autocast, so
an Ampere or newer GPU is expected.

## Quick start

```bash
# Pretraining (4 GPUs for Hiera-B, 2 for ResNet-50; keep the global batch when changing the GPU count)
torchrun --nproc_per_node=4 -m motorsense.pretrain.train --config configs/pretrain/hiera_b16_emg_imu.yaml

# MotorSense action recognition from the released checkpoint, and the K400-MAE baseline
python finetune/action/train.py --init motorsense --ckpt checkpoints/motorsense_hiera_b16_ep150.pt --run_name v_ms
python finetune/action/train.py --init k400_mae --run_name v_k400mae

# MotorSense hand contact
python finetune/contact/train_contact.py --init motorsense --ckpt checkpoints/motorsense_resnet50_f3_ep140.pt --run_name ms_s0

# 3D hand reconstruction (hand-only ArcticNet-SF; also arctic | hot3d, and imagenet for the baseline)
bash finetune/hand_recon/setup.sh && python finetune/hand_recon/download_egoforce.py --datasets h2o
bash finetune/hand_recon/train.sh h2o motorsense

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
finetune/hand_recon/           3D hand reconstruction on ARCTIC / H2O / HOT3D (ResNet-50; patch on the ARCTIC code)
scripts/                       dataset download, Slurm examples, fine-tuning reproduction
tools/                         checkpoint export
docs/                          data, pretraining, fine-tuning, checkpoints
assets/                        README figures
```

## License

Code: see [LICENSE](LICENSE). `finetune/hand_recon/` patches the [ARCTIC](https://github.com/zc-alexfan/arctic) and
uses the [EgoForce](https://github.com/dfki-av/EgoForce) code, which `setup.sh` downloads under their own
(non-commercial) licences; MANO must be obtained separately. Dataset: `<DATA LICENSE>`. The Hiera-B checkpoint is fine-tuned from Meta's Hiera MAE
Kinetics-400 weights (CC BY-NC 4.0), and the ResNet-50 checkpoint from torchvision's ImageNet weights; their terms
apply to the derived checkpoints.

## Citation

```bibtex
@inproceedings{dessalene2026motorsense,
  title     = {{MotorSense}: A Video-{EMG} Dataset of Motoric Representations for Action Understanding},
  author    = {Dessalene, Eadom and Maynord, Michael and Shahidzadeh, Amir-Hossein and He, Botao and Tabatabaee, Yasamin and Liu, Ruoshi and Gao, Ruohan and Liang, Paul Pu and Aloimonos, Yiannis},
  booktitle = {Advances in Neural Information Processing Systems (NeurIPS)},
  year      = {2026}
}
```

## Acknowledgements

The video backbones and fine-tuning recipes build on [Hiera](https://github.com/facebookresearch/hiera) and
torchvision; the EMG/IMU towers follow the temporal-conv + recurrent design of
[emg2pose](https://github.com/facebookresearch/emg2pose); the contact crops follow HACO.
