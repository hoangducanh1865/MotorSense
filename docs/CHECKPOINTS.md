# Pretrained checkpoints

| File | Video tower | Pretraining config | Epoch | Used for |
|---|---|---|---:|---|
| `motorsense_hiera_b16_ep150.pt` | Hiera-B 16×224 | `configs/pretrain/hiera_b16_emg_imu.yaml` | 150 / 180 | action recognition (MotorSense, EPIC-KITCHENS-100, SSv2, Ego-Exo4D) |
| `motorsense_resnet50_f3_ep140.pt` | ResNet-50 (3 frames) | `configs/pretrain/resnet50_f3_emg_imu.yaml` | 140 / 180 | hand contact |

**Download:** `python scripts/download_motorsense.py --only checkpoints` puts both files in `checkpoints/`. Direct
links: [Hiera-B](https://huggingface.co/datasets/edessa/motorsense/resolve/main/checkpoints/motorsense_hiera_b16_ep150.pt)
(216 MB), [ResNet-50](https://huggingface.co/datasets/edessa/motorsense/resolve/main/checkpoints/motorsense_resnet50_f3_ep140.pt)
(113 MB).

Each file is a dict with `model` (the full state dict: `video_tower.*`, `emg_tower.*`, `imu_tower.*`,
`logit_scale`), `epoch` and `config` (the released config). It loads into
`motorsense.pretrain.models.build_model(cfg, emg_channels=16, imu_channels=12)` with `strict=True`; see
[PRETRAINING.md](PRETRAINING.md#using-a-checkpoint). The fine-tuning scripts read only `video_tower.backbone.*`:

```python
import hiera, torch
ckpt = torch.load("checkpoints/motorsense_hiera_b16_ep150.pt", map_location="cpu", weights_only=False)
backbone = hiera.hiera_base_16x224(pretrained=False, num_classes=400)
state = {k[len("video_tower.backbone."):]: v for k, v in ckpt["model"].items()
         if k.startswith("video_tower.backbone.") and not k.startswith("video_tower.backbone.head.")}
print(backbone.load_state_dict(state, strict=False))  # only head.* missing
```

The ResNet-50 backbone is a torchvision `resnet50` with `fc = Identity`.

Both checkpoints were trained on all 370 MotorSense recordings. The Hiera-B checkpoint starts from Hiera's MAE
Kinetics-400 weights and the ResNet-50 one from torchvision's `IMAGENET1K_V2` weights, so their licences also apply
(see the README). `tools/export_checkpoint.py` produced these files from the training checkpoints (optimizer state
removed, config replaced by the released one after checking that the model and data settings agree).
