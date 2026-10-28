# MotorSense data

MotorSense pairs egocentric video with bimanual forearm surface EMG and IMU. Participants wear an 8-channel EMG
armband with a 6-axis IMU on each forearm while doing unscripted kitchen and household activities, filmed by a
head-mounted camera. Video and EMG share one clock, so every frame can be matched to the muscle activity of both arms.

| Capture setup | Recordings | Hours | Frame rate | Frames on disk | Participants |
|---|---:|---:|---|---|---:|
| Project Aria Gen 1 glasses | 18 | 22.0 | 15 fps | 704 × 704 | 6 |
| Project Aria Gen 2 glasses | 19 | 10.0 | 10 / 30 fps | 1280 × 960 / 1008 × 756 | 2 + `M_*` sessions |
| Head-mounted smartphone (ultra-wide camera) | 333 | 38.4 | 30 fps | 896 × 504 | not attributed |
| **Total** | **370** | **70.4** | | 5.97 M frames | |

Hours are the span of the video in each recording. `metadata/recordings.csv` lists every recording with its capture
setup, frame count, frame rate, duration and resolution.

All 370 recordings are used, without labels, for contrastive pretraining. Subsets carry action and hand-contact
annotations (below).

**Download:** [huggingface.co/datasets/edessa/motorsense](https://huggingface.co/datasets/edessa/motorsense)
(≈ 0.9 TB; each recording's frames are one `frames.tar`). `python scripts/download_motorsense.py` downloads,
filters (`--recordings`, `--setup`, `--subset actions|contacts`, `--no_frames`) and unpacks it into `data/MotorSense`,
where the code expects it (or pass `--data_root` / set `data.emg_root`); see the [README](../README.md#download).

## Layout

```text
MotorSense/
├── recordings/
│   └── <recording>/                    e.g. P01_2, M_3, S_042
│       ├── frames/
│       │   ├── frame_000000.jpg        0-indexed, contiguous
│       │   └── manifest.json           frame count, image size, processing applied
│       ├── camera_poses.csv            per-frame timestamps (+ 6-DoF device pose for Aria)
│       ├── hand_bboxes.csv             per-frame left/right hand boxes
│       ├── left.csv                    left-arm EMG + IMU
│       └── right.csv                   right-arm EMG + IMU
├── annotations/
│   ├── actions/                        verb/noun action segments (EPIC-KITCHENS-100 format)
│   └── contacts/                       per-hand contact intervals with touched vertices
└── metadata/
    └── recordings.csv
```

Recording names are `<participant>_<session>` for the Aria participants (`P01`–`P08`), `M_<n>` for additional Aria
Gen 2 sessions and `S_<nnn>` for the smartphone sessions, whose participants are not attributed.

## Per-recording files

### `frames/`

JPEG frames, `frame_{idx:06d}.jpg`. Aria frames are rectified to a linear (pinhole) camera and resized; smartphone
frames are resized. `manifest.json` records the output size (`output.image_width`, `output.image_height`), the
coordinate space and the operations applied. The loaders check that the frames, the manifest and `hand_bboxes.csv`
agree.

### `camera_poses.csv`

One row per frame.

| Column | Meaning |
|---|---|
| `frame_idx` | index of `frames/frame_{idx:06d}.jpg` |
| `frame_timestamp_us` | camera capture time (device clock) |
| `utc_timestamp_ns` | frame time on the EMG clock (Unix time, ns). **This is the column that aligns video and EMG.** |
| `matched_tracking_timestamp_us` | timestamp of the matched hand/device tracking sample (Aria) |
| `tx, ty, tz, qx, qy, qz, qw` | device pose in the world frame (Aria; empty for smartphone recordings) |

### `hand_bboxes.csv`

One row per frame: `has_left`, `left_xmin`, `left_ymin`, `left_xmax`, `left_ymax` and the same for `right`, in pixels
of the stored frames, plus the image geometry (`image_width`, `image_height`, `coordinate_space`, `rectified`,
`resized`) and, where available, fingertip positions (`{left,right}_tip_{0..4}_{x,y}`). Boxes come from the Aria
hand tracking or, where that is unavailable, from a hand detector. Pretraining uses them to bias random crops
towards the hands; the contact task crops around them.

### `left.csv`, `right.csv`

One row per armband sample (500 Hz).

| Column | Meaning |
|---|---|
| `unix_time_s` | sample time on the EMG clock (Unix time, s) |
| `EMG1_Raw` … `EMG8_Raw` | raw surface EMG, 8 electrodes around the forearm |
| `Accel1_Raw` … `Accel3_Raw` | accelerometer |
| `Gyro1_Raw` … `Gyro3_Raw` | gyroscope |

The armbands stream over Wi-Fi, so samples are occasionally lost; lost samples appear as gaps in `unix_time_s`,
not as filled values. Pretraining drops windows with gaps, saturation or artifacts (the EMG QA in
`motorsense/pretrain/data.py`), which removes about 4% of candidate windows.

**Preprocessing used by the models** (done by the loader, not stored): EMG is high-pass filtered at 10 Hz
(4th-order zero-phase Butterworth) and z-scored per channel over the recording; IMU is z-scored per channel. The
arrays are cached under `data.signal_cache_dir` on first use.

## Action annotations (`annotations/actions/`)

Temporal action segments with a verb and a noun, in the EPIC-KITCHENS-100 CSV format, on 85 recordings
(28 Aria, 57 smartphone).

| | Segments | Recordings |
|---|---:|---:|
| `MotorSense_train.csv` | 3,584 | 65 |
| `MotorSense_validation.csv` | 1,625 | 20 |

* 57 verb and 180 noun classes (`MotorSense_{verb,noun}_classes.csv`). Labels are mapped onto EPIC-KITCHENS-100
  class keys where one exists (`epic_id`; `-1` = MotorSense-only class).
* Columns are those of `EPIC_100_train.csv` plus `start_s`, `stop_s`, `fps`, `hand` (`left` / `right` / `both`),
  `annotator_id`, `epic_verb_class`, `epic_noun_class`.
* `start_frame` / `stop_frame` are **0-indexed** into `frames/`. `start_s` / `stop_s` are positions in the frame
  sequence at the nominal frame rate in `MotorSense_video_info.csv` (frame = round(t × fps)).
* Split (`splits.json`): Aria participants each hold out one or two recordings (the validation participants are
  also seen in training, as in EPIC-KITCHENS); smartphone sessions are split by recording.

## Contact annotations (`annotations/contacts/`)

`contact_segments.csv`: per-hand contact intervals on 57 smartphone recordings. Each row is one hand (`left` /
`right`), a frame range (`start_frame`, `end_frame`, inclusive) and either `contact = 1` with the touched
`vertices` (space-separated indices into the 6,173-vertex reference hand of the annotation tool) or `contact = 0`
(the hand touches nothing).

| Split | Contact intervals | No-contact intervals | Recordings |
|---|---:|---:|---:|
| train | 2,424 | 1,367 | 45 |
| val | 564 | 345 | 12 |

The validation recordings are the smartphone validation recordings of the action split. The reference hand mesh is
in `finetune/contact/assets/reference_hand_v2.npz` (palm side, flat; the right hand is the left one mirrored with
the same vertex ids). `finetune/contact/hand_mesh.py` draws per-vertex values on it.

## Notes

* Pretraining uses every recording, including the validation recordings of the action and contact tasks (video and
  signals only, no labels).
* Recording and annotator names are anonymised; the signal files keep only the columns above.
