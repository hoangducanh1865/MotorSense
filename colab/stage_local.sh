#!/usr/bin/env bash
# Build a local, fast copy of the MotorSense fine-tuning data on a Colab VM:
#   /content/data/motorsense/
#     annotations/, metadata/            -> symlinks to Drive
#     recordings/<rec>/*.csv             -> symlinks to Drive (hand boxes, poses, EMG/IMU)
#     recordings/<rec>/frames/*.jpg      <- unpacked from Drive's frames_finetune.tar onto local disk
# Re-running skips recordings already unpacked. ~110 GiB of local disk.
# Usage: bash colab/stage_local.sh [dest] [max_recordings]   (max_recordings: stage only the first N, for checks)
set -euo pipefail
findmnt /content/drive >/dev/null || { echo "Google Drive is not mounted at /content/drive" >&2; exit 1; }

SRC=/content/drive/MyDrive/it/fpt/work/data/datasets/motorsense_finetune_frames
DST=${1:-/content/data/motorsense}
MAX=${2:-0}
mkdir -p "$DST/recordings"
ln -sfn "$SRC/annotations" "$DST/annotations"
ln -sfn "$SRC/metadata" "$DST/metadata"

n=0; total=$(ls -d "$SRC"/recordings/*/ | wc -l)
for d in "$SRC"/recordings/*/; do
  rec=$(basename "$d"); n=$((n + 1))
  out="$DST/recordings/$rec"; mkdir -p "$out"
  for f in "$d"*.csv; do ln -sfn "$f" "$out/$(basename "$f")"; done
  if [ -f "$out/.frames_done" ]; then continue; fi
  if [ ! -f "$d/frames_finetune.tar" ]; then echo "[$n/$total] $rec: no frames_finetune.tar on Drive (skipped)"; continue; fi
  if [ "$MAX" -gt 0 ] && [ "$(ls "$DST"/recordings/*/.frames_done 2>/dev/null | wc -l)" -ge "$MAX" ]; then continue; fi
  tar -xf "$d/frames_finetune.tar" -C "$out"
  touch "$out/.frames_done"
  echo "[$n/$total] $rec: $(ls "$out/frames" | wc -l) frames"
done
df -h /content | tail -1
echo "Staged at $DST"
