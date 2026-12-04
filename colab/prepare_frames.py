"""Keep only the MotorSense frames that fine-tuning can read, as one tar per recording on Drive.

The action and contact loaders read frames only inside annotated spans:
  * actions  (finetune/action/dataset.py): a window of max(1.5 s, segment) <= 3.5 s centred on / inside the
    segment -> every frame in [start_s - 0.75 s, stop_s + 0.75 s]; we keep +-1.0 s.
  * contacts (finetune/contact/dataset.py): frames in [start_frame, end_frame] of each interval.
That is ~30% of the frames of the 85 annotated recordings (~110 GiB instead of 362 GiB).

Per recording: download frames.tar from the Hub to local disk, stream it, write the needed frames (+ manifest.json)
to a local tar, then copy that tar to Drive at a throttled rate (Colab's Drive mount uploads much slower than it
accepts writes; unthrottled, the local upload queue fills the disk and is lost if the VM dies).

Output:  <data_root>/recordings/<rec>/frames_finetune.tar   (+ frames_finetune.json: list of frame ids, sizes)
Usage:   python colab/prepare_frames.py --data_root /content/drive/MyDrive/it/fpt/work/data/datasets/motorsense_finetune_frames
         (parallel: run with --shard 0/3, 1/3, 2/3 and split --drive_mib_s between them)
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import tarfile
import time
from pathlib import Path

import numpy as np
import pandas as pd
from huggingface_hub import hf_hub_download

REPO_ID = "edessa/motorsense"
MARGIN_S = 1.0


def needed_frames(root: Path) -> dict[str, set[int]]:
    info = pd.read_csv(root / "annotations/actions/MotorSense_video_info.csv").set_index("video_id")
    need: dict[str, set[int]] = {}
    for r in pd.read_csv(root / "annotations/actions/MotorSense_all.csv").itertuples():
        fps, n = float(info.fps[r.video_id]), int(info.num_frames[r.video_id])
        s = max(int(np.floor((r.start_s - MARGIN_S) * fps)), 0)
        e = min(int(np.ceil((r.stop_s + MARGIN_S) * fps)), n - 1)
        need.setdefault(r.video_id, set()).update(range(s, e + 1))
    for r in pd.read_csv(root / "annotations/contacts/contact_segments.csv").itertuples():
        need.setdefault(r.recording, set()).update(range(int(r.start_frame), int(r.end_frame) + 1))
    return need


def throttled_copy(src: Path, dst: Path, mib_per_s: float) -> None:
    tmp = dst.with_suffix(dst.suffix + ".part")
    chunk, t0, done = 8 << 20, time.time(), 0
    with open(src, "rb") as fi, open(tmp, "wb") as fo:
        while buf := fi.read(chunk):
            fo.write(buf)
            done += len(buf)
            ahead = done / (mib_per_s * 2**20) - (time.time() - t0)
            if ahead > 0:
                time.sleep(ahead)
        fo.flush()
        os.fsync(fo.fileno())
    os.replace(tmp, dst)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data_root", required=True, type=Path)
    ap.add_argument("--tmp", default="/content/ms_tmp", type=Path, help="local scratch (not Drive)")
    ap.add_argument("--drive_mib_s", type=float, default=25.0, help="throttle for writes to Drive")
    ap.add_argument("--recordings", nargs="*")
    ap.add_argument("--shard", default="0/1", help="i/n: process every n-th recording starting at i (parallel runs)")
    args = ap.parse_args()
    shard_i, shard_n = map(int, args.shard.split("/"))

    if subprocess.run(["findmnt", "/content/drive"], capture_output=True).returncode != 0 and \
            str(args.data_root).startswith("/content/drive"):
        raise SystemExit("Google Drive is not mounted; refusing to write into /content/drive")

    need = needed_frames(args.data_root)
    recs = sorted(args.recordings or need)[shard_i::shard_n]
    total_t0 = time.time()
    for i, rec in enumerate(recs):
        out_dir = args.data_root / "recordings" / rec
        out_tar, out_json = out_dir / "frames_finetune.tar", out_dir / "frames_finetune.json"
        if out_json.exists() and out_tar.exists() and out_tar.stat().st_size == json.load(open(out_json))["tar_bytes"]:
            print(f"[{i + 1}/{len(recs)}] {rec}: done already", flush=True)
            continue
        want = need[rec]
        work = args.tmp / rec
        work.mkdir(parents=True, exist_ok=True)
        t0 = time.time()
        src = Path(hf_hub_download(REPO_ID, f"recordings/{rec}/frames.tar", repo_type="dataset", local_dir=work))
        t_dl = time.time() - t0
        local_out = work / "frames_finetune.tar"
        kept, kept_ids, manifest = 0, [], False
        with tarfile.open(src) as tin, tarfile.open(local_out, "w") as tout:
            for m in tin:
                name = Path(m.name)
                if ".." in name.parts or not m.isfile():
                    continue
                if name.name == "manifest.json":
                    manifest = True
                elif name.suffix == ".jpg" and name.stem.startswith("frame_"):
                    idx = int(name.stem[len("frame_"):])
                    if idx not in want:
                        continue
                    kept_ids.append(idx)
                else:
                    continue
                tout.addfile(m, tin.extractfile(m))
                kept += m.size
        missing = sorted(want - set(kept_ids))
        if missing:
            raise SystemExit(f"{rec}: {len(missing)} needed frames not in frames.tar (first {missing[:5]})")
        out_dir.mkdir(parents=True, exist_ok=True)
        t1 = time.time()
        throttled_copy(local_out, out_tar, args.drive_mib_s)
        meta = dict(recording=rec, frames=len(kept_ids), manifest=manifest, margin_s=MARGIN_S,
                    tar_bytes=local_out.stat().st_size, source_tar_bytes=src.stat().st_size,
                    frame_ids=sorted(kept_ids))
        out_json.write_text(json.dumps(meta))
        shutil.rmtree(work)
        print(f"[{i + 1}/{len(recs)}] {rec}: {len(kept_ids)} frames, {meta['tar_bytes'] / 2**30:.2f} of "
              f"{meta['source_tar_bytes'] / 2**30:.2f} GiB | download {t_dl:.0f}s, Drive copy {time.time() - t1:.0f}s | "
              f"elapsed {(time.time() - total_t0) / 60:.0f} min", flush=True)
    print("DONE", flush=True)


if __name__ == "__main__":
    main()
