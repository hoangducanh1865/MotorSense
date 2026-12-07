"""Fetch the MotorSense fine-tuning data straight from the Hub to a local disk (no Drive needed), ready to train.

For VMs that cannot see our Drive copy (another account's Colab, Kaggle). Writes the same layout as stage_local.sh:
  <dest>/annotations/, <dest>/metadata/
  <dest>/recordings/<rec>/hand_bboxes.csv          (contact task)
  <dest>/recordings/<rec>/frames/frame_XXXXXX.jpg  (only the frames fine-tuning reads; see prepare_frames.py)
  <ckpt_dir>/motorsense_{hiera_b16_ep150,resnet50_f3_ep140}.pt
Per recording: frames.tar (2-10 GiB) is streamed from the Hub and only the needed frames are written.
Re-running skips recordings marked .frames_done.

Usage: python colab/fetch_local.py --dest /content/claude_ms/data/motorsense --ckpt_dir /content/claude_ms/checkpoints \
           --task contact [--workers 2]
"""

from __future__ import annotations

import argparse
import shutil
import sys
import tarfile
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import requests
from huggingface_hub import hf_hub_download, hf_hub_url, snapshot_download
from huggingface_hub.utils import build_hf_headers

sys.path.insert(0, str(Path(__file__).parent))
from prepare_frames import REPO_ID, needed_frames  # noqa: E402

CKPTS = ["motorsense_hiera_b16_ep150.pt", "motorsense_resnet50_f3_ep140.pt"]


def needed(root: Path, task: str) -> dict[str, set[int]]:
    if task == "all":
        return needed_frames(root)
    import pandas as pd

    from prepare_frames import MARGIN_S  # actions: same margin as prepare_frames
    import numpy as np

    need: dict[str, set[int]] = {}
    if task == "contact":
        for r in pd.read_csv(root / "annotations/contacts/contact_segments.csv").itertuples():
            need.setdefault(r.recording, set()).update(range(int(r.start_frame), int(r.end_frame) + 1))
    else:
        info = pd.read_csv(root / "annotations/actions/MotorSense_video_info.csv").set_index("video_id")
        for r in pd.read_csv(root / "annotations/actions/MotorSense_all.csv").itertuples():
            fps, n = float(info.fps[r.video_id]), int(info.num_frames[r.video_id])
            s = max(int(np.floor((r.start_s - MARGIN_S) * fps)), 0)
            e = min(int(np.ceil((r.stop_s + MARGIN_S) * fps)), n - 1)
            need.setdefault(r.video_id, set()).update(range(s, e + 1))
    return need


def fetch_rec(rec: str, want: set[int], dest: Path, tmp: Path, task: str) -> str:
    out = dest / "recordings" / rec
    # one marker per task: contact and actions need different frame subsets of the same recording
    done = out / (".frames_done" if task == "contact" else f".frames_done_{task}")
    if done.exists() or all((out / "frames" / f"frame_{f:06d}.jpg").exists() for f in want):
        done.parent.mkdir(parents=True, exist_ok=True)
        done.touch()
        return f"{rec}: done already"
    t0 = time.time()
    if task in ("contact", "all"):
        hf_hub_download(REPO_ID, f"recordings/{rec}/hand_bboxes.csv", repo_type="dataset", local_dir=dest)
    # Stream frames.tar from the Hub and keep only the needed frames: saving the 2-10 GiB tar first tripled disk IO,
    # which is the bottleneck on 2-CPU Colab VMs (IO pressure ~90%).
    url = hf_hub_url(REPO_ID, f"recordings/{rec}/frames.tar", repo_type="dataset")
    (out / "frames").mkdir(parents=True, exist_ok=True)
    for attempt in range(4):
        kept = 0
        try:
            with requests.get(url, headers=build_hf_headers(), stream=True, timeout=120) as r:
                r.raise_for_status()
                r.raw.decode_content = True
                with tarfile.open(fileobj=r.raw, mode="r|") as tin:
                    for m in tin:
                        name = Path(m.name)
                        if ".." in name.parts or not m.isfile() or name.suffix != ".jpg" or not name.stem.startswith("frame_"):
                            continue
                        if int(name.stem[len("frame_"):]) not in want:
                            continue
                        dst = out / "frames" / name.name
                        data = tin.extractfile(m).read()
                        if not (dst.exists() and dst.stat().st_size == len(data)):
                            dst.write_bytes(data)
                        kept += 1
            break
        except Exception as e:  # dropped stream: retry the recording (frames already written are kept)
            print(f"{rec}: retry {attempt + 1} after {e!r:.120}", flush=True)
            time.sleep(10 * (attempt + 1))
    t_dl = time.time() - t0
    if kept < len(want):
        raise RuntimeError(f"{rec}: only {kept} of {len(want)} needed frames in frames.tar")
    done.touch()
    return f"{rec}: {kept} frames | streamed in {t_dl:.0f}s"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dest", required=True, type=Path)
    ap.add_argument("--ckpt_dir", required=True, type=Path)
    ap.add_argument("--tmp", type=Path, default=None, help="download scratch (default <dest>/../ms_tmp_<dest name>)")
    ap.add_argument("--task", default="contact", choices=["contact", "actions", "all"])
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--recordings", nargs="*")
    args = ap.parse_args()
    tmp = args.tmp or args.dest.parent / f"ms_tmp_{args.dest.name}"  # per dest: concurrent fetches must not share it
    args.dest.mkdir(parents=True, exist_ok=True)
    args.ckpt_dir.mkdir(parents=True, exist_ok=True)
    snapshot_download(REPO_ID, repo_type="dataset", local_dir=args.dest, allow_patterns=["annotations/*", "metadata/*"])
    for c in CKPTS:
        if not (args.ckpt_dir / c).exists():
            p = hf_hub_download(REPO_ID, f"checkpoints/{c}", repo_type="dataset", local_dir=args.ckpt_dir.parent / "_hf")
            shutil.move(p, args.ckpt_dir / c)
    need = needed(args.dest, args.task)
    recs = sorted(args.recordings or need)
    print(f"{len(recs)} recordings, {sum(len(need[r]) for r in recs)} frames ({args.task})", flush=True)
    t0 = time.time()
    with ThreadPoolExecutor(args.workers) as ex:
        futs = [ex.submit(fetch_rec, r, need[r], args.dest, tmp, args.task) for r in recs]
        for i, f in enumerate(futs):
            print(f"[{i + 1}/{len(recs)}] {f.result()} | elapsed {(time.time() - t0) / 60:.0f} min", flush=True)
    shutil.rmtree(tmp, ignore_errors=True)
    print("DONE", flush=True)


if __name__ == "__main__":
    main()
