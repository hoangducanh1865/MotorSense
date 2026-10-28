"""Pre-extract Ego-Exo4D keystep segments from the ego RGB stream (aria*_214-1.mp4) as JPEGs on a fixed time grid.

  python finetune/benchmarks/extract_egoexo_frames.py --egoexo_root <Ego-Exo4D> --out <frames_dir> [--task i --ntasks n]

Frame k of take T is written to <out>/<T>/<k:06d>.jpg and is the video frame round(k/GRID_FPS * fps), i.e. the same
time->index mapping egoexo4d.py uses, so a loader reading frame round(t*GRID_FPS) sees the nearest grid frame.
Only grid points inside a (train or val) keystep segment, padded by 1 s, are written. Short side resized to 256.
A take is skipped if its .done marker exists, so preempted array tasks can simply be rerun.
"""
import argparse
import fnmatch
import json
import os

import cv2

ANN = TAKES = None  # set from --egoexo_root in main()
GRID_FPS = 8
PAD_S = 1.0
SHORT = 256


def take_intervals():
    out = {}
    for split in ("train", "val"):
        blob = json.load(open(os.path.join(ANN, f"keystep_{split}.json")))
        for take in blob["annotations"].values():
            name = take.get("take_name")
            for seg in take.get("segments", []):
                out.setdefault(name, []).append((float(seg["start_time"]) - PAD_S, float(seg["end_time"]) + PAD_S))
    return out


def ego_video(take):
    d = os.path.join(TAKES, take, "frame_aligned_videos")
    try:
        hits = sorted(fn for fn in os.listdir(d) if fnmatch.fnmatch(fn, "aria*_214-1.mp4"))
    except FileNotFoundError:
        return None
    return os.path.join(d, hits[0]) if hits else None


def extract(take, intervals, out_root):
    od = os.path.join(out_root, take)
    if os.path.exists(os.path.join(od, ".done")):
        return 0
    vp = ego_video(take)
    if vp is None:
        print(f"[skip] no ego video for {take}", flush=True)
        return 0
    cap = cv2.VideoCapture(vp)
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    nframes = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    # grid index -> source frame index, only inside padded segments
    want = {}
    for t0, t1 in intervals:
        for k in range(max(0, int(t0 * GRID_FPS)), int(t1 * GRID_FPS) + 2):
            want[k] = min(max(int(round(k / GRID_FPS * fps)), 0), nframes - 1)
    by_src = {}
    for k, i in want.items():
        by_src.setdefault(i, []).append(k)
    os.makedirs(od, exist_ok=True)
    todo = sorted(by_src)
    pos, n = -1, 0
    for i in todo:
        if i - pos > 2 * fps:  # far ahead: seek instead of decoding everything in between
            cap.set(cv2.CAP_PROP_POS_FRAMES, i)
            pos = i - 1
        ok, frame = True, None
        while pos < i:
            ok, frame = cap.read()
            pos += 1
            if not ok:
                break
        if not ok or frame is None:
            continue
        h, w = frame.shape[:2]
        s = SHORT / min(h, w)
        frame = cv2.resize(frame, (round(w * s), round(h * s)), interpolation=cv2.INTER_AREA)
        for k in by_src[i]:
            cv2.imwrite(os.path.join(od, f"{k:06d}.jpg"), frame, [cv2.IMWRITE_JPEG_QUALITY, 90])
            n += 1
    cap.release()
    open(os.path.join(od, ".done"), "w").write(f"{n} {fps} {nframes}\n")
    return n


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--task", type=int, default=int(os.environ.get("SLURM_ARRAY_TASK_ID", 0)))
    ap.add_argument("--ntasks", type=int, default=1)
    ap.add_argument("--egoexo_root", required=True, help="Ego-Exo4D root with annotations/ and takes/")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    global ANN, TAKES
    ANN, TAKES = os.path.join(args.egoexo_root, "annotations"), os.path.join(args.egoexo_root, "takes")
    cv2.setNumThreads(2)
    iv = take_intervals()
    takes = sorted(iv)[args.task :: args.ntasks]
    for j, t in enumerate(takes):
        n = extract(t, iv[t], args.out)
        print(f"[{j + 1}/{len(takes)}] {t}: {n} frames", flush=True)


if __name__ == "__main__":
    main()
