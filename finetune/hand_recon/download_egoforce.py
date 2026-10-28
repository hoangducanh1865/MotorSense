"""Download the EgoForce release of ARCTIC (egocentric view), H2O (egocentric cam4) and HOT3D from the Hugging Face
Hub (https://huggingface.co/datasets/chris10/EgoForce) into finetune/hand_recon/third_party/EgoForce.

  python finetune/hand_recon/download_egoforce.py --datasets h2o            # smallest, ~start here
  python finetune/hand_recon/download_egoforce.py --datasets arctic h2o hot3d
"""
import argparse
import time
from pathlib import Path

from huggingface_hub import snapshot_download

PATTERNS = {
    "arctic": ["README.md", "LICENSE", "ARCTIC/ArcticDatasetSeqNoCropImages/*.json",
               "ARCTIC/ArcticDatasetSeqNoCropImages/filetree.mpk", "ARCTIC/ArcticDatasetSeqNoCropImages/*/*.cam00.tar",
               "ARCTIC/cam0_*.h5", "ARCTIC/cam_0_*.json"],
    "h2o": ["H2O/cam4_*.h5", "H2O/splits/*", "H2O/camera_calibration/*", "H2O/wds/*.tar", "H2O/wds/*.txt",
            "H2O/wds/*.json", "H2O/wds/shards/*_cam4_rgb.tar", "H2O/wds/shards/*_cam4_depth.tar",
            "H2O/wds/shards/*_cam4_annotations.tar"],
    "hot3d": ["HOT3D/*"],
}

ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
ap.add_argument("--datasets", nargs="+", choices=sorted(PATTERNS), default=["h2o"])
ap.add_argument("--out", default=str(Path(__file__).resolve().parent / "third_party" / "EgoForce"))
args = ap.parse_args()
patterns = [p for d in args.datasets for p in PATTERNS[d]]
for attempt in range(10):
    try:
        snapshot_download("chris10/EgoForce", repo_type="dataset", local_dir=args.out, max_workers=8,
                          allow_patterns=patterns)
        print(f"done: {args.out}")
        break
    except Exception as e:  # transient Hub errors; the download resumes
        print(f"attempt {attempt} failed: {e!r}")
        time.sleep(30)
