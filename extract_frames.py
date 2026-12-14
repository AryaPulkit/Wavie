"""
Frame Extraction Script for FaceForensics++-style datasets.

Extracts face-cropped frames from .mp4 videos using MTCNN detection.
Approach mirrors test_splitting.py: imageio decode → MTCNN face crop → resize 224×224 → save JPG.

Supported datasets:
  - DeepFakeDetection
  - FaceShifter

Usage:
    python extract_frames.py --dataset DeepFakeDetection
    python extract_frames.py --dataset FaceShifter
    python extract_frames.py --dataset all

Output structure (mirrors WildDeepfake layout for unified testing):
    data/<Dataset>/frames/real_test/<video_id>/<frame>.jpg
    data/<Dataset>/frames/fake_test/<video_id>/<frame>.jpg
"""

import os
import argparse
import imageio
from pathlib import Path
from tqdm import tqdm
from multiprocessing import Pool, cpu_count
from PIL import Image
from facenet_pytorch import MTCNN

# ─────────────────────────────────────────────
# Dataset configs
# ─────────────────────────────────────────────
DATASET_CONFIGS = {
    "DeepFakeDetection": {
        "real_videos": "./data/DeepFakeDetection/original_sequences/actors/c23/videos",
        "fake_videos": "./data/DeepFakeDetection/manipulated_sequences/DeepFakeDetection/c23/videos",
        "real_out":    "./data/DeepFakeDetection/frames/real_test",
        "fake_out":    "./data/DeepFakeDetection/frames/fake_test",
    },
    "FaceShifter": {
        # FaceShifter has no separate real — shares originals with FF++
        # Use DeepFakeDetection originals as real (same actors, same source)
        "real_videos": "./data/DeepFakeDetection/original_sequences/actors/c23/videos",
        "fake_videos": "./data/FaceShifter/manipulated_sequences/FaceShifter/c23/videos",
        "real_out":    "./data/FaceShifter/frames/real_test",
        "fake_out":    "./data/FaceShifter/frames/fake_test",
    },
}

# ─────────────────────────────────────────────
# Settings
# ─────────────────────────────────────────────
FPS       = 1    # frames per second to extract
FACE_SIZE = 224  # output face crop size
MARGIN    = 20   # pixels of margin around detected face box
IMG_EXT   = ".jpg"

# ─────────────────────────────────────────────
# Worker initialiser — MTCNN created once per process
# ─────────────────────────────────────────────
_worker_mtcnn = None

def _init_worker():
    global _worker_mtcnn
    _worker_mtcnn = MTCNN(image_size=FACE_SIZE, margin=MARGIN, keep_all=False, device='cpu')


def extract_video(args):
    """Extract face-cropped frames from a single video using the worker's MTCNN instance."""
    video_path, out_dir = args
    video_path = Path(video_path)
    out_dir    = Path(out_dir)
    video_out  = out_dir / video_path.stem

    # Skip if already extracted (resume support)
    if video_out.exists() and any(video_out.iterdir()):
        return 0

    video_out.mkdir(parents=True, exist_ok=True)

    saved = 0
    try:
        reader    = imageio.get_reader(str(video_path), "ffmpeg")
        meta      = reader.get_meta_data()
        src_fps   = meta.get("fps", 25)
        duration  = meta.get("duration", 0)
        n_frames  = int(duration * FPS)

        for i in range(n_frames):
            frame_idx = int(i * src_fps / FPS)
            try:
                frame = reader.get_data(frame_idx)
            except Exception:
                continue

            img  = Image.fromarray(frame).convert("RGB")
            w, h = img.size

            boxes, _ = _worker_mtcnn.detect(img)
            if boxes is None or len(boxes) == 0:
                continue

            x1, y1, x2, y2 = boxes[0]
            left   = max(int(x1) - MARGIN, 0)
            top    = max(int(y1) - MARGIN, 0)
            right  = min(int(x2) + MARGIN, w)
            bottom = min(int(y2) + MARGIN, h)

            face = img.crop((left, top, right, bottom)).resize((FACE_SIZE, FACE_SIZE))
            face.save(str(video_out / f"{saved:05d}{IMG_EXT}"))
            saved += 1

        reader.close()
    except Exception:
        pass

    return saved


def extract_split(video_dir: str, out_dir: str, label: str, num_workers: int):
    video_dir = Path(video_dir)
    out_dir   = Path(out_dir)

    videos = sorted(video_dir.glob("*.mp4"))
    if not videos:
        print(f"  [WARN] No .mp4 files found in {video_dir}")
        return

    print(f"\n  Extracting {label} frames")
    print(f"  Source  : {video_dir}  ({len(videos)} videos)")
    print(f"  Output  : {out_dir}")
    print(f"  Workers : {num_workers}  |  FPS: {FPS}  |  Face size: {FACE_SIZE}")

    args = [(str(v), str(out_dir)) for v in videos]

    with Pool(processes=num_workers, initializer=_init_worker) as pool:
        counts = list(tqdm(pool.imap(extract_video, args), total=len(videos), desc=f"  [{label}]"))

    print(f"  Done. Total frames saved: {sum(counts)}")


def run_dataset(name: str, cfg: dict, num_workers: int):
    print(f"\n{'='*60}")
    print(f"Dataset: {name}")
    print(f"{'='*60}")
    extract_split(cfg["real_videos"], cfg["real_out"], "real", num_workers)
    extract_split(cfg["fake_videos"], cfg["fake_out"], "fake", num_workers)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--dataset",
        choices=list(DATASET_CONFIGS.keys()) + ["all"],
        default="all",
        help="Which dataset to extract frames for",
    )
    parser.add_argument(
        "--workers",
        type=int,
        default=min(8, cpu_count()),
        help="Number of parallel workers (default: min(8, cpu_count))",
    )
    args = parser.parse_args()

    datasets = DATASET_CONFIGS if args.dataset == "all" else {args.dataset: DATASET_CONFIGS[args.dataset]}

    for name, cfg in datasets.items():
        run_dataset(name, cfg, args.workers)

    print("\nFrame extraction complete.")


if __name__ == "__main__":
    main()