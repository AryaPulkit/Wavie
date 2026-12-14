"""
Unified Cross-Dataset Evaluation Script for WAVIE.

Usage:
    python unified_cross_dataset_test.py

To add a new dataset, append an entry to DATASETS.
Run extract_frames.py first for video-based datasets (DeepFakeDetection, FaceShifter).

Outputs results to:
    ./cross_dataset_results/all_datasets_<timestamp>.txt
"""

import os
import traceback
import torch
from torch import nn
from torch.amp import autocast
from torch.utils.data import DataLoader
from tqdm import tqdm
from sklearn.metrics import roc_auc_score
from pathlib import Path
from datetime import datetime

from wavie_master.dataset import DeepfakeDataset
from wavie_master.model import WavieModel
from wavie_master.utils import load_checkpoint
from train import PROJ_DIM, N_PROJ

# ─────────────────────────────────────────────
# GPU Selection
# ─────────────────────────────────────────────
def get_best_gpu():
    gpus = [(i, torch.cuda.mem_get_info(i)[0]) for i in range(torch.cuda.device_count())]
    return max(gpus, key=lambda x: x[1])[0]

gpu_id = get_best_gpu()
DEVICE = torch.device(f"cuda:{gpu_id}" if torch.cuda.is_available() else "cpu")
print("Using GPU:", gpu_id)
print("Using DEVICE:", DEVICE)

# ─────────────────────────────────────────────
# Dataset Config
# Add new datasets here. Run extract_frames.py first for video datasets.
# ─────────────────────────────────────────────
DATASETS = [
    {
        "name": "WildDeepfake",
        "real_dir": "./data/WildDeepfake/deepfake_in_the_wild/real_test",
        "fake_dir": "./data/WildDeepfake/deepfake_in_the_wild/fake_test",
    },
    {
        "name": "DeepFakeDetection",
        "real_dir": "./data/DeepFakeDetection/frames/real_test",
        "fake_dir": "./data/DeepFakeDetection/frames/fake_test",
    },
    {
        "name": "FaceShifter",
        # Real = DFD original actors (same FF++ source, no separate real set for FaceShifter)
        "real_dir": "./data/DeepFakeDetection/frames/real_test",
        "fake_dir": "./data/FaceShifter/frames/fake_test",
    },
]

# ─────────────────────────────────────────────
# Checkpoint Config
# ─────────────────────────────────────────────
CHECKPOINT_DIR = "./weights"
CHECKPOINTS = (
    [("best_1024_1_FF_full.pth", "Best")] +
    [(f"epoch_{i}_1_1024_FF_full.pth", f"Epoch {i}") for i in range(1, 10)]
)

# ─────────────────────────────────────────────
# Eval settings
# ─────────────────────────────────────────────
BATCH_SIZE  = 128
NUM_WORKERS = 8
OUTPUT_DIR  = "./cross_dataset_results"

os.makedirs(OUTPUT_DIR, exist_ok=True)


def evaluate(model, real_dir, fake_dir):
    """Run inference and return (avg_loss, accuracy, auc)."""
    transform = model.clip_preprocess
    dataset   = DeepfakeDataset(
        split="all",
        realLoc=Path(real_dir),
        fakeLoc=Path(fake_dir),
        transforms=transform,
    )
    loader = DataLoader(
        dataset,
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=NUM_WORKERS,
        pin_memory=True,
    )

    bce_loss      = nn.BCEWithLogitsLoss()
    total_loss    = 0.0
    total_correct = 0
    total_samples = 0
    all_probs     = []
    all_labels    = []

    model.eval()
    with torch.no_grad():
        bar = tqdm(loader, desc="  [Eval]", leave=False)
        for images, labels in bar:
            images = images.to(DEVICE, non_blocking=True)
            labels = labels.to(DEVICE, non_blocking=True).float().view(-1, 1)

            with autocast(device_type="cuda"):
                logits, _ = model(images)
                loss = bce_loss(logits, labels)

            probs = torch.sigmoid(logits)
            preds = (probs >= 0.5).long()

            bs = images.size(0)
            total_loss    += loss.item() * bs
            total_correct += (preds == labels.long()).sum().item()
            total_samples += bs
            all_probs.append(probs.cpu())
            all_labels.append(labels.cpu())
        bar.close()

    avg_loss = total_loss / total_samples
    accuracy = total_correct / total_samples

    y_true  = torch.cat(all_labels).numpy().ravel()
    y_score = torch.cat(all_probs).numpy().ravel()
    try:
        auc = roc_auc_score(y_true, y_score)
    except Exception:
        auc = float("nan")

    return avg_loss, accuracy, auc


def run_dataset(dataset_cfg, output_file):
    name     = dataset_cfg["name"]
    real_dir = dataset_cfg["real_dir"]
    fake_dir = dataset_cfg["fake_dir"]

    # Skip if frames not yet extracted
    if not os.path.isdir(real_dir) or not os.path.isdir(fake_dir):
        msg = f"[SKIP] {name}: directories not found — run extract_frames.py first\n  real: {real_dir}\n  fake: {fake_dir}"
        print(msg)
        with open(output_file, "a") as f:
            f.write(f"\n{msg}\n")
        return

    print(f"\n{'='*60}")
    print(f"Dataset       : {name}")
    print(f"Real test dir : {real_dir}")
    print(f"Fake test dir : {fake_dir}")
    print(f"{'='*60}")

    with open(output_file, "a") as f:
        f.write(f"\n{'='*60}\n")
        f.write(f"Dataset: {name}\n")
        f.write(f"{'='*60}\n\n")

    for ckpt_filename, label in CHECKPOINTS:
        ckpt_path = os.path.join(CHECKPOINT_DIR, ckpt_filename)
        if not os.path.isfile(ckpt_path):
            msg = f"[SKIP] {label}: checkpoint not found at {ckpt_path}"
            print(msg)
            with open(output_file, "a") as f:
                f.write(msg + "\n")
            continue

        print(f"\nLoading checkpoint: {ckpt_filename}  ({label})")
        result_line = ""
        try:
            model = WavieModel(proj_dim=PROJ_DIM, nproj=N_PROJ, device=DEVICE)
            load_checkpoint(model, path=ckpt_path, device=DEVICE)
            model.to(DEVICE)

            avg_loss, accuracy, auc = evaluate(model, real_dir, fake_dir)

            result_line = (
                f"Checkpoint : {ckpt_filename}  ({label})\n"
                f"  Loss     : {avg_loss:.4f}\n"
                f"  Accuracy : {accuracy:.4f} ({accuracy*100:.2f}%)\n"
                f"  AUC      : {auc:.4f}\n"
            )

        except Exception as ex:
            result_line = (
                f"Checkpoint : {ckpt_filename}  ({label})\n"
                f"  ERROR    : {ex}\n"
            )
            traceback.print_exc()

        finally:
            try:
                del model
            except Exception:
                pass
            torch.cuda.empty_cache()

        print(result_line)
        with open(output_file, "a") as f:
            f.write(result_line + "\n")


def main():
    import argparse
    dataset_names = [d["name"] for d in DATASETS]
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--dataset",
        choices=dataset_names + ["all"],
        default="all",
        help="Dataset to evaluate (default: all)",
    )
    args = parser.parse_args()

    selected = DATASETS if args.dataset == "all" else [d for d in DATASETS if d["name"] == args.dataset]

    timestamp   = datetime.now().strftime("%Y%m%d_%H%M%S")
    tag         = args.dataset.replace(" ", "_")
    output_file = os.path.join(OUTPUT_DIR, f"{tag}_{timestamp}.txt")

    print(f"Device      : {DEVICE}")
    print(f"Output file : {output_file}")

    with open(output_file, "w") as f:
        f.write(f"Unified Cross-Dataset Evaluation\n")
        f.write(f"Run: {timestamp}\n")

    for dataset_cfg in selected:
        run_dataset(dataset_cfg, output_file)

    print(f"\nResults saved to: {output_file}")


if __name__ == "__main__":
    main()
