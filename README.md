# WAVIE — Wavelet-augmented CLIP for Deepfake Detection

WAVIE detects synthetic face imagery by fusing CLIP ViT-L/14 features with 2D Discrete Wavelet Transform (DWT) sub-bands. The model is trained with a hybrid objective — Binary Cross-Entropy on the classification logit plus a Supervised Contrastive (SupCon) term on the projected embeddings — so the learned representation is both discriminative and well-clustered. Training is run on FaceForensics++; cross-dataset evaluation covers WildDeepfake, DeepFakeDetection, and FaceShifter.

**Paper:** [Lightweight Generalized DeepFake Face Detection with WAVIE](https://ieeexplore.ieee.org/document/11788134) — IEEE SMC 2026. See [Citation](#citation).

## Repository layout

```
wavie_clean/
├── README.md
├── LICENSE
├── requirements.txt
├── environment.yaml
├── train.py                       # baseline training loop
├── better_train.py                # recommended trainer (OneCycleLR, EMA, label smoothing, weight decay)
├── test.py                        # in-distribution evaluation (sweeps epoch_1..10)
├── extract_frames.py              # MTCNN face-crop frame extraction for video datasets
├── unified_cross_dataset_test.py  # cross-dataset evaluation (WildDeepfake, DFD, FaceShifter)
├── data/                          # empty — populate per data/README.md
├── weights/                       # empty — checkpoints land here per weights/README.md
├── cross_dataset_results/         # historical run logs
└── wavie_master/                  # core library
    ├── dataset.py                 # DeepfakeDataset (FF_full, cdfv1, cdfv2, WildDeepfake, ...)
    ├── model.py                   # WavieModel (CLIP + DWT/IDWT fusion + projection head)
    ├── losses.py                  # SupConLoss (supervised contrastive)
    ├── utils.py                   # save_checkpoint / load_checkpoint
    ├── model_tsne.py              # t-SNE visualisation variant
    ├── register_datasets.py       # dataset registry
    └── FF_full/, cdfv1/, cdfv2/   # per-dataset config dirs
```

## Setup

### Hardware

- Linux + a CUDA-capable GPU (training was done on a single GPU; cross-dataset eval auto-selects the GPU with the most free memory)
- ~16 GB GPU memory at batch size 32 / proj_dim 1024
- ~150 GB disk if you bring all five evaluation datasets

### Conda (recommended)

```bash
conda env create -f environment.yaml
conda activate wavie
```

The env pins Python 3.10 and Torch 2.7 / CUDA 12.6. If your driver is older, fall back to the pip path below.

### Pip

```bash
python -m venv venv && source venv/bin/activate
pip install -r requirements.txt
```

`requirements.txt` pins Torch wheels to CUDA 11.8. Adjust the `--index-url` lines for a different CUDA version if needed.

## Data preparation

Copy or symlink datasets into `./data/` following the layout in [data/README.md](data/README.md). For video-based datasets (DeepFakeDetection, FaceShifter), extract face-cropped frames first:

```bash
python extract_frames.py --dataset all
# or one at a time:
python extract_frames.py --dataset DeepFakeDetection
python extract_frames.py --dataset FaceShifter
```

Output: 224×224 JPGs sampled at 1 fps, MTCNN face crops with 20 px margin, written under `data/<Dataset>/frames/{real_test,fake_test}/<video_id>/`. The script is resumable — re-running skips already-extracted videos.

### Registering training datasets (`FF_full`, `cdfv1`, `cdfv2`)

Each data tag is a folder `wavie_master/<tag>/` holding `realRatio.txt` and `fakeRatio.txt`. Each line names an image folder, its image count and an optional sampling ratio (e.g. `FF++/real 31155 1`). Relative folders are resolved against the **data root**, which is `./data` by default; point it elsewhere with:

```bash
export WAVIE_DATA_ROOT=/path/to/your/datasets
```

Each listed folder also needs an `info$na.txt` index of its images. Create it (and add the folder to a tag) with:

```bash
python wavie_master/register_datasets.py data/FF++/real 0 FF_full   # 0 = real
python wavie_master/register_datasets.py data/FF++/fake 1 FF_full   # 1 = fake
```

The bundled tags (`FF_full`, `cdfv1`, `cdfv2`) already list their folders, but the `info$na.txt` files are not in the repo: run the command above once for every folder in the tag's ratio files. Re-running is safe, because an existing entry is not added twice. Index files made by older versions of this script contain absolute image paths, so regenerate them whenever you move the data to another machine or location.

## Training

The `<data_tag>` argument selects a dataset registered in [wavie_master/dataset.py](wavie_master/dataset.py) (`FF_full`, `cdfv1`, `cdfv2`).

### Recommended trainer

```bash
python better_train.py FF_full
```

Includes OneCycleLR scheduling, AdamW with weight decay 1e-2, BCE label smoothing (ε = 0.05), gradient clipping at 1.0, EMA model averaging (decay 0.999), and a linear ramp on the contrastive weight over the first 3 epochs.

### Baseline trainer

```bash
python train.py FF_full
```

Plain AdamW + AMP, no scheduler / EMA — useful as a reference and for ablations.

### Default hyperparameters

| Parameter | Value | Where |
|---|---|---|
| `EPOCHS` | 10 | both trainers |
| `BATCH_SIZE` | 32 | both trainers |
| `BASE_LR` / `LEARNING_RATE` | 1e-3 | both trainers |
| `CONTRASTIVE_WEIGHT` | 0.1 (ramped over 3 epochs in `better_train.py`) | both trainers |
| `WEIGHT_DECAY` | 1e-2 | `better_train.py` |
| `EMA_DECAY` | 0.999 | `better_train.py` |
| `SMOOTH_EPS` | 0.05 | `better_train.py` |
| `PROJ_DIM` | 1024 | both trainers |
| `N_PROJ` | 1 | both trainers |

Edit the constants at the top of the trainer to change them. Checkpoints are written to `./weights/`; see [weights/README.md](weights/README.md) for the naming convention.

## Pretrained weights

The FaceForensics++-trained checkpoints are available on Google Drive:

**➡️ [Download WAVIE weights (Google Drive)](GDRIVE_LINK_HERE)**

<!-- TODO: replace GDRIVE_LINK_HERE above with the shared Google Drive link -->

Each checkpoint is about 958 MB. Put the downloaded `.pth` files in `./weights/`; the expected filenames are listed in [weights/README.md](weights/README.md).

## Evaluation

### In-distribution (same dataset as training)

```bash
python test.py FF_full
```

Sweeps `weights/epoch_1_1_1024_FF_full.pth` … `epoch_10_1_1024_FF_full.pth` and prints loss / accuracy / AUC for each. Edit the loop range or `CHECKPOINT_PATH` inside [test.py](test.py) to evaluate a single checkpoint.

### Cross-dataset

```bash
python unified_cross_dataset_test.py                          # all three: WildDeepfake, DFD, FaceShifter
python unified_cross_dataset_test.py --dataset WildDeepfake   # one only
```

For each (dataset × checkpoint) pair the script prints loss, accuracy, AUC and appends them to `cross_dataset_results/<tag>_<timestamp>.txt`. Datasets whose frame folders are missing are skipped with a `[SKIP]` notice (run `extract_frames.py` first).

To add a new dataset, append an entry to the `DATASETS` list at the top of [unified_cross_dataset_test.py](unified_cross_dataset_test.py).

## Results

Trained on FF_full (FaceForensics++ all four manipulations), evaluated cross-dataset. Best checkpoint per target is chosen by AUC.

| Target dataset | Best checkpoint | Accuracy | AUC |
|---|---|---|---|
| WildDeepfake | epoch_2 | 72.62% | 0.831 |
| DeepFakeDetection | epoch_1 | 72.47% | 0.634 |
| FaceShifter¹ | epoch_3 | — | — |

¹ FaceShifter cross-dataset run uses a fakes-only test split (no real_test set in the source distribution) so AUC is undefined. Per-checkpoint accuracies are recorded in `cross_dataset_results/FaceShifter_*.txt`.

Full per-epoch numbers are in [cross_dataset_results/](cross_dataset_results/). The `all_*.txt` files are unified runs across all three target datasets in a single invocation.

## Repro tips

- `train.py` and `better_train.py` both keep CLIP frozen and only train the wavelet-fusion head + projection layer; the full model state is saved each epoch but only the trainable parameters change.
- AMP is enabled by default. Disable by removing the `autocast(...)` block if you hit numerical issues.
- The `data` argument of the trainers is forwarded into `DeepfakeDataset(..., data=data)` — registered keys in `wavie_master/dataset.py` are `FF_full`, `cdfv1`, `cdfv2`.

## Citation

This code accompanies the paper **"Lightweight Generalized DeepFake Face Detection with WAVIE: Wavelet Augmented Vision Intermediate Embeddings"**, published at the 2026 IEEE International Conference on Systems, Man, and Cybernetics (SMC), Bellevue, WA, USA ([IEEE Xplore](https://ieeexplore.ieee.org/document/11788134), DOI [10.1109/SMC63593.2026.11788134](https://doi.org/10.1109/SMC63593.2026.11788134)).

If you use this code, please cite:

```bibtex
@inproceedings{pulkit2026wavie,
  author    = {Pulkit, Arya and Ruhela, Aditya and Kapoor, Akarshan and Bhavsar, Arnav},
  title     = {Lightweight Generalized DeepFake Face Detection with {WAVIE}: Wavelet Augmented Vision Intermediate Embeddings},
  booktitle = {2026 IEEE International Conference on Systems, Man, and Cybernetics (SMC)},
  pages     = {2842--2847},
  year      = {2026},
  address   = {Bellevue, WA, USA},
  publisher = {IEEE},
  doi       = {10.1109/SMC63593.2026.11788134}
}
```

## License

Released under the MIT License — see [LICENSE](LICENSE).