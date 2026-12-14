# `data/` — datasets go here

This folder is empty in the repo. Copy or symlink the datasets you need into the layout below before running training or evaluation. Total disk footprint is ~150 GB if you bring all five datasets.

## Expected layout

### FaceForensics++ (training)

Used by `train.py` / `better_train.py` with the `FF_full` data tag (and by `wavie_master/dataset.py` registry entries).

```
data/
└── FF++/
    ├── original_sequences/youtube/c23/frames/<video_id>/<frame>.jpg
    └── manipulated_sequences/<method>/c23/frames/<video_id>/<frame>.jpg
```

Methods: `Deepfakes`, `Face2Face`, `FaceSwap`, `NeuralTextures`, `FaceShifter` (subset). Each frame is a face crop at 224×224 (extract with `test_splitting.py` from the original repo if not already pre-extracted).

### Celeb-DF v1 / v2

Tags `cdfv1` / `cdfv2`.

```
data/
├── CDFv1/
│   ├── real_test/, real_train/, real_val/
│   └── fake_test/, fake_train/, fake_val/
└── CDFv2/
    └── (same structure)
```

### WildDeepfake (cross-dataset eval)

```
data/
└── WildDeepfake/
    └── deepfake_in_the_wild/
        ├── real_test/<video_id>/<frame>.jpg
        └── fake_test/<video_id>/<frame>.jpg
```

### DeepFakeDetection (cross-dataset eval — needs frame extraction)

`extract_frames.py --dataset DeepFakeDetection` reads videos from:
```
data/DeepFakeDetection/original_sequences/actors/c23/videos/*.mp4
data/DeepFakeDetection/manipulated_sequences/DeepFakeDetection/c23/videos/*.mp4
```
and writes face-cropped frames to:
```
data/DeepFakeDetection/frames/real_test/<video_id>/<frame>.jpg
data/DeepFakeDetection/frames/fake_test/<video_id>/<frame>.jpg
```

### FaceShifter (cross-dataset eval — needs frame extraction)

`extract_frames.py --dataset FaceShifter` reads:
```
data/FaceShifter/manipulated_sequences/FaceShifter/c23/videos/*.mp4
```
and writes:
```
data/FaceShifter/frames/fake_test/<video_id>/<frame>.jpg
```
The "real" set is shared with DeepFakeDetection's originals (`data/DeepFakeDetection/frames/real_test/`), so extract DeepFakeDetection first.

## Quick frame extraction

For both video-based eval datasets at once:

```bash
python extract_frames.py --dataset all
```

This uses MTCNN to crop faces at 224×224 with 20 px margin, sampled at 1 fps. It is resumable — re-running skips videos that already have frames.

## Why this folder is gitignored

Datasets are too large (146 GB+) and are governed by their respective licenses. Each contributor brings their own copy.