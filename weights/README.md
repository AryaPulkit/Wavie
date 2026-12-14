# `weights/` — model checkpoints go here

This folder is empty in the repo. Training writes here; testing reads from here.

## Naming convention

`better_train.py` saves two files per epoch (after validation):

| Filename | Description |
|---|---|
| `epoch_<n>_<N_PROJ>_<PROJ_DIM>_<data_tag>.pth` | Per-epoch checkpoint (e.g. `epoch_5_1_1024_FF_full.pth`) |
| `best_<PROJ_DIM>_<N_PROJ>_<data_tag>.pth` | Best validation-accuracy checkpoint so far (e.g. `best_1024_1_FF_full.pth`) |

`train.py` (baseline trainer) uses a slightly different scheme without the data tag:

| Filename | Description |
|---|---|
| `epoch_<n>_<N_PROJ>_<PROJ_DIM>.pth` | Per-epoch checkpoint |
| `best_model_<PROJ_DIM>_<N_PROJ>.pth` | Best validation-accuracy checkpoint |

Defaults: `PROJ_DIM = 1024`, `N_PROJ = 1`. A 10-epoch run produces ~2 GB of checkpoints; 20 epochs ~4 GB.

## Who reads what

- `test.py` — sweeps `weights/epoch_1_1_1024_FF_full.pth` … `epoch_10_1_1024_FF_full.pth`.
- `unified_cross_dataset_test.py` — evaluates `best_1024_1_FF_full.pth` plus `epoch_1..9_1_1024_FF_full.pth` against each cross-dataset.

If your filenames differ, edit the `CHECKPOINTS` list at the top of `unified_cross_dataset_test.py` or the loop in `test.py`.

## Why this folder is gitignored

Checkpoints are large (~200 MB each) and best distributed via release artifacts or a private storage bucket rather than committed to git history.