"""Smoke-test the train + test pipelines on the small `./data/real` + `./data/fake` sample.

Exercises train.py and test.py as-is (monkey-patches a couple of hyper-params to keep
the run short). Run from the repo root: `python smoke_test.py`.
"""
import os
import sys
from pathlib import Path

# 1) Patch trainer hyper-params for a quick run, then train.
import train
train.EPOCHS = 2
train.BATCH_SIZE = 8
print("[smoke] starting training on local sample (2 epochs, bs=8)")
train.main("local")

# 2) Check checkpoints landed.
ckpt_dir = Path(train.CHECKPOINT_DIR)
ckpts = sorted(ckpt_dir.glob(f"epoch_*_{train.N_PROJ}_{train.PROJ_DIM}.pth"))
print(f"[smoke] checkpoints written: {[c.name for c in ckpts]}")
assert ckpts, "training produced no checkpoints"

# 3) Run test.py against each checkpoint.
import test as test_mod
test_mod.BATCH_SIZE = 16
for ckpt in ckpts:
    print(f"\n[smoke] evaluating {ckpt.name}")
    test_mod.CHECKPOINT_PATH = str(ckpt)
    test_mod.main("test_data", "local")

print("\n[smoke] pipeline smoke-test finished OK")
