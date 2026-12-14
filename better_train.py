#!/usr/bin/env python3
"""
Training script for **WavieModel** (CLIP + wavelet-fusion).

Latest tweak
────────────
Adds a **`data`** CLI argument (taken from `sys.argv[1]`) and forwards it to
`DeepfakeDataset(..., data=data)` so you can easily switch datasets:
```
python better_train.py FF_full
```
"""

import os
import sys
from pathlib import Path

import torch
from torch import optim
from torch.optim.lr_scheduler import OneCycleLR
from torch.optim.swa_utils import AveragedModel, update_bn
from torch.utils.data import DataLoader
import torch.nn.functional as F
from tqdm import tqdm

# AMP import
try:
    from torch.amp import autocast, GradScaler
except ImportError:
    from torch.cuda.amp import autocast, GradScaler  # type: ignore

from wavie_master.dataset import DeepfakeDataset
from wavie_master.model import WavieModel
from wavie_master.losses import SupConLoss
from wavie_master.utils import save_checkpoint

# ── Hyper-parameters ──────────────────────────────────────────────────────────
CHECKPOINT_DIR = Path("./weights"); CHECKPOINT_DIR.mkdir(exist_ok=True)
EPOCHS = 10; BATCH_SIZE = 32; BASE_LR = 1e-3; WEIGHT_DECAY = 1e-2
INIT_CONTRASTIVE_WEIGHT = 0.1; CONTRASTIVE_RAMP_EPOCHS = 3
VAL_INTERVAL = 1; EMA_DECAY = 0.999
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
PROJ_DIM = 1024; N_PROJ = 1; SMOOTH_EPS = 0.05

# ── Helpers ───────────────────────────────────────────────────────────────────

def linear_ramp(e: int, r: int) -> float: return min(1.0, e / max(1, r))

def supports_label_smoothing() -> bool:
    return "label_smoothing" in torch.nn.BCEWithLogitsLoss.__init__.__code__.co_varnames

# ── Main ──────────────────────────────────────────────────────────────────────

def main(data: str):
    """Train WavieModel on `data` split (e.g., 'FF_full')."""
    torch.backends.cudnn.benchmark = True

    model = WavieModel(proj_dim=PROJ_DIM, nproj=N_PROJ, device=DEVICE).to(DEVICE)
    if DEVICE == "cuda":
        model.dwt = model.dwt.half(); model.idwt = model.idwt.half().to(DEVICE)

    trainable_params = [p for p in model.parameters() if p.requires_grad]
    optimizer = optim.AdamW(trainable_params, lr=BASE_LR, weight_decay=WEIGHT_DECAY)

    try:
        scaler = GradScaler(device_type="cuda", enabled=(DEVICE == "cuda"))
    except TypeError:
        scaler = GradScaler(enabled=(DEVICE == "cuda"))

    # Losses --------------------------------------------------------------
    if supports_label_smoothing():
        _bce = torch.nn.BCEWithLogitsLoss(label_smoothing=SMOOTH_EPS)
        bce_loss = lambda l, t: _bce(l, t)
    else:
        _bce = torch.nn.BCEWithLogitsLoss()
        bce_loss = lambda l, t: _bce(l, t * (1-SMOOTH_EPS) + (1-t) * SMOOTH_EPS)
    supcon_loss = SupConLoss()

    # EMA -----------------------------------------------------------------
    ema_model = AveragedModel(model, avg_fn=lambda e, c, n: e * EMA_DECAY + c * (1 - EMA_DECAY))

    # Data ----------------------------------------------------------------
    transform = model.clip_preprocess
    train_loader = DataLoader(DeepfakeDataset('train', transforms=transform, data=data), batch_size=BATCH_SIZE,
                              shuffle=True, num_workers=4, pin_memory=True)
    val_loader   = DataLoader(DeepfakeDataset('val',   transforms=transform, data=data), batch_size=BATCH_SIZE,
                              shuffle=False, num_workers=4, pin_memory=True)

    scheduler = OneCycleLR(optimizer, max_lr=BASE_LR, epochs=EPOCHS,
                           steps_per_epoch=len(train_loader), pct_start=0.1)

    best_val_acc = best_epoch = 0

    # ── Training loop ────────────────────────────────────────────────────
    for epoch in range(1, EPOCHS + 1):
        model.train(); rl = rc = rcon = correct = tot = 0
        c_weight = INIT_CONTRASTIVE_WEIGHT * linear_ramp(epoch, CONTRASTIVE_RAMP_EPOCHS)
        for imgs, lbls in tqdm(train_loader, desc=f"[Train] {epoch}/{EPOCHS}"):
            imgs, lbls = imgs.to(DEVICE, non_blocking=True), lbls.to(DEVICE, non_blocking=True).float().view(-1,1)
            optimizer.zero_grad(set_to_none=True)
            with autocast(device_type=DEVICE):
                logits, feats = model(imgs)
                cls = bce_loss(logits, lbls)
                con = supcon_loss(F.normalize(feats, dim=1).unsqueeze(1), lbls.long().view(-1)) if c_weight else 0
                loss = cls + c_weight * con
            scaler.scale(loss).backward(); torch.nn.utils.clip_grad_norm_(trainable_params, 1.0)
            scaler.step(optimizer); scaler.update(); scheduler.step(); ema_model.update_parameters(model)
            rl += loss.item()*imgs.size(0); rc += cls.item()*imgs.size(0); rcon += (con if torch.is_tensor(con) else 0)*imgs.size(0)
            preds = (torch.sigmoid(logits)>=0.5).long(); correct += (preds==lbls.long()).sum().item(); tot += imgs.size(0)
        avg_loss, avg_cls, avg_con = rl/tot, rc/tot, rcon/tot; train_acc = correct/tot

        # ── Validation ───────────────────────────────────────────────────
        if epoch % VAL_INTERVAL == 0:
            model.eval(); update_bn(train_loader, ema_model, device=DEVICE)
            v_corr = v_tot = v_lsum = 0
            with torch.no_grad():
                for imgs, lbls in tqdm(val_loader, desc=f"[Val]   {epoch}/{EPOCHS}"):
                    imgs, lbls = imgs.to(DEVICE,non_blocking=True), lbls.to(DEVICE,non_blocking=True).float().view(-1,1)
                    with autocast(device_type=DEVICE):
                        logits,_ = ema_model(imgs); l = bce_loss(logits,lbls)
                    preds = (torch.sigmoid(logits)>=0.5).long(); v_corr += (preds==lbls.long()).sum().item(); v_tot += imgs.size(0); v_lsum += l.item()*imgs.size(0)
            val_acc, val_loss = v_corr/v_tot, v_lsum/v_tot
            if val_acc>best_val_acc: best_val_acc, best_epoch = val_acc, epoch; save_checkpoint(ema_model,optimizer,epoch,CHECKPOINT_DIR/f"best_{PROJ_DIM}_{N_PROJ}_{data}.pth")
            print(f"Epoch {epoch}: TrainLoss {avg_loss:.4f}(Cls {avg_cls:.4f},Con {avg_con:.4f}) TrainAcc {train_acc:.4f} | ValLoss {val_loss:.4f} ValAcc {val_acc:.4f}" + (" [BEST]" if epoch==best_epoch else ""))
            save_checkpoint(model, optimizer, epoch, CHECKPOINT_DIR/f"epoch_{epoch}_{N_PROJ}_{PROJ_DIM}_{data}.pth")

    print(f"\nTraining complete! Best ValAcc {best_val_acc:.4f} @ epoch {best_epoch}.")


if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("Usage: python better_train.py <data_tag>"); sys.exit(1)
    main(sys.argv[1])
