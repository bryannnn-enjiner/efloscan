"""
EfloScan - Step 4: Training EfficientNet-B0 multi-label (11 UKK)

Penanganan ketidakseimbangan kelas (plak = ~61% data, urtika < 1%):
  1. Multi-label (sigmoid per kelas), BUKAN softmax. Krusta & plak sering muncul bersama
     (~69% gambar krusta juga plak), jadi model tidak boleh dipaksa memilih satu.
  2. Loss berbobot: pos_weight = neg/pos per kelas (dibatasi POS_WEIGHT_MAX), atau focal loss.
  3. (Opsional) WeightedRandomSampler: gambar yang punya label langka lebih sering diambil.
     Kalau sampler aktif, pos_weight memakai akar (sqrt) supaya tidak koreksi dua kali.
  4. Threshold per kelas dicari dari data validasi (bukan 0.5 untuk semua).

Output: outputs/efloscan_b0.pth, outputs/thresholds.json, outputs/training_curve.png
Jalankan:  python 4_train.py
"""
import os
import json
import time

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, WeightedRandomSampler
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from config import (SPLIT_DIR, OUT_DIR, CLASSES, SEED, BATCH_SIZE, EPOCHS, LR, WEIGHT_DECAY,
                    PATIENCE, LOSS, POS_WEIGHT_MAX, USE_SAMPLER, NUM_WORKERS, IMG_SIZE, USE_WEAK)
from common import (UKKDataset, TRAIN_TF, EVAL_TF, build_model, MaskedLoss, predict,
                    tune_thresholds, macro_auroc, per_class_metrics)


def make_sampler(Y):
    Y = (Y > 0).astype(np.float32)                    # -1 (tidak diketahui) dianggap bukan positif
    freq = Y.mean(0).clip(1e-4)
    w_cls = 1.0 / np.sqrt(freq)                       # kelas langka -> bobot besar
    w_img = np.where(Y.sum(1) > 0, (Y * w_cls).max(1), w_cls.min())
    return WeightedRandomSampler(torch.tensor(w_img, dtype=torch.double), len(Y), replacement=True)


if __name__ == "__main__":
    torch.manual_seed(SEED)
    np.random.seed(SEED)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("=" * 60)
    print(f"STEP 4: TRAINING  |  device={device}  img={IMG_SIZE}  loss={LOSS}  sampler={USE_SAMPLER}")
    print("=" * 60)

    tr = pd.read_csv(os.path.join(SPLIT_DIR, "train.csv"))
    va = pd.read_csv(os.path.join(SPLIT_DIR, "val.csv"))
    weak_path = os.path.join(SPLIT_DIR, "weak.csv")
    if USE_WEAK and os.path.exists(weak_path):
        wk = pd.read_csv(weak_path)
        print(f"+ label lemah (step 3c): {len(wk)} gambar, hanya UKK target (UKK lain di-mask)")
        tr = pd.concat([tr, wk], ignore_index=True)
    Ytr = tr[CLASSES].values.astype(np.float32)          # -1 = tidak diketahui
    print(f"Train={len(tr)}  Val={len(va)}")

    pos = (Ytr > 0).sum(0)
    neg = (Ytr == 0).sum(0)
    pw = np.clip(neg / np.maximum(pos, 1), 1.0, POS_WEIGHT_MAX)
    if USE_SAMPLER:
        pw = np.sqrt(pw)
    print("pos_weight:", {c: round(float(w), 2) for c, w in zip(CLASSES, pw)})
    pw_t = torch.tensor(pw, dtype=torch.float32, device=device)
    criterion = MaskedLoss(pos_weight=pw_t, focal_gamma=2.0 if LOSS == "focal" else None)

    pin = device.type == "cuda"
    train_loader = DataLoader(UKKDataset(tr, TRAIN_TF), batch_size=BATCH_SIZE,
                              sampler=make_sampler(Ytr) if USE_SAMPLER else None,
                              shuffle=not USE_SAMPLER, num_workers=NUM_WORKERS, pin_memory=pin, drop_last=True)
    val_loader = DataLoader(UKKDataset(va, EVAL_TF), batch_size=BATCH_SIZE * 2,
                            num_workers=NUM_WORKERS, pin_memory=pin)

    model = build_model().to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=WEIGHT_DECAY)
    steps = EPOCHS * len(train_loader)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=LR, total_steps=steps, pct_start=0.1)
    scaler = torch.amp.GradScaler(enabled=device.type == "cuda")

    best_auc, best_ep, wait = -1.0, 0, 0
    hist = {"train_loss": [], "val_loss": [], "val_auroc": []}
    ckpt = os.path.join(OUT_DIR, "efloscan_b0.pth")

    for ep in range(1, EPOCHS + 1):
        t0 = time.time()
        model.train()
        tot = 0.0
        for x, y in train_loader:
            x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
            opt.zero_grad(set_to_none=True)
            with torch.autocast(device_type=device.type, enabled=device.type == "cuda"):
                loss = criterion(model(x).float(), y)
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
            sched.step()
            tot += loss.item() * len(x)
        tr_loss = tot / (len(train_loader) * BATCH_SIZE)

        P, Y = predict(model, val_loader, device)
        with torch.no_grad():
            Pl = torch.logit(torch.tensor(P).clamp(1e-6, 1 - 1e-6), eps=None).to(device)
            va_loss = criterion(Pl, torch.tensor(Y, device=device)).item()
        auc = macro_auroc(P, Y)
        hist["train_loss"].append(tr_loss); hist["val_loss"].append(va_loss); hist["val_auroc"].append(auc)
        flag = ""
        if auc > best_auc:
            best_auc, best_ep, wait = auc, ep, 0
            torch.save(model.state_dict(), ckpt)
            flag = "  <- terbaik"
        else:
            wait += 1
        print(f"Ep {ep:02d}/{EPOCHS} | train_loss {tr_loss:.4f} | val_loss {va_loss:.4f} "
              f"| val macro-AUROC {auc:.4f} | {time.time() - t0:.0f}s{flag}")
        if wait >= PATIENCE:
            print(f"Early stopping (tidak membaik {PATIENCE} epoch).")
            break

    # ---- Threshold per kelas dari data validasi ----
    model.load_state_dict(torch.load(ckpt, map_location=device))
    P, Y = predict(model, val_loader, device)
    th = tune_thresholds(P, Y)
    with open(os.path.join(OUT_DIR, "thresholds.json"), "w") as f:
        json.dump({c: float(t) for c, t in zip(CLASSES, th)}, f, indent=2)
    print(f"\nModel terbaik: epoch {best_ep}, val macro-AUROC {best_auc:.4f}")
    print(per_class_metrics(P, Y, th).round(3).to_string(index=False))

    fig, ax = plt.subplots(1, 2, figsize=(12, 4))
    ax[0].plot(hist["train_loss"], label="train"); ax[0].plot(hist["val_loss"], label="val")
    ax[0].set_title("Loss"); ax[0].set_xlabel("epoch"); ax[0].legend()
    ax[1].plot(hist["val_auroc"], color="#3b6ea5"); ax[1].axvline(best_ep - 1, ls="--", c="gray")
    ax[1].set_title("Val macro AUROC"); ax[1].set_xlabel("epoch")
    for a in ax:
        a.spines[["top", "right"]].set_visible(False)
    plt.tight_layout()
    plt.savefig(os.path.join(OUT_DIR, "training_curve.png"), dpi=150)
    print("\n[OK] Step 4 selesai. Lanjut: python 5_evaluate.py")
