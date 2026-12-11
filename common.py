"""EfloScan - dataset, transform, model, dan metrik yang dipakai bersama."""
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image
from torch.utils.data import Dataset
from torchvision import models, transforms
from sklearn.metrics import roc_auc_score, f1_score, precision_score, recall_score

from config import CLASSES, NUM_CLASSES, IMG_SIZE

MEAN, STD = [0.485, 0.456, 0.406], [0.229, 0.224, 0.225]

# Augmentasi sesuai proposal: flip, rotasi, kecerahan ringan. Warna (hue/saturasi) TIDAK diubah
# karena warna lesi informasi penting untuk membedakan UKK.
TRAIN_TF = transforms.Compose([
    transforms.RandomResizedCrop(IMG_SIZE, scale=(0.7, 1.0), ratio=(0.85, 1.15)),
    transforms.RandomHorizontalFlip(),
    transforms.RandomVerticalFlip(),
    transforms.RandomRotation(20),
    transforms.ColorJitter(brightness=0.15, contrast=0.1),
    transforms.ToTensor(),
    transforms.Normalize(MEAN, STD),
])
EVAL_TF = transforms.Compose([
    transforms.Resize(IMG_SIZE),
    transforms.CenterCrop(IMG_SIZE),
    transforms.ToTensor(),
    transforms.Normalize(MEAN, STD),
])


class UKKDataset(Dataset):
    def __init__(self, df: pd.DataFrame, transform):
        self.paths = df["path"].tolist()
        self.y = df[CLASSES].values.astype(np.float32)
        self.tf = transform

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, i):
        img = Image.open(self.paths[i]).convert("RGB")
        return self.tf(img), torch.from_numpy(self.y[i])


def build_model(pretrained=True):
    w = models.EfficientNet_B0_Weights.IMAGENET1K_V1 if pretrained else None
    m = models.efficientnet_b0(weights=w)
    m.classifier = nn.Sequential(nn.Dropout(0.3), nn.Linear(m.classifier[1].in_features, NUM_CLASSES))
    return m


class FocalLoss(nn.Module):
    """Focal loss multi-label (Lin dkk., 2017) dengan alpha per kelas opsional."""
    def __init__(self, gamma=2.0, pos_weight=None):
        super().__init__()
        self.gamma, self.pos_weight = gamma, pos_weight

    def forward(self, logits, y):
        bce = F.binary_cross_entropy_with_logits(logits, y, pos_weight=self.pos_weight, reduction="none")
        p = torch.sigmoid(logits)
        pt = torch.where(y == 1, p, 1 - p)
        return ((1 - pt) ** self.gamma * bce).mean()


class MaskedLoss(nn.Module):
    """
    Loss multi-label dengan label -1 = 'tidak diketahui' (label lemah step 3c) -> tidak dihitung.
    Label lain (0, 1, atau soft 0.9) dipakai seperti biasa. focal_gamma=None -> BCE biasa.
    """
    def __init__(self, pos_weight=None, focal_gamma=None):
        super().__init__()
        self.pos_weight, self.gamma = pos_weight, focal_gamma

    def forward(self, logits, y):
        mask = (y >= 0).float()
        t = y.clamp(min=0)
        loss = F.binary_cross_entropy_with_logits(logits, t, pos_weight=self.pos_weight, reduction="none")
        if self.gamma:
            p = torch.sigmoid(logits)
            pt = t * p + (1 - t) * (1 - p)
            loss = (1 - pt) ** self.gamma * loss
        return (loss * mask).sum() / mask.sum().clamp(min=1)


@torch.no_grad()
def predict(model, loader, device):
    model.eval()
    P, Y = [], []
    for x, y in loader:
        with torch.autocast(device_type=device.type, enabled=device.type == "cuda"):
            P.append(torch.sigmoid(model(x.to(device, non_blocking=True)).float()).cpu())
        Y.append(y)
    return torch.cat(P).numpy(), torch.cat(Y).numpy()


def tune_thresholds(P, Y, max_over=1.2, min_slack=2, beta=1.0):
    """
    Threshold per kelas dari data validasi.

    Versi lama hanya memaksimalkan F1. Untuk kelas yang sangat umum (plak ~61%), F1 terbaik
    sering dicapai dengan threshold sangat rendah -> model "menebak plak" di hampir semua foto.
    Untuk kelas langka, F1 dari beberapa contoh saja sangat tidak stabil.

    Aturan sekarang: pilih threshold dengan F-beta tertinggi, TETAPI jumlah prediksi positif
    tidak boleh lebih dari max_over x jumlah positif asli (+ min_slack untuk kelas sangat langka).
    Jadi model tidak boleh menebak suatu UKK jauh lebih sering daripada kenyataannya.
    """
    grid = np.arange(0.05, 0.96, 0.01)
    th = np.full(P.shape[1], 0.5)
    for k in range(P.shape[1]):
        y, p = Y[:, k], P[:, k]
        n_pos = int(y.sum())
        if n_pos == 0:
            continue
        limit = max(max_over * n_pos, n_pos + min_slack)
        best, best_t = -1.0, None
        for t in grid:
            pred = p >= t
            if pred.sum() > limit:
                continue
            tp = (pred & (y == 1)).sum()
            prec = tp / max(pred.sum(), 1)
            rec = tp / n_pos
            f = (1 + beta**2) * prec * rec / max(beta**2 * prec + rec, 1e-8)
            if f > best:
                best, best_t = f, t
        # kalau tidak ada threshold yang memenuhi batas, ambil yang paling ketat di grid
        th[k] = best_t if best_t is not None else grid[-1]
    return th


def per_class_metrics(P, Y, th):
    """Tabel metrik per kelas + baris MACRO. Kelas tanpa contoh positif -> AUROC NaN (tidak dihitung)."""
    rows = []
    pred = P >= th
    for k, c in enumerate(CLASSES):
        pos = int(Y[:, k].sum())
        auc = roc_auc_score(Y[:, k], P[:, k]) if 0 < pos < len(Y) else np.nan
        rows.append({
            "UKK": c, "positif_asli": pos, "diprediksi_positif": int(pred[:, k].sum()),
            "threshold": round(float(th[k]), 2), "AUROC": auc,
            "precision": precision_score(Y[:, k], pred[:, k], zero_division=0) if pos else np.nan,
            "recall": recall_score(Y[:, k], pred[:, k], zero_division=0) if pos else np.nan,
            "F1": f1_score(Y[:, k], pred[:, k], zero_division=0) if pos else np.nan,
        })
    df = pd.DataFrame(rows)
    macro = {"UKK": "MACRO", "positif_asli": int(Y.sum()), "diprediksi_positif": int(pred.sum()),
             "threshold": np.nan}
    for m in ("AUROC", "precision", "recall", "F1"):
        macro[m] = df[m].mean(skipna=True)
    return pd.concat([df, pd.DataFrame([macro])], ignore_index=True)


def macro_auroc(P, Y):
    aucs = [roc_auc_score(Y[:, k], P[:, k]) for k in range(Y.shape[1]) if 0 < Y[:, k].sum() < len(Y)]
    return float(np.mean(aucs)) if aucs else float("nan")
