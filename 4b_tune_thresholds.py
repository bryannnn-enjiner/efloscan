"""
EfloScan - Step 4b: Hitung ulang threshold per kelas TANPA training ulang

Pakai setelah aturan threshold di common.tune_thresholds diubah.
Threshold dicari di data VALIDASI; data uji tidak disentuh (supaya evaluasi tetap jujur).
Threshold lama disimpan ke outputs/thresholds_old.json.

Jalankan:  .venv\\Scripts\\python 4b_tune_thresholds.py   lalu   .venv\\Scripts\\python 5_evaluate.py
"""
import os
import json
import shutil

import pandas as pd
import torch
from torch.utils.data import DataLoader

from config import SPLIT_DIR, OUT_DIR, CLASSES, BATCH_SIZE, NUM_WORKERS
from common import UKKDataset, EVAL_TF, build_model, predict, tune_thresholds, per_class_metrics


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = build_model(pretrained=False).to(device)
    model.load_state_dict(torch.load(os.path.join(OUT_DIR, "efloscan_b0.pth"), map_location=device))
    va = pd.read_csv(os.path.join(SPLIT_DIR, "val.csv"))
    loader = DataLoader(UKKDataset(va, EVAL_TF), batch_size=BATCH_SIZE * 2, num_workers=NUM_WORKERS)
    P, Y = predict(model, loader, device)

    th_path = os.path.join(OUT_DIR, "thresholds.json")
    old = json.load(open(th_path)) if os.path.exists(th_path) else {}
    if old:
        shutil.copy(th_path, os.path.join(OUT_DIR, "thresholds_old.json"))
    th = tune_thresholds(P, Y)
    json.dump({c: float(t) for c, t in zip(CLASSES, th)}, open(th_path, "w"), indent=2)

    print("Threshold (lama -> baru):")
    for c, t in zip(CLASSES, th):
        print(f"  {c:8s} {old.get(c, float('nan')):.2f} -> {t:.2f}")
    print("\nValidasi dengan threshold baru:")
    print(per_class_metrics(P, Y, th).round(3).to_string(index=False))


if __name__ == "__main__":
    main()
