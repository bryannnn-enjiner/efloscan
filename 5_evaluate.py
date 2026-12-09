"""
EfloScan - Step 5: Evaluasi (sesuai Bab 3.4.d proposal)

  - AUROC, precision, recall, F1 per kelas UKK + rata-rata macro  (test SkinCon & DDI)
  - Performa per kelompok warna kulit Fitzpatrick I-II, III-IV, V-VI
  - Kolom 'diprediksi_positif' vs 'positif_asli' -> cek apakah model masih terlalu sering
    menebak satu kelas (mis. plak).

Output: outputs/metrics_<set>.csv, outputs/metrics_fitz_<set>.csv, outputs/f1_per_kelas.png
Jalankan:  python 5_evaluate.py
"""
import os
import json

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from config import SPLIT_DIR, OUT_DIR, CLASSES, BATCH_SIZE, NUM_WORKERS
from common import UKKDataset, EVAL_TF, build_model, predict, per_class_metrics, macro_auroc
from sklearn.metrics import f1_score

def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = build_model(pretrained=False).to(device)
    model.load_state_dict(torch.load(os.path.join(OUT_DIR, "efloscan_b0.pth"), map_location=device))
    th_d = json.load(open(os.path.join(OUT_DIR, "thresholds.json")))
    th = np.array([th_d[c] for c in CLASSES])

    results = {}
    for name in ("test", "ddi"):
        df = pd.read_csv(os.path.join(SPLIT_DIR, f"{name}.csv"))
        if df.empty:
            print(f"\n[{name}] kosong, dilewati.")
            continue
        loader = DataLoader(UKKDataset(df, EVAL_TF), batch_size=BATCH_SIZE * 2, num_workers=NUM_WORKERS)
        P, Y = predict(model, loader, device)
        m = per_class_metrics(P, Y, th)
        m.to_csv(os.path.join(OUT_DIR, f"metrics_{name}.csv"), index=False)
        results[name] = m
        print("\n" + "=" * 60 + f"\n{name.upper()}  ({len(df)} gambar)\n" + "=" * 60)
        print(m.round(3).to_string(index=False))

        # ---- per kelompok warna kulit ----
        rows = []
        for g in ("I-II", "III-IV", "V-VI"):
            idx = (df["fitz_group"] == g).values
            if idx.sum() < 10:
                continue
            pred = P[idx] >= th
            f1s = [f1_score(Y[idx, k], pred[:, k], zero_division=0) for k in range(len(CLASSES)) if Y[idx, k].sum() > 0]
            rows.append({"fitzpatrick": g, "n": int(idx.sum()),
                         "macro_AUROC": macro_auroc(P[idx], Y[idx]), "macro_F1": float(np.mean(f1s))})
        # ---- per sumber data (SkinCon vs DermaCon-IN) ----
        if "source" in df.columns and df["source"].nunique() > 1:
            print(f"\nPer sumber data ({name}):")
            for src, g in df.groupby("source"):
                idx = (df["source"] == src).values
                pred = P[idx] >= th
                f1s = [f1_score(Y[idx, k], pred[:, k], zero_division=0) for k in range(len(CLASSES)) if Y[idx, k].sum() > 0]
                print(f"  {src:10s} n={idx.sum():5d}  macro_AUROC={macro_auroc(P[idx], Y[idx]):.3f}  macro_F1={np.mean(f1s):.3f}")

        if rows:
            fz = pd.DataFrame(rows)
            fz.to_csv(os.path.join(OUT_DIR, f"metrics_fitz_{name}.csv"), index=False)
            print(f"\nPer warna kulit ({name}):")
            print(fz.round(3).to_string(index=False))

    # ---- Grafik F1 per kelas ----
    if results:
        fig, ax = plt.subplots(figsize=(12, 4.5))
        x = np.arange(len(CLASSES))
        wdt = 0.8 / len(results)
        colors = {"test": "#3b6ea5", "ddi": "#e0884b"}
        for i, (name, m) in enumerate(results.items()):
            vals = m.set_index("UKK").loc[CLASSES, "F1"].values
            ax.bar(x + i * wdt, np.nan_to_num(vals), wdt, label=f"{name} (macro F1 {m.iloc[-1].F1:.2f})",
                   color=colors.get(name))
        ax.set_xticks(x + wdt * (len(results) - 1) / 2)
        ax.set_xticklabels(CLASSES)
        ax.set_ylim(0, 1); ax.set_ylabel("F1"); ax.legend(frameon=False)
        ax.set_title("F1 per kelas UKK (bar kosong = tidak ada contoh di set tersebut)")
        ax.spines[["top", "right"]].set_visible(False)
        plt.tight_layout()
        plt.savefig(os.path.join(OUT_DIR, "f1_per_kelas.png"), dpi=150)
        print(f"\nGrafik: {os.path.join(OUT_DIR, 'f1_per_kelas.png')}")
    print("\n[OK] Step 5 selesai.")


if __name__ == "__main__":
    main()
