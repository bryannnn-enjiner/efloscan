"""
EfloScan - Step 3c: Label lemah (weak labels) untuk UKK langka: urtika, ulkus, pustul, nodul

Masalah: kelas ini hanya punya 42-270 gambar train -> model sulit mengenalinya.
Fitzpatrick17k punya ~12.900 gambar TANPA label UKK, tapi ada label DIAGNOSIS.
Beberapa diagnosis hampir selalu menampilkan UKK tertentu (mis. urticaria -> urtika).

Cara aman memakainya (tanpa verifikasi manual):
  1. Gambar hanya diberi label untuk UKK TARGET (positif, nilai 0.9 = soft label).
     UKK lain diisi -1 = "tidak diketahui" -> TIDAK dihitung di loss (masked BCE di 4_train).
     Jadi gambar urticaria tidak memaksa model bilang "bukan plak" kalau ternyata ada plak.
  2. Diagnosis yang tidak selalu menampilkan UKK target (mis. acne: bisa komedo/papul saja)
     DISARING memakai model saat ini: hanya gambar dengan skor UKK target tertinggi
     (top KEEP%) di diagnosis itu yang dipakai.
  3. Hanya masuk TRAIN. Val/test tetap label dokter (SkinCon/DermaCon) -> evaluasi tetap jujur.

Output: data/splits/weak.csv
Jalankan:  python 3c_weak_labels.py   (lalu python 4_train.py)
"""
import os
import json

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader

from config import META_DIR, F17K_IMG, SPLIT_DIR, OUT_DIR, CLASSES, BATCH_SIZE
from common import UKKDataset, EVAL_TF, build_model, predict

# diagnosis -> (UKK target, porsi yang disimpan setelah disaring model, maks gambar)
WEAK_MAP = {
    # urtika
    "urticaria":                       ("urtika", 1.00, 200),
    # pustul
    "pustular psoriasis":              ("pustul", 1.00, 200),
    "folliculitis":                    ("pustul", 0.50, 120),
    "acne vulgaris":                   ("pustul", 0.40, 100),
    "acne":                            ("pustul", 0.40, 60),
    "rosacea":                         ("pustul", 0.40, 40),
    # nodul
    "prurigo nodularis":               ("nodul", 1.00, 200),
    "erythema nodosum":                ("nodul", 1.00, 200),
    "neurofibromatosis":               ("nodul", 0.60, 100),
    "dermatofibroma":                  ("nodul", 0.60, 50),
    "keloid":                          ("nodul", 0.50, 70),
    "kaposi sarcoma":                  ("nodul", 0.40, 50),
    "hidradenitis":                    ("nodul", 0.50, 40),
    # ulkus
    "neutrophilic dermatoses":         ("ulkus", 0.35, 100),   # pyoderma gangrenosum ada di sini
    "necrobiosis lipoidica":           ("ulkus", 0.35, 35),
    "factitial dermatitis":            ("ulkus", 0.40, 25),
    "squamous cell carcinoma":         ("ulkus", 0.15, 65),
    "basal cell carcinoma":            ("ulkus", 0.15, 50),
}
POS_VALUE = 0.9   # soft label: label lemah tidak 100% pasti


def main():
    f17 = pd.read_csv(os.path.join(META_DIR, "fitz17k.csv"))
    sk = pd.read_csv(os.path.join(META_DIR, "skincon_fitz.csv"))
    labeled = set(sk["ImageID"].str.replace(".jpg", "", regex=False))
    pool = f17[~f17.md5hash.isin(labeled) & f17.label.isin(WEAK_MAP)].copy()
    pool["path"] = pool.md5hash.map(lambda h: os.path.join(F17K_IMG, f"{h}.jpg"))
    pool = pool[pool.path.map(os.path.exists)].drop_duplicates("md5hash").reset_index(drop=True)
    pool["target"] = pool.label.map(lambda l: WEAK_MAP[l][0])
    print(f"Kandidat: {len(pool)} gambar dari {pool.label.nunique()} diagnosis")

    # skor model saat ini untuk menyaring diagnosis yang 'berisik'
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = build_model(pretrained=False).to(device)
    model.load_state_dict(torch.load(os.path.join(OUT_DIR, "efloscan_b0.pth"), map_location=device))
    tmp = pool.copy()
    for c in CLASSES:
        tmp[c] = 0.0
    P, _ = predict(model, DataLoader(UKKDataset(tmp, EVAL_TF), batch_size=BATCH_SIZE * 2, num_workers=0), device)
    pool["score"] = [P[i, CLASSES.index(t)] for i, t in enumerate(pool.target)]

    keep = []
    for diag, g in pool.groupby("label"):
        _, frac, cap = WEAK_MAP[diag]
        g = g.sort_values("score", ascending=False)
        keep.append(g.head(min(cap, int(np.ceil(frac * len(g))))))
    weak = pd.concat(keep, ignore_index=True)

    for c in CLASSES:
        weak[c] = -1.0
    for c in weak.target.unique():
        weak.loc[weak.target == c, c] = POS_VALUE
    weak["source"] = "weak"
    weak["fitz_group"] = weak.fitzpatrick_scale.map(
        lambda s: {1: "I-II", 2: "I-II", 3: "III-IV", 4: "III-IV", 5: "V-VI", 6: "V-VI"}.get(s, "unknown"))
    out = os.path.join(SPLIT_DIR, "weak.csv")
    weak[["path", "md5hash", "label", "fitz_group", "source"] + CLASSES].to_csv(out, index=False)

    print("\nPer diagnosis (dipakai / tersedia):")
    for diag, g in pool.groupby("label"):
        print(f"  {diag:28s} -> {WEAK_MAP[diag][0]:7s} {int((weak.label == diag).sum()):4d} / {len(g)}")
    tr = pd.read_csv(os.path.join(SPLIT_DIR, "train.csv"))
    print("\nTambahan train per UKK:")
    for c in ("urtika", "ulkus", "pustul", "nodul"):
        print(f"  {c:7s} {int(tr[c].sum()):5d} -> {int(tr[c].sum() + (weak.target == c).sum()):5d}")
    print(f"\nDisimpan: {out}\n[OK] Lanjut: python 4_train.py")


if __name__ == "__main__":
    main()
