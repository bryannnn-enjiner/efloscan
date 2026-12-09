"""
EfloScan - Step 2: Pemetaan label SkinCon -> 11 UKK + split 70:15:15

- Konsep SkinCon dipetakan ke 11 kelas UKK (lihat UKK_MAP di config.py)
- Split train/val/test dengan ITERATIVE STRATIFICATION (Sechidis dkk., 2011),
  supaya proporsi tiap label (multi-label) mirip di semua bagian
- Split hanya dihitung dari data SkinCon dengan seed tetap -> test set TIDAK berubah
  walaupun nanti ada data tambahan.
- Kandidat yang SUDAH DIVERIFIKASI (data/candidates/verified.csv dari step 3b)
  hanya dimasukkan ke TRAIN.
- DDI disiapkan sebagai test eksternal (per kelompok warna kulit).

Output: data/splits/{train,val,test,ddi}.csv  +  outputs/distribusi_label.png
Jalankan:  python 2_prepare_labels.py
"""
import os

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from config import (META_DIR, F17K_IMG, DDI_IMG, DDI_META, CAND_DIR, DERMACON_DIR, SPLIT_DIR, OUT_DIR,
                    UKK_MAP, CLASSES, SEED)


def map_concepts(df):
    out = pd.DataFrame(index=df.index)
    for ukk, concepts in UKK_MAP.items():
        out[ukk] = (df[concepts].fillna(0).sum(axis=1) > 0).astype(int)
    return out


def fitz_group(v):
    try:
        v = int(v)
    except (TypeError, ValueError):
        return "unknown"
    return {1: "I-II", 2: "I-II", 3: "III-IV", 4: "III-IV", 5: "V-VI", 6: "V-VI"}.get(v, "unknown")


def iterative_stratification(Y, ratios, seed=SEED):
    """
    Sechidis et al. (2011) iterative stratification untuk multi-label.
    Y: array (n, k) biner. ratios: list proporsi tiap fold. Return array fold id per sampel.
    """
    rng = np.random.RandomState(seed)
    n, k = Y.shape
    ratios = np.asarray(ratios, dtype=float)
    desired = ratios * n                              # sampel per fold
    desired_lbl = np.outer(ratios, Y.sum(0)).astype(float)  # (folds, k)
    fold = -np.ones(n, dtype=int)
    remaining = np.ones(n, dtype=bool)

    while remaining.any():
        counts = Y[remaining].sum(0)
        if counts.sum() == 0:  # sisa sampel tanpa label
            for i in np.where(remaining)[0]:
                f = int(np.argmax(desired))
                fold[i] = f
                desired[f] -= 1
            break
        lbl_choices = np.where(counts > 0)[0]
        l = lbl_choices[np.argmin(counts[lbl_choices])]   # label paling langka dulu
        idx = np.where(remaining & (Y[:, l] == 1))[0]
        rng.shuffle(idx)
        for i in idx:
            cand = np.flatnonzero(desired_lbl[:, l] == desired_lbl[:, l].max())
            if len(cand) > 1:
                cand = cand[desired[cand] == desired[cand].max()]
            f = int(rng.choice(cand))
            fold[i] = f
            remaining[i] = False
            desired_lbl[f] -= Y[i]
            desired[f] -= 1
    return fold


DERMACON_EXTRA = {"plak": ["Hyperkeratotic plaques"]}   # deskriptor DermaCon yang tidak ada di SkinCon


def load_dermacon():
    """
    DermaCon-IN (Harvard Dataverse doi:10.7910/DVN/W7OUZM, CC BY-NC-SA 4.0).
    Kolom 'Descriptors' memakai kosakata konsep yang sama dengan SkinCon.
    Satu pasien bisa punya beberapa foto -> split dilakukan PER PASIEN supaya tidak bocor.
    """
    meta_p = os.path.join(DERMACON_DIR, "Skin_Metadata.tsv")
    if not os.path.exists(meta_p):
        print("DermaCon-IN tidak ditemukan (opsional).")
        return None
    m = pd.read_csv(meta_p, sep="\t")
    m = m[(m.Gradability == "Yes") & ~m.Quality.fillna("").str.startswith("No")].reset_index(drop=True)

    # indeks semua file gambar hasil ekstrak zip
    idx = {}
    for root, _, files in os.walk(DERMACON_DIR):
        for f in files:
            if f.lower().endswith((".jpg", ".jpeg", ".png")):
                idx[f] = os.path.join(root, f)
    m["path"] = m.Image_name.map(idx)
    m = m[m.path.notna()].reset_index(drop=True)
    if m.empty:
        print("DermaCon-IN: metadata ada, tapi gambar belum diekstrak ke data/dermacon/.")
        return None

    desc = m.Descriptors.fillna("").map(lambda s: {x.strip() for x in s.replace(";", ",").split(",")})
    for ukk, concepts in UKK_MAP.items():
        names = set(concepts) | set(DERMACON_EXTRA.get(ukk, []))
        m[ukk] = desc.map(lambda d: int(bool(d & names)))

    # split per pasien: label pasien = gabungan label semua fotonya
    subj = m.groupby("Subject_ID")[CLASSES].max()
    folds = iterative_stratification(subj.values, [0.70, 0.15, 0.15], seed=SEED + 1)
    m["split"] = m.Subject_ID.map(dict(zip(subj.index, np.array(["train", "val", "test"])[folds])))

    m["md5hash"] = "dermacon_" + m.Image_name
    m["label"] = m.Disease_label
    m["fitz_group"] = m.Fitzpatrick.str.extract(r"(\d)")[0].map(fitz_group)
    m["source"] = "dermacon"
    print(f"DermaCon-IN tersedia: {len(m)} gambar dari {m.Subject_ID.nunique()} pasien")
    return m[["path", "md5hash", "label", "fitz_group", "source", "split"] + CLASSES]


def describe(df, name):
    n = len(df)
    s = df[CLASSES].sum()
    print(f"\n  {name} ({n} gambar)")
    for c in CLASSES:
        print(f"    {c:8s} {int(s[c]):5d}  ({s[c] / max(n, 1) * 100:5.1f}%)")
    return s


if __name__ == "__main__":
    print("=" * 60)
    print("STEP 2: PEMETAAN LABEL & SPLIT")
    print("=" * 60)

    # ---------------- SkinCon (Fitzpatrick17k) ----------------
    sk = pd.read_csv(os.path.join(META_DIR, "skincon_fitz.csv"))
    sk = sk[sk["Do not consider this image"] != 1].reset_index(drop=True)
    f17 = pd.read_csv(os.path.join(META_DIR, "fitz17k.csv"))
    sk["md5hash"] = sk["ImageID"].str.replace(".jpg", "", regex=False)

    data = pd.concat([sk[["md5hash"]], map_concepts(sk)], axis=1)
    data = data.merge(f17[["md5hash", "label", "fitzpatrick_scale"]], on="md5hash", how="left")
    data["path"] = data.md5hash.map(lambda h: os.path.join(F17K_IMG, f"{h}.jpg"))
    data["fitz_group"] = data.fitzpatrick_scale.map(fitz_group)
    data["source"] = "skincon"

    # Split dihitung dari SEMUA anotasi SkinCon (bukan hanya yang gambarnya ada),
    # supaya test set stabil walau jumlah gambar yang berhasil diunduh berubah.
    folds = iterative_stratification(data[CLASSES].values, [0.70, 0.15, 0.15])
    data["split"] = np.array(["train", "val", "test"])[folds]

    exists = data.path.map(os.path.exists)
    print(f"\nGambar SkinCon tersedia: {exists.sum()} / {len(data)}")
    if exists.sum() == 0:
        print("[WARN] Belum ada gambar. Jalankan 1_download_data.py / copy gambar ke data/fitz17k_img/")
    data = data[exists]

    # ---------------- DermaCon-IN (kulit India, FST III-VI) ----------------
    dc = load_dermacon()
    if dc is not None:
        data = pd.concat([data, dc], ignore_index=True)

    cols = ["path", "md5hash", "label", "fitz_group", "source"] + CLASSES
    train = data[data.split == "train"][cols]
    val   = data[data.split == "val"][cols]
    test  = data[data.split == "test"][cols]

    # ---------------- Data tambahan terverifikasi (TRAIN saja) ----------------
    ver_path = os.path.join(CAND_DIR, "verified.csv")
    if os.path.exists(ver_path):
        ver = pd.read_csv(ver_path)
        ver = ver[(ver.get("keep", 1) == 1) & ver.path.map(os.path.exists)]
        ver = ver[~ver.md5hash.isin(data.md5hash)]          # jaga-jaga duplikat
        ver["source"] = "candidate_verified"
        ver["fitz_group"] = ver.get("fitzpatrick_scale", pd.Series(dtype=float)).map(fitz_group)
        train = pd.concat([train, ver[cols]], ignore_index=True)
        print(f"Data tambahan terverifikasi masuk TRAIN: {len(ver)} gambar")
    else:
        print("Belum ada data tambahan terverifikasi (opsional, lihat step 3).")

    s_tr = describe(train, "TRAIN")
    describe(val, "VAL")
    describe(test, "TEST")
    for name, d in [("train", train), ("val", val), ("test", test)]:
        d.to_csv(os.path.join(SPLIT_DIR, f"{name}.csv"), index=False)

    # ---------------- DDI (test eksternal) ----------------
    ddi = pd.read_csv(os.path.join(META_DIR, "skincon_ddi.csv"))
    ddi = ddi[ddi["Do not consider this image"] != 1].reset_index(drop=True)
    dd = pd.concat([ddi[["ImageID"]], map_concepts(ddi)], axis=1)
    dd["path"] = dd.ImageID.map(lambda f: os.path.join(DDI_IMG, f))
    dd["md5hash"] = dd.ImageID
    dd["label"] = ""
    dd["source"] = "ddi"
    if os.path.exists(DDI_META):
        meta = pd.read_csv(DDI_META)
        tone = dict(zip(meta["DDI_file"], meta["skin_tone"]))
        dd["fitz_group"] = dd.ImageID.map(tone).map({12: "I-II", 34: "III-IV", 56: "V-VI"}).fillna("unknown")
    else:
        dd["fitz_group"] = "unknown"
    dd = dd[dd.path.map(os.path.exists)]
    if len(dd):
        describe(dd, "DDI (test eksternal)")
        print("  Catatan: DDI tidak punya contoh vesikel, pustul, urtika -> kelas itu tidak bisa dinilai di DDI.")
    else:
        print("\nDDI belum tersedia -> evaluasi eksternal dilewati.")
    dd[cols].to_csv(os.path.join(SPLIT_DIR, "ddi.csv"), index=False)

    # ---------------- Grafik distribusi ----------------
    fig, ax = plt.subplots(figsize=(11, 4.5))
    order = s_tr.sort_values(ascending=False)
    bars = ax.bar(order.index, order.values, color="#3b6ea5")
    for b, v in zip(bars, order.values):
        ax.text(b.get_x() + b.get_width() / 2, v, str(int(v)), ha="center", va="bottom", fontsize=9)
    ax.set_title("Distribusi label UKK - data latih (multi-label, satu gambar bisa >1 label)")
    ax.set_ylabel("Jumlah gambar")
    ax.spines[["top", "right"]].set_visible(False)
    plt.tight_layout()
    plt.savefig(os.path.join(OUT_DIR, "distribusi_label.png"), dpi=150)
    print(f"\nGrafik: {os.path.join(OUT_DIR, 'distribusi_label.png')}")
    print("\n[OK] Step 2 selesai. Lanjut: python 4_train.py  (atau step 3 dulu untuk tambah data)")
