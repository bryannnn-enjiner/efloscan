"""
EfloScan - Step 3: Cari kandidat data tambahan untuk kelas UKK yang langka

Ide: Fitzpatrick17k punya ~12.900 gambar yang BELUM dilabel SkinCon, tapi punya label
DIAGNOSIS. Beberapa diagnosis hampir selalu menampilkan UKK tertentu (Tabel 3.1),
mis. urticaria -> urtika, folliculitis -> pustul. Gambar dari diagnosis ini dijadikan
KANDIDAT.

[!] DIAGNOSIS != UKK. Kandidat TIDAK BOLEH langsung dipakai.
   Setiap gambar wajib diverifikasi manual di step 3b (centang SEMUA UKK yang terlihat,
   bukan hanya UKK target), sebaiknya dicek oleh orang yang paham dermatologi.
   Kandidat hanya masuk data TRAIN, tidak pernah ke val/test.

Output: data/candidates/candidates.csv + gambar di data/fitz17k_img/
Jalankan:  python 3_mine_candidates.py
"""
import os
import importlib

import pandas as pd

from config import META_DIR, F17K_IMG, CAND_DIR, CLASSES

dl = importlib.import_module("1_download_data")

# Diagnosis Fitzpatrick17k -> UKK yang DISARANKAN (hanya pre-centang di alat verifikasi)
DIAG_TO_UKK = {
    # urtika (SkinCon hanya 21 gambar)
    "urticaria":                    ["urtika"],
    # vesikel/bula
    "dyshidrotic eczema":           ["vesikel"],
    "epidermolysis bullosa":        ["vesikel", "erosi"],
    "acquired autoimmune bullous diseaseherpes gestationis": ["vesikel"],
    "porphyria":                    ["vesikel", "erosi", "krusta"],
    "erythema multiforme":          ["vesikel"],
    "stevens johnson syndrome":     ["vesikel", "erosi", "krusta"],
    "hailey hailey disease":        ["erosi", "krusta"],
    # pustul
    "folliculitis":                 ["pustul", "papul"],
    "acne":                         ["pustul", "papul"],
    "acne vulgaris":                ["pustul", "papul"],
    "pustular psoriasis":           ["pustul"],
    "rosacea":                      ["pustul", "papul"],
    "hidradenitis":                 ["nodul", "pustul"],
    # makula
    "vitiligo":                     ["makula"],
    "drug induced pigmentary changes": ["makula"],
    "fixed eruptions":              ["makula"],
    "becker nevus":                 ["makula"],
    # krusta / erosi / ulkus
    "neurotic excoriations":        ["erosi", "krusta"],
    "prurigo nodularis":            ["nodul", "krusta"],
    "neutrophilic dermatoses":      ["ulkus"],
    "necrobiosis lipoidica":        ["ulkus"],
    "factitial dermatitis":         ["ulkus", "erosi"],
    # nodul
    "erythema nodosum":             ["nodul"],
}

MAX_PER_DIAG = 80   # batasi supaya waktu verifikasi masuk akal


if __name__ == "__main__":
    print("=" * 60)
    print("STEP 3: CARI KANDIDAT DATA TAMBAHAN")
    print("=" * 60)
    f17 = pd.read_csv(os.path.join(META_DIR, "fitz17k.csv"))
    sk = pd.read_csv(os.path.join(META_DIR, "skincon_fitz.csv"))
    labeled = set(sk["ImageID"].str.replace(".jpg", "", regex=False))   # termasuk yang 'do not consider'

    pool = f17[~f17.md5hash.isin(labeled) & f17.label.isin(DIAG_TO_UKK)]
    print(f"Kandidat dari {pool.label.nunique()} diagnosis: {len(pool)} gambar. Mengunduh yang tersedia...")

    got = dl.download_many(pool, F17K_IMG)
    # batasi per diagnosis SETELAH tahu gambar mana yang tersedia
    pool = (pool[pool.md5hash.isin(got)].sample(frac=1, random_state=0)
                .groupby("label").head(MAX_PER_DIAG).copy())
    pool["path"] = pool.md5hash.map(lambda h: os.path.join(F17K_IMG, f"{h}.jpg"))
    pool["suggested"] = pool.label.map(lambda l: "|".join(DIAG_TO_UKK[l]))

    print(f"\nBerhasil diunduh: {len(pool)} gambar")
    print(pool.label.value_counts().to_string())
    per_ukk = {c: int(pool.suggested.str.contains(c).sum()) for c in CLASSES}
    print("\nPerkiraan tambahan per UKK (SEBELUM verifikasi):")
    for c, n in per_ukk.items():
        if n:
            print(f"  {c:8s} +{n}")

    out = os.path.join(CAND_DIR, "candidates.csv")
    pool[["md5hash", "path", "label", "fitzpatrick_scale", "suggested", "url"]].to_csv(out, index=False)
    print(f"\nDisimpan: {out}")
    print("[OK] Step 3 selesai. Lanjut verifikasi: python 3b_verify_candidates.py")
