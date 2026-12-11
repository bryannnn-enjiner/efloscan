"""
EfloScan - konfigurasi bersama untuk semua script.
Ubah path di bagian PATH kalau lokasi gambar berbeda.
"""
import os

ROOT = os.path.dirname(os.path.abspath(__file__))

# ============================================================
# PATH
# ============================================================
DATA_DIR    = os.path.join(ROOT, "data")
META_DIR    = os.path.join(DATA_DIR, "meta")          # CSV anotasi SkinCon & Fitzpatrick17k
F17K_IMG    = os.path.join(DATA_DIR, "fitz17k_img")   # gambar Fitzpatrick17k, nama file = <md5hash>.jpg
DDI_IMG     = os.path.join(DATA_DIR, "ddi_img")       # gambar DDI, nama file = 000001.png dst.
DDI_META    = os.path.join(DDI_IMG, "ddi_metadata.csv")  # ikut di zip resmi DDI (kolom DDI_file, skin_tone)
DERMACON_DIR = os.path.join(DATA_DIR, "dermacon")    # DermaCon-IN (Harvard Dataverse), zip diekstrak di sini
CAND_DIR    = os.path.join(DATA_DIR, "candidates")   # kandidat data tambahan (perlu diverifikasi)
SPLIT_DIR   = os.path.join(DATA_DIR, "splits")
OUT_DIR     = os.path.join(ROOT, "outputs")

for d in (META_DIR, F17K_IMG, DDI_IMG, CAND_DIR, SPLIT_DIR, OUT_DIR):
    os.makedirs(d, exist_ok=True)

URLS = {
    "skincon_fitz": "https://skincon-dataset.github.io/files/annotations_fitzpatrick17k.csv",
    "skincon_ddi":  "https://skincon-dataset.github.io/files/annotations_ddi.csv",
    "fitz17k":      "https://raw.githubusercontent.com/mattgroh/fitzpatrick17k/main/fitzpatrick17k.csv",
}

# ============================================================
# 11 KELAS UKK (Tabel 3.1 proposal) -> konsep SkinCon
# ============================================================
UKK_MAP = {
    "makula":  ["Macule", "Patch"],     # patch = makula > 1 cm
    "papul":   ["Papule"],
    "plak":    ["Plaque"],
    "nodul":   ["Nodule"],
    "vesikel": ["Vesicle", "Bulla"],    # vesikel/bula digabung
    "pustul":  ["Pustule"],
    "urtika":  ["Wheal"],
    "skuama":  ["Scale"],
    "krusta":  ["Crust"],
    "erosi":   ["Erosion"],
    "ulkus":   ["Ulcer"],
}
CLASSES = list(UKK_MAP.keys())
NUM_CLASSES = len(CLASSES)

# ============================================================
# TRAINING
# ============================================================
SEED        = 42
IMG_SIZE    = 384
BATCH_SIZE  = 16          # RTX 3050 6GB aman di 16 untuk EfficientNet-B0 @384 (pakai AMP)
EPOCHS      = 30
LR          = 3e-4
WEIGHT_DECAY = 1e-4
PATIENCE    = 6           # early stopping berdasarkan macro AUROC validasi
LOSS        = "bce_weighted"   # "bce_weighted" atau "focal"
POS_WEIGHT_MAX = 30.0     # batas atas pos_weight supaya kelas super-langka tidak meledak
USE_SAMPLER = True        # oversampling gambar yang punya label langka
NUM_WORKERS = 2           # di Windows kalau error, set 0
USE_WEAK    = True        # pakai data/splits/weak.csv (label lemah dari diagnosis, step 3c) kalau ada
