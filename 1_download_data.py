"""
EfloScan - Step 1: Download anotasi + gambar

Yang diunduh otomatis:
  - Anotasi SkinCon (Fitzpatrick17k & DDI)
  - Metadata Fitzpatrick17k (diagnosis, skala Fitzpatrick, URL gambar)
  - Gambar SkinCon yang BELUM ada di data/fitz17k_img/ dicoba diunduh dari URL aslinya

PENTING soal gambar:
  - Sebagian besar URL DermaAmin sudah mati (404). Link Atlas Dermatologico masih hidup.
  - Cara paling lengkap: isi form resmi Fitzpatrick17k (lihat README repo mattgroh/fitzpatrick17k),
    lalu taruh semua gambar di data/fitz17k_img/ dengan nama <md5hash>.jpg.
    Kalau temanmu sudah punya folder gambarnya, cukup copy ke situ.
  - DDI harus diunduh manual dari https://ddi-dataset.github.io/ (perlu daftar di Stanford AIMI).
    Extract ke data/ddi_img/ (berisi 000001.png ... dan ddi_metadata.csv).

Jalankan:  python 1_download_data.py
"""
import os
from concurrent.futures import ThreadPoolExecutor

import pandas as pd
import requests
from PIL import Image

from config import URLS, META_DIR, F17K_IMG, DDI_IMG, DDI_META

HEADERS = {"User-Agent": "Mozilla/5.0 (research dataset downloader)"}


def fetch_csv(name, url):
    path = os.path.join(META_DIR, f"{name}.csv")
    if not os.path.exists(path):
        r = requests.get(url, timeout=60, headers=HEADERS)
        r.raise_for_status()
        with open(path, "wb") as f:
            f.write(r.content)
    print(f"  {name:13s}: {path}")
    return path


def download_image(url, dst):
    """Unduh satu gambar. Return True kalau berhasil & valid."""
    if os.path.exists(dst):
        return True
    try:
        r = requests.get(url, timeout=20, headers=HEADERS)
        if r.status_code != 200 or not r.headers.get("content-type", "").startswith("image"):
            return False
        tmp = dst + ".part"
        with open(tmp, "wb") as f:
            f.write(r.content)
        Image.open(tmp).convert("RGB").save(dst, "JPEG", quality=95)
        os.remove(tmp)
        return True
    except Exception:
        for p in (dst, dst + ".part"):
            if os.path.exists(p):
                os.remove(p)
        return False


def host_alive(urls, n=5):
    """Coba beberapa URL dari satu host. Host dianggap mati kalau semua gagal."""
    for u in list(urls)[:n]:
        try:
            r = requests.get(u, timeout=10, headers=HEADERS)
            if r.status_code == 200 and r.headers.get("content-type", "").startswith("image"):
                return True
        except Exception:
            pass
    return False


def download_many(df, img_dir, workers=16):
    """df harus punya kolom md5hash & url. Return set md5hash yang tersedia (sudah ada / berhasil diunduh)."""
    df = df.copy()
    df["dst"] = df.md5hash.map(lambda h: os.path.join(img_dir, f"{h}.jpg"))
    have = set(df[df.dst.map(os.path.exists)].md5hash)
    todo = df[~df.md5hash.isin(have)]
    todo = todo.assign(host=todo.url.str.extract(r"//([^/]+)")[0])
    for host, g in todo.groupby("host"):
        if not host_alive(g.url.sample(min(len(g), 5), random_state=0)):
            print(f"    host {host}: mati / tidak bisa diakses -> {len(g)} gambar dilewati")
            continue
        print(f"    host {host}: mengunduh {len(g)} gambar...", flush=True)
        with ThreadPoolExecutor(workers) as ex:
            ok = list(ex.map(download_image, g.url, g.dst))
        got = {h for h, k in zip(g.md5hash, ok) if k}
        print(f"      berhasil {len(got)}")
        have |= got
    return have


if __name__ == "__main__":
    print("=" * 60)
    print("STEP 1: DOWNLOAD ANOTASI & GAMBAR")
    print("=" * 60)
    print("\n[1] Anotasi")
    for k, u in URLS.items():
        fetch_csv(k, u)

    sk = pd.read_csv(os.path.join(META_DIR, "skincon_fitz.csv"))
    f17 = pd.read_csv(os.path.join(META_DIR, "fitz17k.csv"))
    sk = sk[sk["Do not consider this image"] != 1]
    sk["md5hash"] = sk["ImageID"].str.replace(".jpg", "", regex=False)
    need = f17[f17.md5hash.isin(sk.md5hash)]

    print(f"\n[2] Gambar SkinCon-Fitzpatrick ({len(need)} gambar) -> {F17K_IMG}")
    have_before = sum(os.path.exists(os.path.join(F17K_IMG, f"{h}.jpg")) for h in need.md5hash)
    print(f"  Sudah ada di folder : {have_before}")
    print("  Mengunduh yang belum ada dari URL asli (bisa beberapa menit)...")
    got = download_many(need, F17K_IMG)
    missing = need[~need.md5hash.isin(got)]
    print(f"  Tersedia sekarang   : {len(got)} / {len(need)}")
    if len(missing):
        missing[["md5hash", "label", "url"]].to_csv(os.path.join(META_DIR, "missing_images.csv"), index=False)
        print(f"  {len(missing)} gambar gagal diunduh (link mati) -> data/meta/missing_images.csv")
        print("  Saran: minta link lengkap lewat form Fitzpatrick17k, atau copy folder gambar milik temanmu.")

    print(f"\n[3] DDI -> {DDI_IMG}")
    n_ddi = len([f for f in os.listdir(DDI_IMG) if f.lower().endswith(".png")])
    if n_ddi == 0:
        print("  Belum ada. Unduh manual dari https://ddi-dataset.github.io/ lalu extract ke folder di atas.")
    else:
        print(f"  {n_ddi} gambar ditemukan. Metadata skin tone: {'ada' if os.path.exists(DDI_META) else 'TIDAK ADA'}")

    print("\n[OK] Step 1 selesai. Lanjut: python 2_prepare_labels.py")
