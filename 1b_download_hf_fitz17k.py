"""
EfloScan - Step 1b: Unduh SEMUA gambar Fitzpatrick17k dari mirror HuggingFace

Sumber : https://huggingface.co/datasets/Layered-Labs/Fitzpatrick17k
Lisensi: CC BY-NC-SA 3.0 (sama dengan Fitzpatrick17k asli) -> hanya untuk non-komersial / akademik.
Ukuran : ~1,5 GB (3 file parquet). Gambar disimpan ke data/fitz17k_img/<md5hash>.jpg,
         sehingga step 2 (SkinCon) dan step 3 (kandidat) otomatis memakainya.

Jalankan:  .venv\\Scripts\\python 1b_download_hf_fitz17k.py
"""
import io
import os

import pyarrow.parquet as pq
import requests
from PIL import Image

from config import DATA_DIR, F17K_IMG

REPO = "https://huggingface.co/datasets/Layered-Labs/Fitzpatrick17k/resolve/main/data"
FILES = [f"train-0000{i}-of-00003.parquet" for i in range(3)]
TMP = os.path.join(DATA_DIR, "hf_tmp")
os.makedirs(TMP, exist_ok=True)


def download(url, dst):
    if os.path.exists(dst):
        return
    with requests.get(url, stream=True, timeout=60) as r:
        r.raise_for_status()
        total = int(r.headers.get("content-length", 0))
        done = 0
        with open(dst + ".part", "wb") as f:
            for chunk in r.iter_content(1 << 20):
                f.write(chunk)
                done += len(chunk)
                if total and done % (50 << 20) < (1 << 20):
                    print(f"    {done / 1e6:.0f}/{total / 1e6:.0f} MB", flush=True)
    os.replace(dst + ".part", dst)


if __name__ == "__main__":
    print("=" * 60)
    print("STEP 1b: UNDUH FITZPATRICK17K LENGKAP (HuggingFace)")
    print("=" * 60)
    saved = skipped = bad = 0
    for fn in FILES:
        p = os.path.join(TMP, fn)
        print(f"\n[{fn}] mengunduh...", flush=True)
        download(f"{REPO}/{fn}", p)
        pf = pq.ParquetFile(p)
        for batch in pf.iter_batches(batch_size=256, columns=["image", "md5hash"]):
            for img, h in zip(batch.column("image").to_pylist(), batch.column("md5hash").to_pylist()):
                dst = os.path.join(F17K_IMG, f"{h}.jpg")
                if os.path.exists(dst):
                    skipped += 1
                    continue
                try:
                    im = Image.open(io.BytesIO(img["bytes"])).convert("RGB")
                    im.save(dst, "JPEG", quality=95)
                    saved += 1
                except Exception:
                    bad += 1
        print(f"  tersimpan sejauh ini: {saved} baru, {skipped} sudah ada, {bad} rusak", flush=True)
        pf.close()
        del pf
        try:
            os.remove(p)   # hemat disk
        except PermissionError:
            pass
    print(f"\nTotal gambar di {F17K_IMG}: {len(os.listdir(F17K_IMG))}")
    print("[OK] Step 1b selesai. Lanjut: python 2_prepare_labels.py")
