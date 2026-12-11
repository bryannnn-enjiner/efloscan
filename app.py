"""
EfloScan - Aplikasi web (desain: halaman1_dashboard / halaman2_hasil, prototipe interaktif).

Backend FastAPI kecil yang melayani web/index.html dan API model:
  GET  /api/config     -> threshold per UKK
  GET  /api/gallery    -> Galeri UKK: contoh foto per UKK (data train, label dokter)
  GET  /api/image/{id}  -> thumbnail foto galeri
  GET  /api/practice   -> 1 soal latihan acak dari data UJI (jawaban belum dikirim)
  POST /api/predict    -> {image: dataURL} atau {case_id}; balikan skor 11 UKK + heatmap Grad-CAM
                          (+ jawaban dokter kalau case_id dari soal latihan/demo)

Foto yang diunggah hanya diproses di memori, TIDAK disimpan.

Jalankan:  .venv\\Scripts\\python app.py           -> http://127.0.0.1:7860
Dari HP (satu Wi-Fi):  .venv\\Scripts\\python app.py --lan
(Versi Gradio lama: app_gradio.py)
"""
import base64
import io
import json
import os
import random
import sys
import threading

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse, Response
from matplotlib import colormaps
from PIL import Image, ImageOps
from pydantic import BaseModel

from config import OUT_DIR, SPLIT_DIR, CLASSES, IMG_SIZE
from common import EVAL_TF, build_model

ROOT = os.path.dirname(os.path.abspath(__file__))
PORT = 7860

if __name__ == "__main__":   # cek port dulu, sebelum memuat model (supaya tidak menunggu lama)
    import socket
    with socket.socket() as _s:
        if _s.connect_ex(("127.0.0.1", PORT)) == 0:
            print(f"[!] Port {PORT} sudah dipakai -> EfloScan kemungkinan SUDAH berjalan.\n"
                  f"    Buka http://127.0.0.1:{PORT} di browser, atau tutup terminal/aplikasi lama dulu.")
            sys.exit(1)
MAX_UPLOAD_BYTES = 15 * 1024 * 1024
MAX_CAMS = 2   # jumlah heatmap yang ditampilkan (sesuai desain: foto + 2 heatmap)

# ============================================================
# Model + Grad-CAM
# ============================================================
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model = build_model(pretrained=False)
model.load_state_dict(torch.load(os.path.join(OUT_DIR, "efloscan_b0.pth"), map_location=device))
model.to(device).eval()
TH = json.load(open(os.path.join(OUT_DIR, "thresholds.json")))
_lock = threading.Lock()   # Grad-CAM memakai hook global -> satu request sekaligus
_feat = {}


def _hook(module, inp, out):
    _feat["act"] = out
    if out.requires_grad:
        out.register_hook(lambda g: _feat.__setitem__("grad", g))


model.features[-1].register_forward_hook(_hook)


def to_data_url(img: Image.Image, max_side=640, quality=88) -> str:
    img = img.convert("RGB")
    img.thumbnail((max_side, max_side))
    buf = io.BytesIO()
    img.save(buf, format="JPEG", quality=quality)
    return "data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode()


def analyze(img: Image.Image, with_cam=True):
    """Skor 11 UKK + overlay Grad-CAM (dataURL) untuk UKK teratas yang terdeteksi."""
    img = img.convert("RGB")
    with _lock:
        x = EVAL_TF(img).unsqueeze(0).to(device).requires_grad_(with_cam)
        with torch.set_grad_enabled(with_cam):
            logits = model(x)
        prob = torch.sigmoid(logits)[0].detach().cpu().numpy()
        order = [int(k) for k in np.argsort(-prob)]
        det = [k for k in order if prob[k] >= TH[CLASSES[k]]]
        cams = []
        if with_cam:
            # tampilan sama dengan EVAL_TF (resize sisi pendek + center crop)
            s = IMG_SIZE / min(img.size)
            r = img.resize((max(IMG_SIZE, round(img.width * s)), max(IMG_SIZE, round(img.height * s))))
            l, t = (r.width - IMG_SIZE) // 2, (r.height - IMG_SIZE) // 2
            base = np.asarray(r.crop((l, t, l + IMG_SIZE, t + IMG_SIZE)), dtype=np.float32) / 255.0
            jet = colormaps["jet"]
            for k in (det or order[:1])[:MAX_CAMS]:
                model.zero_grad()
                logits[0, k].backward(retain_graph=True)
                a, g = _feat["act"], _feat["grad"]
                cam = F.relu((g.mean(dim=(2, 3), keepdim=True) * a).sum(1, keepdim=True))
                cam = F.interpolate(cam, size=(IMG_SIZE, IMG_SIZE), mode="bilinear", align_corners=False)[0, 0]
                cam = cam.detach().cpu().numpy()
                cam = (cam - cam.min()) / (cam.max() - cam.min() + 1e-8)
                ov = (np.clip(0.6 * base + 0.4 * jet(cam)[..., :3], 0, 1) * 255).astype(np.uint8)
                cams.append({"id": CLASSES[k], "prob": float(prob[k]),
                             "image": to_data_url(Image.fromarray(ov), max_side=IMG_SIZE)})
    return {
        "probs": {c: float(prob[i]) for i, c in enumerate(CLASSES)},
        "detected": [CLASSES[k] for k in det],
        "cams": cams,
    }


# ============================================================
# Data uji: soal latihan & sampel demo (label dokter)
# ============================================================
TEST = pd.read_csv(os.path.join(SPLIT_DIR, "test.csv"))
TEST = TEST[TEST[CLASSES].sum(axis=1) > 0]
TEST = TEST[TEST.path.map(os.path.exists)].reset_index(drop=True)
CASES = {str(r.md5hash): r for r in TEST.itertuples(index=False)}


def truth_of(row):
    return [c for c in CLASSES if getattr(row, c) == 1]


# ============================================================
# Galeri UKK: contoh foto per UKK dari data TRAIN (label dokter).
# Bukan dari data uji, supaya jawaban soal latihan tidak bocor.
# ============================================================
GALLERY_PER_UKK = 6
GALLERY_CACHE = os.path.join(OUT_DIR, "gallery_cache.json")
SOURCE_NAME = {"skincon": "SkinCon (Fitzpatrick17k)", "dermacon": "DermaCon-IN (India)"}


def build_gallery():
    """
    Pilih foto yang paling 'jelas' untuk tiap UKK: label dokter sedikit (UKK itu menonjol)
    dan skor model tinggi untuk UKK tsb. Campur sumber (kulit terang & gelap).
    Hasil disimpan di cache supaya start berikutnya cepat.
    """
    model_mtime = os.path.getmtime(os.path.join(OUT_DIR, "efloscan_b0.pth"))
    if os.path.exists(GALLERY_CACHE):
        cache = json.load(open(GALLERY_CACHE, encoding="utf-8"))
        if cache.get("model_mtime") == model_mtime and all(
                os.path.exists(it["path"]) for items in cache["gallery"].values() for it in items):
            return cache["gallery"]

    from torch.utils.data import DataLoader
    from common import UKKDataset, predict
    print("Menyiapkan Galeri UKK (sekali saja, lalu disimpan di cache)...")
    tr = pd.read_csv(os.path.join(SPLIT_DIR, "train.csv"))
    tr = tr[tr.source.isin(SOURCE_NAME) & tr.path.map(os.path.exists)].copy()
    tr["n_labels"] = tr[CLASSES].sum(axis=1)

    pool = []
    for c in CLASSES:
        rows = tr[tr[c] == 1].sort_values("n_labels", kind="stable")
        for src in SOURCE_NAME:   # kandidat dari tiap sumber, utamakan label sedikit
            sub = rows[rows.source == src]
            sub = sub[sub.n_labels <= max(2, int(sub.n_labels.min()) if len(sub) else 2)]
            pool.append(sub.sample(min(len(sub), 20), random_state=0).assign(target=c))
    pool = pd.concat(pool, ignore_index=True)
    uniq = pool.drop_duplicates("md5hash").reset_index(drop=True)
    P, _ = predict(model, DataLoader(UKKDataset(uniq, EVAL_TF), batch_size=16, num_workers=0), device)
    score = {(h, c): float(P[i, k]) for i, h in enumerate(uniq.md5hash) for k, c in enumerate(CLASSES)}

    gallery, used = {}, set()
    for c in CLASSES:
        cand = pool[pool.target == c].copy()
        cand["score"] = [score[(h, c)] for h in cand.md5hash]
        cand = cand[~cand.md5hash.isin(used)].sort_values("score", ascending=False)
        picks = []
        per_src = GALLERY_PER_UKK // 2
        for src in SOURCE_NAME:
            picks += cand[cand.source == src].head(per_src).to_dict("records")
        if len(picks) < GALLERY_PER_UKK:   # sumber lain kurang -> isi dari yang tersisa
            have = {p["md5hash"] for p in picks}
            picks += cand[~cand.md5hash.isin(have)].head(GALLERY_PER_UKK - len(picks)).to_dict("records")
        picks.sort(key=lambda p: -p["score"])
        used |= {p["md5hash"] for p in picks}
        gallery[c] = [{"id": str(p["md5hash"]), "path": p["path"], "source": SOURCE_NAME[p["source"]],
                       "labels": [k for k in CLASSES if p[k] == 1]} for p in picks]
    json.dump({"model_mtime": model_mtime, "gallery": gallery}, open(GALLERY_CACHE, "w", encoding="utf-8"))
    return gallery


GALLERY = build_gallery()
GALLERY_PATHS = {it["id"]: it["path"] for items in GALLERY.values() for it in items}
_thumb_cache = {}


def thumb_bytes(path, w):
    key = (path, w)
    if key not in _thumb_cache:
        img = Image.open(path).convert("RGB")
        img.thumbnail((w, w))
        buf = io.BytesIO()
        img.save(buf, format="JPEG", quality=85)
        _thumb_cache[key] = buf.getvalue()
    return _thumb_cache[key]

# ============================================================
# API
# ============================================================
app = FastAPI(title="EfloScan", docs_url=None, redoc_url=None)


class PredictIn(BaseModel):
    image: str | None = None     # data URL dari upload/kamera
    case_id: str | None = None   # soal latihan / demo


@app.get("/")
def index():
    return FileResponse(os.path.join(ROOT, "web", "index.html"))


@app.get("/api/config")
def api_config():
    return {"classes": CLASSES, "thresholds": TH}


@app.get("/api/gallery")
def api_gallery():
    return {c: [{k: v for k, v in it.items() if k != "path"} for it in items] for c, items in GALLERY.items()}


@app.get("/api/image/{img_id}")
def api_image(img_id: str, w: int = 480):
    path = GALLERY_PATHS.get(img_id)   # hanya foto galeri yang boleh diambil
    if path is None:
        raise HTTPException(404, "Gambar tidak ditemukan.")
    w = 240 if w <= 240 else (480 if w <= 480 else 960)
    return Response(thumb_bytes(path, w), media_type="image/jpeg",
                    headers={"Cache-Control": "public, max-age=86400"})


@app.get("/api/practice")
def api_practice(exclude: str | None = None):
    keys = [k for k in CASES if k != exclude]
    k = random.choice(keys)
    return {"case_id": k, "image": to_data_url(Image.open(CASES[k].path))}


@app.post("/api/predict")
def api_predict(body: PredictIn):
    truth = None
    if body.case_id:
        row = CASES.get(body.case_id)
        if row is None:
            raise HTTPException(404, "Soal tidak ditemukan.")
        img, truth = Image.open(row.path), truth_of(row)
    elif body.image:
        try:
            raw = base64.b64decode(body.image.split(",", 1)[-1], validate=False)
            if len(raw) > MAX_UPLOAD_BYTES:
                raise HTTPException(413, "Ukuran foto maksimal 15 MB.")
            img = ImageOps.exif_transpose(Image.open(io.BytesIO(raw)))   # orientasi foto HP
            img.load()
        except HTTPException:
            raise
        except Exception:
            raise HTTPException(400, "File bukan gambar yang valid.")
    else:
        raise HTTPException(400, "Kirim foto atau case_id.")
    res = analyze(img)
    res["truth"] = truth
    res["thresholds"] = TH
    return res


if __name__ == "__main__":
    import uvicorn
    host = "0.0.0.0" if "--lan" in sys.argv else "127.0.0.1"
    lan = f"  (dari HP: http://<IP-laptop>:{PORT})" if host == "0.0.0.0" else ""
    print(f"\nEfloScan siap: http://127.0.0.1:{PORT}{lan}\n"
          f"Browser akan terbuka otomatis. Biarkan terminal ini tetap terbuka; Ctrl+C untuk berhenti.")
    if "--no-browser" not in sys.argv:
        import webbrowser
        threading.Timer(1.5, lambda: webbrowser.open(f"http://127.0.0.1:{PORT}")).start()
    uvicorn.run(app, host=host, port=PORT, log_level="warning")
