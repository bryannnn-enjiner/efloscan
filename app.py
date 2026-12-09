"""
EfloScan - Prototype aplikasi web (Gradio), sesuai Bab 3.4.e proposal.

Dua mode:
  1. Mode Latihan : soal diambil dari data UJI (label dokter spesialis kulit SkinCon).
                    Tebak dulu -> lihat jawaban dokter + prediksi model + heatmap.
  2. Mode Foto    : unggah foto sendiri -> (opsional) tebak -> prediksi model + heatmap.
Setiap hasil menampilkan kartu ciri khas UKK dan daftar kemungkinan penyakit (Tabel 3.1),
BUKAN diagnosis. Foto yang diunggah tidak disimpan.

Jalankan:  .venv\\Scripts\\python app.py
Buka dari HP (satu Wi-Fi):  .venv\\Scripts\\python app.py --lan
"""
import os
import sys
import json
import random

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
import gradio as gr
from PIL import Image
from matplotlib import colormaps

from config import OUT_DIR, SPLIT_DIR, CLASSES, IMG_SIZE
from common import EVAL_TF, build_model

# ============================================================
# Isi edukasi (Tabel 3.1 proposal) - perlu divalidasi narasumber
# ============================================================
UKK_INFO = {
    "makula":  ("Primer", "Perubahan warna kulit, datar, tidak teraba, < 1 cm (> 1 cm: patch)",
                "Vitiligo, pitiriasis versikolor, melasma, kusta (bercak hipopigmentasi)"),
    "papul":   ("Primer", "Menonjol, padat, < 1 cm",
                "Akne vulgaris, veruka, liken planus, prurigo"),
    "plak":    ("Primer", "Menonjol dan mendatar, > 1 cm, sering gabungan papul",
                "Psoriasis, tinea korporis, dermatitis kronis"),
    "nodul":   ("Primer", "Padat, letak lebih dalam, > 1 cm",
                "Kista epidermoid, eritema nodosum, prurigo nodularis"),
    "vesikel": ("Primer", "Berisi cairan jernih; vesikel < 1 cm, bula > 1 cm",
                "Varisela, herpes zoster, herpes simpleks, pemfigus"),
    "pustul":  ("Primer", "Berisi nanah",
                "Folikulitis, impetigo, akne, psoriasis pustulosa"),
    "urtika":  ("Primer", "Bengkak setempat, timbul cepat, hilang < 24 jam, gatal",
                "Urtikaria, reaksi gigitan serangga"),
    "skuama":  ("Sekunder", "Lapisan tanduk yang terlepas (sisik)",
                "Psoriasis, tinea, dermatitis seboroik, pitiriasis rosea"),
    "krusta":  ("Sekunder", "Cairan tubuh yang mengering (keropeng)",
                "Impetigo krustosa, dermatitis eksudatif, herpes yang mengering"),
    "erosi":   ("Sekunder", "Kehilangan sebagian epidermis, tidak berdarah",
                "Bula atau vesikel yang pecah, ekskoriasi garukan"),
    "ulkus":   ("Sekunder", "Kehilangan kulit sampai dermis atau lebih dalam",
                "Ulkus diabetik, ulkus venosum, ulkus durum"),
}
DISCLAIMER = ("⚠️ **EfloScan adalah alat belajar, bukan alat diagnosis.** Hasil model bisa salah "
              "dan tidak menggantikan anamnesis, pemeriksaan, serta penilaian dokter. "
              "Daftar penyakit hanya bahan berpikir untuk diagnosis banding.")

# ============================================================
# Model
# ============================================================
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model = build_model(pretrained=False)
model.load_state_dict(torch.load(os.path.join(OUT_DIR, "efloscan_b0.pth"), map_location=device))
model.to(device).eval()
TH = json.load(open(os.path.join(OUT_DIR, "thresholds.json")))

_feat = {}


def _hook(module, inp, out):
    _feat["act"] = out
    if out.requires_grad:
        out.register_hook(lambda g: _feat.__setitem__("grad", g))


model.features[-1].register_forward_hook(_hook)


def analyze(img: Image.Image):
    """Return (prob array, daftar index terdeteksi, dict heatmap overlay per index)."""
    x = EVAL_TF(img.convert("RGB")).unsqueeze(0).to(device).requires_grad_(True)
    logits = model(x)
    prob = torch.sigmoid(logits)[0].detach().cpu().numpy()
    det = [k for k in np.argsort(-prob) if prob[k] >= TH[CLASSES[k]]]
    show = det if det else [int(np.argmax(prob))]

    base = np.asarray(img.convert("RGB").resize((IMG_SIZE, IMG_SIZE)), dtype=np.float32) / 255.0
    jet = colormaps["jet"]
    overlays = {}
    for k in show:
        model.zero_grad()
        logits[0, k].backward(retain_graph=True)
        a, g = _feat["act"], _feat["grad"]
        cam = F.relu((g.mean(dim=(2, 3), keepdim=True) * a).sum(1, keepdim=True))
        cam = F.interpolate(cam, size=(IMG_SIZE, IMG_SIZE), mode="bilinear", align_corners=False)[0, 0]
        cam = cam.detach().cpu().numpy()
        cam = (cam - cam.min()) / (cam.max() - cam.min() + 1e-8)
        ov = 0.6 * base + 0.4 * jet(cam)[..., :3]
        overlays[k] = (np.clip(ov, 0, 1) * 255).astype(np.uint8)
    return prob, det, overlays


# ============================================================
# Tampilan hasil
# ============================================================
def prob_table(prob):
    rows = []
    for k in np.argsort(-prob):
        c = CLASSES[k]
        rows.append([c, round(float(prob[k]), 3), TH[c], "✅" if prob[k] >= TH[c] else ""])
    return pd.DataFrame(rows, columns=["UKK", "Skor model", "Threshold", "Terdeteksi"])


def cards_md(ukk_list):
    out = []
    for c in ukk_list:
        jenis, ciri, penyakit = UKK_INFO[c]
        out.append(f"#### {c.capitalize()} ({jenis})\n- **Ciri khas:** {ciri}\n"
                   f"- **Penyakit yang sering memiliki UKK ini:** {penyakit}")
    return "\n\n".join(out) if out else "_Tidak ada UKK yang melewati threshold._"


def compare_md(guess, model_pred, truth=None):
    g, m = set(guess or []), set(model_pred)
    lines = [f"**Tebakanmu:** {', '.join(sorted(g)) or '-'}",
             f"**Prediksi model:** {', '.join(sorted(m)) or '- (tidak yakin)'}"]
    if truth is not None:
        t = set(truth)
        lines.insert(0, f"**Jawaban dokter (label SkinCon):** {', '.join(sorted(t)) or '-'}")
        benar, kurang, lebih = g & t, t - g, g - t
        lines.append("")
        lines.append(f"🟢 Tebakan benar: {', '.join(sorted(benar)) or '-'}  \n"
                     f"🟠 Terlewat: {', '.join(sorted(kurang)) or '-'}  \n"
                     f"🔴 Seharusnya tidak ada: {', '.join(sorted(lebih)) or '-'}")
        lines.append(f"\nModel: benar {len(m & t)}, terlewat {len(t - m)}, salah tambah {len(m - t)}")
    return "\n\n".join(lines)


def run(img, guess, truth=None):
    prob, det, ov = analyze(img)
    pred = [CLASSES[k] for k in det]
    gallery = [(ov[k], f"{CLASSES[k]} ({prob[k]:.2f})") for k in ov]
    shown = sorted(set(pred) | set(truth or []), key=CLASSES.index)
    return compare_md(guess, pred, truth), gallery, prob_table(prob), cards_md(shown)


# ============================================================
# Mode latihan: soal dari data uji
# ============================================================
TEST = pd.read_csv(os.path.join(SPLIT_DIR, "test.csv"))
TEST = TEST[TEST.path.map(os.path.exists)].reset_index(drop=True)


def new_question():
    i = random.randrange(len(TEST))
    return Image.open(TEST.path[i]).convert("RGB"), i, [], "", [], None, ""


def answer_practice(idx, guess):
    if idx is None or idx < 0:
        return "Klik **Soal baru** dulu.", [], None, ""
    if not guess:
        return "Pilih minimal satu UKK dulu sebelum melihat jawaban. 🙂", [], None, ""
    row = TEST.iloc[int(idx)]
    truth = [c for c in CLASSES if row[c] == 1]
    return run(Image.open(row.path), guess, truth)


def answer_photo(img, guess):
    if img is None:
        return "Unggah foto dulu.", [], None, ""
    return run(img, guess)


# ============================================================
# UI
# ============================================================
with gr.Blocks(title="EfloScan") as app:
    gr.Markdown("# EfloScan\nLatihan mengenali **Ujud Kelainan Kulit (UKK)**. Tebak dulu, baru lihat umpan balik.")
    gr.Markdown(DISCLAIMER)

    with gr.Tab("Mode Latihan"):
        q_idx = gr.State(-1)
        with gr.Row():
            with gr.Column(scale=1):
                q_img = gr.Image(label="Soal", interactive=False, height=400)
                b_new = gr.Button("Soal baru", variant="secondary")
            with gr.Column(scale=1):
                q_guess = gr.CheckboxGroup(CLASSES, label="1. Tebakanmu: UKK apa saja yang terlihat?")
                b_ans = gr.Button("2. Lihat jawaban", variant="primary")
                q_cmp = gr.Markdown()
        q_gal = gr.Gallery(label="Heatmap Grad-CAM per UKK (area yang dilihat model)", columns=4, height=320)
        with gr.Row():
            q_tab = gr.Dataframe(label="Skor semua UKK", interactive=False)
            q_cards = gr.Markdown()
        b_new.click(new_question, None, [q_img, q_idx, q_guess, q_cmp, q_gal, q_tab, q_cards])
        b_ans.click(answer_practice, [q_idx, q_guess], [q_cmp, q_gal, q_tab, q_cards])
        app.load(new_question, None, [q_img, q_idx, q_guess, q_cmp, q_gal, q_tab, q_cards])

    with gr.Tab("Mode Foto"):
        with gr.Row():
            with gr.Column(scale=1):
                p_img = gr.Image(label="Foto lesi (kamera HP)", type="pil", sources=["upload", "webcam"], height=400)
            with gr.Column(scale=1):
                p_guess = gr.CheckboxGroup(CLASSES, label="Tebakanmu (opsional)")
                b_run = gr.Button("Analisis", variant="primary")
                p_cmp = gr.Markdown()
        p_gal = gr.Gallery(label="Heatmap Grad-CAM per UKK", columns=4, height=320)
        with gr.Row():
            p_tab = gr.Dataframe(label="Skor semua UKK", interactive=False)
            p_cards = gr.Markdown()
        b_run.click(answer_photo, [p_img, p_guess], [p_cmp, p_gal, p_tab, p_cards])

    gr.Markdown("<small>Model: EfficientNet-B0 multi-label, dilatih pada subset SkinCon. "
                "Foto yang diunggah tidak disimpan.</small>")

if __name__ == "__main__":
    lan = "--lan" in sys.argv
    app.launch(server_name="0.0.0.0" if lan else "127.0.0.1", inbrowser=True)
