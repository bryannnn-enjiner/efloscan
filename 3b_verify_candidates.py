"""
EfloScan - Step 3b: Alat verifikasi kandidat (Gradio, buka di browser)

Untuk tiap gambar:
  - Centang SEMUA UKK yang terlihat (bukan cuma UKK yang disarankan).
    Contoh: plak dengan skuama di atasnya -> centang plak DAN skuama.
  - "Simpan & lanjut"   -> gambar dipakai untuk training dengan label yang dicentang
  - "Buang"             -> gambar tidak dipakai (buram, bukan lesi, ragu, dll.)
Progres tersimpan otomatis di data/candidates/verified.csv, jadi bisa dilanjut kapan saja.

Setelah selesai, jalankan ulang:  python 2_prepare_labels.py

Jalankan:  python 3b_verify_candidates.py
"""
import os

import pandas as pd
import gradio as gr

from config import CAND_DIR, CLASSES

CAND = os.path.join(CAND_DIR, "candidates.csv")
VER = os.path.join(CAND_DIR, "verified.csv")

cand = pd.read_csv(CAND)
cols = ["md5hash", "path", "label", "fitzpatrick_scale", "keep"] + CLASSES
ver = pd.read_csv(VER) if os.path.exists(VER) else pd.DataFrame(columns=cols)


def next_item():
    done = set(ver.md5hash)
    todo = cand[~cand.md5hash.isin(done)]
    if todo.empty:
        return None
    return todo.iloc[0]


def render():
    row = next_item()
    n_done = len(ver)
    if row is None:
        return None, [], f"Selesai! {n_done} gambar diverifikasi. Jalankan 2_prepare_labels.py", ""
    info = (f"**{n_done + 1} / {len(cand)}** · diagnosis asal: *{row.label}* "
            f"(hanya petunjuk, BUKAN label) · saran UKK: {row.suggested.replace('|', ', ')}")
    return row.path, row.suggested.split("|"), info, row.md5hash


def save(md5, labels, keep):
    global ver
    if not md5:
        return render()
    row = cand[cand.md5hash == md5].iloc[0]
    rec = {"md5hash": md5, "path": row.path, "label": row.label,
           "fitzpatrick_scale": row.fitzpatrick_scale, "keep": int(keep and len(labels) > 0)}
    rec.update({c: int(c in labels) for c in CLASSES})
    ver = pd.concat([ver, pd.DataFrame([rec])], ignore_index=True)
    ver.to_csv(VER, index=False)
    return render()


def undo():
    global ver
    if len(ver):
        ver = ver.iloc[:-1]
        ver.to_csv(VER, index=False)
    return render()


with gr.Blocks(title="EfloScan - Verifikasi Label") as app:
    gr.Markdown("## Verifikasi kandidat UKK\nCentang **semua** UKK yang terlihat pada foto.")
    info = gr.Markdown()
    md5 = gr.Textbox(visible=False)
    with gr.Row():
        img = gr.Image(type="filepath", height=480, label="Foto")
        with gr.Column():
            labels = gr.CheckboxGroup(CLASSES, label="UKK yang terlihat")
            b_keep = gr.Button("Simpan & lanjut", variant="primary")
            b_drop = gr.Button("Buang (tidak dipakai)")
            b_undo = gr.Button("Undo terakhir")
    outs = [img, labels, info, md5]
    app.load(render, None, outs)
    b_keep.click(lambda m, l: save(m, l, True), [md5, labels], outs)
    b_drop.click(lambda m, l: save(m, l, False), [md5, labels], outs)
    b_undo.click(undo, None, outs)

if __name__ == "__main__":
    app.launch(inbrowser=True)
