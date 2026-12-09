"""
EfloScan - Step 6: Prediksi satu foto + heatmap Grad-CAM per UKK yang terdeteksi

Pakai untuk mengetes foto sendiri (mis. foto krusta) dan melihat apakah model
benar-benar melihat lesi.

Jalankan:  python 6_predict_gradcam.py path/ke/foto.jpg
Output  :  outputs/gradcam_<nama_file>.png
"""
import os
import sys
import json

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from config import OUT_DIR, CLASSES, IMG_SIZE
from common import EVAL_TF, build_model


class GradCAM:
    def __init__(self, model, layer):
        self.model, self.act, self.grad = model, None, None
        layer.register_forward_hook(self._hook)

    def _hook(self, module, inp, out):
        self.act = out
        out.register_hook(lambda g: setattr(self, "grad", g))

    def __call__(self, x, k):
        self.model.zero_grad()
        out = self.model(x)
        out[0, k].backward(retain_graph=True)
        w = self.grad.mean(dim=(2, 3), keepdim=True)
        cam = F.relu((w * self.act).sum(1, keepdim=True))
        cam = F.interpolate(cam, size=x.shape[-2:], mode="bilinear", align_corners=False)[0, 0]
        cam = cam - cam.min()
        return (cam / (cam.max() + 1e-8)).detach().cpu().numpy()


if __name__ == "__main__":
    if len(sys.argv) < 2:
        sys.exit("Pakai: python 6_predict_gradcam.py foto.jpg")
    path = sys.argv[1]
    model = build_model(pretrained=False)
    model.load_state_dict(torch.load(os.path.join(OUT_DIR, "efloscan_b0.pth"), map_location="cpu"))
    model.eval()
    th = json.load(open(os.path.join(OUT_DIR, "thresholds.json")))

    img = Image.open(path).convert("RGB")
    x = EVAL_TF(img).unsqueeze(0)
    with torch.no_grad():
        prob = torch.sigmoid(model(x))[0].numpy()

    print(f"\n{os.path.basename(path)}")
    print(f"{'UKK':8s} {'prob':>6s} {'thr':>5s}")
    for k in np.argsort(-prob):
        mark = "  <- TERDETEKSI" if prob[k] >= th[CLASSES[k]] else ""
        print(f"{CLASSES[k]:8s} {prob[k]:6.3f} {th[CLASSES[k]]:5.2f}{mark}")

    detected = [k for k in np.argsort(-prob) if prob[k] >= th[CLASSES[k]]] or [int(np.argmax(prob))]
    cam = GradCAM(model, model.features[-1])
    base = np.array(img.resize((IMG_SIZE, IMG_SIZE))) / 255.0
    fig, axes = plt.subplots(1, len(detected) + 1, figsize=(4 * (len(detected) + 1), 4))
    axes = np.atleast_1d(axes)
    axes[0].imshow(base); axes[0].set_title("Foto"); axes[0].axis("off")
    for a, k in zip(axes[1:], detected):
        h = cam(x.clone().requires_grad_(True), k)
        a.imshow(base); a.imshow(h, cmap="jet", alpha=0.4)
        a.set_title(f"{CLASSES[k]} ({prob[k]:.2f})"); a.axis("off")
    plt.tight_layout()
    out = os.path.join(OUT_DIR, f"gradcam_{os.path.splitext(os.path.basename(path))[0]}.png")
    plt.savefig(out, dpi=130)
    print(f"\nHeatmap: {out}")
    print("Catatan: EfloScan alat belajar, bukan alat diagnosis.")
