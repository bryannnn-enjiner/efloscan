# EfloScan – Deteksi Ujud Kelainan Kulit (UKK), multi-label 11 kelas

Pipeline sesuai proposal: SkinCon (Fitzpatrick17k) untuk latih/validasi/uji, DDI untuk uji eksternal
per warna kulit, EfficientNet-B0 multi-label, loss berbobot, threshold per kelas, Grad-CAM.

## Urutan menjalankan
```bash
pip install -r requirements.txt          # torch: pilih versi CUDA dari pytorch.org kalau pakai GPU
python 1_download_data.py                # anotasi + gambar yang link-nya masih hidup
python 2_prepare_labels.py               # pemetaan konsep -> 11 UKK, split 70:15:15 (iterative stratification)
python 3_mine_candidates.py              # (opsional) kandidat data tambahan untuk kelas langka
python 3b_verify_candidates.py           # (opsional) verifikasi manual di browser, lalu ulangi step 2
python 4_train.py                        # training + threshold per kelas
python 5_evaluate.py                     # metrik per kelas, per warna kulit, grafik F1
python 6_predict_gradcam.py foto.jpg     # tes satu foto + heatmap
```

## Gambar
- Link DermaAmin (~76% Fitzpatrick17k) sudah mati; hanya Atlas Dermatologico yang bisa diunduh otomatis.
  Untuk data lengkap: isi form di https://github.com/mattgroh/fitzpatrick17k atau copy folder gambar
  yang sudah ada ke `data/fitz17k_img/` (nama file `<md5hash>.jpg`), lalu ulangi step 1–2.
- DDI: unduh manual dari https://ddi-dataset.github.io/ → extract ke `data/ddi_img/`.

## Kenapa "plak" mendominasi
Di SkinCon, 61% gambar berlabel plak, sementara urtika < 1%. Penanganan di pipeline ini:
multi-label (sigmoid), `pos_weight` per kelas / focal loss, WeightedRandomSampler, dan threshold
per kelas dari validasi. Cek kolom `diprediksi_positif` vs `positif_asli` di `outputs/metrics_test.csv`.

## Catatan data tambahan
Kandidat step 3 dipilih dari DIAGNOSIS, dan diagnosis ≠ UKK. Wajib diverifikasi (centang semua UKK
yang terlihat). Data terverifikasi hanya masuk TRAIN; test set tidak berubah.

EfloScan adalah alat belajar, bukan alat diagnosis.
