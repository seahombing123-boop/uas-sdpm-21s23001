# Prediksi Sampel Perlu Periksa Ulang (UAS 21S4104)

Jalur: Manufaktur/Tangible. Penulis: Adiguna E. Sihombing (21S23001).

Repository: https://github.com/seahombing123-boop/uas-sdpm-21s23001
Colab: https://colab.research.google.com/drive/10newuJlKzzxEhP26Ke3p6AJLo18-RFZU
Video: https://youtu.be/8bDzum7khD4

## Masalah
Menandai sampel anggur yang perlu diperiksa ulang dari hasil uji fisikokimia.

## Data
UCI Wine Quality (id 186), https://doi.org/10.24432/C56S3T. Lisensi: CC BY 4.0. Diakses 2026-12-21.

## Metode
Logistic Regression, MLP, Deep MLP, Autoencoder + classifier.

## Cara menjalankan
1. `pip install -r requirements.txt`
2. Buka `notebooks/UAS_SDPM_Ben.ipynb` di Colab lalu Run all (atau `python SRC/uas_sdpm_ben.py`).

## Struktur folder
- `data/`: dataset gabungan dan kamus data
- `models/`: model dan scaler hasil pelatihan
- `notebooks/`: notebook Colab
- `SRC/`: skrip Python
- `REPORT/`: laporan (PDF dan Word)
- `presentation/`: slide
- `dashboard/`: workbook dashboard dan hasil model
- `gambar/`: gambar untuk laporan
- `Portofolio/`: draf unggahan LinkedIn

## Konfigurasi
Seed 42, split 60:20:20 stratified. Parameter tiap model ada pada notebook.

## Ringkasan eksperimen
- E1: Threshold 0,5 ke 0,3. Recall naik (0.643 menjadi 0.862), precision turun (0.667 menjadi 0.586), kecolongan 142 menjadi 55, alarm palsu 128 menjadi 242. F1 lebih tinggi pada kondisi baru.
- E2: Tanpa ke dengan scaling. Recall naik (0.274 menjadi 0.643), precision turun (0.82 menjadi 0.667), kecolongan 289 menjadi 142, alarm palsu 24 menjadi 128. F1 lebih tinggi pada kondisi baru.
- E3: 8 ke 128 neuron. Recall naik (0.631 menjadi 0.641), precision turun (0.677 menjadi 0.676), kecolongan 147 menjadi 143, alarm palsu 120 menjadi 122. F1 lebih tinggi pada kondisi baru.
- E4: Sigmoid ke ReLU. Recall turun (0.651 menjadi 0.643), precision turun (0.676 menjadi 0.667), kecolongan 139 menjadi 142, alarm palsu 124 menjadi 128. F1 lebih tinggi pada kondisi awal.
- E5: SGD ke Adam. Recall naik (0.482 menjadi 0.643), precision naik (0.625 menjadi 0.667), kecolongan 206 menjadi 142, alarm palsu 115 menjadi 128. F1 lebih tinggi pada kondisi baru.
- E6: 0,1 ke 0,001. Recall naik (0.543 menjadi 0.643), precision turun (0.701 menjadi 0.667), kecolongan 182 menjadi 142, alarm palsu 92 menjadi 128. F1 lebih tinggi pada kondisi baru.
- E7: 16 ke 256. Recall turun (0.631 menjadi 0.623), precision naik (0.668 menjadi 0.676), kecolongan 147 menjadi 150, alarm palsu 125 menjadi 119. F1 lebih tinggi pada kondisi awal.
- E8: 30 ke 300 epoch. Recall naik (0.588 menjadi 0.608), precision turun (0.68 menjadi 0.634), kecolongan 164 menjadi 156, alarm palsu 110 menjadi 140. F1 lebih tinggi pada kondisi awal.
- E9: Dropout 0 ke 0,4. Recall naik (0.603 menjadi 0.611), precision naik (0.637 menjadi 0.669), kecolongan 158 menjadi 155, alarm palsu 137 menjadi 120. F1 lebih tinggi pada kondisi baru. Selisih loss validasi dan latih 0.539 menjadi 0.080.
- E10: Bobot kelas 1 dari 1 ke 2. Recall naik (0.643 menjadi 0.814), precision turun (0.667 menjadi 0.597), kecolongan 142 menjadi 74, alarm palsu 128 menjadi 219. F1 lebih tinggi pada kondisi baru.

## Hasil
Proyek ini memprediksi sampel yang perlu diperiksa ulang dari 5320 sampel unik. Model terpilih adalah Deep dengan threshold 0.2. Pada data uji diperoleh recall 0.904, precision 0.533, F1 0.67, dan ROC-AUC 0.825.

Model dipilih karena biayanya paling rendah di data validasi (asumsi kecolongan 5 kali alarm palsu). Selisih antarmodel pada threshold 0,5 kecil dan hanya diuji pada satu pembagian data, sehingga belum dapat disimpulkan bahwa satu model pasti lebih unggul. Pada threshold 0.2, 674 dari 1064 sampel uji (63%) ditandai untuk diperiksa ulang, termasuk 315 alarm palsu. Kapasitas uji ulang perlu dipastikan sebelum aturan ini dipakai.

## Keterbatasan
Data hanya anggur vinho verde dari satu wilayah, label berasal dari penilaian sensorik, batas mutu dan biaya merupakan asumsi, pembagian data hanya sekali, dan model belum diuji di pabrik.

## Memuat model
`joblib.load('models/scaler.pkl')` dan `keras.models.load_model('models/model_mlp.keras')`. Model hanya untuk pembelajaran, bukan keputusan mutu tanpa pemeriksaan manusia. Nilai acak pada GPU dapat sedikit berbeda.

## Penggunaan AI
Penggunaan AI: asisten AI (Claude) digunakan untuk membantu menyusun kode awal, draf laporan, slide, dan naskah video. Penulis mengetik ulang dan menjalankan kode di Google Colab, merekam video, serta memeriksa seluruh hasil sendiri.

## Catatan berkas
- `requirements.txt` berisi pustaka utama yang dipakai proyek ini.
- `requirements_colab_freeze.txt` adalah hasil `pip freeze` lengkap dari lingkungan Google Colab saat notebook dijalankan, sebagai catatan versi.
- `models/` berisi model dan scaler hasil pelatihan di Colab (`model_lr.pkl`, `scaler.pkl`, `model_mlp.keras`, `model_deep.keras`, `encoder.keras`, `model_ae.keras`).
- `data/winequality_gabungan.csv` adalah gabungan data anggur merah dan putih dari UCI Wine Quality.
