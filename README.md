# Sistem Klasifikasi Tingkat Kematangan Buah Mangga

Aplikasi web berbasis Streamlit untuk mengklasifikasikan tingkat kematangan buah
mangga (Ripe, Rotten, Unripe) menggunakan model Transfer Learning MobileNetV2,
dilengkapi mekanisme penolakan gambar yang bukan buah mangga.

## Struktur Proyek

Seluruh berkas berada langsung dalam satu folder yang sama (tanpa subfolder):

```
klasifikasi_mangga/
├── app.py
├── labels.json
├── mango_illustration.svg
├── mango_ripeness_mobilenetv2.keras
├── requirements.txt
└── metrics.json                 (opsional, untuk menampilkan akurasi hasil evaluasi)
```

`labels.json` berisi daftar nama kelas sesuai urutan indeks keluaran model, contoh:

```json
["Ripe", "Rotten", "Unripe"]
```

Penting: urutan pada `labels.json` harus sama persis dengan urutan kelas yang
digunakan saat pelatihan model (biasanya urutan alfabetis dari nama folder
dataset: Ripe, Rotten, Unripe). Jika urutannya tertukar, label yang
ditampilkan pada hasil klasifikasi akan salah meskipun model bekerja dengan
benar.

## Persyaratan Sistem

- Python versi 3.10 atau 3.11 (disarankan)
- pip (sudah termasuk dalam instalasi Python)
- Koneksi internet saat instalasi paket

## Langkah Instalasi dan Menjalankan Aplikasi

### 1. Buka terminal pada folder proyek

```
cd path/menuju/klasifikasi_mangga
```

### 2. (Disarankan) Buat dan aktifkan virtual environment

**Windows (PowerShell):**
```
python -m venv venv
venv\Scripts\activate
```

**macOS / Linux:**
```
python3 -m venv venv
source venv/bin/activate
```

Setelah aktif, nama `(venv)` akan muncul di awal baris terminal.

### 3. Instal seluruh dependensi

```
pip install -r requirements.txt
```

Proses instalasi TensorFlow dapat memakan waktu beberapa menit tergantung
kecepatan koneksi internet.

### 4. Pastikan berkas model dan label sudah ada

Pastikan `mango_ripeness_mobilenetv2.keras` dan `labels.json` sudah berada
pada folder yang sama dengan `app.py` (sesuai struktur di atas).

Opsional: buat berkas `metrics.json` pada folder yang sama berisi hasil
evaluasi model Anda, agar halaman Beranda dan Tentang menampilkan statistik
akurasi yang sebenarnya, contoh isinya:

```json
{
  "accuracy": 0.95,
  "precision": 0.94,
  "recall": 0.95,
  "f1_score": 0.94,
  "epochs": 20,
  "jumlah_data_latih": 1389,
  "jumlah_data_validasi": 162
}
```

Jika berkas ini tidak ada, aplikasi tetap berjalan normal dengan nilai
statistik default.

### 5. Jalankan aplikasi

```
streamlit run app.py
```

Terminal akan menampilkan alamat lokal seperti:

```
Local URL: http://localhost:8501
```

Aplikasi akan otomatis terbuka di peramban (browser) default. Jika tidak
terbuka secara otomatis, salin alamat tersebut ke peramban secara manual.

### 6. Menghentikan aplikasi

Kembali ke jendela terminal tempat aplikasi berjalan, lalu tekan `Ctrl + C`.

### 7. Menonaktifkan virtual environment (jika digunakan)

```
deactivate
```

## Catatan Penggunaan

- Apabila `mango_ripeness_mobilenetv2.keras` atau `labels.json` belum ada
  pada folder proyek, halaman Klasifikasi akan menampilkan pemberitahuan
  bahwa model belum siap digunakan, tanpa menyebabkan aplikasi berhenti
  berjalan.
- Ambang batas keyakinan untuk menolak gambar non-mangga dapat disesuaikan
  pada bagian `CONFIDENCE_THRESHOLD` dan `MARGIN_THRESHOLD` di berkas
  `app.py`.
- Bagian identitas pengembang pada halaman Kontak (nama, institusi, surel)
  perlu diisi secara manual pada berkas `app.py`, di dalam fungsi
  `halaman_kontak()`.
