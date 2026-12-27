# 🏨 Hotel Review Sentiment Analysis
### BiLSTM vs DistilBERT — Klasifikasi Sentimen Ulasan Hotel di Eropa

[![Python 3.13](https://img.shields.io/badge/python-3.13-blue.svg)](https://www.python.org/downloads/)
[![TensorFlow 2.22](https://img.shields.io/badge/TensorFlow-2.22-orange.svg)](https://www.tensorflow.org/)
[![Flask 3.1](https://img.shields.io/badge/Flask-3.1-lightgrey.svg)](https://flask.palletsprojects.com/)
[![Transformers 4.57](https://img.shields.io/badge/🤗_Transformers-4.57-yellow.svg)](https://huggingface.co/docs/transformers)

<div align="center">
  <img src="https://img.shields.io/badge/BiLSTM_Accuracy-94.53%25-blue" alt="BiLSTM Accuracy">
  <img src="https://img.shields.io/badge/DistilBERT_Accuracy-96.43%25-brightgreen" alt="DistilBERT Accuracy">
  <img src="https://img.shields.io/badge/Dataset-59.997_ulasan-purple" alt="Dataset">
  <img src="https://img.shields.io/badge/Models-2-orange" alt="Models">
</div>

---

## 📋 Daftar Isi
- [Overview](#-overview)
- [Dataset](#-dataset)
- [Preprocessing](#-preprocessing-notebook-01)
- [Model BiLSTM](#-model-bilstm-notebook-02)
- [Model DistilBERT](#-model-distilbert-notebook-03)
- [Perbandingan Model](#-perbandingan-model-notebook-04)
- [Web App (Flask)](#-web-app-flask)
- [Live Demo](#-live-demo)
- [Instalasi & Menjalankan](#-instalasi--menjalankan)
- [Struktur Project](#-struktur-project)
- [Teknologi](#-teknologi)
- [Keterbatasan](#-keterbatasan)
- [Referensi](#-referensi)
- [Kontributor](#-kontributor)

---

## 🎯 Overview

Project ini mengimplementasikan sistem **klasifikasi sentimen ulasan hotel** menggunakan dua pendekatan deep learning yang berbeda:
- **BiLSTM** — model berbasis Recurrent Neural Network yang dilatih dari nol
- **DistilBERT** — model Transformer pre-trained yang di-*fine-tune* (transfer learning)

Kedua model dibandingkan secara adil pada dataset yang **identik**, lalu divisualisasikan melalui **web app Flask** yang interaktif dengan fitur penjelasan kata (LIME).

### 📖 Latar Belakang dan Tujuan

Ulasan tamu adalah sumber umpan balik terbesar bagi industri perhotelan, tetapi jumlahnya terlalu banyak untuk dibaca satu per satu. Klasifikasi sentimen otomatis membantu pengelola hotel memahami kepuasan tamu dengan cepat.

Tujuan project ini:
1. Membangun pipeline data teks yang bersih dan seimbang dari dataset ulasan hotel berskala besar.
2. Membandingkan model yang dilatih dari nol (BiLSTM) dengan model transfer learning (DistilBERT) pada data dan data test yang sama.
3. Menyajikan hasilnya dalam aplikasi web interaktif, lengkap dengan penjelasan kata berpengaruh (XAI) dan penanganan ulasan yang ambigu.

### 🎓 Konteks Akademik
- **Mata Kuliah**: Praktikum Machine Learning — Semester 7
- **Institusi**: Laboratorium Informatika, Universitas Muhammadiyah Malang
- **Project Type**: Ujian Akhir Praktikum (UAP)
- **Tipe Data**: Teks (Text Data)

### 🌟 Highlights
- ✅ Dua model deep learning dari pendekatan berbeda (from-scratch vs transfer learning)
- ✅ Dataset 59.997 ulasan seimbang dari 515.738 data asli
- ✅ Evaluasi komprehensif: accuracy, precision, recall, F1, confusion matrix
- ✅ Uji signifikansi statistik (McNemar's test)
- ✅ Penjelasan prediksi berbasis LIME
- ✅ Web app Flask interaktif dengan landing page & dark mode
- ✅ Keputusan **Netral / Ambigu** ketika kedua model tidak sepakat (aturan di aplikasi, bukan kelas hasil training)

---

## 📊 Dataset

### Informasi Dataset
- **Sumber**: [515K Hotel Reviews Data in Europe](https://www.kaggle.com/datasets/jiashenliu/515k-hotel-reviews-data-in-europe) (Kaggle / Booking.com)
- **Data Asli**: 515.738 baris ulasan dari 1.492 hotel mewah di Eropa (jumlah nama hotel unik pada berkas; deskripsi Kaggle menyebut 1.493)
- **Periode**: 2015–2017
- **Kolom yang digunakan**: `Positive_Review` dan `Negative_Review` (teks dan label); `Hotel_Name` dan `Reviewer_Score` hanya untuk EDA
- **Lisensi dataset**: CC0 (domain publik)
- **Pembentukan label**: isi `Positive_Review` → label 1 (Positif), isi `Negative_Review` → label 0 (Negatif), tanpa pelabelan manual

### Struktur Data Asli
```
   Hotel_Name                  Negative_Review                        Positive_Review         Reviewer_Score
0  Hotel Arena   I am so angry that i made this post available...   Only the park outside ...   2.9
1  Hotel Arena   No Negative                                         No real complaints ...      7.5
2  Hotel Arena   Rooms are nice but for elderly a bit difficul...   Location was good ...       7.1
3  Hotel Arena   My room was dirty and I was afraid to walk ba...   Great location ...          3.8
```

```
Ukuran data: (515738, 4)

Missing value per kolom:
Hotel_Name         0
Negative_Review    0
Positive_Review    0
Reviewer_Score     0

Jumlah hotel unik      : 1492
Jumlah placeholder "No Positive": 35946
Jumlah placeholder "No Negative": 127890
```

---

## 🔧 Preprocessing (Notebook 01)

### Alur Preprocessing

```
515.738 baris raw
     ↓
Pisah kolom Positive/Negative → labeling (1/0)
     ↓  Total: 1.031.476 baris
Buang placeholder & low-info  → -197.716
Buang terlalu pendek/panjang  → -62.620
Buang label bentrok           → -18.671
Buang duplikat                → -41.299
     ↓  Sisa: 711.170 baris
Ambil 30.000 per kelas (balanced sampling)
     ↓  Total: 60.000
Buang baris kosong setelah pembersihan teks → -3
     ↓  Total akhir: 59.997
Split 80/10/10
```

### Output Preprocessing

```
Train:  47997 baris | positif = 50.00%
Val  :   6000 baris | positif = 50.00%
Test :   6000 baris | positif = 50.00%
```

### Dua Versi Teks

Setiap ulasan memiliki dua representasi:

| Versi | Digunakan untuk | Perlakuan |
|-------|----------------|-----------|
| `text_raw` | DistilBERT | Hanya hapus URL & whitespace, biarkan tokenizer HuggingFace menangani sisanya |
| `text_lstm` | BiLSTM | Lowercase, expand contraction, hapus stopword (kata negasi seperti *not*, *no*, *never* dipertahankan), hanya huruf |

```
=== Contoh POSITIF ===
RAW : Comfy pillows and good bus routes but still a distance for central London Good variety of food for breakfast
LSTM: comfy pillows good bus routes but still distance central london good variety food breakfast

RAW : Location is awesome Only 2minutes walk to metro sation u4 and u6 Very friendly staff and nice rooms
LSTM: location awesome only minutes walk metro sation u u very friendly staff nice rooms

=== Contoh NEGATIF ===
RAW : Parking expensive extra
LSTM: parking expensive extra

RAW : Bathroom needed a little upgrading
LSTM: bathroom needed little upgrading
```

### Statistik Panjang Teks

```
            mean   50%    max
label
0 (Negatif)  26.95  17.0  250.0
1 (Positif)  20.57  13.0  247.0
```

### File Output

```
Tersimpan di: /content/drive/MyDrive/UAP-ML/data
['train.csv', 'val.csv', 'test.csv']
```

---

## 🧠 Model BiLSTM (Notebook 02)

### Arsitektur

```
Input (integer sequence, panjang 39)
         ↓
Embedding(vocab=19441, dim=128, mask_zero=True)
         ↓
Bidirectional LSTM(units=64, merge_mode='concat')  → output: 128
         ↓
Dropout(0.4)
         ↓
Dense(64, activation='relu')
         ↓
Dropout(0.4)
         ↓
Dense(1, activation='sigmoid')
```

### Konfigurasi Training

| Hyperparameter | Nilai |
|----------------|-------|
| Vocabulary size | 19.441 (maks. 20.000) |
| MAX_LEN (persentil 95) | 39 token |
| Embedding dim | 128 |
| LSTM units | 64 |
| Dropout | 0.4 |
| Batch size | 128 |
| Learning rate | 0.001 (Adam) |
| Max epochs | 10 |
| Early stopping | patience=2, monitor val_loss |

### Tokenisasi

```
Ukuran vocabulary: 19441
10 token pertama: ['', '[UNK]', 'room', 'very', 'staff', 'hotel', 'not', 'location', 'breakfast', 'good']

Teks   : well located boutique hotel friendly staff well equipped rooms
Indeks : [ 44 195 680   5  13   4  44 555  15   0   0   0   0   0   0]

X_train: (47997, 39) | X_val: (6000, 39) | X_test: (6000, 39)
```

### Training Log

```
Epoch 1/10
375/375 ━━━━━━━━━━━━━━━━━━━━ 13s — accuracy: 0.9276 — loss: 0.2087 — val_accuracy: 0.9452 — val_loss: 0.1558
Epoch 2/10
375/375 ━━━━━━━━━━━━━━━━━━━━  5s — accuracy: 0.9568 — loss: 0.1333 — val_accuracy: 0.9460 — val_loss: 0.1557
Epoch 3/10
375/375 ━━━━━━━━━━━━━━━━━━━━  7s — accuracy: 0.9657 — loss: 0.1068 — val_accuracy: 0.9460 — val_loss: 0.1716
Epoch 4/10
375/375 ━━━━━━━━━━━━━━━━━━━━  5s — accuracy: 0.9708 — loss: 0.0835 — val_accuracy: 0.9418 — val_loss: 0.2091

Waktu training: 0.5 menit | epoch berjalan: 4
(EarlyStopping berhenti di epoch 4; model terbaik = epoch 2)
```

> **Catatan overfitting**: mulai epoch 3, train loss terus turun (0.21 → 0.08) namun val loss naik (0.1557 → 0.2091) — tanda overfitting ringan. EarlyStopping berhasil menyimpan bobot terbaik (epoch 2).

### Evaluasi pada Data Test

```
Test Loss: 0.1557 | Test Accuracy: 0.9453

Classification Report
              precision    recall  f1-score   support
     Negatif     0.9360    0.9560    0.9459      3000
     Positif     0.9550    0.9347    0.9447      3000
    accuracy                         0.9453      6000
   macro avg     0.9455    0.9453    0.9453      6000
weighted avg     0.9455    0.9453    0.9453      6000

Prediksi benar : 5672 / 6000
Prediksi salah : 328  / 6000
```

### Contoh Prediksi BiLSTM

```
Positif (99.22%) | The staff were incredibly friendly and the room was spotless.
Negatif (98.59%) | The room was dirty and the staff were rude. Never again.
Positif (70.19%) | Location was great but the breakfast was not good.
Negatif (79.98%) | Not bad at all, we really enjoyed our stay.
```

> Contoh ke-3 bernada campuran (pujian dan keluhan), sehingga keyakinan model rendah (70%). Contoh ke-4 diprediksi Negatif oleh **kedua** model padahal bermakna positif; hal ini berkaitan dengan label noise pada dataset (lihat bagian Perbandingan Model).

### Contoh Prediksi Salah (Keyakinan Tinggi)

```
=== Contoh Prediksi SALAH dengan keyakinan tinggi (5 teratas) ===
True: Negatif | Pred: Positif (1.00) | Location great comfortable room friendly staff Good value for London
True: Negatif | Pred: Positif (1.00) | Had a fantastic weekend break Hotel set in great location lovely and clean and extremely comfortable bed
True: Negatif | Pred: Positif (1.00) | Excellent staff lovely
True: Negatif | Pred: Positif (1.00) | Comfortable and big rooms
True: Negatif | Pred: Positif (1.00) | Location and quiet room Good breakfast
```

> Kesalahan ini kemungkinan besar disebabkan label noise: ulasan tersebut ditulis di kolom *Negative_Review* padahal isinya bernada positif. Ini kandidat noise pada data, bukan kesalahan murni model.

---

## 🤖 Model DistilBERT (Notebook 03)

### Arsitektur

```
distilbert-base-uncased (pre-trained, 66.36M params)
         ↓
pre_classifier — Dense(768→768, relu)
         ↓
Dropout(0.1)
         ↓
classifier — Dense(768→2, linear)
```

```
Model: "tf_distil_bert_for_sequence_classification"
_________________________________________________________________
 Layer (type)                Output Shape          Param #
=================================================================
 distilbert (TFDistilBert)   multiple              66,362,880
 pre_classifier (Dense)      multiple                 590,592
 classifier (Dense)          multiple                   1,538
 dropout_39 (Dropout)        multiple                       0
=================================================================
Total params: 66,955,010 (255.41 MB)
Trainable params: 66,955,010 (255.41 MB)
```

### Konfigurasi Training

| Hyperparameter | Nilai |
|----------------|-------|
| Base model | `distilbert-base-uncased` |
| MAX_LEN (persentil 95) | 77 token WordPiece |
| Batch size | 32 |
| Learning rate | 2e-5 (Adam) |
| Max epochs | 3 |
| Early stopping | patience=1, monitor val_loss |

### Tokenisasi WordPiece

```
Rata-rata token: 26.9 | median: 18
MAX_LEN        : 77
Ulasan utuh (tidak terpotong): 95.0%

Teks input : well located boutique hotel friendly staff well equipped rooms
Token IDs  : [101, 2092, 2284, 24611, 3309, 5379, 3095, 2092, 6055, 4734, 102, 0, 0, 0, 0]
Tokens     : ['[CLS]', 'well', 'located', 'boutique', 'hotel', 'friendly', 'staff', 'well', 'equipped', 'rooms', '[SEP]', '[PAD]', ...]
```

### Training Log

```
Epoch 1/3
1500/1500 — 528s 308ms/step — loss: 0.1372 — accuracy: 0.9549 — val_loss: 0.1217 — val_accuracy: 0.9583
Epoch 2/3
1500/1500 — 430s 287ms/step — loss: 0.0883 — accuracy: 0.9732 — val_loss: 0.1269 — val_accuracy: 0.9635

Waktu training: 16.0 menit | epoch berjalan: 2
(EarlyStopping berhenti di epoch 2; model terbaik = epoch 1 → val_loss 0.1217)
```

> **Overfitting ringan**: val loss naik tipis di epoch 2 (0.1217 → 0.1269) sementara train loss terus turun (0.1372 → 0.0883), meskipun val accuracy naik (95.83% → 96.35%). EarlyStopping mengembalikan bobot epoch 1 (val_loss terbaik). Gejalanya jauh lebih ringan dibanding BiLSTM.

### Evaluasi pada Data Test

```
Test Loss: 0.1141 | Test Accuracy: 0.9643

Classification Report
              precision    recall  f1-score   support
     Negatif     0.9499    0.9803    0.9649      3000
     Positif     0.9797    0.9483    0.9638      3000
    accuracy                         0.9643      6000
   macro avg     0.9648    0.9643    0.9643      6000
weighted avg     0.9648    0.9643    0.9643      6000

Prediksi benar : 5786 / 6000
Prediksi salah : 214  / 6000
```

### Contoh Prediksi DistilBERT

```
Positif (99.47%) | The staff were incredibly friendly and the room was spotless.
Negatif (97.98%) | The room was dirty and the staff were rude. Never again.
Negatif (76.43%) | Location was great but the breakfast was not good.
Negatif (85.54%) | Not bad at all, we really enjoyed our stay.
```

> Kalimat ke-3 bernada campuran: DistilBERT menilai Negatif dengan keyakinan rendah (76%), sedangkan BiLSTM menilai Positif (70%), sehingga kedua model berbeda pendapat. Kalimat ke-4 ("Not bad at all, we really enjoyed our stay") bermakna positif namun diprediksi Negatif oleh **kedua** model, konsisten dengan temuan label noise pada bagian Perbandingan Model.

---

## 🆚 Perbandingan Model (Notebook 04)

### Ringkasan Metrik

| Model | Accuracy | Precision (macro) | Recall (macro) | F1 (macro) | Test Loss | Parameter | Waktu Training |
|-------|----------|-------------------|----------------|------------|-----------|-----------|----------------|
| **DistilBERT** | **96.43%** | **96.48%** | **96.43%** | **96.43%** | **0.1141** | 66.955.010 | 15.97 menit |
| **BiLSTM** | 94.53% | 94.55% | 94.53% | 94.53% | 0.1557 | 2.595.585 | 0.51 menit |

### Visualisasi Perbandingan

**Perbandingan Metrik (Accuracy, Precision, Recall, F1)**
![Perbandingan metrik](app/static/figures/metric_comparison.png)

**Confusion Matrix Kedua Model**
![Confusion matrix kedua model](app/static/figures/confusion_matrices.png)

### Confusion Matrix (Data Test)

| | BiLSTM: Pred Negatif | BiLSTM: Pred Positif | DistilBERT: Pred Negatif | DistilBERT: Pred Positif |
|---|---|---|---|---|
| **Aktual Negatif** | 2.868 | 132 | 2.941 | 59 |
| **Aktual Positif** | 196 | 2.804 | 155 | 2.845 |

### Analisis Kesalahan

```
Jumlah kesalahan pada data test: BiLSTM = 328 | DistilBERT = 214

                   Kondisi  Jumlah  Persen
            Keduanya benar    5614   93.6%
            Keduanya salah     156    2.6%
    Hanya BiLSTM benar (b)      58    1.0%
Hanya DistilBERT benar (c)     172    2.9%
```

### Uji Signifikansi (McNemar's Test)

```
Uji McNemar (exact): b = 58, c = 172, p-value = 2.68e-14
Selisih kedua model SIGNIFIKAN (p < 0.05)
```

### Kasus Keduanya Salah (Kandidat Label Noise)

```
=== Keduanya SALAH — keyakinan tertinggi (8 dari 156 kasus) ===
True: Negatif | BiLSTM: Positif (1.00) | DistilBERT: Positif (1.00)
    Location great comfortable room friendly staff Good value for London
True: Negatif | BiLSTM: Positif (1.00) | DistilBERT: Positif (1.00)
    Excellent staff lovely
True: Negatif | BiLSTM: Positif (1.00) | DistilBERT: Positif (1.00)
    Lovely staff and environment very classy
True: Negatif | BiLSTM: Positif (1.00) | DistilBERT: Positif (1.00)
    Location and quiet room Good breakfast
True: Negatif | BiLSTM: Positif (1.00) | DistilBERT: Positif (0.99)
    Comfortable and big rooms
True: Positif | BiLSTM: Negatif (1.00) | DistilBERT: Negatif (0.99)
    Lacked some attention to technical details Specifically battery missing from TV buttons and basin did not drain properly
```

> Delapan kasus dengan keyakinan tertinggi dari 156 kasus "keduanya salah" menunjukkan pola yang sama: teks bernada positif berlabel Negatif (dan sebaliknya). Ini kandidat **label noise**, karena label berasal dari kolom tempat tamu menulis. Hanya sampel teratas yang diperiksa; seluruh 156 kasus belum ditinjau satu per satu.

### Bukti Label Noise: Frasa vs Kelas (Data Train)

Untuk menguji dugaan di atas, dihitung di kelas mana sebuah frasa muncul pada data train:

| Frasa | Muncul di Negatif | Muncul di Positif | % di kelas Negatif |
|-------|-------------------|-------------------|--------------------|
| *not bad* | 22 | 13 | 62,9% |
| *nothing to complain* | 21 | 7 | 75,0% |
| *no complaints* | 32 | 29 | 52,5% |
| *could not fault* | 5 | 29 | 14,7% |
| *enjoyed our stay* | 11 | 51 | 17,7% |
| *would recommend* | 24 | 112 | 17,6% |
| *highly recommend* | 11 | 190 | 5,5% |
| *very friendly* | 54 | 1.306 | 4,0% |
| *was dirty* | 73 | 1 | 98,6% |
| *not good* | 235 | 4 | 98,3% |

Frasa yang jelas positif atau negatif berperilaku sesuai harapan (*highly recommend* hanya 5,5% di kelas Negatif, *not good* 98,3%). Namun frasa bernada positif seperti *not bad* dan *nothing to complain* justru lebih sering muncul di kelas Negatif. Jumlah kemunculannya kecil, sehingga ini **indikasi**, bukan bukti pasti.

### Kasus DistilBERT Benar, BiLSTM Salah

```
=== DistilBERT BENAR, BiLSTM SALAH (8 dari 172 kasus) ===
True: Negatif | BiLSTM: Positif (1.00) | DistilBERT: Negatif (0.53)
    It was very quiet and comfortable right near the hop on hop off bus stop but a little removed from the city centre
True: Negatif | BiLSTM: Positif (1.00) | DistilBERT: Negatif (0.53)
    Everything was superb Staff was very helpful Unfortunately we stayed during the error of electricity when it was on and off for a few days and the alarm went off...
True: Negatif | BiLSTM: Positif (0.99) | DistilBERT: Negatif (0.67)
    We stayed here for our wedding night was a lovely hotel check in staff were great My husband left his wedding ring at the hotel in our room by the coffee machine...
True: Positif | BiLSTM: Negatif (0.99) | DistilBERT: Positif (0.82)
    The internet worked very well just as internet should neither too fast nor too slow The room was clean ish The tv was of a size...
```

> Pada 8 contoh teratas, DistilBERT benar pada ulasan panjang dan bernada campuran, tetapi keyakinannya sering rendah (0.53–0.67), artinya keputusan tipis. Rincian akurasi berdasarkan panjang teks ada pada grafik `accuracy_by_length.png`.

**Akurasi Berdasarkan Panjang Teks**
![Akurasi berdasarkan panjang teks](app/static/figures/accuracy_by_length.png)

> DistilBERT secara konsisten lebih unggul pada ulasan panjang dibanding BiLSTM, karena mekanisme self-attention mampu menangkap hubungan antar kata di seluruh kalimat, bukan hanya urutan lokal.

### Kesimpulan Perbandingan

```
1. DistilBERT lebih akurat 1.90 poin persentase (94.53% vs 96.43%).
2. DistilBERT membuat 114 kesalahan lebih sedikit dari 6000 data test (35% lebih sedikit error).
3. Parameter: BiLSTM 2.595.585 vs DistilBERT 66.955.010 (DistilBERT 26× lebih besar).
4. Waktu training: BiLSTM 0.51 menit vs DistilBERT 15.97 menit.
5. Kedua model sama-sama salah pada 156 data (2.6%) — ini kandidat label noise.
```

### Kekuatan & Kelemahan

| Model | ✅ Kekuatan | ⚠️ Kelemahan | 💡 Kapan Digunakan |
|-------|------------|--------------|-------------------|
| **DistilBERT** | Akurasi lebih tinggi dan selisihnya signifikan (McNemar p = 2.68e-14); memanfaatkan pre-training pada korpus besar dan self-attention | 26× lebih besar, 31× lebih lambat dilatih, butuh GPU untuk training | Ketika akurasi adalah prioritas utama |
| **BiLSTM** | Sangat ringan (2.6M params), training < 1 menit, tidak butuh pre-trained weights | Akurasi lebih rendah; mulai overfit lebih awal (val loss naik sejak epoch 3) | Ketika sumber daya terbatas (kecepatan inferensi belum diukur terpisah) |

---

## 🌐 Web App (Flask)

### Fitur Utama

- **Landing Page Interaktif** — animasi floating bubbles contoh ulasan, statistik dataset
- **Tab Analisis** — input teks bebas, contoh 1-klik, prediksi real-time dari kedua model
- **Verdict Card** — keputusan akhir dari kesepakatan kedua model; menampilkan **Netral / Ambigu** (banner kuning) jika kedua model berbeda pendapat atau keyakinan salah satu model < 70%, disertai rincian tiap model
- **LIME Explanation** — visualisasi kata berpengaruh (hijau = dorong Positif, merah = dorong Negatif)
- **Tab Perbandingan Model** — bar chart metrik, tabel ringkasan, grafik evaluasi
- **Tab Tentang** — penjelasan dataset, model, dan keterbatasan
- **Dark Mode** — otomatis mengikuti preferensi sistem

### Aturan Netral / Ambigu

Model hanya dilatih untuk **2 kelas**. "Netral / Ambigu" adalah **aturan di level aplikasi**, bukan kelas ketiga hasil training:

| Kondisi | Hasil |
|---------|-------|
| Kedua model sepakat dan keyakinan keduanya ≥ 70% | Positif atau Negatif |
| Kedua model berbeda pendapat | **Netral / Ambigu** |
| Kedua model sepakat, tetapi keyakinan salah satunya < 70% | **Netral / Ambigu** |

Ambang 70% dipilih secara manual (variabel `AMBIGUOUS_BELOW` di `app/app.py`) dan belum dikalibrasi. Akurasi untuk kategori ini tidak dievaluasi.

### Endpoint API

| Endpoint | Method | Fungsi |
|----------|--------|--------|
| `/` | GET | Halaman utama (index.html) |
| `/healthz` | GET | Status server & model termuat |
| `/api/status` | GET | Metrik & info model |
| `/api/predict` | POST | Prediksi sentimen |
| `/api/explain` | POST | Penjelasan kata (LIME) |

### Contoh Response `/api/predict`

```json
{
  "text": "The staff were incredibly friendly and the room was spotless.",
  "results": {
    "bilstm": {
      "label": "Positif",
      "prob_positive": 0.9922,
      "confidence": 0.9922,
      "latency_ms": 511.3,
      "name": "BiLSTM"
    },
    "distilbert": {
      "label": "Positif",
      "prob_positive": 0.9947,
      "confidence": 0.9947,
      "latency_ms": 225.8,
      "name": "DistilBERT"
    }
  },
  "verdict": {
    "kind": "positive",
    "label": "Positif",
    "confidence": 0.9934,
    "reason": "Kedua model sepakat menilai Positif dengan keyakinan rata-rata 99%."
  },
  "agree": true
}
```

> `latency_ms` pada panggilan pertama mencakup pemanasan model (*warm-up*), sehingga tidak bisa dipakai untuk membandingkan kecepatan inferensi kedua model.

---

## 🌐 Live Demo

### 🎉 Coba Sekarang

**[🚀 Buka Aplikasi](https://achrizqynur--hotel-sentiment-web.us-east.modal.run)**

> Aplikasi di-deploy di **Modal** (serverless). Akses pertama bisa memakan waktu sekitar 1 menit karena model sedang dimuat. Setelah itu langsung responsif.

### Model DistilBERT

Model DistilBERT yang digunakan tersedia di Hugging Face Hub:
**[achrizqy/hotel-sentiment-distilbert](https://huggingface.co/achrizqy/hotel-sentiment-distilbert)**

---

## 🚀 Instalasi & Menjalankan

### Prasyarat
- Python 3.13 (versi yang diuji; modul menyarankan Python 3.10 atau lebih tinggi)
- RAM 8GB+ (untuk memuat DistilBERT)
- GPU opsional (hanya diperlukan saat training ulang)

### Langkah 1 — Clone Repository
```bash
git clone https://github.com/achmadrizqy/UAP-ML-Sentimen-Ulasan-Hotel.git
cd UAP-ML-Sentimen-Ulasan-Hotel
```

### Langkah 2 — Install Dependensi
```bash
python -m venv .venv
.venv\Scripts\activate      # Windows (Mac/Linux: source .venv/bin/activate)
pip install -r app/requirements.txt
```

Versi yang sudah terbukti berjalan:
```
tensorflow==2.22.1
keras==3.15.1
tf_keras==2.22.0
transformers==4.57.6
tokenizers==0.22.2
huggingface_hub==0.36.2
safetensors==0.8.0
flask==3.1.3
lime==0.2.0.1
numpy==2.4.3
```

### Langkah 3 — Siapkan Model

Struktur yang dibutuhkan aplikasi:

```
app/models/bilstm_model.keras                              ← model BiLSTM (ada di repository)
app/models/distilbert_tokenizer/                           ← tokenizer DistilBERT (ada di repository)
app/models/distilbert_model/                               ← model DistilBERT (TIDAK ada di GitHub)
app/assets/vocab.json                                      ← vocabulary BiLSTM
app/assets/config.json                                     ← konfigurasi BiLSTM
app/assets/distilbert_config.json                          ← konfigurasi DistilBERT
```

Model **DistilBERT (±255 MB) tidak ada di GitHub** karena batas 100 MB per file. Unduh dari **[[ISI: link Hugging Face Hub atau Google Drive]]**, lalu letakkan isinya di `app/models/distilbert_model/`. Alternatifnya, latih ulang lewat notebook 03. `app.py` otomatis mengenali folder bersarang hasil ekstrak zip.

### Langkah 4 — Jalankan Server
```bash
cd app
python app.py
```

Buka browser di **http://127.0.0.1:5000**

Output saat server berhasil start:
```
[OK]   BiLSTM dimuat dalam 9.9 detik
[OK]   DistilBERT dimuat dalam 3.1 detik
 * Serving Flask app 'app'
 * Running on http://127.0.0.1:5000
```

### Melatih Ulang dari Nol (Opsional)
Jalankan notebook secara berurutan di Google Colab (GPU direkomendasikan):
```
Source Code/01_preprocessing_done.ipynb   ← siapkan data
Source Code/02_model_bilstm_done.ipynb    ← latih BiLSTM (~1 menit)
Source Code/03_model_distilbert_done.ipynb ← latih DistilBERT (~16 menit, butuh GPU)
Source Code/04_perbandingan_done.ipynb    ← analisis & grafik perbandingan
```

---

## 📁 Struktur Project

```
UAP-ML-Sentimen-Ulasan-Hotel/
├── .gitignore
├── README.md
│
├── Source Code/
│   ├── 01_preprocessing_done.ipynb     ← cleaning & split data
│   ├── 02_model_bilstm_done.ipynb      ← training BiLSTM
│   ├── 03_model_distilbert_done.ipynb  ← fine-tuning DistilBERT
│   └── 04_perbandingan_done.ipynb      ← analisis & visualisasi perbandingan
│
└── app/
    ├── app.py                          ← Flask backend (routes, model loading, LIME)
    ├── requirements.txt                ← dependensi dengan versi pin
    │
    ├── assets/
    │   ├── config.json                 ← {max_len:39, vocab_size:19441, ...}
    │   ├── distilbert_config.json      ← {max_len:77, base_model:distilbert-base-uncased}
    │   ├── preprocess_text.py          ← clean_raw() & clean_lstm() (sama persis dengan training)
    │   └── vocab.json                  ← vocabulary BiLSTM (19.441 token)
    │
    ├── models/
    │   ├── bilstm_model.keras          ← bobot BiLSTM (Keras 3 format)
    │   ├── distilbert_model/           ← bobot DistilBERT (format Hugging Face; tidak ada di GitHub)
    │   └── distilbert_tokenizer/       ← tokenizer WordPiece DistilBERT
    │
    ├── results/
    │   ├── bilstm_metrics.json         ← metrik evaluasi BiLSTM
    │   └── distilbert_metrics.json     ← metrik evaluasi DistilBERT
    │
    ├── static/
    │   ├── css/style.css               ← styling (glassmorphism, dark mode, animasi)
    │   ├── js/app.js                   ← frontend logic (tabs, predict, LIME render)
    │   ├── fonts/                      ← Plus Jakarta Sans (self-hosted, SIL OFL)
    │   └── figures/
    │       ├── metric_comparison.png
    │       ├── confusion_matrices.png
    │       └── accuracy_by_length.png
    │
    └── templates/
        └── index.html                  ← landing page + app (3 tab)
```

---

## 🧰 Teknologi

### Deep Learning
![TensorFlow](https://img.shields.io/badge/TensorFlow-2.22-orange?logo=tensorflow)
![Keras](https://img.shields.io/badge/Keras-3.15-red?logo=keras)
![HuggingFace](https://img.shields.io/badge/🤗_Transformers-4.57-yellow)

### Web Framework
![Flask](https://img.shields.io/badge/Flask-3.1-lightgrey?logo=flask)

### Explainability
![LIME](https://img.shields.io/badge/LIME-0.2.0.1-green)

### Data Processing
![NumPy](https://img.shields.io/badge/NumPy-2.4-blue?logo=numpy)
![Pandas](https://img.shields.io/badge/Pandas-2.x-darkblue?logo=pandas)
![Scikit--learn](https://img.shields.io/badge/scikit--learn-1.x-orange?logo=scikit-learn)
![NLTK](https://img.shields.io/badge/NLTK-stopwords-blue)
![SciPy](https://img.shields.io/badge/SciPy-McNemar-8CAAE6?logo=scipy)

### Visualization
![Matplotlib](https://img.shields.io/badge/Matplotlib-3.x-blue)

---

## 📈 Keterbatasan

- Model hanya dilatih pada ulasan **bahasa Inggris** tentang hotel mewah di Eropa.
- Label berasal dari kolom tempat ulasan ditulis, bukan penilaian manusia, sehingga mengandung **label noise** (lihat Perbandingan Model).
- Tidak ada kelas Netral. "Netral / Ambigu" hanyalah aturan di aplikasi dengan ambang 70% yang belum dikalibrasi.
- Waktu training diukur di lingkungan Google Colab; kecepatan inferensi belum diukur terpisah.
- Pengembangan lanjutan: kelas Netral dengan pelabelan manusia, kalibrasi ambang, ensemble kedua model, dan dukungan bahasa Indonesia.

---

## 📚 Referensi

### Dataset
- Liu, J. (2017). *515K Hotel Reviews Data in Europe*. Kaggle. [Link](https://www.kaggle.com/datasets/jiashenliu/515k-hotel-reviews-data-in-europe)

### Model
- Sanh, V., et al. (2019). *DistilBERT, a distilled version of BERT: smaller, faster, cheaper and lighter*. arXiv:1910.01108. [Link](https://arxiv.org/abs/1910.01108)
- Schuster, M., & Paliwal, K. (1997). *Bidirectional Recurrent Neural Networks*. IEEE Transactions on Signal Processing.
- Hochreiter, S., & Schmidhuber, J. (1997). *Long Short-Term Memory*. Neural Computation, 9(8).

### Explainability
- Ribeiro, M. T., et al. (2016). *"Why Should I Trust You?": Explaining the Predictions of Any Classifier*. KDD 2016. [Link](https://arxiv.org/abs/1602.04938)

---

## 👥 Kontributor

### Tim Project
- **Achmad Rizqy Nur** (202310370311430) — Model training, preprocessing, Flask app, dokumentasi

### Pengampu
- Laboratorium Informatika, Universitas Muhammadiyah Malang

---

<div align="center">


| Metrik | BiLSTM | DistilBERT |
|--------|--------|-----------|
| 🎯 Accuracy | 94.53% | **96.43%** |
| 📊 F1 (macro) | 94.53% | **96.43%** |
| ⚡ Training time | **0.51 menit** | 15.97 menit |
| 📦 Parameters | **2.6 juta** | 67 juta |
| ❌ Errors (6000 test) | 328 | **214** |

</div>

---

**Last Updated**: Desember 2026 | **Version**: 1.0.0
