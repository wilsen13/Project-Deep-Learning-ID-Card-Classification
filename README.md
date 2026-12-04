# Klasifikasi Penggunaan ID Card Mahasiswa Menggunakan Convolutional Neural Network (CNN)

Implementasi proyek mata kuliah **IS794 Deep Learning (Kelas D)**, Program Studi Sistem Informasi, Universitas Multimedia Nusantara, oleh **Kelompok DOA IBU**.

---

## 📋 Overview

Kampus mewajibkan mahasiswa memakai ID card, tetapi pengecekan manual sulit dilakukan di lorong yang ramai. Kartunya kecil, talinya tipis, dan mudah tertukar dengan tali hoodie, kalung, atau lanyard tanpa kartu.

Proyek ini membangun model CNN yang mengklasifikasikan foto seseorang ke dalam dua kelas, **ID Card** dan **Non ID Card**. Selain mengejar skor, kami juga memeriksa apakah model benar-benar melihat kartu, bukan hal lain di foto.

- **Data:** 673 foto asli. Sebanyak 209 foto diambil sendiri di kampus UMN dan 464 foto dikumpulkan dari web lalu dikurasi.
- **Metode:** transfer learning dengan MobileNetV2 dan EfficientNetB0 (fine-tuning dua tahap), dibandingkan dengan CNN yang dilatih dari nol.
- **Hasil utama:** model D (MobileNetV2) mencapai akurasi test **93,6%**, macro F1 **0,936**, dan AUC **0,985**.

### Key Features

- **Enam eksperimen terkontrol (A–F):** membandingkan arsitektur, sumber data latih, class weight, dan input grayscale.
- **Evaluasi per sumber foto:** skor dilaporkan terpisah untuk foto kampus dan foto web, sehingga kelemahan model tidak tertutup oleh rata-rata.
- **Pemeriksaan overfitting:** selisih train dan test per sumber, ditambah model G yang hanya dilatih dengan foto web untuk menguji kemungkinan kebocoran data kampus.
- **Explainability:** Grad-CAM untuk melihat bagian foto yang dipakai model saat memutuskan.
- **Demo banyak orang:** YOLOv8n-pose mendeteksi setiap orang dan memotong area dada, lalu model mengklasifikasikan tiap orang. Antarmuka memakai Gradio.

---

## 🎯 Key Contributions

1. **Dataset primer** berisi foto mahasiswa di lingkungan kampus UMN, dilabeli di Roboflow. Foto kampus dibagi per setelan baju agar baju yang sama tidak muncul di dua split.
2. **Perbandingan sistematis** antara transfer learning dan CNN dari nol pada data kecil, termasuk pengaruh class weight dan grayscale.
3. **Bukti bahwa skor 100% di foto kampus bukan kebocoran data.** Model G, yang tidak pernah melihat foto kampus, tetap mencapai macro F1 0,983 pada 479 file foto kampus.
4. **Temuan shortcut learning.** Grad-CAM menunjukkan model kadang memakai tali lanyard sebagai petunjuk, sehingga lanyard tanpa kartu bisa terbaca sebagai ID Card. Temuan ini kami catat sebagai keterbatasan.

---

## Project Architecture / Research Workflow

Penelitian mengikuti alur CRISP-DM, dari Business Understanding sampai Deployment.

<p align="center">
  <img src="assets/architecture.png" alt="Arsitektur penelitian CRISP-DM">
</p>

---

## 🚀 Installation

Notebook dirancang untuk **Google Colab dengan GPU**. Untuk menjalankan di komputer sendiri:

### Requirements

- Python 3.10+
- TensorFlow 2.15+ (Keras)
- GPU dengan CUDA (disarankan untuk training)
- Pustaka lain ada di `requirements.txt`

### Setup

1. Clone repository:
```bash
git clone https://github.com/Zhidexx17/deep-learning-kelompok-template.git
cd deep-learning-kelompok-template
```

2. Buat environment:
```bash
conda create -n idcard python=3.10
conda activate idcard
```

3. Install dependencies:
```bash
pip install -r requirements.txt
```

---

## 📊 Dataset Preparation

### ID Card Classification v2

| Keterangan | Nilai |
|---|---|
| Sumber | Foto kampus diambil sendiri (data primer) dan foto web hasil crawling yang dikurasi |
| Platform | Roboflow, project `wilsen-gomes/id-card-classification-v2`, version 1 |
| Jumlah foto asli | 673 (209 kampus + 464 web) |
| Kelas | ID Card (345), Non ID Card (328) |
| Format | JPG, 320 × 320 px (resize "Fit, black edges") |
| Augmentasi | Hanya pada train, 3× per foto: flip, crop, rotasi, brightness, blur |

| Split | Foto asli | Persentase | File setelah augmentasi |
|---|---|---|---|
| Train | 457 | 67,9% | 1.371 |
| Valid | 107 | 15,9% | 107 |
| Test | 109 | 16,2% | 109 |

### Download

**Dataset:** [Roboflow Universe: id-card-classification-v2](https://universe.roboflow.com/wilsen-gomes/id-card-classification-v2)

Foto dataset tidak disimpan di repository ini karena memuat wajah mahasiswa dan foto dari web. Notebook mengunduh dataset langsung dari Roboflow. Simpan API key Roboflow kamu di **Colab Secrets** dengan nama `ROBOFLOW_API_KEY`.

Setelah diunduh (format *folder*), strukturnya:
```
id-card-classification-v2-1/
├── train/
│   ├── ID Card/
│   └── Non ID Card/
├── valid/
│   ├── ID Card/
│   └── Non ID Card/
└── test/
    ├── ID Card/
    └── Non ID Card/
```
Nama file foto kampus diawali `kampus_`, sedangkan foto web tidak. Awalan ini dipakai untuk evaluasi per sumber.

---

## 🏋️ Training

Seluruh training ada di `notebooks/IDCard_Classification_DOAIBU.ipynb`. Jalankan sel secara berurutan di Colab (Runtime → GPU).

| Parameter | Nilai |
|---|---|
| Ukuran input | 320 × 320 × 3 |
| Batch size | 32 |
| Optimizer | Adam, loss binary cross-entropy |
| Transfer learning tahap 1 | Backbone dibekukan, latih head, lr 1e-3, maks. 15 epoch |
| Transfer learning tahap 2 | Buka 40 lapisan teratas MobileNetV2 atau 60 lapisan teratas EfficientNetB0 (BatchNorm tetap beku), lr 1e-5, maks. 15 epoch |
| CNN dari nol (eksperimen C) | lr 3e-4, maks. 60 epoch |
| Callback | EarlyStopping dan ReduceLROnPlateau pada `val_loss` |
| Head | GlobalAveragePooling → Dropout 0,3 → Dense sigmoid (CNN dari nol memakai Dropout 0,4) |
| Seed | 42 |

| Kode | Arsitektur | Data latih | Class weight | Grayscale |
|---|---|---|---|---|
| A | EfficientNetB0 | kampus | – | – |
| B | EfficientNetB0 | kampus | ✓ | – |
| C | CNN dari nol | semua | ✓ | – |
| D | MobileNetV2 | semua | ✓ | – |
| E | EfficientNetB0 | semua | ✓ | – |
| F | MobileNetV2 | semua | ✓ | ✓ |

Demo memakai `notebooks/Demo_IDCard_DOAIBU.ipynb`. Notebook ini memuat model terbaik dari Google Drive, lalu menjalankan antarmuka Gradio. Link Gradio hanya aktif selama sel berjalan.

---

## 📊 Results

### Perbandingan eksperimen pada data test (109 foto)

| Kode | Akurasi | Macro F1 | Macro F1 kampus | Macro F1 web | Recall Non ID | AUC |
|---|---|---|---|---|---|---|
| A | 0,807 | 0,802 | 1,000 | 0,703 | 0,636 | 0,911 |
| B | 0,853 | 0,852 | 1,000 | 0,774 | 0,745 | 0,895 |
| C | 0,725 | 0,719 | 0,562 | 0,714 | 0,582 | 0,831 |
| **D** | **0,936** | **0,936** | **1,000** | **0,900** | **0,873** | **0,985** |
| E | 0,917 | 0,917 | 1,000 | 0,871 | 0,873 | 0,986 |
| F | 0,936 | 0,936 | 1,000 | 0,899 | 0,909 | 0,975 |

Model terbaik dipilih berdasarkan macro F1 validasi: **D (MobileNetV2)**. Interval kepercayaan bootstrap 95% untuk akurasi test model D adalah 89,0–98,2%.

<p align="center">
  <img src="assets/results/chart_hasil.png" alt="Macro F1 test foto kampus dan foto web per model" width="640">
  <img src="assets/results/cm_d.png" alt="Confusion matrix model D" width="280">
</p>

### Pemeriksaan overfitting

<p align="center">
  <img src="assets/results/chart_gap.png" alt="Selisih macro F1 train web dan test web" width="420">
</p>

- Model D hanya overfit ringan di foto web (selisih macro F1 train web dan test web 0,088).
- Model A dan B dilatih dengan foto kampus saja, sehingga mereka overfit ke kondisi kampus dan lemah di foto web.
- Skor 100% di foto kampus **bukan kebocoran data**. Model G, yang hanya dilatih dengan foto web, mencapai macro F1 0,983 pada 479 file foto kampus. Foto kampus memang lebih mudah karena framing dan latarnya seragam.

### Keterbatasan

Grad-CAM menunjukkan model kadang fokus pada tali lanyard, bukan kartunya. Akibatnya, lanyard tanpa kartu bisa terbaca sebagai ID Card. Perbaikannya perlu data tambahan berisi lanyard tanpa kartu di kelas Non ID Card.

---

## 🏗️ Project Structure

```
deep-learning-kelompok-template/
├── notebooks/
│   ├── IDCard_Classification_DOAIBU.ipynb   # EDA, training A–F, evaluasi, cek overfitting, Grad-CAM
│   └── Demo_IDCard_DOAIBU.ipynb             # Demo YOLOv8n-pose + Gradio dengan model terbaik
├── assets/
│   ├── architecture.png                     # Diagram alur CRISP-DM
│   └── results/                             # Grafik hasil untuk README
├── requirements.txt                         # Dependensi Python
├── LICENSE
└── README.md
```

---

## 📝 Citation

Proyek ini tidak terkait publikasi. Jika ingin merujuk:

```bibtex
@misc{doaibu2026idcard,
  title  = {Klasifikasi Penggunaan ID Card Mahasiswa Menggunakan Convolutional Neural Network (CNN)},
  author = {Julyana, Rafly Ahmad and Gomes, Wilsen and Alfarisi, Haris and Gunawan, Malvin and Raharjo, Filbert Rei Putra},
  year   = {2026},
  note   = {Proyek mata kuliah IS794 Deep Learning, Universitas Multimedia Nusantara},
  howpublished = {\url{https://github.com/Zhidexx17/deep-learning-kelompok-template}}
}
```

---

## 🙏 Acknowledgments

- Big Data Lab, Program Studi Sistem Informasi, Universitas Multimedia Nusantara (UMN).
- Monika Evelin Johan, S.Kom., M.M.S.I., dosen pengampu mata kuliah IS794 Deep Learning.
- Rekan mahasiswa UMN yang bersedia difoto untuk dataset.

---

## 📧 Contact

Kelompok DOA IBU:
- Rafly Ahmad Julyana (ketua)
- Wilsen Gomes
- Haris Alfarisi
- Malvin Gunawan
- Filbert Rei Putra Raharjo

Untuk pertanyaan, buka *issue* di repository ini atau hubungi ketua: rafly.ahmad@student.umn.ac.id

---

## 📜 License

Kode di repository ini dirilis dengan MIT License. Lihat file [LICENSE](LICENSE). Dataset tidak termasuk dalam lisensi ini.
