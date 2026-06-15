# 📈 Univariate Linear Regression from Scratch

![Python](https://img.shields.io/badge/Python-3.10+-blue?logo=python&logoColor=white)
![NumPy](https://img.shields.io/badge/NumPy-1.24+-blue?logo=numpy&logoColor=white)
![Pytest](https://img.shields.io/badge/Tested%20with-Pytest-green?logo=pytest)
![License](https://img.shields.io/badge/License-MIT-green)
![Status](https://img.shields.io/badge/Status-Portfolio%20Ready-brightgreen)

Implementasi **Univariate Linear Regression** dan **Gradient Descent** dari nol menggunakan Python murni dan NumPy — tanpa library Machine Learning seperti scikit-learn. Proyek ini dibuat untuk mendemonstrasikan pemahaman mendalam tentang matematika di balik supervised learning, sekaligus menerapkan best practices software engineering: modularisasi kode, unit testing, dokumentasi, dan antarmuka CLI.

---

## 🛠️ Tech Stack

| | Teknologi | Kegunaan |
|---|---|---|
| <img src="https://img.shields.io/badge/-Python-3776AB?logo=python&logoColor=white&style=flat"> | Python 3.10+ | Bahasa utama |
| <img src="https://img.shields.io/badge/-NumPy-013243?logo=numpy&logoColor=white&style=flat"> | NumPy | Komputasi numerik (array, operasi vektor) |
| <img src="https://img.shields.io/badge/-Pandas-150458?logo=pandas&logoColor=white&style=flat"> | Pandas | I/O data CSV |
| <img src="https://img.shields.io/badge/-Matplotlib-11557c?logo=python&logoColor=white&style=flat"> | Matplotlib | Visualisasi regresi dan loss curve |
| <img src="https://img.shields.io/badge/-Pytest-0A9EDC?logo=pytest&logoColor=white&style=flat"> | Pytest | Unit testing (45 test cases) |

---

## 🗂️ Struktur Proyek

```
supervised_ml_portfolio/
│
├── data/
│   └── sample_data.csv          # Dataset sintetis (50 sampel, siap pakai)
│
├── models/
│   └── linear_regression.npz    # Pre-trained model (langsung bisa dipakai)
│
├── notebooks/
│   └── supervised_ml.ipynb      # Eksplorasi awal & visualisasi 3D cost surface
│
├── src/
│   ├── __init__.py              # Public API exports
│   ├── model.py                 # Class LinearRegression (fit, predict, save, load)
│   ├── metrics.py               # MSE, MAE, RMSE, R²
│   └── utils.py                 # Data generation, I/O, plotting
│
├── tests/
│   └── test_model.py            # 45 unit tests (model + metrics + utils)
│
├── main.py                      # Entry point CLI (train / evaluate / predict)
├── requirements.txt
├── .gitignore
└── DECISIONS.md                 # Catatan proses berpikir & keputusan desain
```

---

## 📋 Prerequisites

- Python 3.10 atau lebih baru
- Git

---

## 🚀 Installation

```bash
# 1. Clone repository
git clone https://github.com/username-anda/supervised_ml_portfolio.git
cd supervised_ml_portfolio

# 2. Buat dan aktifkan virtual environment
python -m venv .venv
source .venv/bin/activate        # Linux / macOS
# .venv\Scripts\activate         # Windows

# 3. Install dependensi
pip install -r requirements.txt
```

---

## 🎯 Usage / Getting Started

Proyek ini memiliki tiga mode utama yang diakses melalui CLI. Sebuah **pre-trained model** dan **sample dataset** sudah tersedia sehingga Anda bisa langsung mencoba mode `evaluate` dan `predict` tanpa harus training ulang.

### 1. Training

Melatih model dari data CSV dan menyimpan hasilnya ke file `.npz`.

```bash
# Training dengan default (lr=0.01, epochs=1000, data bawaan)
python main.py train

# Training dengan konfigurasi kustom
python main.py train --lr 0.005 --epochs 2000

# Training + simpan plot regresi
python main.py train --plot --plot-output results/regression.png

# Lihat semua opsi
python main.py train --help
```

Output yang diharapkan:
```
==================================================
🚀  TRAINING MODE
==================================================
📂 Data dimuat dari: data/sample_data.csv  (50 sampel)

🔄 Training dengan lr=0.01, epochs=1000 ...
✅ Training selesai!
========================================
       LinearRegression Summary
========================================
  Status        : ✅ Trained
  Learning Rate : 0.01
  Epochs        : 1000
  w (weight)    : -2.506942
  b (bias)      : 8.990503
  Initial Cost  : 86.121088
  Final Cost    : 0.010947
========================================

📊 Metrik pada Data Training:
   MAE  : 0.1287
   MSE  : 0.0219
   RMSE : 0.1480
   R²   : 0.9999
✅ Model tersimpan di: models/linear_regression.npz
```

### 2. Evaluate

Mengevaluasi performa model terhadap dataset.

```bash
# Evaluasi menggunakan model & data default
python main.py evaluate

# Evaluasi dengan model dan data kustom
python main.py evaluate --model models/linear_regression.npz --data data/sample_data.csv

# Evaluasi + simpan plot
python main.py evaluate --plot
```

### 3. Predict

Membuat prediksi untuk satu atau lebih nilai X melalui CLI.

```bash
# Prediksi satu nilai
python main.py predict --x 5.0

# Prediksi beberapa nilai sekaligus
python main.py predict --x -10.0 -5.0 0.0 5.0 10.0
```

Output:
```
🔮  PREDICTION MODE
   Model: w = -2.5069, b = 8.9905
   Formula: ŷ = -2.5069·x + (8.9905)

   ┌───────────────┬───────────────┐
   │      X        │   Prediksi ŷ  │
   ├───────────────┼───────────────┤
   │        5.0000 │       -3.5442 │
   └───────────────┴───────────────┘
```

### 4. Running Tests

```bash
# Jalankan semua test (45 test cases)
pytest tests/ -v

# Ringkas
pytest tests/ -v --tb=short

# Coverage (jika pytest-cov terinstall)
pytest tests/ --cov=src --cov-report=term-missing
```

---

## 🏗️ Arsitektur & Desain Sistem

### Diagram Alur

```
┌──────────────┐    ┌──────────────┐    ┌──────────────────────┐
│   main.py    │───▶│  src/utils   │    │   data/              │
│  (CLI Entry) │    │  generate_   │───▶│   sample_data.csv    │
│              │    │  load_       │    └──────────────────────┘
│  train ──────┼───▶│  save_data   │
│  evaluate ───┤    └──────────────┘    ┌──────────────────────┐
│  predict  ───┤                        │   models/            │
└──────┬───────┘    ┌──────────────┐    │   linear_regression  │
       │            │  src/model   │◀──▶│   .npz               │
       └───────────▶│ LinearReg.   │    └──────────────────────┘
                    │  .fit()      │
                    │  .predict()  │    ┌──────────────────────┐
                    │  .save()     │    │   src/metrics        │
                    │  .load()     │    │   mse, mae,          │
                    └──────────────┘    │   rmse, r2_score     │
                                        └──────────────────────┘
```

### Penjelasan Modul

| Modul | Tanggung Jawab |
|---|---|
| `src/model.py` | Kelas `LinearRegression` — lifecycle model dari fit hingga save/load |
| `src/metrics.py` | Fungsi evaluasi murni: MSE, MAE, RMSE, R² |
| `src/utils.py` | Data generation, CSV I/O, visualisasi (plotting) |
| `main.py` | CLI parser (`argparse`) dan pemanggilan subcommand |
| `tests/test_model.py` | 45 unit test yang menutupi semua modul utama |

### Algoritma: Gradient Descent

Model meminimalkan fungsi cost MSE dengan memperbarui parameter secara iteratif:

```
Forward pass:  ŷ = w·x + b

Cost function: J(w,b) = 1/(2m) · Σ(ŷᵢ - yᵢ)²

Gradients:     ∂J/∂w = (1/m) · Σ(ŷᵢ - yᵢ)·xᵢ
               ∂J/∂b = (1/m) · Σ(ŷᵢ - yᵢ)

Update rule:   w ← w - α · ∂J/∂w
               b ← b - α · ∂J/∂b
```

di mana `α` adalah learning rate dan `m` adalah jumlah sampel.

---

## 📖 Development Story

Proyek ini bukan sekadar tugas; ada proses berpikir dan keputusan desain yang cukup panjang di baliknya — mulai dari memilih pendekatan algoritma, merancang struktur kode, hingga menemukan dan memperbaiki tiga bug yang tidak terlihat di permukaan.

Untuk membaca selengkapnya — mengapa saya memilih gradient descent daripada normal equation, mengapa OOP, mengapa `.npz` untuk model persistence, dan bug apa saja yang ditemukan — silakan baca **[DECISIONS.md](./DECISIONS.md)**.

---

## 📬 Kontak

**[Nama Anda]**
- GitHub: [@username-anda](https://github.com/username-anda)
- LinkedIn: [linkedin.com/in/username-anda](https://linkedin.com/in/username-anda)
- Email: your.email@example.com

---

## 📄 License

Proyek ini menggunakan lisensi [MIT](LICENSE).