# 🧠 Design Decisions & Development Log

> Dokumen ini berisi catatan proses berpikir, alasan di balik setiap keputusan arsitektur, dan tantangan yang saya hadapi selama membangun proyek ini. Tujuannya bukan untuk menjelaskan kode, melainkan untuk mendokumentasikan *mengapa* kode ditulis seperti itu — sesuatu yang jarang terlihat dari sekadar melihat repository.

---

## 1. Mengapa Membuat Ini?

Saya sudah bisa menulis `from sklearn.linear_model import LinearRegression` dan mendapatkan model dalam dua baris. Tapi pertanyaan yang mengganggu saya adalah: *kalau saya hanya mengandalkan library, apakah saya benar-benar memahami apa yang terjadi?*

Proyek ini dimulai dari keputusan sederhana: saya ingin membuktikan kepada diri sendiri bahwa saya mengerti matematika di balik gradient descent — turunan parsial, cost function, update rule — bukan hanya memakai API-nya. Notebook `supervised_ml.ipynb` adalah langkah pertama eksplorasi itu.

Setelah notebook berjalan, langkah berikutnya adalah mengubahnya menjadi sesuatu yang bisa digunakan orang lain — dan itu jauh lebih sulit dari yang saya bayangkan.

---

## 2. Keputusan: Gradient Descent vs Normal Equation

Untuk regresi linear dengan satu variabel, ada dua pendekatan untuk menemukan parameter optimal:

**Normal Equation** (solusi analitik):
```
θ = (XᵀX)⁻¹ · Xᵀy
```
Ini memberikan solusi eksak dalam satu langkah. Tidak perlu iterasi.

**Gradient Descent** (solusi iteratif):
Memperbarui w dan b secara bertahap menggunakan turunan dari cost function.

**Mengapa saya memilih Gradient Descent?**

Dua alasan utama: Pertama, Gradient Descent adalah fondasi hampir semua algoritma Machine Learning modern — termasuk Neural Networks dan Deep Learning. Memahaminya secara mendalam jauh lebih berharga jangka panjang. Kedua, Normal Equation tidak skalabel: kompleksitasnya O(n³) karena operasi inversi matriks, yang menjadi masalah serius pada dataset besar. Gradient Descent, sebaliknya, skalabel ke jutaan parameter.

Untuk proyek eksplorasi seperti ini, memilih metode yang lebih sulit tetapi lebih fundamental adalah keputusan yang tepat.

---

## 3. Keputusan: Fungsional vs OOP

Kode awal di notebook sepenuhnya fungsional — serangkaian fungsi lepas seperti `f_wb()`, `compute_gradients()`, `gradient_descent()`. Ini cukup untuk eksplorasi.

Namun ketika diubah menjadi library yang bisa digunakan orang lain, pendekatan fungsional memiliki masalah:

- State tersebar (variabel `w` dan `b` ada di mana-mana)
- Tidak ada enkapsulasi — user harus tahu urutan pemanggilan fungsi yang benar
- Model tidak bisa "dibawa" dari satu tempat ke tempat lain (tidak ada objek yang mewakilinya)

**Solusi: Kelas `LinearRegression`**

Dengan OOP, model menjadi satu entitas yang memiliki state-nya sendiri. Lifecycle menjadi jelas:

```python
model = LinearRegression(learning_rate=0.01, epochs=1000)
model.fit(X, y)          # training
y_pred = model.predict(X)  # inference
model.save("models/lr.npz") # persistence
```

Method chaining (`model.fit(X, y)` mengembalikan `self`) juga membuat kode lebih ekspresif:
```python
model = LinearRegression(epochs=2000).fit(X, y)
```

Ini juga konsisten dengan interface scikit-learn yang sudah familiar di komunitas Python ML.

---

## 4. Keputusan: Model Persistence dengan `.npz`

Setelah training, ada kebutuhan untuk menyimpan model agar tidak perlu training ulang setiap kali. Ada beberapa opsi:

| Format | Kelebihan | Kekurangan |
|---|---|---|
| `pickle` | Simpel, bisa simpan objek apapun | Security risk, tidak portable antar versi Python |
| `JSON` | Human-readable | Tidak efisien untuk array besar |
| `numpy .npz` | Efisien, aman, portable | Perlu serialisasi manual |
| `joblib` | Standard scikit-learn | Tambah dependency |

**Pilihan: NumPy `.npz`**

Karena model ini hanya menyimpan beberapa nilai numerik (`w`, `b`, `loss_history`, hyperparameter), `.npz` adalah pilihan ideal. Format ini native NumPy, tidak ada security risk, dan tidak membutuhkan library tambahan di luar NumPy yang memang sudah dipakai.

Satu tradeoff: saya harus menulis serialisasi manual:
```python
np.savez(path, w=self.w, b=self.b, loss_history=..., ...)
```
vs `pickle` yang bisa langsung `dump(self, file)`. Tapi tradeoff ini worth it dari sisi keamanan dan portabilitas.

---

## 5. Keputusan: Struktur Modul

Kode awal semua ada dalam satu notebook. Refactor ke tiga modul terpisah:

```
src/model.py    → LinearRegression class
src/metrics.py  → MSE, MAE, RMSE, R²
src/utils.py    → Data generation, I/O, plotting
```

**Prinsip yang diikuti: Single Responsibility Principle.**

Setiap modul punya satu alasan untuk berubah. Jika saya ingin mengganti library visualisasi dari Matplotlib ke Plotly, hanya `utils.py` yang perlu diubah. Jika saya ingin menambah metrik baru, hanya `metrics.py`. Ini membuat kode lebih mudah di-maintain dan di-test secara terpisah.

Awalnya saya juga mempertimbangkan untuk memasukkan plotting langsung ke dalam kelas `LinearRegression`. Ini saya tolak karena visualisasi bukan tanggung jawab model — model hanya bertanggung jawab untuk belajar dari data, bukan untuk menampilkan hasilnya.

---

## 6. Keputusan: CLI dengan `argparse`

Target akhir proyek ini adalah agar orang lain bisa menggunakan model tanpa perlu membaca kode. CLI adalah solusi paling universal untuk ini.

**Desain subcommand:**
```
python main.py train    → melatih model
python main.py evaluate → mengevaluasi model  
python main.py predict  → membuat prediksi
```

Saya memilih pola subcommand (seperti `git`, `docker`) dibanding satu command besar dengan banyak flag karena:
1. Setiap subcommand punya set argumen yang berbeda dan spesifik
2. `--help` per subcommand lebih informatif
3. Lebih mudah dikembangkan — bisa tambah subcommand baru tanpa mengubah yang lama

---

## 7. Bug yang Ditemukan & Diperbaiki

Proses refactor mengungkap tiga bug yang tidak terlihat saat kode hanya dijalankan di notebook:

### Bug #1: `f_wb` tidak di-import di `utils.py` → `NameError`

```python
# utils.py original
def plot_regression(X, y, w, b, title="Linear Regression"):
    plt.plot(X, f_wb(X, w, b), ...)  # ← f_wb tidak di-import!
```

`utils.py` memanggil `f_wb()` yang didefinisikan di `model.py`, tapi tidak pernah mengimportnya. Di notebook ini tidak terlihat karena semua fungsi didefinisikan dalam sel yang sama. Refactor ke modul terpisah langsung mengekspos bug ini.

**Fix:** Hapus dependency dengan menghitung langsung: `y_pred = w * X + b`

### Bug #2: `np.random.uniform(low, high)` dengan `low > high` → `ValueError`

```python
# utils.py original
noise = np.random.uniform(-((w0 * X[30]) / 2), ((w0 * X[30]) / 2), size=n)
```

Ketika `w0 * X[30]` bernilai negatif (yang sering terjadi karena `w0` bisa negatif), argumen `low` menjadi positif dan `high` menjadi negatif — melanggar kontrak `np.random.uniform`.

Saya menemukan bug ini dengan mensimulasikan kondisi dengan `np.random.seed(42)`:
```
w0 = -2.509, X[30] = 2.245
→ (w0 * X[30]) / 2 = -2.816
→ np.random.uniform(2.816, -2.816)  ← ValueError!
```

**Fix:** `noise_range = abs((w0 * X[n // 2]) / 2)`

### Bug #3: Hardcoded index `X[30]` → `IndexError` untuk `n < 31`

Bug ini adalah konsekuensi langsung dari Bug #2. Bahkan setelah menggunakan `abs()`, index `[30]` masih hardcoded dan akan crash jika user memanggil `generate_data(n=20)`.

Ini terungkap ketika unit test memanggil `generate_data(n=30)` dan `generate_data(n=10)`:
```
IndexError: index 30 is out of bounds for axis 0 with size 10
```

**Fix:** Gunakan index relatif: `X[n // 2]` (titik tengah array, selalu valid)

### Bug #4 (Notebook): Formula R² yang salah

Di notebook, fungsi `r2` memiliki bug subtle di denominator:
```python
# notebook: SALAH
r2 = 1 - (np.sum((fwb - yi)**2) / np.sum((fwb - np.mean(yi))**2))
#                                              ^^^
#                                   Harusnya yi, bukan fwb!
```

Formula R² yang benar:
```
R² = 1 - SS_res/SS_tot
SS_res = Σ(yᵢ - ŷᵢ)²      ← residual
SS_tot = Σ(yᵢ - ȳ)²       ← total variance
```

Versi `metrics.py` sudah benar. Unit test `test_uses_y_true_mean_in_denominator` secara eksplisit memvalidasi ini.

---

## 8. Keputusan: Testing Strategy

Saya memutuskan menulis 45 unit test yang dikelompokkan dalam 6 class:

1. **TestLinearRegressionInit** — memastikan inisialisasi benar
2. **TestLinearRegressionFit** — memastikan training berjalan dan konvergen
3. **TestLinearRegressionPredict** — memastikan prediksi akurat dan error di-handle
4. **TestLinearRegressionSaveLoad** — memastikan persistence bekerja end-to-end
5. **TestMetrics** (MSE, MAE, RMSE, R²) — memastikan formula matematika benar
6. **TestUtils** — memastikan data I/O reliable

Filosofi testing yang saya ikuti:

- **Test behavior, bukan implementation** — test memeriksa *apa* yang dilakukan fungsi, bukan *bagaimana* implementasinya
- **Test edge cases** — `predict()` sebelum `fit()` harus raise error, bukan silent return
- **Test mathematical correctness** — `test_uses_y_true_mean_in_denominator` memvalidasi formula R² eksplisit untuk mencegah bug regresi
- **Test dengan known values** — `mse([1,2,3], [2,3,4])` harus 1.0, bukan "kira-kira 1"

---

## 9. Pelajaran yang Dipetik

**Refactoring mengungkap bug yang tidak terlihat.** Tiga dari empat bug di atas tidak terlihat sama sekali di notebook karena semua dijalankan dalam satu sesi. Memisahkan ke modul dan menulis tests adalah cara paling efektif untuk menemukan bug tersembunyi.

**Unit tests adalah dokumentasi yang bisa di-execute.** `test_fit_converges_to_correct_params` menjelaskan bahwa `LinearRegression(lr=0.01, epochs=2000)` harus konvergen dengan toleransi error ≤ 5% — informasi yang tidak ada di docstring manapun.

**Single Responsibility membuat debugging lebih mudah.** Ketika ada bug di prediksi, saya tahu persis di mana melihat: `src/model.py`, bukan mencari di seluruh codebase.

**CLI memaksa saya berpikir dari perspektif user.** Saat membuat argparse, saya bertanya: "Apa yang akan user ketik pertama kali?" Ini menghasilkan default yang reasonable (`--data data/sample_data.csv`, `--model models/linear_regression.npz`) sehingga user bisa langsung `python main.py train` tanpa perlu membaca semua opsi.