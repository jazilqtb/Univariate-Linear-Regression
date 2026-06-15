"""
model.py
--------
Implementasi Univariate Linear Regression dengan Gradient Descent dari nol.

Kelas LinearRegression mengenkapsulasi seluruh lifecycle model:
inisialisasi → training → evaluasi → simpan/muat.
"""

from __future__ import annotations

import os

import numpy as np


class LinearRegression:
    """
    Univariate Linear Regression menggunakan Gradient Descent.

    Model mempelajari parameter w (weight) dan b (bias) dari data training
    sehingga meminimalkan Mean Squared Error (MSE) menggunakan algoritma
    Gradient Descent.

    Formula prediksi: ŷ = w·x + b

    Parameters
    ----------
    learning_rate : float
        Ukuran langkah gradient descent. Default: 0.01.
    epochs : int
        Jumlah iterasi training. Default: 1000.

    Attributes
    ----------
    w : float
        Parameter weight hasil training.
    b : float
        Parameter bias hasil training.
    loss_history : list[float]
        Riwayat nilai cost function di setiap epoch.
    """

    def __init__(self, learning_rate: float = 0.01, epochs: int = 1000) -> None:
        self.learning_rate = learning_rate
        self.epochs = epochs
        self.w: float = 0.0
        self.b: float = 0.0
        self.loss_history: list[float] = []
        self._is_trained: bool = False

    # ------------------------------------------------------------------
    # Private helpers
    # ------------------------------------------------------------------

    def _predict_raw(self, X: np.ndarray) -> np.ndarray:
        """Menghitung prediksi linear: ŷ = w·X + b (tanpa validasi trained)."""
        return self.w * X + self.b

    def _compute_cost(self, X: np.ndarray, y: np.ndarray) -> float:
        """
        Menghitung cost function (MSE yang dibagi 2 untuk kemudahan turunan).

        J(w, b) = 1/(2m) · Σ (ŷᵢ - yᵢ)²
        """
        m = len(X)
        predictions = self._predict_raw(X)
        return float((1 / (2 * m)) * np.sum((predictions - y) ** 2))

    def _compute_gradients(
        self, X: np.ndarray, y: np.ndarray
    ) -> tuple[float, float]:
        """
        Menghitung gradien (turunan parsial) terhadap w dan b.

        ∂J/∂w = (1/m) · Σ (ŷᵢ - yᵢ) · xᵢ
        ∂J/∂b = (1/m) · Σ (ŷᵢ - yᵢ)
        """
        m = len(X)
        predictions = self._predict_raw(X)
        error = predictions - y
        dj_dw = float((1 / m) * np.sum(error * X))
        dj_db = float((1 / m) * np.sum(error))
        return dj_dw, dj_db

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def fit(self, X: np.ndarray, y: np.ndarray) -> LinearRegression:
        """
        Melatih model menggunakan Gradient Descent.

        Parameter w dan b diupdate di setiap epoch:
            w ← w - α · ∂J/∂w
            b ← b - α · ∂J/∂b

        Parameters
        ----------
        X : np.ndarray, shape (m,)
            Fitur input (satu variabel).
        y : np.ndarray, shape (m,)
            Target/label.

        Returns
        -------
        self
            Mengembalikan instance sendiri untuk method chaining.
        """
        self.w, self.b = 0.0, 0.0
        self.loss_history = []

        for _ in range(self.epochs):
            dj_dw, dj_db = self._compute_gradients(X, y)
            self.w -= self.learning_rate * dj_dw
            self.b -= self.learning_rate * dj_db
            self.loss_history.append(self._compute_cost(X, y))

        self._is_trained = True
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        """
        Memprediksi nilai y untuk input X.

        Parameters
        ----------
        X : np.ndarray
            Nilai fitur yang akan diprediksi.

        Returns
        -------
        np.ndarray
            Nilai prediksi ŷ.

        Raises
        ------
        RuntimeError
            Jika model belum di-training.
        """
        if not self._is_trained:
            raise RuntimeError(
                "Model belum di-training. Jalankan .fit() terlebih dahulu."
            )
        return self._predict_raw(np.asarray(X, dtype=float))

    def save(self, path: str) -> None:
        """
        Menyimpan parameter model ke file .npz (NumPy binary format).

        Parameters
        ----------
        path : str
            Path file tujuan (contoh: 'models/linear_regression.npz').

        Raises
        ------
        RuntimeError
            Jika model belum di-training.
        """
        if not self._is_trained:
            raise RuntimeError(
                "Model belum di-training. Jalankan .fit() terlebih dahulu."
            )
        dir_name = os.path.dirname(path)
        if dir_name:
            os.makedirs(dir_name, exist_ok=True)

        np.savez(
            path,
            w=np.array(self.w),
            b=np.array(self.b),
            loss_history=np.array(self.loss_history),
            learning_rate=np.array(self.learning_rate),
            epochs=np.array(self.epochs),
        )
        print(f"✅ Model tersimpan di: {path}")

    @classmethod
    def load(cls, path: str) -> LinearRegression:
        """
        Memuat model dari file .npz.

        Parameters
        ----------
        path : str
            Path file model (contoh: 'models/linear_regression.npz').

        Returns
        -------
        LinearRegression
            Instance model yang sudah ter-load.

        Raises
        ------
        FileNotFoundError
            Jika file tidak ditemukan.
        """
        if not os.path.exists(path):
            raise FileNotFoundError(f"File model tidak ditemukan: '{path}'")

        data = np.load(path)
        model = cls(
            learning_rate=float(data["learning_rate"]),
            epochs=int(data["epochs"]),
        )
        model.w = float(data["w"])
        model.b = float(data["b"])
        model.loss_history = data["loss_history"].tolist()
        model._is_trained = True
        print(f"✅ Model berhasil dimuat dari: {path}")
        return model

    def summary(self) -> None:
        """Menampilkan ringkasan konfigurasi dan parameter model."""
        status = "✅ Trained" if self._is_trained else "⏳ Untrained"
        print("=" * 40)
        print("       LinearRegression Summary")
        print("=" * 40)
        print(f"  Status        : {status}")
        print(f"  Learning Rate : {self.learning_rate}")
        print(f"  Epochs        : {self.epochs}")
        if self._is_trained:
            print(f"  w (weight)    : {self.w:.6f}")
            print(f"  b (bias)      : {self.b:.6f}")
            if self.loss_history:
                print(f"  Initial Cost  : {self.loss_history[0]:.6f}")
                print(f"  Final Cost    : {self.loss_history[-1]:.6f}")
        print("=" * 40)