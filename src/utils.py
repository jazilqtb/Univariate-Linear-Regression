"""
utils.py
--------
Fungsi utilitas untuk data generation, I/O, dan visualisasi.

Modul ini sengaja dipisahkan dari model.py dan metrics.py agar
setiap modul punya tanggung jawab yang tunggal (Single Responsibility Principle).
"""

from __future__ import annotations

import os

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

# Gunakan backend non-interaktif agar kompatibel di environment
# tanpa display (server, WSL tanpa X11, CI pipeline).
# Diganti ke 'TkAgg' atau 'Qt5Agg' jika ingin window interaktif.
matplotlib.use("Agg")


# ---------------------------------------------------------------------------
# Data Generation
# ---------------------------------------------------------------------------


def generate_data(
    n: int = 50, seed: int = 42
) -> tuple[np.ndarray, np.ndarray, float, float]:
    """
    Membuat dataset sintetis untuk regresi linear univariat.

    Data dibuat dengan rumus: y = w₀·x + b₀ + noise
    di mana w₀ dan b₀ adalah parameter acak, dan noise adalah
    gangguan acak yang proporsional terhadap skala data.

    Catatan implementasi: noise_range menggunakan abs() untuk memastikan
    lower bound selalu ≤ upper bound pada np.random.uniform().

    Parameters
    ----------
    n : int
        Jumlah titik data. Default: 50.
    seed : int
        Random seed untuk reproduktibilitas. Default: 42.

    Returns
    -------
    X : np.ndarray, shape (n,)
        Fitur input, terdistribusi merata di [-10, 10].
    y : np.ndarray, shape (n,)
        Target output dengan noise.
    w0 : float
        Parameter weight sebenarnya (ground truth).
    b0 : float
        Parameter bias sebenarnya (ground truth).
    """
    np.random.seed(seed)
    X = np.linspace(-10, 10, n)
    w0 = np.random.uniform(-10, 10)
    b0 = np.random.uniform(-10, 10)

    # abs() mencegah low > high yang menyebabkan ValueError.
    # Gunakan X[n//2] (titik tengah) bukan X[30] yang hardcoded
    # agar fungsi bekerja untuk sembarang nilai n.
    noise_range = abs((w0 * X[n // 2]) / 2)
    noise = np.random.uniform(-noise_range, noise_range, size=n)

    y = w0 * X + b0 + noise
    return X, y, w0, b0


# ---------------------------------------------------------------------------
# Data I/O
# ---------------------------------------------------------------------------


def save_data(X: np.ndarray, y: np.ndarray, path: str) -> None:
    """
    Menyimpan dataset ke file CSV.

    Parameters
    ----------
    X : np.ndarray
        Array fitur input.
    y : np.ndarray
        Array target output.
    path : str
        Path file tujuan (contoh: 'data/sample_data.csv').
    """
    dir_name = os.path.dirname(path)
    if dir_name:
        os.makedirs(dir_name, exist_ok=True)

    df = pd.DataFrame({"X": X, "y": y})
    df.to_csv(path, index=False)
    print(f"✅ Data tersimpan di: {path}  ({len(X)} baris)")


def load_data(path: str) -> tuple[np.ndarray, np.ndarray]:
    """
    Memuat dataset dari file CSV.

    File CSV harus memiliki kolom 'X' dan 'y'.

    Parameters
    ----------
    path : str
        Path file CSV.

    Returns
    -------
    X : np.ndarray
        Array fitur input.
    y : np.ndarray
        Array target output.

    Raises
    ------
    FileNotFoundError
        Jika file tidak ditemukan.
    KeyError
        Jika kolom 'X' atau 'y' tidak ada.
    """
    if not os.path.exists(path):
        raise FileNotFoundError(f"File data tidak ditemukan: '{path}'")

    df = pd.read_csv(path)
    if "X" not in df.columns or "y" not in df.columns:
        raise KeyError("File CSV harus memiliki kolom 'X' dan 'y'.")

    return df["X"].values, df["y"].values


# ---------------------------------------------------------------------------
# Visualisasi
# ---------------------------------------------------------------------------


def plot_regression(
    X: np.ndarray,
    y: np.ndarray,
    w: float,
    b: float,
    title: str = "Univariate Linear Regression",
    save_path: str | None = None,
) -> None:
    """
    Memplot scatter data dan garis regresi hasil training.

    Parameters
    ----------
    X : np.ndarray
        Array fitur input.
    y : np.ndarray
        Array target aktual.
    w : float
        Parameter weight model.
    b : float
        Parameter bias model.
    title : str
        Judul plot.
    save_path : str | None
        Jika diberikan, plot disimpan ke path ini (PNG).
        Jika None, plot ditampilkan interaktif (perlu backend GUI).
    """
    y_pred = w * X + b  # ŷ = wX + b (langsung, tanpa circular import)

    fig, ax = plt.subplots(figsize=(9, 6))
    ax.scatter(X, y, color="steelblue", alpha=0.75, label="Data Aktual", zorder=3, s=50)
    ax.plot(
        X, y_pred, color="tomato", linewidth=2.5,
        label=f"Garis Regresi  (w={w:.3f}, b={b:.3f})"
    )
    ax.set_title(title, fontsize=14, fontweight="bold", pad=12)
    ax.set_xlabel("X", fontsize=12)
    ax.set_ylabel("y", fontsize=12)
    ax.legend(fontsize=11)
    ax.grid(True, alpha=0.3, linestyle="--")
    plt.tight_layout()

    _save_or_show(fig, save_path)


def plot_loss_curve(
    loss_history: list[float],
    title: str = "Training Loss Curve",
    save_path: str | None = None,
) -> None:
    """
    Memplot kurva penurunan loss (cost) selama training.

    Parameters
    ----------
    loss_history : list[float]
        Riwayat nilai cost di setiap epoch.
    title : str
        Judul plot.
    save_path : str | None
        Path untuk menyimpan plot (PNG). None = tampil interaktif.
    """
    epochs = range(1, len(loss_history) + 1)

    fig, ax = plt.subplots(figsize=(9, 5))
    ax.plot(epochs, loss_history, color="steelblue", linewidth=2)
    ax.set_title(title, fontsize=14, fontweight="bold", pad=12)
    ax.set_xlabel("Epoch", fontsize=12)
    ax.set_ylabel("Cost (J)", fontsize=12)
    ax.grid(True, alpha=0.3, linestyle="--")
    plt.tight_layout()

    _save_or_show(fig, save_path)


# ---------------------------------------------------------------------------
# Internal helper
# ---------------------------------------------------------------------------


def _save_or_show(fig: plt.Figure, save_path: str | None) -> None:
    """Simpan plot ke file atau tampilkan, lalu tutup figure."""
    if save_path:
        dir_name = os.path.dirname(save_path)
        if dir_name:
            os.makedirs(dir_name, exist_ok=True)
        fig.savefig(save_path, dpi=150, bbox_inches="tight")
        print(f"✅ Plot tersimpan di: {save_path}")
    else:
        plt.show()
    plt.close(fig)