"""
metrics.py
----------
Fungsi-fungsi evaluasi performa model regresi linear.

Semua fungsi menerima array NumPy dan mengembalikan nilai float.
"""

import numpy as np


def mse(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """
    Menghitung Mean Squared Error (MSE).

    MSE = (1/m) · Σ (yᵢ - ŷᵢ)²

    Semakin rendah nilainya, semakin baik prediksi model.
    Sensitif terhadap outlier karena mengkuadratkan error.

    Parameters
    ----------
    y_true : np.ndarray
        Nilai aktual (ground truth).
    y_pred : np.ndarray
        Nilai prediksi model.

    Returns
    -------
    float
        Nilai MSE (selalu ≥ 0).
    """
    return float(np.mean((y_true - y_pred) ** 2))


def mae(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """
    Menghitung Mean Absolute Error (MAE).

    MAE = (1/m) · Σ |yᵢ - ŷᵢ|

    Lebih robust terhadap outlier dibanding MSE karena tidak mengkuadratkan error.
    Nilainya dalam satuan yang sama dengan variabel target.

    Parameters
    ----------
    y_true : np.ndarray
        Nilai aktual.
    y_pred : np.ndarray
        Nilai prediksi.

    Returns
    -------
    float
        Nilai MAE (selalu ≥ 0).
    """
    return float(np.mean(np.abs(y_true - y_pred)))


def rmse(mse_value: float) -> float:
    """
    Menghitung Root Mean Squared Error (RMSE).

    RMSE = √MSE

    Memiliki satuan yang sama dengan variabel target (berbeda dengan MSE),
    sehingga lebih mudah diinterpretasi.

    Parameters
    ----------
    mse_value : float
        Nilai MSE yang sudah dihitung.

    Returns
    -------
    float
        Nilai RMSE (selalu ≥ 0).
    """
    return float(np.sqrt(mse_value))


def r2_score(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """
    Menghitung R² (Coefficient of Determination).

    R² = 1 - (SS_res / SS_tot)

    di mana:
        SS_res = Σ (yᵢ - ŷᵢ)²   ← residual sum of squares
        SS_tot = Σ (yᵢ - ȳ)²    ← total sum of squares

    Interpretasi:
        R² = 1.0  → model sempurna
        R² = 0.0  → model setara dengan prediksi rata-rata
        R² < 0.0  → model lebih buruk dari prediksi rata-rata

    Parameters
    ----------
    y_true : np.ndarray
        Nilai aktual.
    y_pred : np.ndarray
        Nilai prediksi.

    Returns
    -------
    float
        Nilai R² (range: -∞ sampai 1.0).
    """
    ss_res = np.sum((y_true - y_pred) ** 2)
    ss_tot = np.sum((y_true - np.mean(y_true)) ** 2)
    return float(1 - (ss_res / ss_tot))