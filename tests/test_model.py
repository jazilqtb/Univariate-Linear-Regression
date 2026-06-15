"""
tests/test_model.py
-------------------
Test suite untuk Univariate Linear Regression.

Menguji:
    1. LinearRegression — inisialisasi, training, prediksi, save/load
    2. Metrics          — mse, mae, rmse, r2_score dengan nilai known
    3. Utils            — generate_data, save_data, load_data

Jalankan dengan:
    pytest tests/ -v
    pytest tests/ -v --tb=short   (ringkas)
"""

import os

import numpy as np
import pytest

from src.metrics import mae, mse, r2_score, rmse
from src.model import LinearRegression
from src.utils import generate_data, load_data, save_data


# ===========================================================================
# Fixtures
# ===========================================================================


@pytest.fixture
def simple_data() -> tuple[np.ndarray, np.ndarray]:
    """Dataset sederhana: y = 2x + 1, tanpa noise."""
    X = np.linspace(0, 10, 50)
    y = 2.0 * X + 1.0
    return X, y


@pytest.fixture
def trained_model(simple_data) -> LinearRegression:
    """Model yang sudah di-training pada simple_data."""
    X, y = simple_data
    model = LinearRegression(learning_rate=0.01, epochs=2000)
    model.fit(X, y)
    return model


# ===========================================================================
# 1. LinearRegression — Inisialisasi
# ===========================================================================


class TestLinearRegressionInit:
    def test_default_hyperparameters(self):
        model = LinearRegression()
        assert model.learning_rate == 0.01
        assert model.epochs == 1000

    def test_custom_hyperparameters(self):
        model = LinearRegression(learning_rate=0.1, epochs=500)
        assert model.learning_rate == 0.1
        assert model.epochs == 500

    def test_initial_weights_are_zero(self):
        model = LinearRegression()
        assert model.w == 0.0
        assert model.b == 0.0

    def test_initial_is_trained_false(self):
        model = LinearRegression()
        assert model._is_trained is False

    def test_initial_loss_history_empty(self):
        model = LinearRegression()
        assert model.loss_history == []


# ===========================================================================
# 2. LinearRegression — Training (fit)
# ===========================================================================


class TestLinearRegressionFit:
    def test_fit_returns_self_for_chaining(self, simple_data):
        X, y = simple_data
        model = LinearRegression(epochs=100)
        result = model.fit(X, y)
        assert result is model

    def test_fit_sets_is_trained_true(self, simple_data):
        X, y = simple_data
        model = LinearRegression(epochs=10)
        model.fit(X, y)
        assert model._is_trained is True

    def test_fit_updates_w_and_b(self, simple_data):
        X, y = simple_data
        model = LinearRegression(epochs=100)
        model.fit(X, y)
        # Setelah training, w dan b harus berubah dari 0
        assert model.w != 0.0
        assert model.b != 0.0

    def test_fit_converges_to_correct_params(self, simple_data):
        """y = 2x + 1 → w≈2, b≈1 setelah training cukup."""
        X, y = simple_data
        model = LinearRegression(learning_rate=0.01, epochs=2000)
        model.fit(X, y)
        assert abs(model.w - 2.0) < 0.05
        assert abs(model.b - 1.0) < 0.05

    def test_fit_tracks_loss_history(self, simple_data):
        X, y = simple_data
        model = LinearRegression(epochs=100)
        model.fit(X, y)
        assert len(model.loss_history) == 100

    def test_loss_decreases_over_time(self, simple_data):
        """Loss harus turun (model belajar)."""
        X, y = simple_data
        model = LinearRegression(learning_rate=0.01, epochs=500)
        model.fit(X, y)
        # Loss di 10 epoch pertama vs 10 epoch terakhir
        assert np.mean(model.loss_history[:10]) > np.mean(model.loss_history[-10:])

    def test_fit_resets_on_retrain(self, simple_data):
        """Memanggil fit() kedua kali harus mereset state."""
        X, y = simple_data
        model = LinearRegression(epochs=50)
        model.fit(X, y)
        w_first = model.w

        model.fit(X, y)
        # Loss history harus direset (50, bukan 100)
        assert len(model.loss_history) == 50


# ===========================================================================
# 3. LinearRegression — Prediksi
# ===========================================================================


class TestLinearRegressionPredict:
    def test_predict_raises_if_not_trained(self):
        model = LinearRegression()
        with pytest.raises(RuntimeError, match="belum di-training"):
            model.predict(np.array([1.0, 2.0]))

    def test_predict_output_shape_matches_input(self, trained_model, simple_data):
        X, _ = simple_data
        preds = trained_model.predict(X)
        assert preds.shape == X.shape

    def test_predict_single_value(self, trained_model):
        result = trained_model.predict(np.array([5.0]))
        assert result.shape == (1,)

    def test_predict_multiple_values(self, trained_model):
        X = np.array([-5.0, 0.0, 5.0])
        result = trained_model.predict(X)
        assert result.shape == (3,)

    def test_predict_accuracy_on_perfect_data(self, trained_model, simple_data):
        """Prediksi harus mendekati y aktual pada data tanpa noise."""
        X, y = simple_data
        y_pred = trained_model.predict(X)
        # Toleransi kecil karena gradient descent bukan solusi eksak
        np.testing.assert_allclose(y_pred, y, rtol=0.02)


# ===========================================================================
# 4. LinearRegression — Save & Load
# ===========================================================================


class TestLinearRegressionSaveLoad:
    def test_save_raises_if_not_trained(self, tmp_path):
        model = LinearRegression()
        with pytest.raises(RuntimeError, match="belum di-training"):
            model.save(str(tmp_path / "model.npz"))

    def test_save_creates_file(self, trained_model, tmp_path):
        path = str(tmp_path / "model.npz")
        trained_model.save(path)
        assert os.path.exists(path)

    def test_load_raises_if_file_not_found(self):
        with pytest.raises(FileNotFoundError):
            LinearRegression.load("nonexistent/path/model.npz")

    def test_load_restores_params(self, trained_model, tmp_path):
        path = str(tmp_path / "model.npz")
        trained_model.save(path)
        loaded = LinearRegression.load(path)

        assert abs(loaded.w - trained_model.w) < 1e-9
        assert abs(loaded.b - trained_model.b) < 1e-9

    def test_load_restores_hyperparams(self, simple_data, tmp_path):
        X, y = simple_data
        model = LinearRegression(learning_rate=0.005, epochs=300)
        model.fit(X, y)

        path = str(tmp_path / "model.npz")
        model.save(path)
        loaded = LinearRegression.load(path)

        assert loaded.learning_rate == 0.005
        assert loaded.epochs == 300

    def test_loaded_model_can_predict(self, trained_model, tmp_path):
        path = str(tmp_path / "model.npz")
        trained_model.save(path)
        loaded = LinearRegression.load(path)

        result = loaded.predict(np.array([3.0]))
        assert result.shape == (1,)

    def test_roundtrip_predictions_match(self, trained_model, simple_data, tmp_path):
        """Prediksi sebelum dan setelah save/load harus identik."""
        X, _ = simple_data
        pred_before = trained_model.predict(X)

        path = str(tmp_path / "model.npz")
        trained_model.save(path)
        loaded = LinearRegression.load(path)
        pred_after = loaded.predict(X)

        np.testing.assert_array_almost_equal(pred_before, pred_after)


# ===========================================================================
# 5. Metrics
# ===========================================================================


class TestMSE:
    def test_perfect_prediction_is_zero(self):
        y = np.array([1.0, 2.0, 3.0])
        assert mse(y, y) == 0.0

    def test_known_value(self):
        """Error konstan = 1 → MSE = 1."""
        y_true = np.array([1.0, 2.0, 3.0])
        y_pred = np.array([2.0, 3.0, 4.0])
        assert mse(y_true, y_pred) == pytest.approx(1.0)

    def test_always_non_negative(self):
        rng = np.random.default_rng(0)
        y_true = rng.standard_normal(100)
        y_pred = rng.standard_normal(100)
        assert mse(y_true, y_pred) >= 0


class TestMAE:
    def test_perfect_prediction_is_zero(self):
        y = np.array([1.0, 2.0, 3.0])
        assert mae(y, y) == 0.0

    def test_known_value(self):
        """Error konstan = 1 → MAE = 1."""
        y_true = np.array([0.0, 0.0, 0.0])
        y_pred = np.array([1.0, 1.0, 1.0])
        assert mae(y_true, y_pred) == pytest.approx(1.0)

    def test_always_non_negative(self):
        rng = np.random.default_rng(1)
        y_true = rng.standard_normal(100)
        y_pred = rng.standard_normal(100)
        assert mae(y_true, y_pred) >= 0


class TestRMSE:
    def test_is_sqrt_of_mse(self):
        y_true = np.array([1.0, 2.0, 3.0])
        y_pred = np.array([2.0, 3.0, 4.0])
        mse_val = mse(y_true, y_pred)
        assert rmse(mse_val) == pytest.approx(np.sqrt(mse_val))

    def test_rmse_known_value(self):
        """MSE = 4 → RMSE = 2."""
        assert rmse(4.0) == pytest.approx(2.0)


class TestR2Score:
    def test_perfect_prediction_is_one(self):
        y = np.array([1.0, 2.0, 3.0, 4.0, 5.0])
        assert r2_score(y, y) == pytest.approx(1.0)

    def test_range_at_most_one(self):
        rng = np.random.default_rng(2)
        y_true = rng.standard_normal(100)
        y_pred = rng.standard_normal(100)
        assert r2_score(y_true, y_pred) <= 1.0

    def test_mean_prediction_is_zero(self):
        """Memprediksi rata-rata selalu → R² = 0."""
        y_true = np.array([1.0, 2.0, 3.0, 4.0, 5.0])
        y_pred = np.full_like(y_true, np.mean(y_true))
        assert r2_score(y_true, y_pred) == pytest.approx(0.0)

    def test_uses_y_true_mean_in_denominator(self):
        """
        Memvalidasi rumus benar: SS_tot = Σ(y_true - mean(y_true))²
        Bukan Σ(y_pred - mean(y_true))² — bug yang ada di versi notebook.
        """
        y_true = np.array([1.0, 2.0, 3.0])
        y_pred = np.array([1.1, 2.1, 3.1])
        # Manual hitung
        ss_res = np.sum((y_true - y_pred) ** 2)
        ss_tot = np.sum((y_true - np.mean(y_true)) ** 2)
        expected = 1 - ss_res / ss_tot
        assert r2_score(y_true, y_pred) == pytest.approx(expected)


# ===========================================================================
# 6. Utils
# ===========================================================================


class TestGenerateData:
    def test_output_shapes(self):
        X, y, w0, b0 = generate_data(n=50)
        assert X.shape == (50,)
        assert y.shape == (50,)

    def test_returns_scalar_params(self):
        _, _, w0, b0 = generate_data()
        assert isinstance(w0, float)
        assert isinstance(b0, float)

    def test_reproducible_with_same_seed(self):
        X1, y1, _, _ = generate_data(n=50, seed=42)
        X2, y2, _, _ = generate_data(n=50, seed=42)
        np.testing.assert_array_equal(X1, X2)
        np.testing.assert_array_equal(y1, y2)

    def test_different_seed_gives_different_data(self):
        _, y1, _, _ = generate_data(seed=1)
        _, y2, _, _ = generate_data(seed=2)
        assert not np.array_equal(y1, y2)

    def test_no_error_on_generation(self):
        """Bug lama: noise low > high menyebabkan ValueError."""
        # Seharusnya tidak raise apapun
        X, y, w0, b0 = generate_data(n=50, seed=42)
        assert X is not None


class TestSaveLoadData:
    def test_save_creates_csv(self, tmp_path):
        X, y, _, _ = generate_data(n=30)
        path = str(tmp_path / "data.csv")
        save_data(X, y, path)
        assert os.path.exists(path)

    def test_load_restores_data(self, tmp_path):
        X, y, _, _ = generate_data(n=30)
        path = str(tmp_path / "data.csv")
        save_data(X, y, path)
        X_loaded, y_loaded = load_data(path)
        np.testing.assert_array_almost_equal(X, X_loaded)
        np.testing.assert_array_almost_equal(y, y_loaded)

    def test_load_raises_if_file_not_found(self):
        with pytest.raises(FileNotFoundError):
            load_data("nonexistent/data.csv")

    def test_save_creates_parent_directories(self, tmp_path):
        X, y, _, _ = generate_data(n=10)
        path = str(tmp_path / "nested" / "dir" / "data.csv")
        save_data(X, y, path)
        assert os.path.exists(path)