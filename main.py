"""
main.py
-------
Entry point CLI untuk Univariate Linear Regression.

Tiga subcommand tersedia:
    train    → Melatih model dari data CSV dan menyimpannya
    evaluate → Mengevaluasi model terhadap dataset
    predict  → Membuat prediksi untuk satu atau lebih nilai X

Contoh penggunaan:
    python main.py train
    python main.py train --data data/sample_data.csv --lr 0.005 --epochs 2000
    python main.py evaluate
    python main.py predict --x 5.0
    python main.py predict --x -3.0 0.0 7.5
"""

import argparse
import sys

import numpy as np

from src.metrics import mae, mse, r2_score, rmse
from src.model import LinearRegression
from src.utils import generate_data, load_data, plot_loss_curve, plot_regression, save_data

# ---------------------------------------------------------------------------
# Default paths
# ---------------------------------------------------------------------------

DEFAULT_DATA_PATH = "data/sample_data.csv"
DEFAULT_MODEL_PATH = "models/linear_regression.npz"


# ---------------------------------------------------------------------------
# Subcommand handlers
# ---------------------------------------------------------------------------


def cmd_train(args: argparse.Namespace) -> None:
    """Handler untuk subcommand `train`."""
    print("=" * 50)
    print("🚀  TRAINING MODE")
    print("=" * 50)

    # 1. Load atau generate data
    data_path = args.data
    try:
        X, y = load_data(data_path)
        print(f"📂 Data dimuat dari: {data_path}  ({len(X)} sampel)")
    except FileNotFoundError:
        print(f"⚠️  File '{data_path}' tidak ditemukan.")
        print("    Membuat dataset baru dan menyimpannya...")
        X, y, w0, b0 = generate_data(n=50, seed=42)
        save_data(X, y, data_path)
        print(f"    True w={w0:.4f}, True b={b0:.4f}")

    # 2. Training
    print(f"\n🔄 Training dengan lr={args.lr}, epochs={args.epochs} ...")
    model = LinearRegression(learning_rate=args.lr, epochs=args.epochs)
    model.fit(X, y)
    print(f"✅ Training selesai!")

    # 3. Tampilkan summary
    model.summary()

    # 4. Evaluasi cepat pada data training
    y_pred = model.predict(X)
    mse_val = mse(y, y_pred)
    print("\n📊 Metrik pada Data Training:")
    print(f"   MAE  : {mae(y, y_pred):.4f}")
    print(f"   MSE  : {mse_val:.4f}")
    print(f"   RMSE : {rmse(mse_val):.4f}")
    print(f"   R²   : {r2_score(y, y_pred):.4f}")

    # 5. Simpan model
    model.save(args.save)

    # 6. Simpan plot (opsional)
    if args.plot:
        plot_path = args.plot_output
        plot_regression(
            X, y, model.w, model.b,
            title="Hasil Training — Univariate Linear Regression",
            save_path=plot_path,
        )
        plot_loss_curve(
            model.loss_history,
            title="Training Loss Curve",
            save_path=plot_path.replace(".png", "_loss.png") if plot_path else None,
        )


def cmd_evaluate(args: argparse.Namespace) -> None:
    """Handler untuk subcommand `evaluate`."""
    print("=" * 50)
    print("📊  EVALUATION MODE")
    print("=" * 50)

    # 1. Load model
    model = LinearRegression.load(args.model)
    model.summary()

    # 2. Load data
    X, y = load_data(args.data)
    print(f"\n📂 Data dimuat dari: {args.data}  ({len(X)} sampel)")

    # 3. Prediksi & hitung metrik
    y_pred = model.predict(X)
    mse_val = mse(y, y_pred)

    print("\n📊 Hasil Evaluasi:")
    print("   ┌─────────────┬────────────┐")
    print("   │   Metrik    │    Nilai   │")
    print("   ├─────────────┼────────────┤")
    print(f"   │ MAE         │ {mae(y, y_pred):>10.4f} │")
    print(f"   │ MSE         │ {mse_val:>10.4f} │")
    print(f"   │ RMSE        │ {rmse(mse_val):>10.4f} │")
    print(f"   │ R²          │ {r2_score(y, y_pred):>10.4f} │")
    print("   └─────────────┴────────────┘")

    # 4. Plot regresi (opsional)
    if args.plot:
        plot_regression(
            X, y, model.w, model.b,
            title="Evaluasi Model — Univariate Linear Regression",
            save_path=args.plot_output,
        )


def cmd_predict(args: argparse.Namespace) -> None:
    """Handler untuk subcommand `predict`."""
    print("=" * 50)
    print("🔮  PREDICTION MODE")
    print("=" * 50)

    # 1. Load model
    model = LinearRegression.load(args.model)

    # 2. Prediksi
    X_input = np.array(args.x, dtype=float)
    y_pred = model.predict(X_input)

    print(f"\n   Model: w = {model.w:.4f}, b = {model.b:.4f}")
    print(f"   Formula: ŷ = {model.w:.4f}·x + ({model.b:.4f})\n")
    print("   ┌───────────────┬───────────────┐")
    print("   │      X        │   Prediksi ŷ  │")
    print("   ├───────────────┼───────────────┤")
    for x_val, y_val in zip(X_input, y_pred):
        print(f"   │ {x_val:>13.4f} │ {y_val:>13.4f} │")
    print("   └───────────────┴───────────────┘")


# ---------------------------------------------------------------------------
# Argument parser
# ---------------------------------------------------------------------------


def build_parser() -> argparse.ArgumentParser:
    """Membangun parser CLI dengan semua subcommand."""
    parser = argparse.ArgumentParser(
        prog="main.py",
        description=(
            "Univariate Linear Regression from Scratch\n"
            "Implementasi Gradient Descent tanpa library ML."
        ),
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=(
            "Contoh:\n"
            "  python main.py train\n"
            "  python main.py train --lr 0.005 --epochs 2000 --plot\n"
            "  python main.py evaluate\n"
            "  python main.py predict --x 5.0\n"
            "  python main.py predict --x -3.0 0.0 7.5\n"
        ),
    )
    subparsers = parser.add_subparsers(dest="command", metavar="COMMAND")
    subparsers.required = True

    # ------------------------------------------------------------------
    # Subcommand: train
    # ------------------------------------------------------------------
    train_p = subparsers.add_parser(
        "train",
        help="Melatih model dari data CSV.",
        description="Melatih model Linear Regression menggunakan Gradient Descent.",
    )
    train_p.add_argument(
        "--data",
        type=str,
        default=DEFAULT_DATA_PATH,
        metavar="PATH",
        help=f"Path ke file CSV data. Default: {DEFAULT_DATA_PATH}",
    )
    train_p.add_argument(
        "--lr",
        type=float,
        default=0.01,
        metavar="FLOAT",
        help="Learning rate gradient descent. Default: 0.01",
    )
    train_p.add_argument(
        "--epochs",
        type=int,
        default=1000,
        metavar="INT",
        help="Jumlah epoch training. Default: 1000",
    )
    train_p.add_argument(
        "--save",
        type=str,
        default=DEFAULT_MODEL_PATH,
        metavar="PATH",
        help=f"Path untuk menyimpan model .npz. Default: {DEFAULT_MODEL_PATH}",
    )
    train_p.add_argument(
        "--plot",
        action="store_true",
        help="Simpan plot regresi dan loss curve setelah training.",
    )
    train_p.add_argument(
        "--plot-output",
        type=str,
        default="results/regression.png",
        metavar="PATH",
        help="Path output plot PNG. Default: results/regression.png",
    )

    # ------------------------------------------------------------------
    # Subcommand: evaluate
    # ------------------------------------------------------------------
    eval_p = subparsers.add_parser(
        "evaluate",
        help="Mengevaluasi model terhadap dataset.",
        description="Memuat model dan menghitung metrik evaluasi (MAE, MSE, RMSE, R²).",
    )
    eval_p.add_argument(
        "--data",
        type=str,
        default=DEFAULT_DATA_PATH,
        metavar="PATH",
        help=f"Path ke file CSV data. Default: {DEFAULT_DATA_PATH}",
    )
    eval_p.add_argument(
        "--model",
        type=str,
        default=DEFAULT_MODEL_PATH,
        metavar="PATH",
        help=f"Path ke file model .npz. Default: {DEFAULT_MODEL_PATH}",
    )
    eval_p.add_argument(
        "--plot",
        action="store_true",
        help="Simpan plot regresi hasil evaluasi.",
    )
    eval_p.add_argument(
        "--plot-output",
        type=str,
        default="results/evaluation.png",
        metavar="PATH",
        help="Path output plot PNG. Default: results/evaluation.png",
    )

    # ------------------------------------------------------------------
    # Subcommand: predict
    # ------------------------------------------------------------------
    pred_p = subparsers.add_parser(
        "predict",
        help="Membuat prediksi untuk nilai X yang diberikan.",
        description="Memuat model dan memprediksi ŷ untuk satu atau lebih nilai X.",
    )
    pred_p.add_argument(
        "--x",
        type=float,
        nargs="+",
        required=True,
        metavar="FLOAT",
        help="Satu atau lebih nilai X. Contoh: --x 5.0  atau  --x 1.0 2.5 -3.0",
    )
    pred_p.add_argument(
        "--model",
        type=str,
        default=DEFAULT_MODEL_PATH,
        metavar="PATH",
        help=f"Path ke file model .npz. Default: {DEFAULT_MODEL_PATH}",
    )

    return parser


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------


def main() -> None:
    parser = build_parser()
    args = parser.parse_args()

    try:
        if args.command == "train":
            cmd_train(args)
        elif args.command == "evaluate":
            cmd_evaluate(args)
        elif args.command == "predict":
            cmd_predict(args)
    except FileNotFoundError as e:
        print(f"\n❌ Error: {e}", file=sys.stderr)
        sys.exit(1)
    except Exception as e:
        print(f"\n❌ Terjadi error: {e}", file=sys.stderr)
        sys.exit(1)


if __name__ == "__main__":
    main()