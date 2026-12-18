"""Shared training and prediction module for Position Salary Regression."""

import json
from pathlib import Path
from typing import Any

import joblib
import matplotlib
import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import PolynomialFeatures

matplotlib.use("Agg")
import matplotlib.pyplot as plt

PROJECT_ROOT = Path(__file__).resolve().parent
DATASET_PATH = PROJECT_ROOT / "Position_Salaries.csv"
MODEL_PATH = PROJECT_ROOT / "model.pkl"
METRICS_PATH = PROJECT_ROOT / "metrics_summary.json"
ASSETS_DIR = PROJECT_ROOT / "assets"


def load_salary_data(csv_path: Path | str = DATASET_PATH) -> pd.DataFrame:
    """Load Position_Salaries.csv cleanly without missing or duplicate rows."""
    df = pd.read_csv(csv_path).dropna().drop_duplicates().reset_index(drop=True)
    df["Level"] = pd.to_numeric(df["Level"], errors="raise")
    df["Salary"] = pd.to_numeric(df["Salary"], errors="raise")
    return df


def train_and_save_model(
    csv_path: Path | str = DATASET_PATH,
    save_artifacts: bool = True,
) -> dict[str, Any]:
    """Train Linear and Polynomial regression models, optionally save artifacts and plot."""
    df = load_salary_data(csv_path)
    X = df[["Level"]]
    y = df["Salary"]

    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

    linear = LinearRegression().fit(X_train, y_train)
    poly = Pipeline(
        steps=[
            ("poly", PolynomialFeatures(degree=3, include_bias=False)),
            ("reg", LinearRegression()),
        ]
    ).fit(X_train, y_train)

    lin_pred_test = linear.predict(X_test)
    poly_pred_test = poly.predict(X_test)
    poly_pred_all = poly.predict(X)

    metrics = {
        "rows": int(len(df)),
        "linear_test": {
            "mae": round(float(mean_absolute_error(y_test, lin_pred_test)), 2),
            "mse": round(float(mean_squared_error(y_test, lin_pred_test)), 2),
            "r2": round(float(r2_score(y_test, lin_pred_test)), 4),
        },
        "polynomial_test": {
            "mae": round(float(mean_absolute_error(y_test, poly_pred_test)), 2),
            "mse": round(float(mean_squared_error(y_test, poly_pred_test)), 2),
            "r2": round(float(r2_score(y_test, poly_pred_test)), 4),
        },
        "polynomial_full_r2": round(float(r2_score(y, poly_pred_all)), 4),
    }

    if save_artifacts:
        ASSETS_DIR.mkdir(parents=True, exist_ok=True)
        joblib.dump(poly, MODEL_PATH)
        METRICS_PATH.write_text(json.dumps(metrics, indent=2), encoding="utf-8")

        # Plot actual salaries vs Linear and Polynomial fits
        grid = pd.DataFrame({"Level": np.linspace(float(X["Level"].min()), float(X["Level"].max()), 200)})
        fig, ax = plt.subplots(figsize=(8, 4.5), dpi=150)
        ax.scatter(X["Level"], y, color="#e11d48", s=65, zorder=5, label="Actual Salary")
        ax.plot(grid["Level"], linear.predict(grid), "--", color="#64748b", lw=1.8, label="Linear Regression")
        ax.plot(grid["Level"], poly.predict(grid), "-", color="#2563eb", lw=2.4, label="Polynomial Regression (deg=3)")
        ax.set_title("Position Level vs Salary Prediction")
        ax.set_xlabel("Position Level")
        ax.set_ylabel("Salary ($)")
        ax.legend()
        ax.grid(True, alpha=0.3)
        fig.tight_layout()
        fig.savefig(ASSETS_DIR / "salary_curve.png")
        plt.close(fig)

    return metrics


def predict_salary(level: float, model: Any | None = None) -> float:
    """Predict annual salary for a numeric Position Level."""
    estimator = model if model is not None else joblib.load(MODEL_PATH)
    features = pd.DataFrame({"Level": [float(level)]})
    return max(0.0, float(estimator.predict(features)[0]))


if __name__ == "__main__":
    print(json.dumps(train_and_save_model(), indent=2))
