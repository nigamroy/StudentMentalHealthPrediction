"""Standalone local training script mirroring `colab/train_mental_health_model.ipynb`.

Trains the leak-free scikit-learn `ColumnTransformer` (`preprocessor.pkl`) and the
TensorFlow/Keras Deep Neural Network (`mental_health_model.keras`) on
`data/raw/Student Social Media And Mental Health Impact.csv`, evaluates against
classical baselines on a held-out 15% test split (750 students), and exports all
three artifacts into `artifacts/`.
"""

from __future__ import annotations

import json
from pathlib import Path
import pickle
import random

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OneHotEncoder, OrdinalEncoder, StandardScaler
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers

SEED = 42
PROJECT_ROOT = Path(__file__).resolve().parent.parent
CSV_PATH = PROJECT_ROOT / "data" / "raw" / "Student Social Media And Mental Health Impact.csv"
ARTIFACTS_DIR = PROJECT_ROOT / "artifacts"

TARGET_COL = "Mental_Health_Score"
FEATURE_COLS = [
    "Age",
    "Gender",
    "Country",
    "Academic_Level",
    "Most_Used_Platform",
    "Purpose_Of_Use",
    "Avg_Daily_Usage_Hours",
    "Daily_Unlocks",
    "Study_Hours",
    "Physical_Activity_Hours",
    "Sleep_Hours_Per_Night",
    "Stress_Level",
]

NUMERIC_COLS = [
    "Age",
    "Avg_Daily_Usage_Hours",
    "Daily_Unlocks",
    "Study_Hours",
    "Physical_Activity_Hours",
    "Sleep_Hours_Per_Night",
]
ORDINAL_COLS = ["Academic_Level", "Stress_Level"]
ORDINAL_CATEGORIES = [
    ["High School", "Undergraduate", "Graduate"],
    ["Low", "Medium", "High", "Very High"],
]
NOMINAL_COLS = ["Gender", "Country", "Most_Used_Platform", "Purpose_Of_Use"]


def build_mental_health_dnn(input_dim: int) -> keras.Model:
    """Build 3-hidden-layer regularized Keras MLP for continuous score regression."""
    inputs = keras.Input(shape=(input_dim,), name="student_features")

    x = layers.Dense(128, kernel_initializer="he_normal")(inputs)
    x = layers.BatchNormalization()(x)
    x = layers.Activation("relu")(x)
    x = layers.Dropout(0.20)(x)

    x = layers.Dense(64, kernel_initializer="he_normal")(x)
    x = layers.BatchNormalization()(x)
    x = layers.Activation("relu")(x)
    x = layers.Dropout(0.15)(x)

    x = layers.Dense(32, activation="relu", kernel_initializer="he_normal")(x)
    outputs = layers.Dense(1, name="mental_health_score")(x)

    model = keras.Model(inputs=inputs, outputs=outputs, name="StudentMentalHealthDNN")
    model.compile(
        optimizer=keras.optimizers.Adam(learning_rate=1e-3),
        loss=keras.losses.Huber(delta=1.0),
        metrics=["mae", keras.metrics.RootMeanSquaredError(name="rmse")],
    )
    return model


def main() -> None:
    random.seed(SEED)
    np.random.seed(SEED)
    tf.random.set_seed(SEED)

    if not CSV_PATH.is_file():
        raise FileNotFoundError(f"Dataset not found at {CSV_PATH}")

    df = pd.read_csv(CSV_PATH)
    # Clip impossible negative physical activity hours (< 0) to 0.0
    df["Physical_Activity_Hours"] = df["Physical_Activity_Hours"].clip(lower=0.0)

    X = df[FEATURE_COLS].copy()
    y = df[TARGET_COL].astype("float32").values

    # Strict 70% Train / 15% Val / 15% Test split BEFORE fitting preprocessors
    X_train, X_temp, y_train, y_temp = train_test_split(X, y, test_size=0.30, random_state=SEED)
    X_val, X_test, y_val, y_test = train_test_split(X_temp, y_temp, test_size=0.50, random_state=SEED)

    preprocessor = ColumnTransformer(
        transformers=[
            ("num", StandardScaler(), NUMERIC_COLS),
            (
                "ord",
                OrdinalEncoder(
                    categories=ORDINAL_CATEGORIES,
                    handle_unknown="use_encoded_value",
                    unknown_value=-1,
                ),
                ORDINAL_COLS,
            ),
            (
                "nom",
                OneHotEncoder(
                    handle_unknown="infrequent_if_exist",
                    min_frequency=25,
                    sparse_output=False,
                ),
                NOMINAL_COLS,
            ),
        ],
        remainder="drop",
    )

    X_train_proc = preprocessor.fit_transform(X_train).astype("float32")
    X_val_proc = preprocessor.transform(X_val).astype("float32")
    X_test_proc = preprocessor.transform(X_test).astype("float32")

    # Benchmark baselines
    baselines = {
        "Naive Mean Baseline": DummyRegressor(strategy="mean"),
        "Ridge Linear Regression": Ridge(alpha=1.0, random_state=SEED),
        "Random Forest (200 trees)": RandomForestRegressor(
            n_estimators=200, random_state=SEED, n_jobs=-1
        ),
    }
    baseline_preds = {}
    for name, reg in baselines.items():
        reg.fit(X_train_proc, y_train)
        baseline_preds[name] = reg.predict(X_test_proc)

    # Train Keras Deep Neural Network
    dnn_model = build_mental_health_dnn(X_train_proc.shape[1])
    callbacks = [
        keras.callbacks.EarlyStopping(
            monitor="val_mae", patience=15, restore_best_weights=True, verbose=1
        ),
        keras.callbacks.ReduceLROnPlateau(
            monitor="val_mae", factor=0.5, patience=6, min_lr=1e-5, verbose=1
        ),
    ]
    dnn_model.fit(
        X_train_proc,
        y_train,
        validation_data=(X_val_proc, y_val),
        epochs=120,
        batch_size=32,
        callbacks=callbacks,
        verbose=2,
    )

    dnn_test_preds = dnn_model.predict(X_test_proc, verbose=0).squeeze()
    all_preds = {**baseline_preds, "Keras Deep Neural Network (MLP)": dnn_test_preds}

    leaderboard = {}
    print("\n=== Held-Out Test Set Leaderboard (750 Unseen Students) ===")
    for name, preds in all_preds.items():
        r2 = float(r2_score(y_test, preds))
        mae = float(mean_absolute_error(y_test, preds))
        rmse = float(np.sqrt(mean_squared_error(y_test, preds)))
        within_0_5 = float(np.mean(np.abs(y_test - preds) <= 0.5) * 100.0)
        leaderboard[name] = {
            "r2": round(r2, 4),
            "mae": round(mae, 4),
            "rmse": round(rmse, 4),
            "within_0_5_pct": round(within_0_5, 2),
        }
        print(
            f"{name:34s} | R²={r2:.4f} | MAE={mae:.4f} | RMSE={rmse:.4f} | Within ±0.5={within_0_5:.2f}%"
        )

    ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)
    with (ARTIFACTS_DIR / "preprocessor.pkl").open("wb") as f:
        pickle.dump(preprocessor, f)
    dnn_model.save(ARTIFACTS_DIR / "mental_health_model.keras")

    metadata = {
        "model_name": "StudentMentalHealthDNN (TensorFlow/Keras MLP)",
        "architecture": (
            "Input -> Dense(128)+BN+ReLU+Dropout(0.20) -> "
            "Dense(64)+BN+ReLU+Dropout(0.15) -> Dense(32, ReLU) -> Dense(1)"
        ),
        "optimizer": "Adam (initial lr=1e-3 with ReduceLROnPlateau)",
        "loss": "Huber (delta=1.0)",
        "feature_columns": FEATURE_COLS,
        "target_column": TARGET_COL,
        "test_metrics": leaderboard["Keras Deep Neural Network (MLP)"],
        "baseline_comparison": leaderboard,
    }
    (ARTIFACTS_DIR / "model_metadata.json").write_text(
        json.dumps(metadata, indent=2), encoding="utf-8"
    )
    print(f"\nSaved artifacts to {ARTIFACTS_DIR}")


if __name__ == "__main__":
    main()
