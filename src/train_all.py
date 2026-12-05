"""CareGuard AI model training script for clinical deterioration and OOP cost models."""

from __future__ import annotations

from pathlib import Path

import joblib
import numpy as np
from sklearn.metrics import (
    classification_report,
    mean_absolute_error,
    mean_squared_error,
    r2_score,
    roc_auc_score,
)
from xgboost import XGBClassifier, XGBRegressor

ROOT_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT_DIR / "data"
MODELS_DIR = ROOT_DIR / "models"


def log(message: str) -> None:
    """Print status immediately during model training."""
    print(message, flush=True)


def train_clinical_model() -> None:
    """Load clinical splits, train XGBClassifier, evaluate, and save model."""
    splits_path = DATA_DIR / "clin_splits.pkl"
    if not splits_path.exists():
        raise FileNotFoundError(
            f"Missing clinical splits at {splits_path}. Run src/preprocess_all.py first."
        )

    log(f"[Clinical] Loading splits from {splits_path} ...")
    splits = joblib.load(splits_path)
    X_train = splits["X_train"]
    X_test = splits["X_test"]
    y_train = np.asarray(splits["y_train"])
    y_test = np.asarray(splits["y_test"])

    pos_count = int(np.sum(y_train == 1))
    neg_count = int(np.sum(y_train == 0))
    scale_pos_weight = float(neg_count / max(pos_count, 1))
    log(
        f"[Clinical] Train samples: {len(y_train):,} "
        f"(pos={pos_count:,}, neg={neg_count:,}, scale_pos_weight={scale_pos_weight:.3f})"
    )

    model = XGBClassifier(
        n_estimators=250,
        max_depth=5,
        learning_rate=0.05,
        subsample=0.85,
        colsample_bytree=0.85,
        scale_pos_weight=scale_pos_weight,
        eval_metric="logloss",
        random_state=42,
        n_jobs=-1,
    )
    log("[Clinical] Training XGBClassifier ...")
    model.fit(X_train, y_train)

    y_prob = model.predict_proba(X_test)[:, 1]
    y_pred = (y_prob >= 0.5).astype(int)

    if len(np.unique(y_test)) > 1:
        roc_auc = float(roc_auc_score(y_test, y_prob))
        log(f"[Clinical] Test ROC-AUC: {roc_auc:.4f}")
    else:
        log("[Clinical] Test ROC-AUC: N/A (single class in y_test)")

    log("[Clinical] Classification Report:")
    log(classification_report(y_test, y_pred, digits=4, zero_division=0))

    model_path = MODELS_DIR / "clinical_xgb.pkl"
    joblib.dump(model, model_path)
    log(f"[Clinical] Saved XGBClassifier -> {model_path}")


def train_cost_model() -> None:
    """Load financial splits, train XGBRegressor, evaluate in INR, and save model."""
    splits_path = DATA_DIR / "fin_splits.pkl"
    if not splits_path.exists():
        raise FileNotFoundError(
            f"Missing financial splits at {splits_path}. Run src/preprocess_all.py first."
        )

    log(f"[Cost] Loading splits from {splits_path} ...")
    splits = joblib.load(splits_path)
    X_train = splits["X_train"]
    X_test = splits["X_test"]
    y_train = np.asarray(splits["y_train"], dtype=float)
    y_test = np.asarray(splits["y_test"], dtype=float)

    log(f"[Cost] Train samples: {len(y_train):,} (mean OOP = ₹{np.mean(y_train):,.2f})")

    model = XGBRegressor(
        n_estimators=250,
        max_depth=5,
        learning_rate=0.05,
        subsample=0.85,
        colsample_bytree=0.85,
        objective="reg:squarederror",
        random_state=42,
        n_jobs=-1,
    )
    log("[Cost] Training XGBRegressor ...")
    model.fit(X_train, y_train)

    y_pred = np.clip(model.predict(X_test), 0.0, None)
    mae = float(mean_absolute_error(y_test, y_pred))
    rmse = float(np.sqrt(mean_squared_error(y_test, y_pred)))
    r2 = float(r2_score(y_test, y_pred))

    log(f"[Cost] Test MAE:  ₹{mae:,.2f}")
    log(f"[Cost] Test RMSE: ₹{rmse:,.2f}")
    log(f"[Cost] Test R²:   {r2:.4f}")

    model_path = MODELS_DIR / "cost_xgb.pkl"
    joblib.dump(model, model_path)
    log(f"[Cost] Saved XGBRegressor -> {model_path}")


def main() -> None:
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    log("=== CareGuard AI Model Training Started ===")
    train_clinical_model()
    train_cost_model()
    log("=== CareGuard AI Model Training Complete ===")


if __name__ == "__main__":
    main()
