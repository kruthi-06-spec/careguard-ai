"""CareGuard AI FastAPI dual-risk inference engine with SHAP explainability."""

from __future__ import annotations

from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
import shap
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, ConfigDict, Field

ROOT_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT_DIR / "data"
MODELS_DIR = ROOT_DIR / "models"

SHAP_BACKGROUND_ROWS = 100


class PredictRequest(BaseModel):
    """Dual-risk prediction payload supporting standard and custom feature names."""

    model_config = ConfigDict(extra="allow")

    age: float | None = Field(default=None, description="Patient age in years")
    heart_rate: float | None = Field(default=None, description="Heart rate (bpm)")
    systolic_bp: float | None = Field(default=None, description="Systolic BP (mmHg)")
    resp_rate: float | None = Field(default=None, description="Respiratory rate (breaths/min)")
    spo2: float | None = Field(default=None, description="Oxygen saturation (%)")
    temperature: float | None = Field(default=None, description="Body temperature")
    wbc_count: float | None = Field(default=None, description="WBC count")

    visits: float | None = Field(default=None, description="Home health visits / days / LOS")
    visit_type: float | None = Field(default=None, description="Visit or procedure type code")
    insurance: float | None = Field(default=None, description="Insurance coverage code")


class ShapDriver(BaseModel):
    feature: str
    shap_value: float
    feature_value: float | None = None
    direction: str


class PredictResponse(BaseModel):
    clinical_probability: float
    clinical_risk_tier: str
    estimated_oop_inr: float
    clinical_shap_drivers: list[ShapDriver]
    cost_shap_drivers: list[ShapDriver]


class _EngineState:
    def __init__(self) -> None:
        self.loaded = False
        self.clin_imputer: Any = None
        self.clin_scaler: Any = None
        self.clin_cols: list[str] = []
        self.clinical_model: Any = None
        self.clin_explainer: Any = None

        self.fin_imputer: Any = None
        self.fin_scaler: Any = None
        self.fin_cols: list[str] = []
        self.cost_model: Any = None
        self.cost_explainer: Any = None

        self._clin_df_cache: pd.DataFrame | None = None
        self._clin_mtime: float | None = None
        self._meps_df_cache: pd.DataFrame | None = None
        self._meps_mtime: float | None = None


state = _EngineState()


def _sample_background(splits_path: Path, feature_names: list[str]) -> pd.DataFrame:
    splits = joblib.load(splits_path)
    X_train = splits["X_train"]
    if not isinstance(X_train, pd.DataFrame):
        X_train = pd.DataFrame(X_train, columns=feature_names)
    else:
        X_train = X_train[feature_names]

    n = min(SHAP_BACKGROUND_ROWS, len(X_train))
    return X_train.sample(n=n, random_state=42).reset_index(drop=True)


def _extract_shap_1d(raw_shap: Any, n_features: int, is_classifier: bool) -> np.ndarray:
    """Normalize SHAP output across TreeExplainer / Explainer / list formats."""
    values = getattr(raw_shap, "values", raw_shap)

    if isinstance(values, list):
        arr = np.asarray(values[1] if (is_classifier and len(values) > 1) else values[0], dtype=float)
    else:
        arr = np.asarray(values, dtype=float)

    if arr.ndim == 3:
        # Shape: (n_samples, n_features, n_classes) or (n_classes, n_samples, n_features)
        if arr.shape[1] == n_features and arr.shape[2] >= 2:
            vec = arr[0, :, 1 if is_classifier else 0]
        elif arr.shape[0] >= 2 and arr.shape[2] == n_features:
            vec = arr[1 if is_classifier else 0, 0, :]
        else:
            vec = arr.reshape(-1)[:n_features]
    elif arr.ndim == 2:
        vec = arr[0]
    else:
        vec = arr.reshape(-1)[:n_features]

    return np.asarray(vec, dtype=float)


def _build_safe_explainer(model: Any, bg_df: pd.DataFrame, is_classifier: bool) -> Any:
    """Build a compatibility-safe SHAP explainer, verifying it on 1 sample."""
    probe = bg_df.iloc[[0]]

    # 1. Try fast TreeExplainer first
    try:
        explainer = shap.TreeExplainer(model, data=bg_df)
        _ = _extract_shap_1d(explainer(probe), bg_df.shape[1], is_classifier)
        return explainer
    except Exception:
        pass

    # 2. Try TreeExplainer without explicit background
    try:
        explainer = shap.TreeExplainer(model)
        _ = _extract_shap_1d(explainer(probe), bg_df.shape[1], is_classifier)
        return explainer
    except Exception:
        pass

    # 3. Fallback to model-agnostic SHAP Explainer on prediction callable
    if is_classifier:
        predict_fn = lambda data: model.predict_proba(
            pd.DataFrame(data, columns=bg_df.columns)
        )[:, 1]
    else:
        predict_fn = lambda data: model.predict(
            pd.DataFrame(data, columns=bg_df.columns)
        )

    explainer = shap.Explainer(predict_fn, bg_df)
    _ = _extract_shap_1d(explainer(probe), bg_df.shape[1], is_classifier=False)
    return explainer


def load_artifacts() -> None:
    """Load preprocessors, XGBoost models, and SHAP explainers into memory."""
    required_files = [
        MODELS_DIR / "clin_imputer.pkl",
        MODELS_DIR / "clin_scaler.pkl",
        MODELS_DIR / "clin_cols.pkl",
        MODELS_DIR / "clinical_xgb.pkl",
        MODELS_DIR / "fin_imputer.pkl",
        MODELS_DIR / "fin_scaler.pkl",
        MODELS_DIR / "fin_cols.pkl",
        MODELS_DIR / "cost_xgb.pkl",
        DATA_DIR / "clin_splits.pkl",
        DATA_DIR / "fin_splits.pkl",
    ]
    missing = [str(p) for p in required_files if not p.exists()]
    if missing:
        raise FileNotFoundError(
            "Required model/data artifacts are missing. Run src/preprocess_all.py and "
            f"src/train_all.py first. Missing: {missing}"
        )

    state.clin_imputer = joblib.load(MODELS_DIR / "clin_imputer.pkl")
    state.clin_scaler = joblib.load(MODELS_DIR / "clin_scaler.pkl")
    state.clin_cols = list(joblib.load(MODELS_DIR / "clin_cols.pkl"))
    state.clinical_model = joblib.load(MODELS_DIR / "clinical_xgb.pkl")

    state.fin_imputer = joblib.load(MODELS_DIR / "fin_imputer.pkl")
    state.fin_scaler = joblib.load(MODELS_DIR / "fin_scaler.pkl")
    state.fin_cols = list(joblib.load(MODELS_DIR / "fin_cols.pkl"))
    state.cost_model = joblib.load(MODELS_DIR / "cost_xgb.pkl")

    clin_bg = _sample_background(DATA_DIR / "clin_splits.pkl", state.clin_cols)
    fin_bg = _sample_background(DATA_DIR / "fin_splits.pkl", state.fin_cols)

    state.clin_explainer = _build_safe_explainer(
        state.clinical_model, clin_bg, is_classifier=True
    )
    state.cost_explainer = _build_safe_explainer(
        state.cost_model, fin_bg, is_classifier=False
    )
    state.loaded = True


def _ensure_loaded() -> None:
    if not state.loaded:
        load_artifacts()


def _build_feature_frame(payload: dict[str, Any], cols: list[str]) -> pd.DataFrame:
    """Extract ordered feature values from request payload (case-insensitive fallback)."""
    lower_lookup = {str(k).lower(): v for k, v in payload.items()}
    row: dict[str, float] = {}
    for col in cols:
        val = payload.get(col, lower_lookup.get(col.lower()))
        if val is None or val == "":
            row[col] = np.nan
        else:
            try:
                num = float(val)
                row[col] = num if np.isfinite(num) else np.nan
            except (TypeError, ValueError):
                row[col] = np.nan
    return pd.DataFrame([row], columns=cols)


def _format_shap_drivers(
    cols: list[str],
    raw_df: pd.DataFrame,
    shap_vec: np.ndarray,
    precision: int,
    positive_label: str,
    negative_label: str,
) -> list[ShapDriver]:
    drivers: list[ShapDriver] = []
    for idx, col in enumerate(cols):
        raw_val = raw_df.iloc[0][col]
        clean_val = None if pd.isna(raw_val) else round(float(raw_val), 3)
        s_val = float(shap_vec[idx])
        drivers.append(
            ShapDriver(
                feature=col,
                shap_value=round(s_val, precision),
                feature_value=clean_val,
                direction=positive_label if s_val >= 0 else negative_label,
            )
        )
    drivers.sort(key=lambda d: abs(d.shap_value), reverse=True)
    return drivers


def _get_cleaned_dataframe(kind: str) -> pd.DataFrame:
    path = DATA_DIR / ("clinical_cleaned.csv" if kind == "clinical" else "meps_cleaned.csv")
    if not path.exists():
        raise FileNotFoundError(f"Cleaned dataset not found: {path}")

    mtime = path.stat().st_mtime
    if kind == "clinical":
        if state._clin_df_cache is None or state._clin_mtime != mtime:
            state._clin_df_cache = pd.read_csv(path, low_memory=False)
            state._clin_mtime = mtime
        return state._clin_df_cache

    if state._meps_df_cache is None or state._meps_mtime != mtime:
        state._meps_df_cache = pd.read_csv(path, low_memory=False)
        state._meps_mtime = mtime
    return state._meps_df_cache


@asynccontextmanager
async def lifespan(_: FastAPI):
    try:
        load_artifacts()
    except FileNotFoundError:
        # Allow app import/startup before training; endpoints will report clearly or load on demand
        pass
    yield


app = FastAPI(title="CareGuard AI Dual-Risk Engine", lifespan=lifespan)


@app.get("/health")
def health() -> dict[str, Any]:
    """Return engine readiness and loaded feature schemas."""
    return {
        "status": "ready" if state.loaded else "not_loaded",
        "clinical_features": state.clin_cols,
        "financial_features": state.fin_cols,
    }


@app.post("/predict", response_model=PredictResponse)
def predict(request: PredictRequest) -> PredictResponse:
    """Predict clinical deterioration risk (%) and out-of-pocket expense (INR) with SHAP drivers."""
    try:
        _ensure_loaded()
        payload = request.model_dump()

        # 1. Clinical preprocessing & inference
        clin_raw_df = _build_feature_frame(payload, state.clin_cols)
        clin_imp = state.clin_imputer.transform(clin_raw_df)
        clin_scaled = pd.DataFrame(
            state.clin_scaler.transform(clin_imp), columns=state.clin_cols
        )

        clin_prob = float(state.clinical_model.predict_proba(clin_scaled)[0, 1])
        clin_pct = round(float(np.clip(clin_prob * 100.0, 0.0, 100.0)), 1)
        if clin_pct >= 65.0:
            risk_tier = "HIGH"
        elif clin_pct >= 35.0:
            risk_tier = "MODERATE"
        else:
            risk_tier = "LOW"

        clin_shap_raw = state.clin_explainer(clin_scaled)
        clin_shap_vec = _extract_shap_1d(
            clin_shap_raw, len(state.clin_cols), is_classifier=True
        )
        clinical_drivers = _format_shap_drivers(
            state.clin_cols,
            clin_raw_df,
            clin_shap_vec,
            precision=4,
            positive_label="Increases Risk",
            negative_label="Decreases Risk",
        )

        # 2. Financial preprocessing & inference
        fin_raw_df = _build_feature_frame(payload, state.fin_cols)
        fin_imp = state.fin_imputer.transform(fin_raw_df)
        fin_scaled = pd.DataFrame(
            state.fin_scaler.transform(fin_imp), columns=state.fin_cols
        )

        raw_oop = float(state.cost_model.predict(fin_scaled)[0])
        estimated_oop_inr = round(max(0.0, raw_oop), 2)

        cost_shap_raw = state.cost_explainer(fin_scaled)
        cost_shap_vec = _extract_shap_1d(
            cost_shap_raw, len(state.fin_cols), is_classifier=False
        )
        cost_drivers = _format_shap_drivers(
            state.fin_cols,
            fin_raw_df,
            cost_shap_vec,
            precision=2,
            positive_label="Increases Cost (₹)",
            negative_label="Decreases Cost (₹)",
        )

        return PredictResponse(
            clinical_probability=clin_pct,
            clinical_risk_tier=risk_tier,
            estimated_oop_inr=estimated_oop_inr,
            clinical_shap_drivers=clinical_drivers,
            cost_shap_drivers=cost_drivers,
        )
    except HTTPException:
        raise
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Prediction error: {exc}") from exc


@app.get("/next-record")
def next_record() -> dict[str, Any]:
    """Sample one record each from clinical and MEPS cleaned datasets for live demo intake."""
    try:
        _ensure_loaded()
        clin_df = _get_cleaned_dataframe("clinical")
        meps_df = _get_cleaned_dataframe("meps")

        clin_row = clin_df.sample(n=1).iloc[0]
        meps_row = meps_df.sample(n=1).iloc[0]

        record: dict[str, Any] = {}
        for col in state.clin_cols:
            if col in clin_row.index:
                val = clin_row[col]
                record[col] = None if pd.isna(val) else round(float(val), 2)

        for col in state.fin_cols:
            if col in meps_row.index and col not in record:
                val = meps_row[col]
                record[col] = None if pd.isna(val) else round(float(val), 2)

        record["clinical_features"] = state.clin_cols
        record["financial_features"] = state.fin_cols
        if "target" in clin_row.index and pd.notna(clin_row["target"]):
            record["actual_clinical_target"] = int(clin_row["target"])
        if "oop_inr" in meps_row.index and pd.notna(meps_row["oop_inr"]):
            record["actual_oop_inr"] = round(float(meps_row["oop_inr"]), 2)

        return record
    except HTTPException:
        raise
    except Exception as exc:
        raise HTTPException(
            status_code=500, detail=f"Failed to fetch next record: {exc}"
        ) from exc
