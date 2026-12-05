from __future__ import annotations

import os
from typing import Any

import joblib
import matplotlib.pyplot as plt
import pandas as pd
import streamlit as st

DEFAULT_API_URL = "http://127.0.0.1:8000"

STANDARD_CLINICAL_FIELDS = [
    "age",
    "heart_rate",
    "systolic_bp",
    "resp_rate",
    "spo2",
    "temperature",
    "wbc_count",
]

STANDARD_FINANCIAL_FIELDS = [
    "age",
    "visits",
    "visit_type",
    "insurance",
]


DEFAULT_API_URL = "http://127.0.0.1:8000"


def resolve_api_url() -> str:
    """Return a valid HTTP(S) base URL with no trailing slash without mutating widget state."""
    raw = str(st.session_state.get("api_url") or DEFAULT_API_URL).strip().rstrip("/")
    if not raw:
        raw = DEFAULT_API_URL
    if not raw.startswith(("http://", "https://")):
        raw = f"http://{raw}"
    return raw


def init_session_state() -> None:
    """Initialize required session_state keys safely."""
    if "api_url" not in st.session_state:
        st.session_state["api_url"] = DEFAULT_API_URL
    if "patient_payload" not in st.session_state or not isinstance(
        st.session_state["patient_payload"], dict
    ):
        st.session_state["patient_payload"] = {
            "age": 62,
            "heart_rate": 96,
            "systolic_bp": 118,
            "resp_rate": 20,
            "spo2": 95,
            "temperature": 37.4,
            "wbc_count": 11.2,
            "visits": 8,
            "visit_type": 1,
            "insurance": 1,
        }
    if "assessment_result" not in st.session_state:
        st.session_state["assessment_result"] = None
    if "live_record_meta" not in st.session_state:
        st.session_state["live_record_meta"] = None


@st.cache_data(show_spinner=False)
def load_schema_cols() -> tuple[list[str], list[str]]:
    """Load saved clinical and financial feature column lists if available."""
    clin_cols: list[str] = []
    fin_cols: list[str] = []
    if os.path.exists("models/clin_cols.pkl"):
        try:
            loaded = joblib.load("models/clin_cols.pkl")
            if isinstance(loaded, (list, tuple)):
                clin_cols = [str(c) for c in loaded]
        except Exception:
            clin_cols = []
    if os.path.exists("models/fin_cols.pkl"):
        try:
            loaded = joblib.load("models/fin_cols.pkl")
            if isinstance(loaded, (list, tuple)):
                fin_cols = [str(c) for c in loaded]
        except Exception:
            fin_cols = []
    return clin_cols, fin_cols


def safe_slider(
    label: str,
    min_val: float,
    max_val: float,
    default_val: Any,
    step: float = 1.0,
    is_int: bool = False,
) -> float | int:
    """Render a slider clamped safely within [min_val, max_val]."""
    try:
        num = float(default_val)
    except (TypeError, ValueError):
        num = float(min_val)
    if pd.isna(num):
        num = float(min_val)
    clamped = max(float(min_val), min(float(max_val), num))
    if is_int:
        return st.slider(
            label,
            min_value=int(min_val),
            max_value=int(max_val),
            value=int(round(clamped)),
            step=int(step),
        )
    return st.slider(
        label,
        min_value=float(min_val),
        max_value=float(max_val),
        value=float(clamped),
        step=float(step),
    )


def render_shap_bar_chart(
    drivers: list[dict[str, Any]],
    title: str,
    value_label: str,
) -> None:
    """Render a horizontal bar chart for SHAP feature contributions."""
    if not drivers:
        st.info("No SHAP driver values returned for this prediction.")
        return

    df = pd.DataFrame(drivers)
    if "feature" not in df.columns or "shap_value" not in df.columns:
        st.dataframe(df, use_container_width=True)
        return

    df["shap_value"] = pd.to_numeric(df["shap_value"], errors="coerce").fillna(0.0)
    df = df.sort_values("shap_value", key=abs, ascending=True).tail(8)

    colors = ["#d9534f" if v > 0 else "#2b8cbe" for v in df["shap_value"]]
    fig, ax = plt.subplots(figsize=(6.5, 3.8))
    ax.barh(df["feature"].astype(str), df["shap_value"], color=colors)
    ax.axvline(0, color="#555555", linewidth=0.9)
    ax.set_title(title)
    ax.set_xlabel(value_label)
    plt.tight_layout()
    st.pyplot(fig, clear_figure=True)
    plt.close(fig)


def render_drivers_table(drivers: list[dict[str, Any]]) -> None:
    """Render a clean summary table of SHAP drivers."""
    if not drivers:
        st.info("No feature attribution rows available.")
        return
    df = pd.DataFrame(drivers)
    st.dataframe(df, use_container_width=True, hide_index=True)


def render_page_nav_buttons(current_page: str) -> None:
    """Render quick cross-navigation buttons across pages."""
    st.divider()
    cols = st.columns(4)
    pages = [
        ("intake", "🩺 Patient Intake", "pages/1_intake.py"),
        ("clinical", "🫀 Clinical Risk", "pages/2_clinical.py"),
        ("financial", "💰 Financial Forecast", "pages/3_financial.py"),
        ("cohort", "📊 Cohort Explorer", "pages/4_cohort_data.py"),
    ]
    for idx, (key, label, path) in enumerate(pages):
        with cols[idx]:
            if st.button(
                label,
                key=f"nav_{current_page}_{key}",
                disabled=(current_page == key),
                use_container_width=True,
            ):
                st.switch_page(path)