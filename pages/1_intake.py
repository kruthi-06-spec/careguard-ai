"""Page 1: Patient Intake, Live Record Fetching, and Dual-Risk Assessment."""

from __future__ import annotations

from typing import Any

import requests
import streamlit as st

from src.ui_helpers import (
    STANDARD_CLINICAL_FIELDS,
    init_session_state,
    load_schema_cols,
    resolve_api_url,
    safe_slider,
)

init_session_state()
api_url = resolve_api_url()
payload: dict[str, Any] = st.session_state["patient_payload"]
clin_cols, _ = load_schema_cols()

st.title("🩺 Patient Intake & Dual-Risk Triage")
st.caption(
    "Enter clinical vitals and labs, or stream a live record to evaluate clinical deterioration risk "
    "and configure billing/home health coverage on the Financial Forecast page."
)

btn_col1, btn_col2 = st.columns(2)
with btn_col1:
    fetch_clicked = st.button(
        "Fetch Live Record (`GET /next-record`)",
        use_container_width=True,
        type="secondary",
    )
with btn_col2:
    predict_clicked = st.button(
        "Run Dual-Risk Assessment (`POST /predict`)",
        use_container_width=True,
        type="primary",
    )

if fetch_clicked:
    try:
        resp = requests.get(f"{api_url}/next-record", timeout=15)
        resp.raise_for_status()
        live_data = resp.json()

        meta: dict[str, Any] = {}
        for meta_key in (
            "actual_clinical_target",
            "actual_oop_inr",
            "clinical_features",
            "financial_features",
        ):
            if meta_key in live_data:
                meta[meta_key] = live_data.pop(meta_key)

        updated = dict(payload)
        for k, v in live_data.items():
            if v is not None:
                updated[k] = float(v)
        st.session_state["patient_payload"] = updated
        st.session_state["live_record_meta"] = meta
        st.session_state["assessment_result"] = None
        st.toast("Loaded live patient & MEPS record.", icon="✅")
        st.rerun()
    except requests.RequestException as exc:
        st.error(f"Could not fetch live record from `{api_url}/next-record`: {exc}")

if st.session_state.get("live_record_meta"):
    meta = st.session_state["live_record_meta"]
    meta_parts = []
    if "actual_clinical_target" in meta:
        meta_parts.append(
            f"Ground-Truth Clinical Label: **{'Deteriorated (1)' if meta['actual_clinical_target'] == 1 else 'Stable (0)'}**"
        )
    if "actual_oop_inr" in meta:
        meta_parts.append(f"Ground-Truth MEPS OOP: **₹{meta['actual_oop_inr']:,.2f}**")
    if meta_parts:
        st.info("Live Record Ground Truth — " + " | ".join(meta_parts))

st.divider()

st.subheader("Clinical Vitals & Labs")
col_left, col_right = st.columns(2, gap="large")

with col_left:
    payload["age"] = safe_slider("Age (years)", 0, 105, payload.get("age", 62), step=1, is_int=True)
    payload["heart_rate"] = safe_slider("Heart Rate (bpm)", 30, 200, payload.get("heart_rate", 96), step=1, is_int=True)
    payload["systolic_bp"] = safe_slider("Systolic Blood Pressure (mmHg)", 50, 240, payload.get("systolic_bp", 118), step=1, is_int=True)
    payload["resp_rate"] = safe_slider("Respiratory Rate (breaths/min)", 6, 50, payload.get("resp_rate", 20), step=1, is_int=True)

with col_right:
    payload["spo2"] = safe_slider("SpO2 (%)", 50, 100, payload.get("spo2", 95), step=1, is_int=True)
    payload["temperature"] = safe_slider("Temperature", 33.0, 42.5, payload.get("temperature", 37.4), step=0.1)
    payload["wbc_count"] = safe_slider("WBC Count (10^9/L)", 0.5, 45.0, payload.get("wbc_count", 11.2), step=0.1)

    custom_clin = [c for c in clin_cols if c not in STANDARD_CLINICAL_FIELDS]
    if custom_clin:
        st.markdown("**Additional Model Clinical Features**")
        for feat in custom_clin:
            cur = float(payload.get(feat, 0.0) or 0.0)
            payload[feat] = float(
                st.number_input(f"{feat} (clinical)", value=cur, format="%.3f")
            )

st.session_state["patient_payload"] = payload

if predict_clicked:
    try:
        with st.spinner("Running XGBoost + SHAP Dual-Risk Inference..."):
            resp = requests.post(f"{api_url}/predict", json=payload, timeout=20)
            resp.raise_for_status()
            st.session_state["assessment_result"] = resp.json()
        st.rerun()
    except requests.RequestException as exc:
        st.error(f"Prediction request failed (`{api_url}/predict`): {exc}")

result = st.session_state.get("assessment_result")
if result:
    st.divider()
    st.subheader("Executive Dual-Risk Assessment")
    m1, m2, m3 = st.columns(3)
    m1.metric("Clinical Deterioration Risk", f"{result['clinical_probability']:.1f}%")
    m2.metric("Clinical Risk Tier", result["clinical_risk_tier"])
    m3.metric("Estimated Out-of-Pocket Expense", f"₹{result['estimated_oop_inr']:,.2f}")

    tier = result["clinical_risk_tier"]
    if tier == "HIGH":
        st.error("🚨 HIGH clinical deterioration risk detected. Immediate clinical review recommended.")
    elif tier == "MODERATE":
        st.warning("⚠️ MODERATE clinical deterioration risk detected. Close monitoring advised.")
    else:
        st.success("✅ LOW clinical deterioration risk. Standard care pathway.")

    nav1, nav2, nav3 = st.columns(3)
    with nav1:
        if st.button("Open Clinical Risk Deep-Dive 🫀", use_container_width=True, type="primary"):
            st.switch_page("pages/2_clinical.py")
    with nav2:
        if st.button("Open Financial Forecast Deep-Dive 💰", use_container_width=True, type="primary"):
            st.switch_page("pages/3_financial.py")
    with nav3:
        if st.button("Explore Cohort Data 📊", use_container_width=True):
            st.switch_page("pages/4_cohort_data.py")