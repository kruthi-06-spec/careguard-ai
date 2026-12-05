"""Page 2: Clinical Deterioration Risk Alert, Vitals, and SHAP Explainability."""

from __future__ import annotations

import streamlit as st

from src.ui_helpers import (
    init_session_state,
    render_drivers_table,
    render_page_nav_buttons,
    render_shap_bar_chart,
)

init_session_state()

st.title("🫀 Clinical Deterioration Risk Analysis")

result = st.session_state.get("assessment_result")
payload = st.session_state.get("patient_payload", {})

if not result:
    st.info(
        "No active dual-risk assessment found. Go to **Patient Intake** to load a live record "
        "or enter vitals and run an assessment."
    )
    if st.button("Go to Patient Intake 🩺", type="primary"):
        st.switch_page("pages/1_intake.py")
else:
    prob = float(result["clinical_probability"])
    tier = str(result["clinical_risk_tier"])

    # Dedicated clinical deterioration alert banner
    if tier == "HIGH":
        st.error(
            f"🚨 **HIGH CLINICAL DETERIORATION ALERT — {prob:.1f}% Probability** | "
            "Escalate for rapid clinical evaluation and continuous monitoring."
        )
    elif tier == "MODERATE":
        st.warning(
            f"⚠️ **MODERATE CLINICAL RISK — {prob:.1f}% Probability** | "
            "Increase vital sign check frequency and review abnormal drivers."
        )
    else:
        st.success(
            f"✅ **LOW CLINICAL RISK — {prob:.1f}% Probability** | "
            "Patient vitals are within lower-risk bounds."
        )

    st.subheader("Current Patient Vital Signs")
    v1, v2, v3, v4, v5, v6, v7 = st.columns(7)
    v1.metric("Age", f"{payload.get('age', 0):.0f} yr")
    v2.metric("Heart Rate", f"{payload.get('heart_rate', 0):.0f} bpm")
    v3.metric("Systolic BP", f"{payload.get('systolic_bp', 0):.0f} mmHg")
    v4.metric("Resp Rate", f"{payload.get('resp_rate', 0):.0f} /min")
    v5.metric("SpO2", f"{payload.get('spo2', 0):.0f} %")
    v6.metric("Temp", f"{payload.get('temperature', 0):.1f}")
    v7.metric("WBC", f"{payload.get('wbc_count', 0):.1f}")

    st.divider()
    st.subheader("Clinical Deterioration SHAP Explainability")
    drivers = result.get("clinical_shap_drivers", [])

    chart_col, table_col = st.columns([3, 2], gap="large")
    with chart_col:
        render_shap_bar_chart(
            drivers,
            title="Top Clinical Feature Contributions (SHAP Log-Odds / Risk Impact)",
            value_label="SHAP Impact on Deterioration Risk",
        )
    with table_col:
        st.markdown("**Top Risk Drivers Breakdown**")
        render_drivers_table(drivers)

render_page_nav_buttons("clinical")
