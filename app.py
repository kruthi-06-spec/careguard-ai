"""CareGuard AI multi-page Streamlit entrypoint."""

from __future__ import annotations

import streamlit as st

from src.ui_helpers import init_session_state

st.set_page_config(
    page_title="CareGuard AI — Dual-Risk Early Warning",
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="expanded",
)

init_session_state()

with st.sidebar:
    st.markdown("## 🛡️ CareGuard AI")
    st.caption("Clinical Deterioration & Financial Toxicity Early Warning System")
    st.text_input(
        "FastAPI Backend URL",
        key="api_url",
        help="Base URL of the running CareGuard AI FastAPI service.",
    )
    if st.session_state.get("assessment_result"):
        res = st.session_state["assessment_result"]
        st.divider()
        st.caption("Latest Assessment Snapshot")
        if "clinical_probability" in res and "clinical_risk_tier" in res:
            st.metric(
                "Clinical Risk",
                f"{float(res['clinical_probability']):.1f}% ({res['clinical_risk_tier']})",
            )
        if "estimated_oop_inr" in res:
            st.metric("Est. OOP Expense", f"₹{float(res['estimated_oop_inr']):,.2f}")
pg = st.navigation(
    [
        st.Page("pages/1_intake.py", title="Patient Intake", icon="🩺", default=True),
        st.Page("pages/2_clinical.py", title="Clinical Risk", icon="🫀"),
        st.Page("pages/3_financial.py", title="Financial Forecast", icon="💰"),
        st.Page("pages/4_cohort_data.py", title="Cohort Explorer", icon="📊"),
    ]
)
pg.run()
