"""Page 3: Billing Controls, Overall Bill & Out-of-Pocket Expense Forecast (INR)."""

from __future__ import annotations

from typing import Any

import requests
import streamlit as st

from src.ui_helpers import (
    STANDARD_FINANCIAL_FIELDS,
    init_session_state,
    load_schema_cols,
    render_drivers_table,
    render_page_nav_buttons,
    render_shap_bar_chart,
    resolve_api_url,
    safe_slider,
)

init_session_state()
api_url = resolve_api_url()
payload: dict[str, Any] = st.session_state["patient_payload"]
_, fin_cols = load_schema_cols()


def estimate_overall_bill_inr(est_oop: float, ins_code: int, api_result: dict[str, Any]) -> tuple[float, str]:
    """Return (estimated_overall_bill_inr, calculation_note)."""
    for total_key in ("estimated_overall_inr", "estimated_total_inr", "total_bill_inr", "estimated_charge_inr"):
        if total_key in api_result and api_result[total_key] is not None:
            return float(api_result[total_key]), "Model-predicted total care bill"

    self_pay_share_map = {1: 0.25, 2: 0.12, 3: 1.00}
    share = self_pay_share_map.get(ins_code, 0.25)
    if share <= 0.0:
        return est_oop, "Estimated from out-of-pocket baseline"
    return est_oop / share, f"Estimated from OOP assuming ~{int(share * 100)}% patient share (code {ins_code})"


st.title("💰 Financial & Overall Bill Forecast (₹)")
st.caption(
    "Configure home health visits and insurance coverage to estimate both the overall care bill "
    "and patient out-of-pocket expense (₹) with SHAP explainability."
)

st.subheader("Billing, Home Health Visits & Coverage")
b_col1, b_col2, b_col3 = st.columns(3, gap="medium")

with b_col1:
    payload["visits"] = safe_slider(
        "Home Health Visits / Days",
        1,
        120,
        payload.get("visits", 8),
        step=1,
        is_int=True,
    )

with b_col2:
    visit_options = {
        1: "1 — Agency / Standard Home Health Visit",
        2: "2 — Independent / Specialized Care",
        3: "3 — Skilled Nursing / Therapy Intensive",
        4: "4 — Other / Extended Care",
    }
    cur_vtype = int(round(float(payload.get("visit_type", 1))))
    if cur_vtype not in visit_options:
        visit_options[cur_vtype] = f"{cur_vtype} — Code {cur_vtype}"
    vtype_keys = sorted(visit_options.keys())
    selected_vtype = st.selectbox(
        "Visit / Procedure Type",
        options=vtype_keys,
        index=vtype_keys.index(cur_vtype),
        format_func=lambda k: visit_options[k],
    )
    payload["visit_type"] = float(selected_vtype)

with b_col3:
    ins_options = {
        1: "1 — Any Private Insurance",
        2: "2 — Public Insurance Only (Medicare/Medicaid)",
        3: "3 — Uninsured",
    }
    cur_ins = int(round(float(payload.get("insurance", 1))))
    if cur_ins not in ins_options:
        ins_options[cur_ins] = f"{cur_ins} — Coverage Code {cur_ins}"
    ins_keys = sorted(ins_options.keys())
    selected_ins = st.selectbox(
        "Insurance Coverage (`INSCOV` / `INSURC`)",
        options=ins_keys,
        index=ins_keys.index(cur_ins),
        format_func=lambda k: ins_options[k],
    )
    payload["insurance"] = float(selected_ins)

custom_fin = [c for c in fin_cols if c not in STANDARD_FINANCIAL_FIELDS]
if custom_fin:
    st.markdown("**Additional Model Financial Features**")
    extra_cols = st.columns(min(len(custom_fin), 3))
    for idx, feat in enumerate(custom_fin):
        with extra_cols[idx % len(extra_cols)]:
            cur = float(payload.get(feat, 0.0) or 0.0)
            payload[feat] = float(
                st.number_input(f"{feat} (financial)", value=cur, format="%.3f")
            )

st.session_state["patient_payload"] = payload

if st.button("Calculate Overall Bill & Out-of-Pocket Forecast", type="primary", use_container_width=True):
    try:
        with st.spinner("Running MEPS Financial & SHAP Inference..."):
            resp = requests.post(f"{api_url}/predict", json=payload, timeout=20)
            resp.raise_for_status()
            st.session_state["assessment_result"] = resp.json()
    except requests.RequestException as exc:
        st.error(f"Financial forecast request failed (`{api_url}/predict`): {exc}")

st.divider()

result = st.session_state.get("assessment_result")
if not result:
    st.info(
        "Adjust your visits and coverage above and click **Calculate Overall Bill & Out-of-Pocket Forecast** "
        "(or run an assessment from **Patient Intake**) to view bill estimates and SHAP drivers."
    )
else:
    est_oop = float(result["estimated_oop_inr"])
    ins_code = int(round(float(payload.get("insurance", 1))))
    est_overall, bill_note = estimate_overall_bill_inr(est_oop, ins_code, result)
    est_covered = max(est_overall - est_oop, 0.0)

    if est_oop >= 25_000 or est_overall >= 100_000:
        st.error(
            f"💸 **HIGH FINANCIAL EXPOSURE — Estimated Overall Bill: ₹{est_overall:,.2f} | "
            f"Estimated Out-of-Pocket: ₹{est_oop:,.2f}**"
        )
    elif est_oop >= 5_000:
        st.warning(
            f"💳 **MODERATE EXPENSE — Estimated Overall Bill: ₹{est_overall:,.2f} | "
            f"Estimated Out-of-Pocket: ₹{est_oop:,.2f}**"
        )
    else:
        st.success(
            f"✅ **LOW EXPENSE — Estimated Overall Bill: ₹{est_overall:,.2f} | "
            f"Estimated Out-of-Pocket: ₹{est_oop:,.2f}**"
        )

    st.subheader("Overall Bill & Out-of-Pocket Summary")
    k1, k2, k3, k4 = st.columns(4)
    k1.metric("Estimated Overall Bill", f"₹{est_overall:,.2f}")
    k2.metric("Estimated Out-of-Pocket (OOP)", f"₹{est_oop:,.2f}")
    k3.metric("Estimated Covered / Other Share", f"₹{est_covered:,.2f}")
    k4.metric("Home Health Visits / Days", f"{float(payload.get('visits', 0)):.0f}")
    st.caption(bill_note)

    st.divider()
    st.subheader("Financial SHAP Explainability (MEPS 2021 Home Health Model)")
    drivers = result.get("cost_shap_drivers", [])

    chart_col, table_col = st.columns([3, 2], gap="large")
    with chart_col:
        render_shap_bar_chart(
            drivers,
            title="Top Out-of-Pocket Expense Drivers (SHAP ₹ Impact)",
            value_label="SHAP Impact on Out-of-Pocket Cost (₹)",
        )
    with table_col:
        st.markdown("**Cost Driver Breakdown**")
        render_drivers_table(drivers)

render_page_nav_buttons("financial")