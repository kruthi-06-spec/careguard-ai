"""Page 4: Cohort Explorer for Cleaned Clinical and 2021 MEPS Home Health Data."""

from __future__ import annotations

import matplotlib.pyplot as plt
import pandas as pd
import streamlit as st

from src.ui_helpers import DATA_DIR, init_session_state, render_page_nav_buttons

init_session_state()

st.title("📊 Cohort Data Explorer")
st.caption("Inspect the preprocessed clinical deterioration cohort and 2021 MEPS Home Health OOP dataset.")

clin_path = DATA_DIR / "clinical_cleaned.csv"
meps_path = DATA_DIR / "meps_cleaned.csv"


@st.cache_data(show_spinner=False)
def load_csv(path_str: str) -> pd.DataFrame:
    return pd.read_csv(path_str, low_memory=False)


clin_df = load_csv(str(clin_path)) if clin_path.exists() else None
meps_df = load_csv(str(meps_path)) if meps_path.exists() else None

# Cohort summary metrics
s1, s2, s3, s4 = st.columns(4)
s1.metric("Clinical Cohort Rows", f"{len(clin_df):,}" if clin_df is not None else "N/A")
s2.metric(
    "Deterioration Rate",
    f"{clin_df['target'].mean():.2%}" if (clin_df is not None and "target" in clin_df.columns) else "N/A",
)
s3.metric("MEPS Cohort Rows", f"{len(meps_df):,}" if meps_df is not None else "N/A")
s4.metric(
    "Mean MEPS OOP (₹)",
    f"₹{meps_df['oop_inr'].mean():,.2f}" if (meps_df is not None and "oop_inr" in meps_df.columns) else "N/A",
)

tab_clin, tab_meps = st.tabs(
    ["🫀 Clinical Cohort (`clinical_cleaned.csv`)", "💰 MEPS Home Health Cohort (`meps_cleaned.csv`)"]
)

with tab_clin:
    if clin_df is None:
        st.warning(f"Dataset not found at `{clin_path}`. Run `python src/preprocess_all.py` first.")
    else:
        c1, c2 = st.columns(2, gap="large")
        with c1:
            if "target" in clin_df.columns:
                fig, ax = plt.subplots(figsize=(5.5, 3.4))
                counts = clin_df["target"].value_counts().sort_index()
                labels = ["Stable (0)" if k == 0 else "Deteriorated (1)" for k in counts.index]
                ax.bar(labels, counts.values, color=["#10b981", "#ef4444"], width=0.5)
                ax.set_title("Clinical Outcome Distribution")
                ax.set_ylabel("Patient Records")
                ax.spines["top"].set_visible(False)
                ax.spines["right"].set_visible(False)
                fig.tight_layout()
                st.pyplot(fig, use_container_width=True)
                plt.close(fig)
        with c2:
            numeric_clin = [c for c in clin_df.columns if c != "target"]
            if numeric_clin:
                chosen_feat = st.selectbox("Select Clinical Feature Distribution", numeric_clin)
                fig, ax = plt.subplots(figsize=(5.5, 3.4))
                vals = clin_df[chosen_feat].dropna()
                ax.hist(vals, bins=30, color="#3b82f6", alpha=0.85, edgecolor="white")
                ax.set_title(f"{chosen_feat} Distribution")
                ax.set_xlabel(chosen_feat)
                ax.set_ylabel("Count")
                ax.spines["top"].set_visible(False)
                ax.spines["right"].set_visible(False)
                fig.tight_layout()
                st.pyplot(fig, use_container_width=True)
                plt.close(fig)

        st.markdown("**Clinical Summary Statistics**")
        st.dataframe(clin_df.describe().T, use_container_width=True)
        st.markdown("**Sample Records (Top 100)**")
        st.dataframe(clin_df.head(100), use_container_width=True, hide_index=True)

with tab_meps:
    if meps_df is None:
        st.warning(f"Dataset not found at `{meps_path}`. Run `python src/preprocess_all.py` first.")
    else:
        m1, m2 = st.columns(2, gap="large")
        with m1:
            if "oop_inr" in meps_df.columns:
                fig, ax = plt.subplots(figsize=(5.5, 3.4))
                oop_vals = meps_df["oop_inr"].dropna()
                upper = float(oop_vals.quantile(0.95)) if len(oop_vals) else 1000.0
                clipped = oop_vals[oop_vals <= max(upper, 1.0)]
                ax.hist(clipped, bins=30, color="#f59e0b", alpha=0.85, edgecolor="white")
                ax.set_title("Out-of-Pocket Expense Distribution (<= 95th pct, ₹)")
                ax.set_xlabel("Out-of-Pocket Expense (₹)")
                ax.set_ylabel("Visits")
                ax.spines["top"].set_visible(False)
                ax.spines["right"].set_visible(False)
                fig.tight_layout()
                st.pyplot(fig, use_container_width=True)
                plt.close(fig)
        with m2:
            if "insurance" in meps_df.columns and "oop_inr" in meps_df.columns:
                fig, ax = plt.subplots(figsize=(5.5, 3.4))
                grouped = meps_df.groupby("insurance")["oop_inr"].mean().sort_index()
                ax.bar(grouped.index.astype(str), grouped.values, color="#6366f1", width=0.5)
                ax.set_title("Mean OOP Expense (₹) by Insurance Code")
                ax.set_xlabel("Insurance Coverage Code")
                ax.set_ylabel("Mean OOP (₹)")
                ax.spines["top"].set_visible(False)
                ax.spines["right"].set_visible(False)
                fig.tight_layout()
                st.pyplot(fig, use_container_width=True)
                plt.close(fig)

        st.markdown("**MEPS Summary Statistics**")
        st.dataframe(meps_df.describe().T, use_container_width=True)
        st.markdown("**Sample Records (Top 100)**")
        st.dataframe(meps_df.head(100), use_container_width=True, hide_index=True)

render_page_nav_buttons("cohort")
