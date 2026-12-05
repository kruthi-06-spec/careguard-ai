"""CareGuard AI preprocessing pipeline for clinical deterioration and MEPS OOP expenses."""

from __future__ import annotations

import gc
from pathlib import Path
from typing import Iterable

import joblib
import numpy as np
import pandas as pd
from sklearn.impute import KNNImputer
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import MinMaxScaler

ROOT_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT_DIR / "data"
MODELS_DIR = ROOT_DIR / "models"

MAX_CLINICAL_ROWS = 150_000
USD_TO_INR = 85.0
IMPUTE_BATCH_SIZE = 5_000

CLINICAL_TARGET_PATTERNS = [
    "clinical_deterioration",
    "deterioration",
    "sepsislabel",
    "sepsis",
    "hospital_expire_flag",
    "in_hospital_mortality",
    "icu_mortality",
    "mortality",
    "outcome",
    "target",
    "label",
    "risk",
    "expired",
    "death",
]

CLINICAL_FEATURE_ALIASES: dict[str, list[str]] = {
    "age": ["age", "patient_age", "anchor_age", "age_years", "age_yrs"],
    "heart_rate": ["heart_rate", "hr", "heartrate", "pulse", "pulse_rate", "bpm"],
    "systolic_bp": [
        "systolic_bp",
        "sbp",
        "sysbp",
        "bp_systolic",
        "systolic",
        "nibp_sbp",
        "art_sbp",
        "bp_sys",
    ],
    "resp_rate": [
        "resp_rate",
        "respiratory_rate",
        "resprate",
        "resp",
        "rr",
        "breathing_rate",
    ],
    "spo2": [
        "spo2",
        "o2sat",
        "oxygen_saturation",
        "sao2",
        "o2_sat",
        "sp_o2",
    ],
    "temperature": [
        "temperature",
        "temp",
        "temp_c",
        "temp_f",
        "body_temp",
        "body_temperature",
    ],
    "wbc_count": [
        "wbc_count",
        "wbc",
        "white_blood_cells",
        "white_blood_cell_count",
        "leukocytes",
        "wbc_val",
    ],
}

MEPS_EXCLUDED_SUBSTRINGS = (
    "DUID",
    "PID",
    "DUPERSID",
    "PERSON_ID",
    "EVNTIDX",
    "PANEL",
    "FAMID",
    "RULETR",
    "RUSIZE",
    "VARSTR",
    "VARPSU",
    "PERWT",
    "WEIGHT",
    "SAQWT",
    "DIABW",
    "SPOUSE",
    "BIRTH_",
    "PAID_",
    "TOTAL_PAID",
    "TOTAL_CHARGE",
)

MEPS_EXPENDITURE_LEAKAGE_SUFFIXES = (
    "XP21X",
    "SF21X",
    "MR21X",
    "MD21X",
    "PV21X",
    "VA21X",
    "TR21X",
    "OF21X",
    "SL21X",
    "OT21X",
    "WC21X",
    "OR21X",
    "OU21X",
    "TC21X",
)


def log(message: str) -> None:
    """Print status immediately for long-running preprocessing steps."""
    print(message, flush=True)


def _norm_col(name: str) -> str:
    return str(name).strip().lower().replace(" ", "_").replace("-", "_")


def _find_matching_column(columns: Iterable[str], candidates: list[str]) -> str | None:
    """Find best matching column by exact normalized name first, then substring."""
    norm_map = {_norm_col(c): c for c in columns}
    for cand in candidates:
        if cand in norm_map:
            return norm_map[cand]
    for cand in candidates:
        for norm, orig in norm_map.items():
            if cand in norm:
                return orig
    return None


def _coerce_binary_target(series: pd.Series) -> pd.Series:
    """Convert numeric or string target labels to 0/1 floats (NaN if invalid)."""
    if pd.api.types.is_numeric_dtype(series):
        numeric = pd.to_numeric(series, errors="coerce")
        unique_vals = set(numeric.dropna().unique().tolist())
        if unique_vals.issubset({0, 1, 0.0, 1.0}):
            return numeric
        # Binarize continuous/multi-level risk score if needed
        median_or_thresh = 0.5 if (numeric.min() >= 0 and numeric.max() <= 1) else numeric.median()
        return (numeric > median_or_thresh).where(numeric.notna(), np.nan).astype(float)

    mapping = {
        "1": 1.0,
        "true": 1.0,
        "yes": 1.0,
        "y": 1.0,
        "positive": 1.0,
        "pos": 1.0,
        "high": 1.0,
        "deterioration": 1.0,
        "expired": 1.0,
        "dead": 1.0,
        "sepsis": 1.0,
        "0": 0.0,
        "false": 0.0,
        "no": 0.0,
        "n": 0.0,
        "negative": 0.0,
        "neg": 0.0,
        "low": 0.0,
        "alive": 0.0,
        "normal": 0.0,
        "stable": 0.0,
    }
    cleaned = series.astype(str).str.strip().str.lower().map(mapping)
    if cleaned.notna().sum() == 0:
        return pd.to_numeric(series, errors="coerce")
    return cleaned


def _detect_clinical_target(df: pd.DataFrame) -> str:
    """Auto-detect the clinical deterioration/outcome target column."""
    cols = list(df.columns)
    norm_map = {_norm_col(c): c for c in cols}

    # First pass: exact matches
    for pattern in CLINICAL_TARGET_PATTERNS:
        if pattern in norm_map:
            return norm_map[pattern]

    # Second pass: substring matches, preferring binary-like columns
    candidates: list[str] = []
    for pattern in CLINICAL_TARGET_PATTERNS:
        for norm, orig in norm_map.items():
            if pattern in norm and orig not in candidates:
                candidates.append(orig)

    for cand in candidates:
        uniq = df[cand].dropna().nunique()
        if 1 < uniq <= 2:
            return cand
    if candidates:
        return candidates[0]

    # Last resort: look for any binary column near the end of the table
    for orig in reversed(cols):
        if df[orig].dropna().nunique() == 2:
            return orig

    raise ValueError(
        "Could not auto-detect clinical target column in data/clinical_raw.csv. "
        f"Available columns: {cols}"
    )


def _impute_in_batches(
    imputer: KNNImputer, X: pd.DataFrame, label: str
) -> np.ndarray:
    """Transform X with KNNImputer in memory-safe batches."""
    n_rows = len(X)
    if n_rows <= IMPUTE_BATCH_SIZE:
        return imputer.transform(X)

    chunks: list[np.ndarray] = []
    for start in range(0, n_rows, IMPUTE_BATCH_SIZE):
        end = min(start + IMPUTE_BATCH_SIZE, n_rows)
        chunks.append(imputer.transform(X.iloc[start:end]))
        if end % (IMPUTE_BATCH_SIZE * 4) == 0 or end == n_rows:
            log(f"    Imputed {label}: {end:,}/{n_rows:,} rows")
    return np.vstack(chunks)


def _resolve_input_csv(preferred_name: str, fallback_name: str) -> Path:
    """Resolve raw CSV path, supporting both *_raw.csv and simplified *.csv names."""
    preferred = DATA_DIR / preferred_name
    if preferred.exists():
        return preferred
    fallback = DATA_DIR / fallback_name
    if fallback.exists():
        return fallback
    raise FileNotFoundError(
        f"Missing required dataset: expected {preferred} (or {fallback})."
    )


def preprocess_clinical() -> None:
    """Preprocess clinical deterioration dataset and save splits/transformers."""
    raw_path = _resolve_input_csv("clinical_raw.csv", "clinical.csv")

    log(f"[Clinical] Loading {raw_path} ...")
    df = pd.read_csv(raw_path, low_memory=False)
    log(f"[Clinical] Loaded {len(df):,} rows and {len(df.columns)} columns.")

    if len(df) > MAX_CLINICAL_ROWS:
        log(f"[Clinical] Sampling {MAX_CLINICAL_ROWS:,} rows (random_state=42)...")
        df = df.sample(n=MAX_CLINICAL_ROWS, random_state=42).reset_index(drop=True)
        gc.collect()

    target_col = _detect_clinical_target(df)
    log(f"[Clinical] Auto-detected target column: '{target_col}'")

    # Auto-detect standard clinical vitals/labs and map to canonical names
    selected_map: dict[str, str] = {}
    used_raw_cols = {target_col}
    for canonical, aliases in CLINICAL_FEATURE_ALIASES.items():
        available = [c for c in df.columns if c not in used_raw_cols]
        match = _find_matching_column(available, aliases)
        if match is not None:
            selected_map[match] = canonical
            used_raw_cols.add(match)

    # Add fallback numeric columns if fewer than 7 standard vitals were matched
    exclude_id_tokens = ("id", "index", "unnamed", "timestamp", "time", "date")
    if len(selected_map) < len(CLINICAL_FEATURE_ALIASES):
        for col in df.columns:
            if col in used_raw_cols:
                continue
            norm = _norm_col(col)
            if any(tok == norm or norm.endswith(f"_{tok}") for tok in exclude_id_tokens):
                continue
            numeric_series = pd.to_numeric(df[col], errors="coerce")
            if numeric_series.notna().mean() >= 0.3 and numeric_series.nunique(dropna=True) > 1:
                selected_map[col] = col
                used_raw_cols.add(col)
            if len(selected_map) >= len(CLINICAL_FEATURE_ALIASES):
                break

    if not selected_map:
        raise ValueError("No valid clinical feature columns found in data/clinical_raw.csv.")

    clin_cols = list(selected_map.values())
    log(f"[Clinical] Selected {len(clin_cols)} features: {clin_cols}")

    # Build clean DataFrame with canonical/selected feature names + target
    clean_df = pd.DataFrame(index=df.index)
    for raw_col, out_col in selected_map.items():
        clean_df[out_col] = pd.to_numeric(df[raw_col], errors="coerce")
    clean_df["target"] = _coerce_binary_target(df[target_col])

    del df
    gc.collect()

    clean_df.replace([np.inf, -np.inf], np.nan, inplace=True)
    clean_df.dropna(subset=["target"], inplace=True)
    clean_df["target"] = clean_df["target"].astype(int)

    # Drop rows where all clinical feature columns are missing
    clean_df.dropna(subset=clin_cols, how="all", inplace=True)
    # Drop any feature column that is completely NaN after coercion
    valid_clin_cols = [c for c in clin_cols if clean_df[c].notna().any()]
    if valid_clin_cols != clin_cols:
        dropped = set(clin_cols) - set(valid_clin_cols)
        log(f"[Clinical] Dropped all-NaN columns: {sorted(dropped)}")
        clin_cols = valid_clin_cols
        clean_df = clean_df[clin_cols + ["target"]]

    clean_df.reset_index(drop=True, inplace=True)

    if clean_df["target"].nunique() < 2:
        raise ValueError("Clinical target has fewer than 2 classes after cleaning.")

    cleaned_path = DATA_DIR / "clinical_cleaned.csv"
    clean_df.to_csv(cleaned_path, index=False)
    log(
        f"[Clinical] Saved cleaned dataset ({len(clean_df):,} rows, "
        f"pos rate={clean_df['target'].mean():.2%}) -> {cleaned_path}"
    )

    X = clean_df[clin_cols]
    y = clean_df["target"]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    log("[Clinical] Fitting KNNImputer(n_neighbors=5) and MinMaxScaler() on train split...")
    clin_imputer = KNNImputer(n_neighbors=5)
    clin_imputer.fit(X_train)

    X_train_imp = _impute_in_batches(clin_imputer, X_train, "train")
    X_test_imp = _impute_in_batches(clin_imputer, X_test, "test")

    clin_scaler = MinMaxScaler()
    X_train_scaled = pd.DataFrame(
        clin_scaler.fit_transform(X_train_imp),
        columns=clin_cols,
        index=X_train.index,
    )
    X_test_scaled = pd.DataFrame(
        clin_scaler.transform(X_test_imp),
        columns=clin_cols,
        index=X_test.index,
    )

    joblib.dump(clin_imputer, MODELS_DIR / "clin_imputer.pkl")
    joblib.dump(clin_scaler, MODELS_DIR / "clin_scaler.pkl")
    joblib.dump(clin_cols, MODELS_DIR / "clin_cols.pkl")
    joblib.dump(
        {
            "X_train": X_train_scaled,
            "X_test": X_test_scaled,
            "y_train": y_train.reset_index(drop=True),
            "y_test": y_test.reset_index(drop=True),
            "feature_names": clin_cols,
            "target_name": "target",
        },
        DATA_DIR / "clin_splits.pkl",
    )
    log("[Clinical] Saved imputer, scaler, feature list, and train/test splits.")


def _detect_meps_columns(columns: list[str]) -> tuple[str, dict[str, str]]:
    """Auto-detect MEPS OOP target and predictors from uppercase MEPS column names."""
    # 1. Detect out-of-pocket / self-pay target
    oop_candidates = [
        "HHSF21X",
        "TOTSLF21",
        "PAID_FAMILY",
        "OOP_EXPENSE",
        "OUT_OF_POCKET",
        "SELF_PAY",
    ]
    target_col = None
    for cand in oop_candidates:
        if cand in columns:
            target_col = cand
            break
    if target_col is None:
        for col in columns:
            if col.endswith("SF21X") or (col.endswith("X") and "SF" in col):
                target_col = col
                break
    if target_col is None:
        for col in columns:
            if any(
                tok in col
                for tok in ("OOP", "SELF_PAY", "SELFPAY", "OUT_OF_POCKET", "SLF", "PAID_FAMILY")
            ):
                target_col = col
                break
    if target_col is None:
        raise ValueError(
            "Could not auto-detect out-of-pocket expense column in MEPS CSV. "
            f"Available columns: {columns}"
        )

    # 2. Detect canonical MEPS predictors
    feature_map: dict[str, str] = {}
    used = {target_col}

    def pick(patterns: list[str], exact_first: bool = True) -> str | None:
        if exact_first:
            for p in patterns:
                if p in columns and p not in used:
                    return p
        for p in patterns:
            for col in columns:
                if col not in used and p in col:
                    return col
        return None

    age_col = pick(["AGE21X", "AGE_2021", "AGE_LAST", "AGELAST", "AGE", "PATIENT_AGE"])
    if age_col:
        feature_map[age_col] = "age"
        used.add(age_col)

    visits_col = pick(
        [
            "HHDAYS21",
            "DAYS_IN_HOME_HEALTH",
            "DAYS_MONTHLY",
            "DAYS_WEEKLY",
            "HHNUMVIS",
            "NUMVIS",
            "VISITS",
            "NIGHTS",
            "LOS",
            "IPNGTD21",
            "VSTRELCN",
            "EVENTRN",
        ]
    )
    if visits_col:
        feature_map[visits_col] = "visits"
        used.add(visits_col)

    proc_col = pick(
        [
            "HHINDD21",
            "PROVIDER_TYPE",
            "EVENT_TYPE",
            "HHAGNCY",
            "PROCTYPE",
            "VISIT_TYPE",
            "VSTCTGRY",
            "SEETLKPV",
            "MPCELIG",
            "SKILNURS",
            "PHYSTHER",
            "HHTYPE",
        ]
    )
    if proc_col:
        feature_map[proc_col] = "visit_type"
        used.add(proc_col)

    ins_col = pick(["INSCOV21", "INSURC21", "INSCOV", "INSURC", "INSURANCE", "PRIV21", "MCARE21"])
    if ins_col:
        feature_map[ins_col] = "insurance"
        used.add(ins_col)

    return target_col, feature_map


def preprocess_meps() -> None:
    """Preprocess 2021 MEPS Home Health Visits dataset and save splits/transformers."""
    raw_path = _resolve_input_csv("meps_raw.csv", "meps.csv")

    log(f"[MEPS] Loading {raw_path} ...")
    df = pd.read_csv(raw_path, low_memory=False)
    df.columns = [str(c).strip().upper() for c in df.columns]
    log(f"[MEPS] Loaded {len(df):,} rows and {len(df.columns)} columns.")

    target_col, feature_map = _detect_meps_columns(list(df.columns))
    log(f"[MEPS] Auto-detected OOP target column: '{target_col}'")

    # Add non-leakage fallback numeric columns if fewer than 4 canonical predictors found
    used = {target_col, *feature_map.keys()}
    if len(feature_map) < 4:
        for col in df.columns:
            if col in used:
                continue
            if any(tok in col for tok in MEPS_EXCLUDED_SUBSTRINGS):
                continue
            if col.endswith(MEPS_EXPENDITURE_LEAKAGE_SUFFIXES):
                continue
            num_series = pd.to_numeric(df[col], errors="coerce")
            valid_ratio = (num_series >= 0).mean() if num_series.notna().any() else 0.0
            if valid_ratio >= 0.25 and num_series.nunique(dropna=True) > 1:
                feature_map[col] = col.lower()
                used.add(col)
            if len(feature_map) >= 6:
                break

    if not feature_map:
        raise ValueError("No valid MEPS predictor columns found in data/meps_raw.csv.")

    fin_cols = list(feature_map.values())
    log(f"[MEPS] Selected {len(fin_cols)} predictors: {fin_cols} (from {list(feature_map.keys())})")

    clean_df = pd.DataFrame(index=df.index)
    for raw_col, out_col in feature_map.items():
        series = pd.to_numeric(df[raw_col], errors="coerce")
        # MEPS negative codes (-1, -7, -8, -9, -15) represent missing/inapplicable
        series = series.where(series >= 0, np.nan)
        clean_df[out_col] = series

    oop_usd = pd.to_numeric(df[target_col], errors="coerce")
    clean_df["oop_inr"] = oop_usd * USD_TO_INR

    del df
    gc.collect()

    clean_df.replace([np.inf, -np.inf], np.nan, inplace=True)
    # Filter invalid negative MEPS codes on target
    clean_df = clean_df[clean_df["oop_inr"].notna() & (clean_df["oop_inr"] >= 0)].copy()

    # Drop any predictor column that is entirely NaN
    valid_fin_cols = [c for c in fin_cols if clean_df[c].notna().any()]
    if not valid_fin_cols:
        raise ValueError("All selected MEPS predictor columns are NaN after filtering negative codes.")
    if valid_fin_cols != fin_cols:
        dropped = set(fin_cols) - set(valid_fin_cols)
        log(f"[MEPS] Dropped all-NaN predictor columns: {sorted(dropped)}")
        fin_cols = valid_fin_cols
        clean_df = clean_df[fin_cols + ["oop_inr"]]

    clean_df.dropna(subset=fin_cols, how="all", inplace=True)
    clean_df.reset_index(drop=True, inplace=True)

    cleaned_path = DATA_DIR / "meps_cleaned.csv"
    clean_df.to_csv(cleaned_path, index=False)
    log(
        f"[MEPS] Saved cleaned dataset ({len(clean_df):,} rows, "
        f"mean OOP=₹{clean_df['oop_inr'].mean():,.2f}) -> {cleaned_path}"
    )

    X = clean_df[fin_cols]
    y = clean_df["oop_inr"]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    log("[MEPS] Fitting KNNImputer(n_neighbors=5) and MinMaxScaler() on train split...")
    fin_imputer = KNNImputer(n_neighbors=5)
    fin_imputer.fit(X_train)

    X_train_imp = _impute_in_batches(fin_imputer, X_train, "train")
    X_test_imp = _impute_in_batches(fin_imputer, X_test, "test")

    fin_scaler = MinMaxScaler()
    X_train_scaled = pd.DataFrame(
        fin_scaler.fit_transform(X_train_imp),
        columns=fin_cols,
        index=X_train.index,
    )
    X_test_scaled = pd.DataFrame(
        fin_scaler.transform(X_test_imp),
        columns=fin_cols,
        index=X_test.index,
    )

    joblib.dump(fin_imputer, MODELS_DIR / "fin_imputer.pkl")
    joblib.dump(fin_scaler, MODELS_DIR / "fin_scaler.pkl")
    joblib.dump(fin_cols, MODELS_DIR / "fin_cols.pkl")
    joblib.dump(
        {
            "X_train": X_train_scaled,
            "X_test": X_test_scaled,
            "y_train": y_train.reset_index(drop=True),
            "y_test": y_test.reset_index(drop=True),
            "feature_names": fin_cols,
            "target_name": "oop_inr",
        },
        DATA_DIR / "fin_splits.pkl",
    )
    log("[MEPS] Saved imputer, scaler, feature list, and train/test splits.")


def main() -> None:
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    log("=== CareGuard AI Preprocessing Started ===")
    preprocess_clinical()
    preprocess_meps()
    log("=== CareGuard AI Preprocessing Complete ===")


if __name__ == "__main__":
    main()
