"""
model_training.py
-----------------
Dataset validation, leak-free scikit-learn preprocessing pipelines, model
training & comparison, and placement prediction for:
"Student Placement Prediction Using Machine Learning"

Beginner-friendly design notes:
- Keeps the CSV dataset's actual feature column names and target column name.
- Splits data into train and test sets (stratified when possible) BEFORE
  fitting any imputer, scaler, or encoder, preventing data leakage.
- Model predictions are statistical estimates, never a guarantee of placement.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import math
import re
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.tree import DecisionTreeClassifier


DEFAULT_TARGET_COLUMN = "PlacementStatus"

TARGET_ALIASES: Tuple[str, ...] = (
    "placementstatus",
    "placement_status",
    "placed",
    "status",
    "placement",
    "placement_outcome",
)

# Columns that look like personal identifiers or contact fields are excluded so
# the model never learns from IDs or displays personal data.
PII_OR_ID_PATTERNS: Tuple[str, ...] = (
    "studentid",
    "student_id",
    "rollno",
    "roll_no",
    "rollnumber",
    "regno",
    "name",
    "studentname",
    "email",
    "phone",
    "mobile",
    "contact",
    "address",
    "sl_no",
    "serial",
    "id",
)

POSITIVE_LABELS = {"placed", "yes", "1", "1.0", "true", "y"}
NEGATIVE_LABELS = {"not placed", "notplaced", "no", "0", "0.0", "false", "n"}


class DatasetValidationError(ValueError):
    """Raised when an uploaded CSV is missing required columns or valid target labels."""


@dataclass
class ModelResult:
    """Stores trained pipeline and held-out test metrics for one model."""

    name: str
    pipeline: Pipeline
    accuracy: float
    precision: float
    recall: float
    f1: float
    confusion_mat: np.ndarray
    supports_proba: bool
    feature_associations: pd.DataFrame


@dataclass
class TrainingReport:
    """Complete summary of dataset preparation and 3-model comparison."""

    dataset_df: pd.DataFrame
    feature_columns: List[str]
    numeric_features: List[str]
    categorical_features: List[str]
    categorical_options: Dict[str, List[str]]
    numeric_stats: Dict[str, Dict[str, float]]
    integer_like_features: List[str]
    target_column: str
    dropped_target_rows: int
    excluded_columns: List[str]
    train_size: int
    test_size: int
    stratified: bool
    class_counts: Dict[str, int]
    models: Dict[str, ModelResult]
    best_model_name: str
    train_medians: Dict[str, float] = field(default_factory=dict)
    placed_numeric_stats: Dict[str, Dict[str, Any]] = field(default_factory=dict)
    placed_categorical_stats: Dict[str, Dict[str, Any]] = field(default_factory=dict)


def normalize_col_name(name: str) -> str:
    """Normalize a column header for flexible pattern matching."""
    cleaned = re.sub(r"[^a-zA-Z0-9]+", "_", str(name).strip().lower())
    return cleaned.strip("_")


def _is_pii_or_id_column(col_name: str) -> bool:
    """Return True if a column looks like a personal identifier or contact field."""
    norm = normalize_col_name(col_name)
    if norm in PII_OR_ID_PATTERNS:
        return True
    tokens = set(norm.split("_"))
    return bool(tokens & {"email", "phone", "mobile", "address", "name", "roll", "aadhaar"})


def detect_target_column(df: pd.DataFrame) -> Optional[str]:
    """Find the most likely placement outcome column in a DataFrame."""
    if DEFAULT_TARGET_COLUMN in df.columns:
        return DEFAULT_TARGET_COLUMN
    norm_to_orig = {normalize_col_name(c): str(c).strip() for c in df.columns}
    for alias in TARGET_ALIASES:
        if alias in norm_to_orig:
            return norm_to_orig[alias]
    return None


def encode_binary_target(series: pd.Series, target_col: str) -> Tuple[pd.Series, pd.Series]:
    """
    Convert target column values into binary 0 (Not Placed) and 1 (Placed).

    Raises DatasetValidationError if unrecognized or single-class labels are found.
    """
    def _parse_val(val: Any) -> Optional[int]:
        if pd.isna(val):
            return None
        text = str(val).strip().lower()
        if text in POSITIVE_LABELS:
            return 1
        if text in NEGATIVE_LABELS:
            return 0
        return None

    mapped = series.map(_parse_val)
    valid_mask = mapped.notna()
    unrecognized = series[series.notna() & ~valid_mask].unique().tolist()
    if unrecognized:
        sample_bad = ", ".join(str(v) for v in unrecognized[:5])
        raise DatasetValidationError(
            f"Target column '{target_col}' contains incompatible values ({sample_bad}). "
            "Expected binary placement labels such as 'Placed' / 'Not Placed', 'Yes' / 'No', or 1 / 0."
        )

    y_clean = mapped[valid_mask].astype(int)
    if y_clean.nunique() < 2:
        raise DatasetValidationError(
            f"Target column '{target_col}' must include both Placed and Not Placed examples."
        )
    return y_clean, valid_mask


def _prepare_features_and_target(
    raw_df: pd.DataFrame,
    target_col: Optional[str] = None,
) -> Tuple[pd.DataFrame, str, List[str]]:
    """
    Validate raw CSV columns using their actual names and separate usable
    feature columns from excluded ID/PII or non-predictive columns.
    """
    if raw_df is None or raw_df.empty:
        raise DatasetValidationError("The CSV file is empty. Please provide a dataset with student records.")

    df = raw_df.copy()
    df.columns = [str(c).strip() for c in df.columns]

    resolved_target = target_col.strip() if target_col else detect_target_column(df)
    if not resolved_target or resolved_target not in df.columns:
        actual_cols = ", ".join(df.columns.tolist())
        raise DatasetValidationError(
            f"Missing placement outcome column (expected '{DEFAULT_TARGET_COLUMN}' or similar). "
            f"Actual columns found: {actual_cols}"
        )

    excluded_cols: List[str] = []
    usable_features: List[str] = []

    for col in df.columns:
        if col == resolved_target:
            continue
        if _is_pii_or_id_column(col):
            excluded_cols.append(col)
            continue
        non_null = df[col].dropna()
        if non_null.empty:
            excluded_cols.append(col)
            continue
        if not pd.api.types.is_numeric_dtype(df[col]):
            # Check if object column is actually numeric strings (e.g., "7.8", "")
            coerced = pd.to_numeric(non_null, errors="coerce")
            numeric_ratio = coerced.notna().mean()
            if numeric_ratio >= 0.85:
                df[col] = pd.to_numeric(df[col], errors="coerce")
            else:
                n_unique = non_null.astype(str).str.strip().nunique()
                if n_unique > 25 or n_unique <= 1:
                    excluded_cols.append(col)
                    continue
        usable_features.append(col)

    if len(usable_features) < 2:
        actual_cols = ", ".join(df.columns.tolist())
        raise DatasetValidationError(
            "The CSV does not contain enough usable feature columns (at least 2 academic/skill "
            f"columns are required alongside '{resolved_target}'). Columns found: {actual_cols}"
        )

    return df[usable_features + [resolved_target]].copy(), resolved_target, excluded_cols


def _split_feature_types(
    df: pd.DataFrame, feature_columns: List[str]
) -> Tuple[pd.DataFrame, List[str], List[str], List[str]]:
    """Classify each actual feature column as numeric or categorical."""
    X = df[feature_columns].copy()
    numeric_features: List[str] = []
    categorical_features: List[str] = []
    integer_like_features: List[str] = []

    for col in feature_columns:
        if pd.api.types.is_numeric_dtype(X[col]):
            X[col] = pd.to_numeric(X[col], errors="coerce")
            numeric_features.append(col)
            non_null = X[col].dropna()
            if not non_null.empty and np.all(np.isclose(non_null, np.round(non_null))):
                # Treat count-like columns (internships, projects, backlogs, certs) as integer inputs
                norm = normalize_col_name(col)
                if any(tok in norm for tok in ("intern", "project", "cert", "workshop", "backlog")) or (
                    non_null.nunique() <= 15 and non_null.min() >= 0 and non_null.max() <= 30
                ):
                    integer_like_features.append(col)
        else:
            X[col] = X[col].where(X[col].notna(), np.nan)
            X[col] = X[col].map(lambda v: str(v).strip() if pd.notna(v) else np.nan)
            categorical_features.append(col)

    return X, numeric_features, categorical_features, integer_like_features


def _build_preprocessor(
    numeric_features: List[str],
    categorical_features: List[str],
    scale_numeric: bool,
) -> ColumnTransformer:
    """Create a leak-free ColumnTransformer for numeric and categorical columns."""
    transformers: List[Tuple[str, Any, List[str]]] = []

    if numeric_features:
        num_steps: List[Tuple[str, Any]] = [("imputer", SimpleImputer(strategy="median"))]
        if scale_numeric:
            num_steps.append(("scaler", StandardScaler()))
        transformers.append(("num", Pipeline(steps=num_steps), numeric_features))

    if categorical_features:
        cat_pipe = Pipeline(
            steps=[
                ("imputer", SimpleImputer(strategy="most_frequent")),
                ("encoder", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
            ]
        )
        transformers.append(("cat", cat_pipe, categorical_features))

    return ColumnTransformer(transformers=transformers, remainder="drop")


def _extract_feature_associations(
    pipeline: Pipeline,
    numeric_features: List[str],
    categorical_features: List[str],
) -> pd.DataFrame:
    """Extract normalized feature associations/importances mapped back to actual column names."""
    clf = pipeline.named_steps["classifier"]
    pre = pipeline.named_steps["preprocessor"]

    raw_names: List[str] = list(numeric_features)
    if categorical_features:
        ohe = pre.named_transformers_["cat"].named_steps["encoder"]
        raw_names.extend(ohe.get_feature_names_out(categorical_features).tolist())

    if hasattr(clf, "feature_importances_"):
        scores = np.asarray(clf.feature_importances_, dtype=float)
    elif hasattr(clf, "coef_"):
        scores = np.abs(np.asarray(clf.coef_, dtype=float)).ravel()
    else:
        scores = np.zeros(len(raw_names), dtype=float)

    grouped: Dict[str, float] = {col: 0.0 for col in numeric_features + categorical_features}
    for idx, feat_name in enumerate(raw_names):
        val = float(scores[idx]) if idx < len(scores) else 0.0
        matched_cat = next(
            (cat_col for cat_col in categorical_features if feat_name.startswith(f"{cat_col}_")),
            None,
        )
        if matched_cat:
            grouped[matched_cat] += val
        elif feat_name in grouped:
            grouped[feat_name] += val

    total = sum(grouped.values())
    rows = [
        {
            "Feature": col,
            "AssociationScore": round((score / total) if total > 0 else 0.0, 4),
        }
        for col, score in grouped.items()
    ]
    return pd.DataFrame(rows).sort_values("AssociationScore", ascending=False).reset_index(drop=True)


def train_and_evaluate_models(
    raw_df: pd.DataFrame,
    target_col: Optional[str] = None,
    test_size: float = 0.2,
    random_state: int = 42,
) -> TrainingReport:
    """
    Validate dataset, perform stratified train/test split when possible,
    fit preprocessing only on training data, and evaluate Logistic Regression,
    Decision Tree, and Random Forest on the held-out test set.
    """
    cleaned_df, resolved_target, excluded_cols = _prepare_features_and_target(
        raw_df, target_col=target_col
    )

    y_clean, valid_mask = encode_binary_target(cleaned_df[resolved_target], resolved_target)
    dropped_rows = int((~valid_mask).sum())
    cleaned_df = cleaned_df.loc[valid_mask].copy().reset_index(drop=True)
    y_clean = y_clean.reset_index(drop=True)

    if len(cleaned_df) < 20:
        raise DatasetValidationError(
            f"Dataset has only {len(cleaned_df)} valid labeled rows. "
            "Please provide at least 20 labeled rows to split into training and test sets."
        )

    feature_columns = [c for c in cleaned_df.columns if c != resolved_target]
    X, numeric_features, categorical_features, integer_like_features = _split_feature_types(
        cleaned_df, feature_columns
    )

    min_class_count = int(y_clean.value_counts().min())
    use_stratify = min_class_count >= 5
    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y_clean,
        test_size=test_size,
        random_state=random_state,
        stratify=y_clean if use_stratify else None,
    )

    # Compute training-split statistics only (never from test data) for form defaults & comparisons.
    numeric_stats: Dict[str, Dict[str, float]] = {}
    train_medians: Dict[str, float] = {}
    placed_numeric_stats: Dict[str, Dict[str, Any]] = {}
    placed_mask = y_train == 1
    not_placed_mask = y_train == 0

    for col in numeric_features:
        series = X_train[col].dropna()
        c_min = float(series.min()) if not series.empty else 0.0
        c_max = float(series.max()) if not series.empty else 100.0
        c_med = float(series.median()) if not series.empty else 0.0
        c_std = float(series.std()) if len(series) > 1 else 1.0
        numeric_stats[col] = {"min": c_min, "max": c_max, "median": c_med}
        train_medians[col] = c_med

        p_vals = X_train.loc[placed_mask, col].dropna()
        np_vals = X_train.loc[not_placed_mask, col].dropna()
        p_med = float(p_vals.median()) if not p_vals.empty else c_med
        p_mean = float(p_vals.mean()) if not p_vals.empty else c_med
        np_med = float(np_vals.median()) if not np_vals.empty else c_med
        np_mean = float(np_vals.mean()) if not np_vals.empty else c_med
        p_q25 = float(p_vals.quantile(0.25)) if not p_vals.empty else c_min
        p_q75 = float(p_vals.quantile(0.75)) if not p_vals.empty else c_max

        # Infer direction strictly from training-data class patterns (higher vs lower among placed)
        if not np.isclose(p_med, np_med):
            higher_is_better = p_med > np_med
        else:
            higher_is_better = p_mean >= np_mean

        spread = c_std if (math.isfinite(c_std) and c_std > 1e-6) else max(abs(p_q75 - p_q25), 1.0)
        placed_numeric_stats[col] = {
            "median": p_med,
            "mean": p_mean,
            "q25": p_q25,
            "q75": p_q75,
            "spread": float(spread),
            "higher_is_better": bool(higher_is_better),
        }

    categorical_options: Dict[str, List[str]] = {}
    placed_categorical_stats: Dict[str, Dict[str, Any]] = {}
    for col in categorical_features:
        opts = sorted(X_train[col].dropna().astype(str).unique().tolist())
        categorical_options[col] = opts if opts else ["Unknown"]

        p_cat = X_train.loc[placed_mask, col].dropna().astype(str)
        np_cat = X_train.loc[not_placed_mask, col].dropna().astype(str)
        if not p_cat.empty:
            counts = p_cat.value_counts()
            top_val = str(counts.index[0])
            p_share = float(counts.iloc[0] / len(p_cat))
            np_share = float((np_cat == top_val).mean()) if not np_cat.empty else 0.0
            placed_categorical_stats[col] = {
                "top_value": top_val,
                "placed_share": p_share,
                "not_placed_share": np_share,
            }

    model_specs: Dict[str, Tuple[Any, bool]] = {
        "Logistic Regression": (
            LogisticRegression(max_iter=1000, random_state=random_state),
            True,
        ),
        "Decision Tree": (
            DecisionTreeClassifier(max_depth=5, min_samples_leaf=5, random_state=random_state),
            False,
        ),
        "Random Forest": (
            RandomForestClassifier(
                n_estimators=200, max_depth=8, min_samples_leaf=3, random_state=random_state
            ),
            False,
        ),
    }

    results: Dict[str, ModelResult] = {}
    for name, (estimator, scale_num) in model_specs.items():
        preprocessor = _build_preprocessor(
            numeric_features=numeric_features,
            categorical_features=categorical_features,
            scale_numeric=scale_num,
        )
        pipeline = Pipeline(
            steps=[
                ("preprocessor", preprocessor),
                ("classifier", estimator),
            ]
        )
        pipeline.fit(X_train, y_train)
        y_pred = pipeline.predict(X_test)

        results[name] = ModelResult(
            name=name,
            pipeline=pipeline,
            accuracy=float(accuracy_score(y_test, y_pred)),
            precision=float(precision_score(y_test, y_pred, zero_division=0)),
            recall=float(recall_score(y_test, y_pred, zero_division=0)),
            f1=float(f1_score(y_test, y_pred, zero_division=0)),
            confusion_mat=confusion_matrix(y_test, y_pred, labels=[0, 1]),
            supports_proba=hasattr(pipeline, "predict_proba"),
            feature_associations=_extract_feature_associations(
                pipeline, numeric_features, categorical_features
            ),
        )

    best_model_name = max(
        results.keys(),
        key=lambda m: (round(results[m].f1, 6), round(results[m].accuracy, 6)),
    )

    class_counts = {
        "Placed": int((y_clean == 1).sum()),
        "Not Placed": int((y_clean == 0).sum()),
    }

    display_df = X.copy()
    display_df[resolved_target] = np.where(y_clean == 1, "Placed", "Not Placed")

    return TrainingReport(
        dataset_df=display_df,
        feature_columns=feature_columns,
        numeric_features=numeric_features,
        categorical_features=categorical_features,
        categorical_options=categorical_options,
        numeric_stats=numeric_stats,
        integer_like_features=integer_like_features,
        target_column=resolved_target,
        dropped_target_rows=dropped_rows,
        excluded_columns=excluded_cols,
        train_size=len(X_train),
        test_size=len(X_test),
        stratified=use_stratify,
        class_counts=class_counts,
        models=results,
        best_model_name=best_model_name,
        train_medians=train_medians,
        placed_numeric_stats=placed_numeric_stats,
        placed_categorical_stats=placed_categorical_stats,
    )


def _format_feature_value(col: str, val: Any, is_int: bool) -> str:
    """Format a student value cleanly according to its numeric/integer/categorical role."""
    if val is None:
        return "—"
    if isinstance(val, str):
        return val
    num = float(val)
    if is_int:
        return f"{int(round(num))}"
    return f"{num:.2f}"


def _format_placed_reference(col: str, p_stats: Dict[str, Any], is_int: bool) -> str:
    """Format the placed-student training median and interquartile range."""
    med = float(p_stats["median"])
    q25 = float(p_stats["q25"])
    q75 = float(p_stats["q75"])
    if is_int:
        low_i, high_i = int(round(q25)), int(round(q75))
        med_i = int(round(med))
        if low_i == high_i:
            return f"Placed median: {med_i} (most placed records: {low_i})"
        return f"Placed median: {med:.1f} (typical range: {low_i}–{high_i})"
    return f"Placed median: {med:.2f} (typical range: {q25:.2f}–{q75:.2f})"


def _practical_suggestion_for_feature(
    col: str,
    higher_is_better: bool = True,
    placed_top_cat: Optional[str] = None,
) -> str:
    """Return practical, respectful preparation guidance tailored to an actual feature."""
    norm = normalize_col_name(col)
    pretty = col.replace("_", " ")

    if "backlog" in norm:
        return (
            "Prioritize clearing active backlogs early, as campus placement eligibility often "
            "requires zero pending backlogs."
        )
    if "cgpa" in norm or norm == "gpa" or "degree" in norm or "prev_sem" in norm or "academic" in norm:
        return (
            "Focus on upcoming semester coursework, core CS subjects (DSA, DBMS, OS, CN, OOP), "
            "and lab evaluations to raise your academic standing."
        )
    if any(tok in norm for tok in ("tenth", "10th", "ssc", "twelfth", "12th", "hsc")):
        return (
            "Past board scores cannot be changed, so offset them by targeting skill-based hiring "
            "tracks and strengthening coding tests, projects, and interview readiness."
        )
    if "intern" in norm:
        return (
            "Seek a summer or virtual internship, open-source contribution, or faculty-mentored "
            "applied project to gain practical team experience."
        )
    if "project" in norm:
        return (
            "Build 1–2 end-to-end projects with clean code, documentation, and a live demo so you "
            "can discuss real technical trade-offs in interviews."
        )
    if "cert" in norm or "workshop" in norm:
        return (
            "Complete 1–2 hands-on technical certifications or workshops aligned with your target "
            "role (such as backend, cloud, or data engineering)."
        )
    if any(tok in norm for tok in ("coding", "aptitude", "etest", "programming", "iq")):
        return (
            "Practice timed DSA/coding problems and quantitative aptitude mock tests consistently "
            "to sharpen online assessment performance."
        )
    if any(tok in norm for tok in ("soft", "comm", "rating")):
        return (
            "Practice mock HR and technical interviews, project walkthroughs, and structured "
            "behavioral answers to communicate ideas clearly."
        )
    if placed_top_cat is not None:
        return (
            f"Consider participating in '{pretty}' opportunities (option '{placed_top_cat}' was "
            "more common among placed students in the training data)."
        )
    if not higher_is_better:
        return f"Work on reducing '{pretty}' where possible, as lower values were more common among placed profiles."
    return f"Look for practical ways to strengthen '{pretty}' alongside core technical and interview preparation."


def build_placement_improvement_plan(
    report: TrainingReport,
    model_name: str,
    student_inputs: Dict[str, Any],
    predicted_label: str,
) -> Dict[str, Any]:
    """
    Build an explainable Placement Improvement Plan strictly from training-data
    patterns of placed students and the selected model's feature associations.

    Never invents missing fields or fixed cutoffs, and never claims causation.
    """
    model_res = report.models[model_name]
    assoc_df = model_res.feature_associations
    assoc_map = {
        str(row["Feature"]): float(row["AssociationScore"])
        for _, row in assoc_df.iterrows()
    }

    gap_items: List[Dict[str, Any]] = []
    aligned_items: List[Dict[str, Any]] = []
    all_numeric_candidates: List[Dict[str, Any]] = []

    for col in report.numeric_features:
        if col not in student_inputs or student_inputs[col] is None:
            continue
        p_stats = report.placed_numeric_stats.get(col)
        if not p_stats:
            continue

        val = float(student_inputs[col])
        is_int = col in report.integer_like_features
        higher_is_better = bool(p_stats["higher_is_better"])
        p_med = float(p_stats["median"])
        spread = float(p_stats["spread"])
        weight = assoc_map.get(col, 0.0)

        raw_gap = (p_med - val) if higher_is_better else (val - p_med)
        norm_gap = raw_gap / spread if spread > 0 else raw_gap
        priority = norm_gap * (0.5 + weight)

        formatted_current = _format_feature_value(col, val, is_int)
        formatted_ref = _format_placed_reference(col, p_stats, is_int)
        direction_phrase = "higher" if higher_is_better else "lower"

        item = {
            "feature": col,
            "label": col.replace("_", " "),
            "current_value": formatted_current,
            "reference_value": formatted_ref,
            "model_weight_pct": round(weight * 100.0, 1),
            "priority": float(priority),
            "raw_gap": float(raw_gap),
            "pattern_note": (
                f"Placed students in the training data tended to show {direction_phrase} values for "
                f"{col.replace('_', ' ')} (model association: {weight * 100:.1f}%)."
            ),
            "suggestion": _practical_suggestion_for_feature(col, higher_is_better=higher_is_better),
        }
        all_numeric_candidates.append(item)

        if raw_gap > 1e-6:
            gap_items.append(item)
        else:
            aligned_items.append(item)

    for col in report.categorical_features:
        if col not in student_inputs or student_inputs[col] is None:
            continue
        cat_stats = report.placed_categorical_stats.get(col)
        if not cat_stats:
            continue
        val_str = str(student_inputs[col]).strip()
        top_val = str(cat_stats["top_value"])
        p_share = float(cat_stats["placed_share"])
        np_share = float(cat_stats["not_placed_share"])
        weight = assoc_map.get(col, 0.0)

        ref_text = f"Most common among placed students: '{top_val}' ({p_share * 100:.0f}%)"
        if val_str != top_val and p_share >= 0.55 and p_share > np_share + 0.05:
            gap_items.append(
                {
                    "feature": col,
                    "label": col.replace("_", " "),
                    "current_value": val_str,
                    "reference_value": ref_text,
                    "model_weight_pct": round(weight * 100.0, 1),
                    "priority": float((p_share - np_share) * (0.5 + weight)),
                    "raw_gap": 1.0,
                    "pattern_note": (
                        f"'{top_val}' was noticeably more common among placed students in the training data "
                        f"({p_share * 100:.0f}% vs. {np_share * 100:.0f}%)."
                    ),
                    "suggestion": _practical_suggestion_for_feature(col, placed_top_cat=top_val),
                }
            )
        elif val_str == top_val and p_share >= 0.55:
            aligned_items.append(
                {
                    "feature": col,
                    "label": col.replace("_", " "),
                    "current_value": val_str,
                    "reference_value": ref_text,
                    "model_weight_pct": round(weight * 100.0, 1),
                    "priority": float(weight),
                    "raw_gap": 0.0,
                    "pattern_note": f"Matches the common pattern among placed training profiles ('{top_val}').",
                    "suggestion": _practical_suggestion_for_feature(col, placed_top_cat=top_val),
                }
            )

    gap_items.sort(key=lambda x: x["priority"], reverse=True)
    aligned_items.sort(key=lambda x: x["model_weight_pct"], reverse=True)

    if predicted_label == "Not Placed":
        focus_areas = gap_items[:3]
        if len(focus_areas) < 2 and all_numeric_candidates:
            # Supplement up to 2–3 areas by highest model association without inventing gaps
            existing = {item["feature"] for item in focus_areas}
            by_weight = sorted(all_numeric_candidates, key=lambda x: x["model_weight_pct"], reverse=True)
            for cand in by_weight:
                if cand["feature"] not in existing:
                    cand_copy = dict(cand)
                    cand_copy["pattern_note"] = (
                        f"{cand['label']} carries strong weight ({cand['model_weight_pct']:.1f}%) "
                        "in this model; keeping it strong supports overall competitiveness."
                    )
                    focus_areas.append(cand_copy)
                    existing.add(cand["feature"])
                if len(focus_areas) >= 2:
                    break
        return {
            "status": "not_placed",
            "headline": "Top Areas Contributing to This Estimate & Ways to Strengthen Them",
            "intro": (
                "Comparing your inputs against placed students in the training data highlights the "
                "following 2–3 patterns that may be contributing to the 'Not Placed' estimate:"
            ),
            "improvement_areas": focus_areas[:3],
            "aligned_areas": aligned_items[:3],
        }

    # Predicted "Placed": positive result + optional areas to keep strengthening
    optional_strengthen = gap_items[:2]
    if not optional_strengthen and all_numeric_candidates:
        # Suggest top model-weighted areas to maintain momentum
        by_weight = sorted(all_numeric_candidates, key=lambda x: x["model_weight_pct"], reverse=True)
        for cand in by_weight[:2]:
            cand_copy = dict(cand)
            cand_copy["pattern_note"] = (
                f"Your {cand['label']} aligns well with placed profiles and has high model association "
                f"({cand['model_weight_pct']:.1f}%). Continuing to build on it is great practice."
            )
            optional_strengthen.append(cand_copy)

    return {
        "status": "placed",
        "headline": "Positive Profile Alignment & Optional Areas to Keep Strengthening",
        "intro": (
            "Your inputs align well with patterns seen among placed students in the training data. "
            "Below are your strongest aligned areas and optional skills to keep sharpening:"
        ),
        "improvement_areas": optional_strengthen,
        "aligned_areas": aligned_items[:3],
    }


def predict_student_placement(
    report: TrainingReport,
    model_name: str,
    student_inputs: Dict[str, Any],
) -> Dict[str, Any]:
    """
    Predict 'Placed' or 'Not Placed' for one student profile using the selected
    model, include probability only when supported, and build an explainable
    Placement Improvement Plan from training-data patterns.
    """
    model_res = report.models[model_name]
    row = {col: student_inputs.get(col, np.nan) for col in report.feature_columns}
    input_df = pd.DataFrame([row])

    predicted_class = int(model_res.pipeline.predict(input_df)[0])
    predicted_label = "Placed" if predicted_class == 1 else "Not Placed"

    probability: Optional[float] = None
    if model_res.supports_proba and hasattr(model_res.pipeline, "predict_proba"):
        probs = model_res.pipeline.predict_proba(input_df)[0]
        classes = list(model_res.pipeline.classes_)
        if 1 in classes:
            probability = float(probs[classes.index(1)])

    suggestions = _generate_brief_suggestions(student_inputs, report.train_medians)
    improvement_plan = build_placement_improvement_plan(
        report=report,
        model_name=model_name,
        student_inputs=student_inputs,
        predicted_label=predicted_label,
    )

    return {
        "model_name": model_name,
        "predicted_label": predicted_label,
        "probability": probability,
        "suggestions": suggestions,
        "improvement_plan": improvement_plan,
    }


def _generate_brief_suggestions(
    inputs: Dict[str, Any],
    train_medians: Dict[str, float],
) -> List[str]:
    """
    Generate brief, general preparation tips based on whichever standard inputs
    exist in the active dataset. Kept secondary to the placement prediction.
    """
    tips: List[str] = []

    for col, raw_val in inputs.items():
        if raw_val is None or isinstance(raw_val, str):
            continue
        norm = normalize_col_name(col)
        val = float(raw_val)

        if "backlog" in norm and val > 0:
            tips.append("Clear pending backlogs early, as many campus drives require zero active backlogs.")
        elif ("cgpa" in norm or norm == "gpa") and val < max(6.5, train_medians.get(col, 7.0) - 0.5):
            tips.append("Focus on semester coursework and core CS fundamentals to strengthen your CGPA.")
        elif "intern" in norm and val < 1:
            tips.append("Consider pursuing an internship or guided industry project for practical experience.")
        elif "project" in norm and val < 2:
            tips.append("Build 1–2 well-documented projects to showcase hands-on problem solving.")
        elif ("aptitude" in norm or "coding" in norm or "etest" in norm) and val < max(60.0, train_medians.get(col, 65.0) - 5.0):
            tips.append("Practice timed aptitude and coding/DSA problems regularly.")
        elif ("soft" in norm or "comm" in norm) and val < 3.0:
            tips.append("Practice mock HR/technical interviews to build communication confidence.")

    if not tips:
        tips.append("Maintain consistent preparation across coding, aptitude, core subjects, and mock interviews.")

    return tips[:4]
