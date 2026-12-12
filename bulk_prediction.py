"""
bulk_prediction.py
------------------
In-memory Bulk Excel (.xlsx) validation, column matching, batch inference,
and Excel report export for:
"Student Placement Prediction Using Machine Learning"

Privacy & Model Integrity Rules:
- Reads uploaded .xlsx files strictly in memory (never saved or retained).
- Never retrains the model on uploaded prediction sheets.
- Never requires a PlacementStatus column; uses it only for optional
  comparison if already present and clearly explained.
- Excludes personal identifiers (names, emails, phones, IDs) from features.
- Never invents missing values; validates every required column and row.
"""

from __future__ import annotations

import io
import math
import zipfile
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)

from model_training import (
    NEGATIVE_LABELS,
    POSITIVE_LABELS,
    TARGET_ALIASES,
    TrainingReport,
    _is_pii_or_id_column,
    build_placement_improvement_plan,
    normalize_col_name,
)

MAX_EXCEL_BYTES = 10 * 1024 * 1024  # 10 MB safety limit
MAX_BULK_ROWS = 5000

# Semantic alias groups to help match common Excel header variations automatically.
SEMANTIC_SYNONYM_GROUPS: Tuple[Tuple[str, ...], ...] = (
    ("cgpa", "gpa", "degree_p", "degree_percentage", "cumulative_gpa"),
    ("tenth_marks", "tenth_percentage", "10th_marks", "10th_percentage", "10th", "ssc_marks", "ssc_p", "class_10"),
    ("twelfth_marks", "twelfth_percentage", "12th_marks", "12th_percentage", "12th", "hsc_marks", "hsc_p", "class_12"),
    ("internships", "internship", "num_internships", "no_of_internships", "internship_count"),
    ("projects", "project", "num_projects", "no_of_projects", "projects_completed", "project_count"),
    ("certifications", "certification", "workshops", "workshops_certifications", "certs"),
    (
        "aptitude_coding_score",
        "coding_aptitude_score",
        "aptitudetestscore",
        "aptitude_score",
        "coding_score",
        "etest_p",
        "test_score",
    ),
    (
        "soft_skills_rating",
        "communication_rating",
        "softskillsrating",
        "soft_skills",
        "communication",
        "comm_rating",
    ),
    ("backlogs", "backlog", "active_backlogs", "num_backlogs", "pending_backlogs"),
    ("placement_training", "placementtraining", "training", "prep_training"),
)


class BulkExcelError(ValueError):
    """Raised when an uploaded .xlsx file is invalid, oversized, or missing required data."""


def read_uploaded_excel(file_bytes: bytes, filename: str) -> pd.DataFrame:
    """
    Safely read an uploaded .xlsx workbook from memory with strict size and format checks.
    """
    if not filename or not filename.lower().endswith(".xlsx"):
        raise BulkExcelError("Please upload a valid Excel workbook with the `.xlsx` extension.")

    if not file_bytes:
        raise BulkExcelError("The uploaded Excel file is empty.")

    if len(file_bytes) > MAX_EXCEL_BYTES:
        raise BulkExcelError(
            "The uploaded Excel file exceeds the 10 MB safety limit. Please split it into smaller batches."
        )

    try:
        df = pd.read_excel(io.BytesIO(file_bytes), engine="openpyxl")
    except (zipfile.BadZipFile, ValueError, OSError):
        raise BulkExcelError(
            "Could not read the `.xlsx` file. It may be corrupted or not a standard Excel workbook."
        )
    except Exception:
        raise BulkExcelError("Unable to open the uploaded Excel sheet. Please verify the file and retry.")

    if df.empty:
        raise BulkExcelError("The uploaded Excel sheet has no student rows.")

    if len(df) > MAX_BULK_ROWS:
        raise BulkExcelError(
            f"The uploaded sheet has {len(df)} rows, exceeding the {MAX_BULK_ROWS}-row local limit."
        )

    df = df.copy()
    df.columns = [str(c).strip() for c in df.columns]
    # Drop completely empty rows if Excel left trailing blank formatted rows
    df = df.dropna(how="all").reset_index(drop=True)
    if df.empty:
        raise BulkExcelError("The uploaded Excel sheet contains only empty rows.")

    return df


def _find_synonym_group(norm_name: str) -> Optional[Tuple[str, ...]]:
    for grp in SEMANTIC_SYNONYM_GROUPS:
        if norm_name in grp:
            return grp
    return None


def auto_match_excel_columns(
    excel_columns: List[str],
    model_features: List[str],
    model_target_col: str,
) -> Tuple[Dict[str, Optional[str]], List[str], Optional[str], List[str]]:
    """
    Match uploaded Excel columns to the trained model's required input features.

    Returns:
        mapping: Dict[model_feature -> matched Excel column or None]
        unmapped: List of model features that need manual user mapping
        detected_target_col: Optional actual outcome column in Excel (kept separate!)
        pii_cols: Columns identified as personal identifiers / PII
    """
    pii_cols = [c for c in excel_columns if _is_pii_or_id_column(c)]
    target_norm_set = set(TARGET_ALIASES) | {normalize_col_name(model_target_col)}

    detected_target_col: Optional[str] = None
    for c in excel_columns:
        if c in pii_cols:
            continue
        if normalize_col_name(c) in target_norm_set:
            detected_target_col = c
            break

    candidate_cols = [c for c in excel_columns if c not in pii_cols and c != detected_target_col]
    used_excel_cols: set[str] = set()
    mapping: Dict[str, Optional[str]] = {}

    for feat in model_features:
        feat_norm = normalize_col_name(feat)
        matched: Optional[str] = None

        # 1. Exact match (case-insensitive)
        for col in candidate_cols:
            if col not in used_excel_cols and col.strip().lower() == feat.strip().lower():
                matched = col
                break

        # 2. Normalized match
        if matched is None:
            for col in candidate_cols:
                if col not in used_excel_cols and normalize_col_name(col) == feat_norm:
                    matched = col
                    break

        # 3. Common variation synonym match
        if matched is None:
            grp = _find_synonym_group(feat_norm)
            if grp:
                for col in candidate_cols:
                    if col not in used_excel_cols and normalize_col_name(col) in grp:
                        matched = col
                        break

        if matched is not None:
            used_excel_cols.add(matched)
        mapping[feat] = matched

    unmapped = [feat for feat, m in mapping.items() if m is None]
    return mapping, unmapped, detected_target_col, pii_cols


def validate_and_prepare_bulk_inputs(
    raw_df: pd.DataFrame,
    column_mapping: Dict[str, Optional[str]],
    report: TrainingReport,
) -> pd.DataFrame:
    """
    Validate mapped columns and row values strictly without inventing missing values.
    Returns a clean DataFrame aligned to `report.feature_columns`.
    """
    missing_mappings = [feat for feat in report.feature_columns if not column_mapping.get(feat)]
    if missing_mappings:
        raise BulkExcelError(
            "Please map all required model feature columns before predicting: "
            + ", ".join(missing_mappings)
        )

    mapped_excel_cols = [str(column_mapping[feat]) for feat in report.feature_columns]
    if len(set(mapped_excel_cols)) != len(mapped_excel_cols):
        raise BulkExcelError(
            "Two or more model features are mapped to the same Excel column. Please choose distinct columns."
        )

    # Guard against accidentally mapping an identifier/PII column unless the model itself requires it
    for feat, excel_col in column_mapping.items():
        if excel_col and _is_pii_or_id_column(excel_col) and not _is_pii_or_id_column(feat):
            raise BulkExcelError(
                f"Identifier/personal column '{excel_col}' cannot be mapped to predictive feature '{feat}'."
            )

    prepared = pd.DataFrame(index=raw_df.index)
    errors: List[str] = []

    for feat in report.feature_columns:
        src_col = str(column_mapping[feat])
        series = raw_df[src_col]

        if feat in report.numeric_features:
            missing_mask = series.isna() | (series.astype(str).str.strip() == "")
            if missing_mask.any():
                bad_rows = [str(i + 2) for i in raw_df.index[missing_mask][:5]]
                errors.append(
                    f"Column `{src_col}` (mapped to `{feat}`) has blank/missing value(s) at Excel row(s): "
                    + ", ".join(bad_rows)
                )
                continue

            numeric_vals = pd.to_numeric(series, errors="coerce")
            non_num_mask = numeric_vals.isna() | ~np.isfinite(numeric_vals)
            if non_num_mask.any():
                bad_rows = [str(i + 2) for i in raw_df.index[non_num_mask][:5]]
                errors.append(
                    f"Column `{src_col}` (mapped to `{feat}`) contains non-numeric value(s) at Excel row(s): "
                    + ", ".join(bad_rows)
                )
                continue

            # Range validation using sensible domain & training-aligned rules
            norm = normalize_col_name(feat)
            if "cgpa" in norm or norm == "gpa":
                bad_range = (numeric_vals < 0.0) | (numeric_vals > 10.0)
                if bad_range.any():
                    bad_rows = [str(i + 2) for i in raw_df.index[bad_range][:5]]
                    errors.append(
                        f"`{src_col}` (CGPA) must be between 0 and 10 (invalid at Excel row(s): {', '.join(bad_rows)})."
                    )
                    continue
            elif any(tok in norm for tok in ("percent", "marks", "ssc", "hsc", "aptitude", "coding", "etest")):
                upper = 100.0 if report.numeric_stats[feat]["max"] <= 100.0 else float(report.numeric_stats[feat]["max"] * 1.5)
                bad_range = (numeric_vals < 0.0) | (numeric_vals > upper)
                if bad_range.any():
                    bad_rows = [str(i + 2) for i in raw_df.index[bad_range][:5]]
                    errors.append(
                        f"`{src_col}` (`{feat}`) must be between 0 and {upper:g} (invalid at Excel row(s): {', '.join(bad_rows)})."
                    )
                    continue
            elif (numeric_vals < 0.0).any():
                bad_rows = [str(i + 2) for i in raw_df.index[numeric_vals < 0.0][:5]]
                errors.append(
                    f"`{src_col}` (`{feat}`) cannot contain negative values (invalid at Excel row(s): {', '.join(bad_rows)})."
                )
                continue

            prepared[feat] = numeric_vals.astype(float)
        else:
            missing_cat = series.isna() | (series.astype(str).str.strip() == "")
            if missing_cat.any():
                bad_rows = [str(i + 2) for i in raw_df.index[missing_cat][:5]]
                errors.append(
                    f"Categorical column `{src_col}` (mapped to `{feat}`) has blank value(s) at Excel row(s): "
                    + ", ".join(bad_rows)
                )
                continue
            prepared[feat] = series.astype(str).str.strip()

    if errors:
        raise BulkExcelError(" ; ".join(errors[:4]))

    return prepared


def _parse_optional_actual_outcomes(series: pd.Series) -> Optional[pd.Series]:
    """Parse an optional actual PlacementStatus column if all non-null rows are binary."""
    def _parse(v: Any) -> Optional[int]:
        if pd.isna(v):
            return None
        t = str(v).strip().lower()
        if t in POSITIVE_LABELS:
            return 1
        if t in NEGATIVE_LABELS:
            return 0
        return -1

    parsed = series.map(_parse)
    if (parsed == -1).any() or parsed.dropna().empty:
        return None
    return parsed


def run_bulk_predictions(
    raw_df: pd.DataFrame,
    prepared_X: pd.DataFrame,
    report: TrainingReport,
    model_name: str,
    optional_actual_col: Optional[str] = None,
) -> Dict[str, Any]:
    """
    Run batch placement predictions using the ALREADY-TRAINED model pipeline.
    Never trains on the uploaded file.
    """
    model_res = report.models[model_name]
    preds = model_res.pipeline.predict(prepared_X)
    pred_labels = ["Placed" if int(p) == 1 else "Not Placed" for p in preds]

    probs: Optional[List[float]] = None
    if model_res.supports_proba and hasattr(model_res.pipeline, "predict_proba"):
        prob_matrix = model_res.pipeline.predict_proba(prepared_X)
        classes = list(model_res.pipeline.classes_)
        if 1 in classes:
            pos_idx = classes.index(1)
            probs = [float(row[pos_idx]) for row in prob_matrix]

    # Build concise, explainable improvement focus for each student row
    focus_notes: List[str] = []
    for idx, row_series in prepared_X.iterrows():
        row_dict = row_series.to_dict()
        label = pred_labels[idx]
        plan = build_placement_improvement_plan(
            report=report,
            model_name=model_name,
            student_inputs=row_dict,
            predicted_label=label,
        )
        areas = plan.get("improvement_areas", [])
        if label == "Not Placed" and areas:
            parts = [f"{a['label']} ({a['current_value']} vs. {a['reference_value']})" for a in areas[:2]]
            focus_notes.append("Potential focus: " + "; ".join(parts))
        elif label == "Placed" and areas:
            focus_notes.append(f"Aligned with placed patterns; keep strengthening {areas[0]['label']}.")
        else:
            focus_notes.append("Model estimate based on uploaded inputs.")

    result_df = raw_df.copy()
    result_df["Predicted_Placement"] = pred_labels
    if probs is not None:
        result_df["Estimated_Probability_Pct"] = [round(p * 100.0, 1) for p in probs]
    result_df["Improvement_Focus_Estimate"] = focus_notes
    result_df["Model_Used"] = model_name
    result_df["Estimate_Notice"] = "Model estimate only; does not guarantee placement."

    placed_count = sum(1 for lbl in pred_labels if lbl == "Placed")
    not_placed_count = len(pred_labels) - placed_count

    optional_eval: Optional[Dict[str, Any]] = None
    if optional_actual_col and optional_actual_col in raw_df.columns:
        y_true_all = _parse_optional_actual_outcomes(raw_df[optional_actual_col])
        if y_true_all is not None:
            valid_idx = y_true_all.notna()
            y_true = y_true_all.loc[valid_idx].astype(int)
            y_pred_sub = pd.Series(preds, index=raw_df.index).loc[valid_idx].astype(int)
            if len(y_true) >= 1:
                optional_eval = {
                    "column": optional_actual_col,
                    "evaluated_rows": int(len(y_true)),
                    "accuracy": float(accuracy_score(y_true, y_pred_sub)),
                    "precision": float(precision_score(y_true, y_pred_sub, zero_division=0)),
                    "recall": float(recall_score(y_true, y_pred_sub, zero_division=0)),
                    "f1": float(f1_score(y_true, y_pred_sub, zero_division=0)),
                    "confusion_mat": confusion_matrix(y_true, y_pred_sub, labels=[0, 1]),
                }

    return {
        "result_df": result_df,
        "total_rows": len(result_df),
        "placed_count": placed_count,
        "not_placed_count": not_placed_count,
        "supports_proba": probs is not None,
        "optional_eval": optional_eval,
    }


def dataframe_to_excel_bytes(df: pd.DataFrame, sheet_name: str = "Placement_Predictions") -> bytes:
    """Serialize a DataFrame into an in-memory .xlsx workbook with clean column widths."""
    buf = io.BytesIO()
    with pd.ExcelWriter(buf, engine="openpyxl") as writer:
        df.to_excel(writer, index=False, sheet_name=sheet_name[:31])
        ws = writer.sheets[sheet_name[:31]]
        for col_idx, col_name in enumerate(df.columns, start=1):
            max_len = max(
                [len(str(col_name))] + [len(str(v)) for v in df[col_name].head(50).tolist()]
            )
            col_letter = ws.cell(row=1, column=col_idx).column_letter
            ws.column_dimensions[col_letter].width = min(max(max_len + 4, 14), 48)
    buf.seek(0)
    return buf.getvalue()


def build_sample_excel_template_df(report: TrainingReport) -> pd.DataFrame:
    """
    Build a small fictional sample Excel template matching the active model's
    required feature columns (with NO PlacementStatus column and NO PII).
    """
    sample_presets = [
        {
            "cgpa": 8.6, "tenth": 87.0, "ssc": 87.0, "twelfth": 85.0, "hsc": 85.0,
            "intern": 2, "project": 4, "cert": 3, "workshop": 3,
            "aptitude": 84.0, "coding": 84.0, "etest": 84.0,
            "soft": 4.3, "comm": 4.3, "backlog": 0, "training": "Yes",
        },
        {
            "cgpa": 7.4, "tenth": 76.0, "ssc": 76.0, "twelfth": 74.0, "hsc": 74.0,
            "intern": 1, "project": 2, "cert": 2, "workshop": 2,
            "aptitude": 67.0, "coding": 67.0, "etest": 67.0,
            "soft": 3.4, "comm": 3.4, "backlog": 0, "training": "Yes",
        },
        {
            "cgpa": 6.1, "tenth": 63.0, "ssc": 63.0, "twelfth": 60.0, "hsc": 60.0,
            "intern": 0, "project": 1, "cert": 0, "workshop": 0,
            "aptitude": 46.0, "coding": 46.0, "etest": 46.0,
            "soft": 2.4, "comm": 2.4, "backlog": 2, "training": "No",
        },
    ]

    rows: List[Dict[str, Any]] = []
    for preset in sample_presets:
        row: Dict[str, Any] = {}
        for col in report.feature_columns:
            norm = normalize_col_name(col)
            if col in report.categorical_options:
                opts = report.categorical_options[col]
                want = preset["training"]
                row[col] = want if want in opts else opts[0]
            else:
                val = report.train_medians.get(col, 0.0)
                for tok, p_val in preset.items():
                    if tok == "training":
                        continue
                    if tok in norm:
                        val = float(p_val)
                        break
                if col in report.integer_like_features:
                    row[col] = int(round(max(0.0, val)))
                else:
                    row[col] = round(float(val), 2)
        rows.append(row)

    return pd.DataFrame(rows)
