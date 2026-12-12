"""
app.py
------
Streamlit web application for:
"Student Placement Prediction Using Machine Learning"

Design & Academic Demo Scope:
- Styled with a clean, responsive "Campus Tech" theme (deep navy, purple
  accents, and teal highlights).
- Central feature: Predict whether a student is likely to be "Placed" or
  "Not Placed" based on academic and skill details supported by the dataset.
- Includes What-If comparison, Feature Importance (model association),
  Student Profile Summary, downloadable CSV report, and Dataset Quality KPIs.
- Runs 100% locally with no login/signup, no admin roles, and no prediction history.
- Predictions are statistical estimates only, never a guarantee of placement.
"""

from datetime import datetime
import hashlib
import html
import math
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from bulk_prediction import (
    BulkExcelError,
    auto_match_excel_columns,
    build_sample_excel_template_df,
    dataframe_to_excel_bytes,
    read_uploaded_excel,
    run_bulk_predictions,
    validate_and_prepare_bulk_inputs,
)
from github_profile import (
    GitHubFetchError,
    GitHubProfileSummary,
    fetch_public_github_profile,
    infer_fields_from_github,
)
from improvement_resources import get_resources_for_improvement_areas
from model_training import (
    DatasetValidationError,
    TrainingReport,
    detect_target_column,
    normalize_col_name,
    predict_student_placement,
    train_and_evaluate_models,
)

DEMO_CSV_PATH = Path(__file__).parent / "data" / "synthetic_demo_placement.csv"

# Consistent Dark Bento Lime + Violet Palette across the entire app
BG_OBSIDIAN = "#090b10"
SURFACE_DARK = "#12151f"
LIME_PLACED = "#b8f53d"
VIOLET_ACCENT = "#8b5cf6"
INDIGO_ALT = "#6366f1"
ROSE_NOT_PLACED = "#fb7185"
SLATE_SUBTLE = "#64748b"
OUTCOME_COLOR_MAP = {"Placed": LIME_PLACED, "Not Placed": ROSE_NOT_PLACED}

ACADEMIC_TOKENS = (
    "cgpa",
    "gpa",
    "tenth",
    "10th",
    "ssc",
    "twelfth",
    "12th",
    "hsc",
    "degree",
    "backlog",
    "prev_sem",
    "academic",
    "iq",
    "mba_p",
)

SAMPLE_DEMO_VALUES: Dict[str, Any] = {
    "cgpa": 7.85,
    "tenth": 81.0,
    "ssc": 81.0,
    "twelfth": 79.5,
    "hsc": 79.5,
    "intern": 1,
    "project": 3,
    "cert": 2,
    "workshop": 2,
    "aptitude": 74.0,
    "coding": 74.0,
    "etest": 74.0,
    "soft": 3.8,
    "comm": 3.8,
    "backlog": 0,
}


def _style_plotly_dark(fig: go.Figure, height: int = 340) -> go.Figure:
    """Apply consistent Dark Bento Lime + Violet styling to all Plotly charts."""
    fig.update_layout(
        height=height,
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font=dict(color="#e2e8f0", size=12),
        title_font=dict(color="#f8fafc", size=15),
        legend=dict(font=dict(color="#cbd5e1")),
        margin=dict(l=24, r=24, t=48, b=24),
    )
    fig.update_xaxes(
        gridcolor="rgba(255,255,255,0.06)",
        zerolinecolor="rgba(255,255,255,0.1)",
        tickfont=dict(color="#cbd5e1"),
        title_font=dict(color="#cbd5e1"),
    )
    fig.update_yaxes(
        gridcolor="rgba(255,255,255,0.06)",
        zerolinecolor="rgba(255,255,255,0.1)",
        tickfont=dict(color="#cbd5e1"),
        title_font=dict(color="#cbd5e1"),
    )
    return fig


def _configure_page() -> None:
    """Configure Streamlit layout and apply the Dark Bento Lime + Violet CSS theme."""
    st.set_page_config(
        page_title="Student Placement Prediction Using Machine Learning",
        page_icon="🎓",
        layout="wide",
        initial_sidebar_state="expanded",
    )
    st.markdown(
        """
        <style>
        /* Dark Bento Canvas */
        .stApp {
            background:
                radial-gradient(circle at 12% 6%, rgba(139, 92, 246, 0.16), transparent 36%),
                radial-gradient(circle at 88% 10%, rgba(184, 245, 61, 0.08), transparent 30%),
                #090b10;
            color: #f8fafc;
        }
        [data-testid="stHeader"] {
            background: rgba(9, 11, 16, 0.78) !important;
            backdrop-filter: blur(8px);
        }
        .block-container,
        [data-testid="stMainBlockContainer"] {
            padding-top: 4.35rem !important;
            padding-bottom: 2.5rem;
            max-width: 1280px;
        }

        /* Primary Lime Buttons with Crisp Dark Text */
        button[kind="primary"],
        [data-testid*="primary"] {
            background: linear-gradient(135deg, #c6fb50 0%, #a3e635 100%) !important;
            color: #090b10 !important;
            border: none !important;
            border-radius: 12px !important;
            font-weight: 700 !important;
            box-shadow: 0 4px 14px rgba(184, 245, 61, 0.25);
        }
        button[kind="primary"] *,
        [data-testid*="primary"] * {
            color: #090b10 !important;
            font-weight: 700 !important;
        }
        button[kind="primary"]:hover,
        [data-testid="stFormSubmitButton"] button[kind="primary"]:hover {
            filter: brightness(1.05);
        }

        /* Obsidian Sidebar */
        [data-testid="stSidebar"] {
            background: linear-gradient(180deg, #0b0d14 0%, #111420 100%);
            border-right: 1px solid rgba(255, 255, 255, 0.07);
        }
        [data-testid="stSidebar"] [data-testid="stFileUploaderDropzone"] {
            background-color: #161a28;
            border: 1px dashed #8b5cf6;
        }

        /* Top Bento Bar Header */
        .campus-header {
            padding: 1.25rem 1.5rem;
            border-radius: 20px;
            background: linear-gradient(135deg, #131622 0%, #17152c 62%, #24194a 100%);
            border: 1px solid rgba(255, 255, 255, 0.09);
            box-shadow: 0 14px 36px rgba(0, 0, 0, 0.45);
            color: #ffffff;
            margin-bottom: 1rem;
            display: flex;
            flex-direction: column;
            gap: 0.45rem;
        }
        .header-top-row {
            display: flex;
            align-items: center;
            justify-content: space-between;
            flex-wrap: wrap;
            gap: 0.6rem;
        }
        .campus-header .eyebrow {
            display: inline-flex;
            align-items: center;
            gap: 0.4rem;
            font-size: 0.76rem;
            font-weight: 800;
            letter-spacing: 0.06em;
            text-transform: uppercase;
            color: #090b10;
            background: #b8f53d;
            padding: 0.24rem 0.72rem;
            border-radius: 999px;
        }
        .status-pill {
            display: inline-flex;
            align-items: center;
            gap: 0.35rem;
            font-size: 0.75rem;
            font-weight: 600;
            color: #ddd6fe;
            background: rgba(139, 92, 246, 0.18);
            border: 1px solid rgba(167, 139, 250, 0.35);
            padding: 0.24rem 0.7rem;
            border-radius: 999px;
        }
        .demo-badge {
            display: inline-flex;
            align-items: center;
            gap: 0.35rem;
            font-size: 0.75rem;
            font-weight: 700;
            color: #fde68a;
            background: rgba(245, 158, 11, 0.14);
            border: 1px solid rgba(251, 191, 36, 0.4);
            padding: 0.24rem 0.72rem;
            border-radius: 999px;
            cursor: help;
        }
        .real-badge {
            display: inline-flex;
            align-items: center;
            gap: 0.35rem;
            font-size: 0.75rem;
            font-weight: 700;
            color: #b8f53d;
            background: rgba(184, 245, 61, 0.12);
            border: 1px solid rgba(184, 245, 61, 0.38);
            padding: 0.24rem 0.72rem;
            border-radius: 999px;
            cursor: help;
        }

        /* Lock-Screen Welcome Intro */
        @keyframes floatUpArrow {
            0%, 100% { transform: translateY(0px); opacity: 0.85; }
            50% { transform: translateY(-7px); opacity: 1; }
        }
        @keyframes dashboardSlideIn {
            from { opacity: 0; transform: translateY(24px); }
            to { opacity: 1; transform: translateY(0); }
        }
        .campus-header,
        [data-testid="stTabs"] {
            animation: dashboardSlideIn 0.42s cubic-bezier(0.22, 1, 0.36, 1);
        }
        .lock-screen-card {
            max-width: 430px;
            margin: 0.1rem auto 0.65rem auto;
            padding: 1.35rem 1.45rem 1.05rem 1.45rem;
            border-radius: 28px;
            background:
                radial-gradient(circle at 50% 0%, rgba(139, 92, 246, 0.34), transparent 58%),
                radial-gradient(circle at 85% 90%, rgba(184, 245, 61, 0.14), transparent 48%),
                linear-gradient(180deg, #131624 0%, #0b0d14 100%);
            border: 1px solid rgba(255, 255, 255, 0.14);
            box-shadow: 0 24px 60px rgba(0, 0, 0, 0.65), inset 0 1px 0 rgba(255, 255, 255, 0.1);
            text-align: center;
            cursor: grab;
            user-select: none;
            touch-action: pan-x;
            transition: transform 0.35s cubic-bezier(0.22, 1, 0.36, 1), opacity 0.3s ease;
        }
        .lock-screen-card:active {
            cursor: grabbing;
        }
        .lock-pill {
            display: inline-flex;
            align-items: center;
            gap: 0.4rem;
            font-size: 0.72rem;
            font-weight: 700;
            letter-spacing: 0.06em;
            text-transform: uppercase;
            color: #ddd6fe;
            background: rgba(139, 92, 246, 0.22);
            border: 1px solid rgba(167, 139, 250, 0.38);
            padding: 0.24rem 0.75rem;
            border-radius: 999px;
            margin-bottom: 0.85rem;
        }
        .lock-icon-ring {
            width: 58px;
            height: 58px;
            margin: 0 auto 0.75rem auto;
            border-radius: 18px;
            background: linear-gradient(135deg, #c6fb50 0%, #a3e635 100%);
            color: #090b10;
            font-size: 1.75rem;
            display: flex;
            align-items: center;
            justify-content: center;
            box-shadow: 0 10px 26px rgba(184, 245, 61, 0.28);
        }
        .lock-title {
            font-size: 1.62rem;
            font-weight: 800;
            color: #f8fafc;
            margin: 0 0 0.35rem 0;
            line-height: 1.18;
        }
        .lock-subtitle {
            font-size: 0.94rem;
            color: #94a3b8;
            margin: 0 0 0.85rem 0;
        }
        .lock-chips {
            display: flex;
            flex-wrap: wrap;
            justify-content: center;
            gap: 0.4rem;
            margin-bottom: 1.05rem;
        }
        .lock-chip {
            font-size: 0.74rem;
            font-weight: 600;
            color: #e2e8f0;
            background: rgba(255, 255, 255, 0.06);
            border: 1px solid rgba(255, 255, 255, 0.1);
            padding: 0.22rem 0.6rem;
            border-radius: 999px;
        }
        .swipe-cue {
            padding-top: 0.75rem;
            border-top: 1px solid rgba(255, 255, 255, 0.08);
        }
        .swipe-arrow {
            display: inline-block;
            font-size: 1.25rem;
            font-weight: 800;
            color: #b8f53d;
            animation: floatUpArrow 1.7s ease-in-out infinite;
            margin-bottom: 0.15rem;
        }
        .swipe-text {
            font-size: 0.88rem;
            font-weight: 700;
            color: #f8fafc;
            margin: 0;
        }
        .swipe-sub {
            font-size: 0.75rem;
            color: #94a3b8;
            margin: 0.15rem 0 0.65rem 0;
        }
        .swipe-bar {
            width: 96px;
            height: 5px;
            margin: 0 auto;
            border-radius: 999px;
            background: linear-gradient(90deg, #8b5cf6 0%, #b8f53d 100%);
            opacity: 0.85;
        }
        .campus-header h1 {
            margin: 0;
            font-size: 1.72rem;
            font-weight: 800;
            line-height: 1.22;
            color: #f8fafc;
        }
        .campus-header p {
            margin: 0;
            font-size: 0.94rem;
            color: #94a3b8;
            max-width: 850px;
        }

        /* Dark Bento Cards */
        [data-testid="stVerticalBlockBorderWrapper"] {
            background: linear-gradient(180deg, #141825 0%, #10131e 100%);
            border: 1px solid rgba(255, 255, 255, 0.08) !important;
            border-radius: 18px !important;
            box-shadow: 0 10px 28px rgba(0, 0, 0, 0.36);
        }
        .section-title {
            font-size: 1.04rem;
            font-weight: 700;
            color: #f8fafc;
            margin-bottom: 0.5rem;
            padding-bottom: 0.38rem;
            border-bottom: 2px solid rgba(255, 255, 255, 0.10);
            display: flex;
            align-items: center;
            gap: 0.45rem;
        }
        .section-title.teal { border-bottom-color: #b8f53d; }
        .section-title.rose { border-bottom-color: #fb7185; }
        .section-title.purple { border-bottom-color: #8b5cf6; }

        /* Verdict Badges */
        .verdict-badge {
            display: inline-block;
            padding: 0.45rem 1.2rem;
            border-radius: 999px;
            font-weight: 800;
            font-size: 1.08rem;
            margin-bottom: 0.65rem;
        }
        .verdict-placed {
            background-color: #b8f53d;
            color: #090b10;
            box-shadow: 0 0 18px rgba(184, 245, 61, 0.25);
        }
        .verdict-not-placed {
            background-color: rgba(251, 113, 133, 0.16);
            color: #fda4af;
            border: 1px solid rgba(251, 113, 133, 0.45);
        }
        .resource-badge {
            display: inline-block;
            padding: 0.16rem 0.6rem;
            border-radius: 999px;
            font-size: 0.74rem;
            font-weight: 700;
            margin-bottom: 0.4rem;
        }
        .resource-badge-yt {
            background-color: rgba(251, 113, 133, 0.16);
            color: #fda4af;
            border: 1px solid rgba(251, 113, 133, 0.4);
        }
        .resource-badge-pdf {
            background-color: rgba(139, 92, 246, 0.2);
            color: #ddd6fe;
            border: 1px solid rgba(167, 139, 250, 0.4);
        }
        .resource-link {
            display: inline-block;
            margin-top: 0.55rem;
            font-weight: 700;
            color: #b8f53d !important;
            text-decoration: none;
        }
        .resource-link:hover {
            text-decoration: underline;
        }

        /* Bento KPI Cards (Obsidian, Electric Lime Hero, & Violet Glow) */
        .kpi-card {
            background: linear-gradient(180deg, #161a29 0%, #111420 100%);
            border: 1px solid rgba(255, 255, 255, 0.08);
            border-radius: 18px;
            padding: 1rem 1.15rem;
            box-shadow: 0 8px 24px rgba(0, 0, 0, 0.32);
            margin-bottom: 0.75rem;
        }
        .kpi-card.lime {
            background: linear-gradient(135deg, #c6fb50 0%, #a3e635 100%);
            border: none;
        }
        .kpi-card.lime .kpi-label,
        .kpi-card.lime .kpi-value,
        .kpi-card.lime .kpi-sub {
            color: #090b10 !important;
        }
        .kpi-card.teal {
            border-left: 4px solid #b8f53d;
        }
        .kpi-card.rose {
            border-left: 4px solid #fb7185;
        }
        .kpi-card.violet {
            background: linear-gradient(135deg, #1f163b 0%, #3b1d7a 60%, #4c1d95 100%);
            border: 1px solid rgba(167, 139, 250, 0.35);
        }
        .kpi-card.navy {
            border-left: 4px solid #6366f1;
        }
        .kpi-label {
            font-size: 0.76rem;
            font-weight: 700;
            text-transform: uppercase;
            letter-spacing: 0.05em;
            color: #94a3b8;
            margin-bottom: 0.3rem;
        }
        .kpi-value {
            font-size: 1.48rem;
            font-weight: 800;
            color: #f8fafc;
            line-height: 1.2;
            overflow-wrap: break-word;
        }
        .kpi-sub {
            font-size: 0.82rem;
            color: #cbd5e1;
            margin-top: 0.25rem;
        }

        /* Pill Navigation Tabs */
        .stTabs [data-baseweb="tab-list"] {
            gap: 0.4rem;
            row-gap: 0.35rem;
            background: #12151f;
            border: 1px solid rgba(255, 255, 255, 0.08);
            border-radius: 20px;
            padding: 0.35rem 0.45rem;
            border-bottom: none;
            max-width: 100%;
            flex-wrap: wrap !important;
        }
        .stTabs [data-baseweb="tab"] {
            border-radius: 999px !important;
            padding: 0.42rem 0.95rem;
            font-weight: 600;
            color: #94a3b8;
            border: none !important;
            white-space: nowrap;
        }
        .stTabs [data-baseweb="tab"]:hover {
            color: #f8fafc;
        }
        .stTabs [aria-selected="true"] {
            background: #b8f53d !important;
            color: #090b10 !important;
            font-weight: 700 !important;
            border-bottom: none !important;
        }
        .stTabs [data-baseweb="tab-highlight"] {
            display: none !important;
        }

        /* Mobile Responsiveness */
        @media (max-width: 768px) {
            .block-container,
            [data-testid="stMainBlockContainer"] {
                padding-left: 0.8rem;
                padding-right: 0.8rem;
                padding-top: 4.1rem !important;
            }
            .campus-header {
                padding: 1rem 1.1rem;
            }
            .campus-header h1 {
                font-size: 1.28rem;
            }
            .stTabs [data-baseweb="tab-list"] {
                border-radius: 16px;
                width: 100%;
            }
            .kpi-value {
                font-size: 1.25rem;
            }
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


@st.cache_data(show_spinner=False)
def _load_demo_csv() -> pd.DataFrame:
    """Load the clearly labeled synthetic demo CSV."""
    if not DEMO_CSV_PATH.exists():
        raise FileNotFoundError("Synthetic demo CSV was not found.")
    return pd.read_csv(DEMO_CSV_PATH)


@st.cache_data(show_spinner=False)
def _train_cached_models(df: pd.DataFrame, target_col: str | None) -> TrainingReport:
    """Train and evaluate models with caching per dataset and target column."""
    return train_and_evaluate_models(df, target_col=target_col)


def _compute_dataset_signature(df: pd.DataFrame, target_col: str | None, is_synthetic: bool) -> str:
    """Create a short hash so stale predictions clear if the user changes CSV or target."""
    key_str = f"{is_synthetic}|{target_col}|{df.shape}|{list(df.columns)}"
    return hashlib.sha1(key_str.encode("utf-8")).hexdigest()[:12]


def _group_feature_columns(feature_columns: List[str]) -> Tuple[List[str], List[str]]:
    """Split actual dataset columns into Academic Details and Experience & Skills."""
    academic_cols: List[str] = []
    skill_cols: List[str] = []
    for col in feature_columns:
        norm = normalize_col_name(col)
        if any(tok in norm for tok in ACADEMIC_TOKENS):
            academic_cols.append(col)
        else:
            skill_cols.append(col)
    return academic_cols, skill_cols


def _infer_numeric_widget_spec(
    col: str, stats: Dict[str, float], is_int: bool
) -> Tuple[float, float, float, float]:
    """
    Infer user-friendly (min_val, max_val, default_val, step) for a numeric column
    based on its actual column name and training-set statistics.
    """
    norm = normalize_col_name(col)
    c_min = float(stats["min"])
    c_max = float(stats["max"])
    c_med = float(stats["median"])

    if "cgpa" in norm or norm == "gpa":
        return 0.0, max(10.0, c_max), float(min(max(c_med, 0.0), 10.0)), 0.05
    if any(tok in norm for tok in ("percent", "marks", "ssc", "hsc", "score", "aptitude", "coding", "etest")):
        upper = 100.0 if c_max <= 100.0 else float(max(c_max * 1.5, 100.0))
        return 0.0, upper, float(min(max(c_med, 0.0), upper)), 0.5
    if any(tok in norm for tok in ("soft", "comm", "rating")):
        upper = 5.0 if c_max <= 5.0 else (10.0 if c_max <= 10.0 else float(c_max))
        return 0.0, upper, float(min(max(c_med, 0.0), upper)), 0.1
    if is_int:
        upper = float(max(25, int(c_max * 2) + 5))
        return 0.0, upper, float(max(0, int(round(c_med)))), 1.0

    low = float(min(0.0, c_min))
    high = float(max(c_max * 1.5, c_min + 10.0))
    return low, high, float(c_med), 0.5


def _ensure_input_defaults(report: TrainingReport) -> None:
    """Initialize widget session state values cleanly from training-split medians."""
    for col in report.feature_columns:
        key = f"input_{col}"
        if key in st.session_state:
            continue
        if col in report.categorical_options:
            st.session_state[key] = report.categorical_options[col][0]
        else:
            is_int = col in report.integer_like_features
            _, _, default_val, _ = _infer_numeric_widget_spec(
                col, report.numeric_stats[col], is_int
            )
            st.session_state[key] = int(round(default_val)) if is_int else float(round(default_val, 2))


def _load_sample_profile(report: TrainingReport) -> None:
    """Populate the student form with a sample demo profile matching active columns."""
    for col in report.feature_columns:
        key = f"input_{col}"
        norm = normalize_col_name(col)
        if col in report.categorical_options:
            opts = report.categorical_options[col]
            st.session_state[key] = "Yes" if "Yes" in opts else opts[0]
            continue

        is_int = col in report.integer_like_features
        min_v, max_v, med_v, _ = _infer_numeric_widget_spec(col, report.numeric_stats[col], is_int)
        chosen = med_v
        for token, sample_val in SAMPLE_DEMO_VALUES.items():
            if token in norm:
                chosen = float(sample_val)
                break
        chosen = min(max(chosen, min_v), max_v)
        st.session_state[key] = int(round(chosen)) if is_int else float(round(chosen, 2))

    st.session_state["sample_loaded"] = True


def _reset_inputs(report: TrainingReport) -> None:
    """Clear current widget inputs and active prediction state back to medians."""
    for col in report.feature_columns:
        st.session_state.pop(f"input_{col}", None)
        st.session_state.pop(f"whatif_{col}", None)
    st.session_state.pop("sample_loaded", None)
    st.session_state.pop("active_prediction", None)


def _validate_student_inputs(
    student_inputs: Dict[str, Any], report: TrainingReport
) -> List[str]:
    """Validate all numeric form inputs against sensible dataset bounds."""
    errors: List[str] = []
    for col in report.numeric_features:
        val = student_inputs.get(col)
        if val is None or not math.isfinite(float(val)):
            errors.append(f"'{col}' must be a valid finite number.")
            continue
        is_int = col in report.integer_like_features
        min_v, max_v, _, _ = _infer_numeric_widget_spec(col, report.numeric_stats[col], is_int)
        if float(val) < min_v or float(val) > max_v:
            errors.append(f"'{col}' must be between {min_v:g} and {max_v:g}.")
    return errors


def _select_whatif_columns(report: TrainingReport, max_cols: int = 4) -> List[str]:
    """Pick up to 4 intuitive numeric features present in the dataset for What-If comparison."""
    priority_tokens = ("cgpa", "intern", "project", "aptitude", "coding", "soft", "comm", "backlog")
    chosen: List[str] = []
    for tok in priority_tokens:
        for col in report.numeric_features:
            if tok in normalize_col_name(col) and col not in chosen:
                chosen.append(col)
                if len(chosen) >= max_cols:
                    return chosen
    for col in report.numeric_features:
        if col not in chosen:
            chosen.append(col)
            if len(chosen) >= max_cols:
                break
    return chosen


def _build_prediction_report_csv(
    inputs: Dict[str, Any],
    prediction: Dict[str, Any],
    timestamp: str,
    is_synthetic: bool,
) -> bytes:
    """Create a downloadable single-row CSV report with no personal identifiers."""
    prob = prediction["probability"]
    row: Dict[str, Any] = {
        "Timestamp": timestamp,
        "Dataset_Source": "SYNTHETIC_DEMO_DATA" if is_synthetic else "Uploaded_CSV",
        "Model_Used": prediction["model_name"],
        "Predicted_Placement": prediction["predicted_label"],
        "Estimated_Probability_Pct": f"{prob * 100:.1f}%" if prob is not None else "Not Supported",
    }
    for col, val in inputs.items():
        row[col] = val
    row["Disclaimer"] = "Model estimate only; does not guarantee placement."
    return pd.DataFrame([row]).to_csv(index=False).encode("utf-8")


def _render_sidebar() -> Tuple[pd.DataFrame | None, bool, str | None, str | None]:
    """Render sidebar controls for uploading a CSV or choosing synthetic demo data."""
    st.sidebar.markdown("## 🎓 Campus Tech Controls")
    st.sidebar.caption("Configure your placement dataset source below.")
    mode = st.sidebar.radio(
        "Dataset Source",
        options=["Upload CSV Dataset", "SYNTHETIC DEMO DATA (Built-in)"],
        index=1,
        help="Upload your own placement CSV or use the clearly labeled built-in synthetic demo dataset.",
    )

    if mode.startswith("SYNTHETIC"):
        try:
            df = _load_demo_csv()
            st.sidebar.markdown(
                '<span class="demo-badge" title="Active dataset is synthetic demo data (260 simulated rows, not real students). Predictions are estimates only.">● Demo data</span>',
                unsafe_allow_html=True,
            )
            st.sidebar.caption(
                "Using synthetic demo data (260 simulated rows, not real student records). "
                "Predictions are model estimates only."
            )
            return df, True, detect_target_column(df), None
        except Exception:
            return None, True, None, (
                "Could not load the built-in synthetic demo CSV. Please upload a CSV file instead."
            )

    uploaded = st.sidebar.file_uploader(
        "Upload a Placement CSV",
        type=["csv"],
        help="CSV must contain student academic/skill columns and a binary outcome column like PlacementStatus.",
    )
    if uploaded is None:
        return None, False, None, None

    try:
        raw_df = pd.read_csv(uploaded)
    except UnicodeDecodeError:
        return None, False, None, "Could not decode CSV text. Please save the file as UTF-8 and retry."
    except Exception:
        return None, False, None, "Unable to parse the uploaded file as a valid CSV."

    if raw_df.empty:
        return None, False, None, "The uploaded CSV file contains no rows."

    columns = [str(c).strip() for c in raw_df.columns]
    detected = detect_target_column(raw_df)
    default_idx = columns.index(detected) if detected in columns else len(columns) - 1
    target_col = st.sidebar.selectbox(
        "Placement Outcome Column",
        options=columns,
        index=default_idx,
        help="Select the binary column indicating Placed vs. Not Placed (e.g., PlacementStatus).",
    )
    st.sidebar.markdown(
        '<span class="real-badge" title="Using your uploaded CSV dataset. Predictions are model estimates only.">● Custom CSV</span>',
        unsafe_allow_html=True,
    )
    st.sidebar.caption("Using uploaded CSV (local memory only). Predictions are estimates only.")
    return raw_df, False, target_col, None


def _get_optional_github_token() -> Optional[str]:
    """Read an optional GitHub token from Streamlit secrets without failing if absent."""
    try:
        token = st.secrets.get("GITHUB_TOKEN")
        return str(token) if token else None
    except Exception:
        return None


def _render_numeric_or_categorical_field(
    col: str,
    report: TrainingReport,
    key_prefix: str = "input_",
    allow_blank: bool = False,
) -> Any:
    """
    Render an appropriately bounded widget for one actual dataset column.
    When allow_blank=True (used in Quick Profile for fields GitHub cannot infer),
    widgets start empty so missing values are never silently invented.
    """
    label = col.replace("_", " ")
    key = f"{key_prefix}{col}"

    if col in report.categorical_options:
        if allow_blank:
            return st.selectbox(
                label,
                options=report.categorical_options[col],
                index=None,
                placeholder="Required — select option",
                key=key,
                help=f"Dataset column: {col} (not inferable from GitHub)",
            )
        return st.selectbox(
            label,
            options=report.categorical_options[col],
            key=key,
            help=f"Dataset column: {col}",
        )

    is_int = col in report.integer_like_features
    min_v, max_v, _, step_v = _infer_numeric_widget_spec(col, report.numeric_stats[col], is_int)
    if is_int:
        kwargs: Dict[str, Any] = {
            "min_value": int(min_v),
            "max_value": int(max_v),
            "step": 1,
            "key": key,
            "help": f"Dataset column: {col}",
        }
        if allow_blank and key not in st.session_state:
            kwargs["value"] = None
            kwargs["placeholder"] = "Required"
        return st.number_input(f"{label} ({int(min_v)} – {int(max_v)})", **kwargs)

    kwargs_f: Dict[str, Any] = {
        "min_value": float(min_v),
        "max_value": float(max_v),
        "step": float(step_v),
        "format": "%.2f",
        "key": key,
        "help": f"Dataset column: {col}",
    }
    if allow_blank and key not in st.session_state:
        kwargs_f["value"] = None
        kwargs_f["placeholder"] = "Required"
    return st.number_input(f"{label} ({min_v:.1f} – {max_v:.1f})", **kwargs_f)


def _render_prediction_outcome_block(
    prediction: Dict[str, Any],
    orig_inputs: Dict[str, Any],
    timestamp: str,
    is_synthetic: bool,
    key_suffix: str,
) -> None:
    """Render the shared Placed/Not Placed result card, profile summary, and CSV report."""
    label_out = prediction["predicted_label"]
    prob = prediction["probability"]
    title_accent = "teal" if label_out == "Placed" else "rose"
    badge_cls = "verdict-placed" if label_out == "Placed" else "verdict-not-placed"

    st.divider()
    res_col, summary_col = st.columns([1.15, 1.0])

    with res_col:
        with st.container(border=True):
            st.markdown(f'<div class="section-title {title_accent}">📊 Placement Prediction Result</div>', unsafe_allow_html=True)
            st.markdown(
                f'<span class="verdict-badge {badge_cls}">Predicted Outcome: {label_out}</span>',
                unsafe_allow_html=True,
            )
            st.write(f"**Model Used:** {prediction['model_name']} &nbsp;|&nbsp; **Evaluated:** {timestamp}")

            if prob is not None:
                st.metric(
                    label="Estimated Placement Probability",
                    value=f"{prob * 100:.1f}%",
                    help="Displayed only because the selected classifier supports probability estimates.",
                )
                fig = go.Figure(
                    go.Indicator(
                        mode="gauge+number",
                        value=round(prob * 100, 1),
                        number={"suffix": "%", "font": {"color": "#f8fafc"}},
                        title={"text": "Model Probability Estimate", "font": {"color": "#cbd5e1", "size": 15}},
                        gauge={
                            "axis": {"range": [0, 100], "tickcolor": "#94a3b8", "tickfont": {"color": "#cbd5e1"}},
                            "bgcolor": "#1e293b",
                            "borderwidth": 0,
                            "bar": {"color": LIME_PLACED if label_out == "Placed" else ROSE_NOT_PLACED},
                            "steps": [
                                {"range": [0, 50], "color": "rgba(251, 113, 133, 0.16)"},
                                {"range": [50, 100], "color": "rgba(184, 245, 61, 0.16)"},
                            ],
                        },
                    )
                )
                fig.update_layout(
                    height=215,
                    margin=dict(l=35, r=35, t=45, b=15),
                    paper_bgcolor="rgba(0,0,0,0)",
                    font=dict(color="#e2e8f0"),
                )
                st.plotly_chart(fig, width="stretch", key=f"gauge_{key_suffix}")
            else:
                st.caption("Probability estimate is not shown because the selected model does not support probabilities.")

            st.warning(
                "**Model Estimate Only:** Predicted from patterns in the "
                + ("**SYNTHETIC DEMO DATA**" if is_synthetic else "uploaded dataset")
                + ". Model quality depends on the dataset and **does not guarantee placement**."
            )

    with summary_col:
        with st.container(border=True):
            st.markdown('<div class="section-title purple">🪪 Student Profile Summary</div>', unsafe_allow_html=True)
            st.caption("Entered academic and skill inputs used for this estimate (no personal identifiers stored).")

            summary_rows = []
            for col, val in orig_inputs.items():
                formatted_val = f"{val:.2f}" if isinstance(val, float) else str(val)
                summary_rows.append({"Input Feature": col.replace("_", " "), "Entered Value": formatted_val})
            summary_rows.append({"Input Feature": "Predicted Outcome", "Entered Value": label_out})
            summary_rows.append(
                {
                    "Input Feature": "Estimated Probability",
                    "Entered Value": f"{prob * 100:.1f}%" if prob is not None else "Not Supported",
                }
            )
            st.dataframe(pd.DataFrame(summary_rows), width="stretch", hide_index=True, height=320)

            csv_bytes = _build_prediction_report_csv(orig_inputs, prediction, timestamp, is_synthetic)
            st.download_button(
                label="⬇️ Download Prediction Report (CSV)",
                data=csv_bytes,
                file_name=f"placement_prediction_report_{datetime.now().strftime('%Y%m%d_%H%M%S')}.csv",
                mime="text/csv",
                width="stretch",
                key=f"download_report_{key_suffix}",
            )

    plan = prediction.get("improvement_plan")
    if plan:
        _render_improvement_plan_card(plan)
        areas = plan.get("improvement_areas", [])
        if areas:
            _render_improvement_resources_section(areas)


def _render_improvement_plan_card(plan: Dict[str, Any]) -> None:
    """Render an explainable Placement Improvement Plan comparing inputs with placed training records."""
    is_placed = plan.get("status") == "placed"
    title_accent = "teal" if is_placed else "purple"
    areas: List[Dict[str, Any]] = plan.get("improvement_areas", [])
    aligned: List[Dict[str, Any]] = plan.get("aligned_areas", [])

    with st.container(border=True):
        st.markdown(
            f'<div class="section-title {title_accent}">🗺️ Placement Improvement Plan</div>',
            unsafe_allow_html=True,
        )
        if is_placed:
            st.success(f"**{plan['headline']}** — {plan['intro']}")
        else:
            st.info(f"**{plan['headline']}** — {plan['intro']}")

        if is_placed and aligned:
            st.markdown("**Strongest Aligned Areas (vs. Placed Training Data):**")
            a_cols = st.columns(len(aligned))
            for idx, item in enumerate(aligned):
                with a_cols[idx]:
                    st.markdown(
                        f'<div class="kpi-card teal"><div class="kpi-label">{item["label"]}</div>'
                        f'<div class="kpi-value" style="font-size:1.2rem;">Your value: {item["current_value"]}</div>'
                        f'<div class="kpi-sub">{item["reference_value"]}</div></div>',
                        unsafe_allow_html=True,
                    )

        if areas:
            sub_heading = (
                "**Optional Areas to Keep Strengthening:**"
                if is_placed
                else "**Top Areas to Improve (Compared With Placed Training Records):**"
            )
            st.markdown(sub_heading)
            cols = st.columns(len(areas))
            for idx, item in enumerate(areas):
                with cols[idx]:
                    with st.container(border=True):
                        st.markdown(f"**{item['label']}**")
                        st.write(f"**Your Value:** `{item['current_value']}`")
                        st.write(f"**Training Reference:** {item['reference_value']}")
                        st.caption(item["pattern_note"])
                        st.write(f"**Suggestion:** {item['suggestion']}")

        if not is_placed and aligned:
            aligned_names = ", ".join(f"`{item['label']}` ({item['current_value']})" for item in aligned)
            st.caption(f"**Already aligned with placed training medians:** {aligned_names}")

        st.caption(
            "**Guidance Notice:** Comparisons come from placed student patterns in the training split "
            "and model feature associations. They do **not** prove cause and effect, and following "
            "these suggestions is general guidance that **does not guarantee placement**."
        )


def _render_improvement_resources_section(areas: List[Dict[str, Any]]) -> None:
    """
    Render the Improvement Resources section matching ONLY the improvement areas
    shown for the student, using verified free YouTube and PDF resources.
    """
    grouped = get_resources_for_improvement_areas(areas)
    if not grouped:
        return

    with st.container(border=True):
        st.markdown(
            '<div class="section-title teal">📚 Improvement Resources (Free & Openly Accessible)</div>',
            unsafe_allow_html=True,
        )
        st.caption(
            "Curated free YouTube videos/playlists and open-access PDFs matched specifically to the "
            "improvement areas shown above. No login, subscription, or payment is required."
        )

        for group in grouped:
            st.markdown(f"**Resources for {group['label']}**")
            resources = group["resources"]
            cols = st.columns(len(resources))
            for idx, res in enumerate(resources):
                with cols[idx]:
                    with st.container(border=True):
                        fmt = res["format"]
                        badge_cls = "resource-badge-yt" if fmt == "YouTube" else "resource-badge-pdf"
                        fmt_icon = "▶️" if fmt == "YouTube" else "📄"
                        safe_title = html.escape(res["title"])
                        safe_desc = html.escape(res["description"])
                        safe_url = html.escape(res["url"], quote=True)
                        st.markdown(
                            f'<span class="resource-badge {badge_cls}">{fmt_icon} {fmt}</span><br/>'
                            f'<strong style="color:#f8fafc;">{safe_title}</strong><br/>'
                            f'<span style="font-size:0.86rem; color:#94a3b8;">{safe_desc}</span><br/>'
                            f'<a class="resource-link" href="{safe_url}" target="_blank" rel="noopener noreferrer">'
                            f'Open {fmt} Resource ↗</a>',
                            unsafe_allow_html=True,
                        )

        st.caption(
            "**Disclaimer:** These free learning resources are provided strictly for self-paced study. "
            "Watching a video or reading a PDF does **not** guarantee placement."
        )


def _render_prediction_tab(
    report: TrainingReport, is_synthetic: bool, dataset_sig: str
) -> None:
    """Render the central Student Placement Prediction form, result card, summary, and What-If tool."""
    st.markdown("### 🎯 Predict Student Placement (Placed vs. Not Placed)")
    st.caption(
        f"Form fields match the actual columns in the active dataset (target: `{report.target_column}`)."
    )

    c_btn, c_model = st.columns([1.2, 1.8])
    with c_btn:
        if st.button("✨ Fill Sample Student Inputs", width="stretch"):
            _load_sample_profile(report)
    with c_model:
        model_names = list(report.models.keys())
        best_idx = model_names.index(report.best_model_name)
        selected_model = st.selectbox(
            "Trained Model",
            options=model_names,
            index=best_idx,
            help=f"Defaults to '{report.best_model_name}', the highest F1-score model on the held-out test split.",
        )

    if st.session_state.get("sample_loaded"):
        st.info("Sample student inputs loaded for quick testing. Adjust any field below before predicting.")

    _ensure_input_defaults(report)
    academic_cols, skill_cols = _group_feature_columns(report.feature_columns)

    with st.form("placement_prediction_form"):
        student_inputs: Dict[str, Any] = {}
        col_left, col_right = st.columns(2)

        with col_left:
            st.markdown('<div class="section-title">📚 Academic Details</div>', unsafe_allow_html=True)
            if academic_cols:
                for col in academic_cols:
                    student_inputs[col] = _render_numeric_or_categorical_field(col, report)
            else:
                st.caption("No separate academic-named columns detected; all dataset features appear under Experience & Skills.")

        with col_right:
            st.markdown('<div class="section-title">💼 Experience & Skills</div>', unsafe_allow_html=True)
            if skill_cols:
                for col in skill_cols:
                    student_inputs[col] = _render_numeric_or_categorical_field(col, report)
            else:
                st.caption("All detected columns appear under Academic Details.")

        b1, b2 = st.columns([2.2, 1])
        with b1:
            submitted = st.form_submit_button("Predict Placement", type="primary", width="stretch")
        with b2:
            reset_clicked = st.form_submit_button("Reset to Medians", width="stretch")

    if reset_clicked:
        _reset_inputs(report)
        st.rerun()

    if submitted:
        val_errors = _validate_student_inputs(student_inputs, report)
        if val_errors:
            for err in val_errors:
                st.error(err)
            return

        prediction = predict_student_placement(report, selected_model, student_inputs)
        timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        st.session_state["active_prediction"] = {
            "inputs": dict(student_inputs),
            "model_name": selected_model,
            "result": prediction,
            "timestamp": timestamp,
            "dataset_signature": dataset_sig,
        }
        for col in report.feature_columns:
            st.session_state[f"whatif_{col}"] = student_inputs[col]

    active = st.session_state.get("active_prediction")
    if not active or active.get("dataset_signature") != dataset_sig:
        return

    if active["model_name"] != selected_model:
        active["model_name"] = selected_model
        active["result"] = predict_student_placement(report, selected_model, active["inputs"])
        active["timestamp"] = datetime.now().strftime("%Y-%m-%d %H:%M:%S")

    prediction = active["result"]
    orig_inputs = active["inputs"]
    label_out = prediction["predicted_label"]
    prob = prediction["probability"]

    _render_prediction_outcome_block(
        prediction=prediction,
        orig_inputs=orig_inputs,
        timestamp=active["timestamp"],
        is_synthetic=is_synthetic,
        key_suffix="manual",
    )

    # What-If Comparison
    whatif_cols = _select_whatif_columns(report, max_cols=4)
    if whatif_cols:
        with st.container(border=True):
            st.markdown('<div class="section-title purple">🔄 What-If Comparison (Model Estimate)</div>', unsafe_allow_html=True)
            st.caption(
                "Adjust key inputs below to see how the trained model's estimate changes compared to your original prediction."
            )

            whatif_inputs = dict(orig_inputs)
            wi_grid = st.columns(len(whatif_cols))
            for idx, col in enumerate(whatif_cols):
                with wi_grid[idx]:
                    key = f"whatif_{col}"
                    if key not in st.session_state:
                        st.session_state[key] = orig_inputs[col]
                    is_int = col in report.integer_like_features
                    min_v, max_v, _, step_v = _infer_numeric_widget_spec(col, report.numeric_stats[col], is_int)
                    if is_int:
                        whatif_inputs[col] = st.slider(
                            col.replace("_", " "),
                            min_value=int(min_v),
                            max_value=int(max_v),
                            step=1,
                            key=key,
                        )
                    else:
                        whatif_inputs[col] = st.slider(
                            col.replace("_", " "),
                            min_value=float(min_v),
                            max_value=float(max_v),
                            step=float(step_v),
                            key=key,
                        )

            wi_pred = predict_student_placement(report, active["model_name"], whatif_inputs)
            wi_label = wi_pred["predicted_label"]
            wi_prob = wi_pred["probability"]

            cmp1, cmp2, cmp3 = st.columns(3)
            with cmp1:
                st.metric(
                    "Original Prediction",
                    label_out,
                    f"{prob * 100:.1f}% est. prob." if prob is not None else "No probability",
                )
            with cmp2:
                if prob is not None and wi_prob is not None:
                    delta_pct = (wi_prob - prob) * 100.0
                    delta_str = f"{delta_pct:+.1f}% vs. original"
                else:
                    delta_str = "Unchanged" if wi_label == label_out else f"Changed from {label_out}"
                st.metric("What-If Prediction", wi_label, delta_str)
            with cmp3:
                if wi_prob is not None and prob is not None:
                    st.metric(
                        "What-If Probability (Estimate)",
                        f"{wi_prob * 100:.1f}%",
                        f"{(wi_prob - prob) * 100:+.1f}%",
                    )
                else:
                    st.metric("What-If Model", active["model_name"])

            st.caption(
                "**Estimate Notice:** What-if results are model estimates only and show how the model responds to changed inputs—not guaranteed placement."
            )


def _clear_quick_profile_session(report: TrainingReport) -> None:
    """Clear any GitHub URL, fetched profile data, and Quick Profile inputs from session state."""
    for col in report.feature_columns:
        st.session_state.pop(f"qp_input_{col}", None)
    for k in (
        "qp_github_url",
        "qp_github_summary",
        "qp_inferred_notes",
        "qp_manual_cols",
        "qp_dataset_sig",
        "qp_active_prediction",
    ):
        st.session_state.pop(k, None)


def _render_quick_profile_tab(
    report: TrainingReport, is_synthetic: bool, dataset_sig: str
) -> None:
    """Render Quick Profile Prediction using optional public GitHub profile data + manual required fields."""
    if st.session_state.get("qp_dataset_sig") not in (None, dataset_sig):
        _clear_quick_profile_session(report)

    st.markdown("### ⚡ Quick Profile Prediction (Public GitHub + Manual Review)")
    st.caption(
        "Optionally prefill project count and coding/project activity from a public GitHub profile, "
        "review the values, and enter academic/experience details that GitHub cannot supply."
    )

    st.info(
        "**Privacy & Scope Notice:** Only publicly available GitHub profile and repository metadata are "
        "fetched via GitHub's public REST API. Nothing is saved after your session, and fields like "
        "CGPA, 10th/12th marks, internships, certifications, backlogs, or soft skills are never inferred from GitHub."
    )

    url_col, btn_fetch_col, btn_clear_col = st.columns([2.4, 1.0, 0.9])
    with url_col:
        github_url = st.text_input(
            "Public GitHub Profile URL",
            placeholder="https://github.com/username",
            key="qp_github_url",
            help="Enter a public GitHub user profile URL (optional). You can also enter all values manually below.",
        )
    with btn_fetch_col:
        st.markdown("<div style='height:1.75rem;'></div>", unsafe_allow_html=True)
        fetch_clicked = st.button("Fetch Public Profile", type="primary", width="stretch")
    with btn_clear_col:
        st.markdown("<div style='height:1.75rem;'></div>", unsafe_allow_html=True)
        clear_clicked = st.button("Clear Profile", width="stretch")

    if clear_clicked:
        _clear_quick_profile_session(report)
        st.rerun()

    if fetch_clicked:
        try:
            summary = fetch_public_github_profile(
                github_url, token=_get_optional_github_token()
            )
            suggested, inferred_notes, manual_cols = infer_fields_from_github(
                summary, report.feature_columns, report.numeric_stats
            )
            # Clear previous qp_input_* before applying fresh GitHub suggestions
            for col in report.feature_columns:
                st.session_state.pop(f"qp_input_{col}", None)
            for col, val in suggested.items():
                st.session_state[f"qp_input_{col}"] = val

            st.session_state["qp_github_summary"] = summary
            st.session_state["qp_inferred_notes"] = inferred_notes
            st.session_state["qp_manual_cols"] = manual_cols
            st.session_state["qp_dataset_sig"] = dataset_sig
            st.session_state.pop("qp_active_prediction", None)
        except GitHubFetchError as exc:
            st.warning(f"{exc} You can still enter all fields manually in the form below.")

    summary: Optional[GitHubProfileSummary] = st.session_state.get("qp_github_summary")
    if summary is not None:
        inferred_notes: List[str] = st.session_state.get("qp_inferred_notes", [])
        manual_cols: List[str] = st.session_state.get("qp_manual_cols", [])

        with st.container(border=True):
            st.markdown(
                f'<div class="section-title teal">🐙 Fetched Public GitHub Profile: @{summary.username}</div>',
                unsafe_allow_html=True,
            )
            g1, g2, g3, g4 = st.columns(4)
            g1.metric("Public Repositories", f"{summary.public_repos_total}")
            g2.metric("Original Repos (Sampled)", f"{summary.original_repos_sampled}")
            g3.metric("Active Repos (90 Days)", f"{summary.recent_active_repos_90d}")
            g4.metric("Top Languages", ", ".join(summary.languages[:3]) if summary.languages else "None listed")

            if summary.recent_repositories:
                with st.expander("View Recent Public Repositories", expanded=False):
                    st.dataframe(pd.DataFrame(summary.recent_repositories), width="stretch", hide_index=True)

            if inferred_notes:
                st.markdown("**Prefilled / Suggested from GitHub (please review & edit if needed):**")
                for note in inferred_notes:
                    st.write(f"- {note}")
            else:
                st.caption("No project or coding-activity column names were matched in this dataset; please fill fields below.")

            if manual_cols:
                st.markdown(
                    "**Required Manual Fields (cannot be inferred from GitHub):** "
                    + ", ".join(f"`{c}`" for c in manual_cols)
                )

    # Review & Complete Form (missing non-GitHub fields stay blank so nothing is invented)
    model_names = list(report.models.keys())
    best_idx = model_names.index(report.best_model_name)
    qp_model = st.selectbox(
        "Trained Model for Quick Profile",
        options=model_names,
        index=best_idx,
        key="qp_model_select",
        help=f"Uses the exact same trained pipeline (defaults to '{report.best_model_name}').",
    )

    academic_cols, skill_cols = _group_feature_columns(report.feature_columns)
    with st.form("quick_profile_prediction_form"):
        qp_inputs: Dict[str, Any] = {}
        col_left, col_right = st.columns(2)

        with col_left:
            st.markdown('<div class="section-title">📚 Academic Details</div>', unsafe_allow_html=True)
            if academic_cols:
                for col in academic_cols:
                    qp_inputs[col] = _render_numeric_or_categorical_field(
                        col, report, key_prefix="qp_input_", allow_blank=True
                    )
            else:
                st.caption("No separate academic-named columns detected; see Experience & Skills.")

        with col_right:
            st.markdown('<div class="section-title">💼 Experience & Skills</div>', unsafe_allow_html=True)
            if skill_cols:
                for col in skill_cols:
                    qp_inputs[col] = _render_numeric_or_categorical_field(
                        col, report, key_prefix="qp_input_", allow_blank=True
                    )
            else:
                st.caption("All detected columns appear under Academic Details.")

        qp_submit = st.form_submit_button("Predict Placement", type="primary", width="stretch")

    if qp_submit:
        missing_fields = [col for col, val in qp_inputs.items() if val is None or val == ""]
        if missing_fields:
            st.error(
                "Please fill in the remaining required fields that GitHub cannot provide: "
                + ", ".join(f"`{c}`" for c in missing_fields)
            )
            return

        val_errors = _validate_student_inputs(qp_inputs, report)
        if val_errors:
            for err in val_errors:
                st.error(err)
            return

        qp_pred = predict_student_placement(report, qp_model, qp_inputs)
        st.session_state["qp_active_prediction"] = {
            "inputs": dict(qp_inputs),
            "model_name": qp_model,
            "result": qp_pred,
            "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            "dataset_signature": dataset_sig,
        }
        st.session_state["qp_dataset_sig"] = dataset_sig

    qp_active = st.session_state.get("qp_active_prediction")
    if not qp_active or qp_active.get("dataset_signature") != dataset_sig:
        return

    if qp_active["model_name"] != qp_model:
        qp_active["model_name"] = qp_model
        qp_active["result"] = predict_student_placement(report, qp_model, qp_active["inputs"])
        qp_active["timestamp"] = datetime.now().strftime("%Y-%m-%d %H:%M:%S")

    _render_prediction_outcome_block(
        prediction=qp_active["result"],
        orig_inputs=qp_active["inputs"],
        timestamp=qp_active["timestamp"],
        is_synthetic=is_synthetic,
        key_suffix="quick",
    )


def _render_bulk_excel_tab(
    report: TrainingReport, is_synthetic: bool, dataset_sig: str
) -> None:
    """Render Bulk Excel (.xlsx) upload, column mapping, batch prediction, and Excel download."""
    st.markdown("### 📊 Bulk Excel Prediction (`.xlsx`)")
    st.caption(
        "Upload an Excel sheet of students to predict Placed / Not Placed for every row using the already-trained model."
    )

    st.warning(
        "**Privacy & Safety Notice:** Please do **not** upload sensitive personal information (names, phone numbers, "
        "emails, or student IDs). Uploaded `.xlsx` files are processed strictly in memory for this session only, "
        "never saved or retained, never sent to external APIs, and **never used to train the model**."
    )

    tpl_col, info_col = st.columns([1.2, 2.0])
    with tpl_col:
        tpl_df = build_sample_excel_template_df(report)
        tpl_bytes = dataframe_to_excel_bytes(tpl_df, sheet_name="Sample_Fictional_Students")
        st.download_button(
            label="⬇️ Download Sample Excel Template (.xlsx)",
            data=tpl_bytes,
            file_name="sample_bulk_students_template.xlsx",
            mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
            width="stretch",
            help="Downloads a small template with fictional demo rows matching the trained model's required input columns.",
        )
    with info_col:
        st.info(
            "**Required Input Columns (no `PlacementStatus` needed):** "
            + ", ".join(f"`{c}`" for c in report.feature_columns)
        )

    uploaded_xlsx = st.file_uploader(
        "Upload Student Excel File (.xlsx)",
        type=["xlsx"],
        key="bulk_xlsx_uploader",
        help="Upload a .xlsx workbook (max 10 MB, up to 5,000 rows). PlacementStatus is NOT required.",
    )

    if uploaded_xlsx is None:
        st.session_state.pop("bulk_excel_results", None)
        return

    try:
        raw_excel_df = read_uploaded_excel(uploaded_xlsx.getvalue(), uploaded_xlsx.name)
    except BulkExcelError as exc:
        st.error(f"Excel file error: {exc}")
        return

    excel_cols = raw_excel_df.columns.tolist()
    auto_map, unmapped_feats, detected_target, pii_cols = auto_match_excel_columns(
        excel_columns=excel_cols,
        model_features=report.feature_columns,
        model_target_col=report.target_column,
    )

    # Preview uploaded rows & column names
    with st.container(border=True):
        st.markdown('<div class="section-title purple">👀 Uploaded Excel Preview</div>', unsafe_allow_html=True)
        p1, p2, p3 = st.columns(3)
        p1.metric("Uploaded Rows", f"{len(raw_excel_df)}")
        p2.metric("Detected Columns", f"{len(excel_cols)}")
        p3.metric("Auto-Matched Features", f"{len(report.feature_columns) - len(unmapped_feats)} / {len(report.feature_columns)}")

        st.caption("**Columns found in Excel:** " + ", ".join(f"`{c}`" for c in excel_cols))
        if pii_cols:
            st.warning(
                "Potential identifier/personal columns detected and automatically excluded from prediction features: "
                + ", ".join(f"`{c}`" for c in pii_cols)
            )
        if detected_target:
            st.info(
                f"Optional outcome column `{detected_target}` detected in your Excel sheet. It is **not** used "
                "as a prediction input or for training; it will only be used for optional post-prediction comparison."
            )
        st.dataframe(raw_excel_df.head(10), width="stretch", hide_index=True)

    # Column mapping screen (expanded automatically if any column is unclear)
    non_pii_candidates = [c for c in excel_cols if c not in pii_cols and c != detected_target]
    mapping_options = ["-- Not Mapped --"] + non_pii_candidates
    file_sig = f"{dataset_sig}|{uploaded_xlsx.name}|{len(raw_excel_df)}|{excel_cols}"

    with st.container(border=True):
        st.markdown('<div class="section-title teal">🔗 Column Mapping & Model Selection</div>', unsafe_allow_html=True)
        if unmapped_feats:
            st.warning(
                "Some model input features could not be matched automatically: "
                + ", ".join(f"`{f}`" for f in unmapped_feats)
                + ". Please map them below."
            )
        else:
            st.success("All required model input features were matched automatically. Review or adjust mappings below if needed.")

        user_mapping: Dict[str, Optional[str]] = {}
        map_cols = st.columns(2)
        for idx, feat in enumerate(report.feature_columns):
            with map_cols[idx % 2]:
                default_choice = auto_map.get(feat)
                default_idx = mapping_options.index(default_choice) if default_choice in mapping_options else 0
                selected_excel_col = st.selectbox(
                    f"Model Feature: {feat}",
                    options=mapping_options,
                    index=default_idx,
                    key=f"bulk_map_{hashlib.sha1(file_sig.encode()).hexdigest()[:8]}_{feat}",
                )
                user_mapping[feat] = None if selected_excel_col == "-- Not Mapped --" else selected_excel_col

        model_names = list(report.models.keys())
        bulk_model = st.selectbox(
            "Select Trained Model for Bulk Prediction",
            options=model_names,
            index=model_names.index(report.best_model_name),
            key="bulk_model_select",
            help="Uses the already-trained model; does NOT retrain on your uploaded Excel file.",
        )

        run_bulk_btn = st.button("Predict Placement for All Students", type="primary", width="stretch")

    if run_bulk_btn:
        try:
            prepared_X = validate_and_prepare_bulk_inputs(raw_excel_df, user_mapping, report)
            bulk_out = run_bulk_predictions(
                raw_df=raw_excel_df,
                prepared_X=prepared_X,
                report=report,
                model_name=bulk_model,
                optional_actual_col=detected_target,
            )
            st.session_state["bulk_excel_results"] = {
                "file_sig": file_sig,
                "model_name": bulk_model,
                "output": bulk_out,
            }
        except BulkExcelError as exc:
            st.error(f"Validation issue in Excel sheet: {exc}")
            st.session_state.pop("bulk_excel_results", None)
            return

    saved_bulk = st.session_state.get("bulk_excel_results")
    if not saved_bulk or saved_bulk.get("file_sig") != file_sig:
        return

    out = saved_bulk["output"]
    res_df: pd.DataFrame = out["result_df"]
    total_r = out["total_rows"]
    placed_r = out["placed_count"]
    not_placed_r = out["not_placed_count"]
    placed_pct_r = (placed_r / total_r * 100.0) if total_r else 0.0

    st.divider()
    st.markdown("### ✅ Bulk Prediction Results")

    b1, b2, b3, b4 = st.columns(4)
    with b1:
        st.markdown(
            f'<div class="kpi-card navy"><div class="kpi-label">Students Predicted</div>'
            f'<div class="kpi-value">{total_r}</div><div class="kpi-sub">Processed in memory</div></div>',
            unsafe_allow_html=True,
        )
    with b2:
        st.markdown(
            f'<div class="kpi-card lime"><div class="kpi-label">Predicted Placed</div>'
            f'<div class="kpi-value">{placed_r}</div><div class="kpi-sub">{placed_pct_r:.1f}% (Estimate)</div></div>',
            unsafe_allow_html=True,
        )
    with b3:
        st.markdown(
            f'<div class="kpi-card rose"><div class="kpi-label">Predicted Not Placed</div>'
            f'<div class="kpi-value">{not_placed_r}</div><div class="kpi-sub">{100 - placed_pct_r:.1f}% (Estimate)</div></div>',
            unsafe_allow_html=True,
        )
    with b4:
        st.markdown(
            f'<div class="kpi-card violet"><div class="kpi-label">Model Used</div>'
            f'<div class="kpi-value" style="font-size:1.15rem;">{saved_bulk["model_name"]}</div>'
            f'<div class="kpi-sub">{"Probabilities included" if out["supports_proba"] else "Class labels only"}</div></div>',
            unsafe_allow_html=True,
        )

    st.warning(
        "**Model Estimate Only:** All bulk predictions are statistical estimates from the already-trained model ("
        + ("trained on **SYNTHETIC DEMO DATA**" if is_synthetic else "trained on your active CSV dataset")
        + ") and **never guarantee placement**."
    )

    with st.container(border=True):
        st.markdown('<div class="section-title purple">📋 Completed Predictions Table</div>', unsafe_allow_html=True)
        st.dataframe(res_df, width="stretch", hide_index=True)

        out_xlsx_bytes = dataframe_to_excel_bytes(res_df, sheet_name="Placement_Predictions")
        st.download_button(
            label="⬇️ Download Completed Results (.xlsx)",
            data=out_xlsx_bytes,
            file_name=f"placement_bulk_predictions_{datetime.now().strftime('%Y%m%d_%H%M%S')}.xlsx",
            mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
            width="stretch",
            key="download_bulk_xlsx_btn",
        )

    opt_eval = out.get("optional_eval")
    if opt_eval is not None:
        with st.container(border=True):
            st.markdown(
                f'<div class="section-title teal">📏 Optional Comparison Against Known Outcomes (`{opt_eval["column"]}`)</div>',
                unsafe_allow_html=True,
            )
            st.info(
                "**Explanation:** Your uploaded Excel file already included a known outcome column "
                f"(`{opt_eval['column']}`). The model was **not** trained on this file; these metrics "
                f"compare predictions against the {opt_eval['evaluated_rows']} known outcomes in your sheet."
            )
            e1, e2, e3, e4 = st.columns(4)
            e1.metric("Accuracy", f"{opt_eval['accuracy']:.3f}")
            e2.metric("Precision", f"{opt_eval['precision']:.3f}")
            e3.metric("Recall", f"{opt_eval['recall']:.3f}")
            e4.metric("F1-Score", f"{opt_eval['f1']:.3f}")


def _render_dashboard_tab(report: TrainingReport, is_synthetic: bool) -> None:
    """Render Dark Bento placement counts, donut ring, exploratory charts, and feature importance."""
    st.markdown("### 📈 Placement Dashboard & Model Insights")
    if is_synthetic:
        st.caption("Charts below summarize the active **SYNTHETIC DEMO DATA**.")

    total = len(report.dataset_df)
    placed = report.class_counts["Placed"]
    not_placed = report.class_counts["Not Placed"]
    placed_pct = (placed / total * 100.0) if total else 0.0
    best_res = report.models[report.best_model_name]

    # Bento KPI Row (including featured Electric Lime & Violet Glow cards)
    k1, k2, k3, k4 = st.columns(4)
    with k1:
        st.markdown(
            f'<div class="kpi-card navy"><div class="kpi-label">Total Valid Records</div>'
            f'<div class="kpi-value">{total}</div><div class="kpi-sub">Labeled student records</div></div>',
            unsafe_allow_html=True,
        )
    with k2:
        st.markdown(
            f'<div class="kpi-card lime"><div class="kpi-label">Placed Rate</div>'
            f'<div class="kpi-value">{placed_pct:.1f}%</div><div class="kpi-sub">{placed} students placed</div></div>',
            unsafe_allow_html=True,
        )
    with k3:
        st.markdown(
            f'<div class="kpi-card rose"><div class="kpi-label">Not Placed</div>'
            f'<div class="kpi-value">{not_placed}</div><div class="kpi-sub">{100 - placed_pct:.1f}% of dataset</div></div>',
            unsafe_allow_html=True,
        )
    with k4:
        st.markdown(
            f'<div class="kpi-card violet"><div class="kpi-label">AI Model Highlight</div>'
            f'<div class="kpi-value" style="font-size:1.18rem;">{report.best_model_name}</div>'
            f'<div class="kpi-sub">F1: {best_res.f1:.2f} | Acc: {best_res.accuracy:.2f}</div></div>',
            unsafe_allow_html=True,
        )

    df_plot = report.dataset_df.copy()
    target = report.target_column

    c1, c2 = st.columns(2)
    with c1:
        with st.container(border=True):
            counts_df = pd.DataFrame({"Outcome": ["Placed", "Not Placed"], "Count": [placed, not_placed]})
            fig_ring = px.pie(
                counts_df,
                names="Outcome",
                values="Count",
                hole=0.62,
                color="Outcome",
                color_discrete_map=OUTCOME_COLOR_MAP,
                title="Placed vs. Not Placed Split",
            )
            fig_ring.update_traces(
                textinfo="value+percent",
                textposition="outside",
                textfont=dict(size=12, color="#f8fafc"),
            )
            _style_plotly_dark(fig_ring, height=340)
            fig_ring.update_layout(
                margin=dict(l=55, r=55, t=50, b=45),
                legend=dict(orientation="h", y=-0.12, x=0.5, xanchor="center"),
            )
            st.plotly_chart(fig_ring, width="stretch")

    num_cols = report.numeric_features
    cat_cols = report.categorical_features

    with c2:
        if num_cols:
            with st.container(border=True):
                first_num = num_cols[0]
                fig_num1 = px.box(
                    df_plot,
                    x=target,
                    y=first_num,
                    color=target,
                    color_discrete_map=OUTCOME_COLOR_MAP,
                    title=f"{first_num} by {target}",
                )
                _style_plotly_dark(fig_num1, height=340)
                fig_num1.update_layout(showlegend=False)
                st.plotly_chart(fig_num1, width="stretch")

    if len(num_cols) > 1 or cat_cols:
        c3, c4 = st.columns(2)
        with c3:
            if len(num_cols) > 1:
                with st.container(border=True):
                    chosen_num = st.selectbox(
                        "Explore Numeric Feature",
                        options=num_cols,
                        index=min(6, len(num_cols) - 1),
                    )
                    fig_hist = px.histogram(
                        df_plot,
                        x=chosen_num,
                        color=target,
                        barmode="overlay",
                        opacity=0.78,
                        color_discrete_map=OUTCOME_COLOR_MAP,
                        title=f"{chosen_num} Distribution by {target}",
                    )
                    _style_plotly_dark(fig_hist, height=320)
                    st.plotly_chart(fig_hist, width="stretch")
        with c4:
            if cat_cols:
                with st.container(border=True):
                    chosen_cat = cat_cols[0]
                    cat_summary = df_plot.groupby([chosen_cat, target], as_index=False).size().rename(columns={"size": "Count"})
                    fig_cat = px.bar(
                        cat_summary,
                        x=chosen_cat,
                        y="Count",
                        color=target,
                        barmode="group",
                        color_discrete_map=OUTCOME_COLOR_MAP,
                        title=f"{chosen_cat} vs. {target}",
                    )
                    _style_plotly_dark(fig_cat, height=382)
                    st.plotly_chart(fig_cat, width="stretch")
            elif len(num_cols) > 2:
                with st.container(border=True):
                    third_num = num_cols[2]
                    fig_num3 = px.box(
                        df_plot,
                        x=target,
                        y=third_num,
                        color=target,
                        color_discrete_map=OUTCOME_COLOR_MAP,
                        title=f"{third_num} by {target}",
                    )
                    _style_plotly_dark(fig_num3, height=382)
                    fig_num3.update_layout(showlegend=False)
                    st.plotly_chart(fig_num3, width="stretch")

    # Feature Importance (Model Association)
    with st.container(border=True):
        st.markdown('<div class="section-title purple">🔍 Feature Importance (Model Association)</div>', unsafe_allow_html=True)
        f_col1, f_col2 = st.columns([1.2, 2.2])
        with f_col1:
            model_names = list(report.models.keys())
            inspected_model = st.selectbox(
                "Inspect Feature Importance For",
                options=model_names,
                index=model_names.index(report.best_model_name),
            )
        with f_col2:
            st.info(
                "**Association Only, Not Cause and Effect:** Feature importance shows which input columns "
                "influenced the trained model's predictions most. It reflects statistical association in the "
                "dataset and does not prove causation."
            )

        assoc_df = report.models[inspected_model].feature_associations.copy()
        assoc_df["FeatureLabel"] = assoc_df["Feature"].str.replace("_", " ", regex=False)
        fig_imp = px.bar(
            assoc_df,
            x="AssociationScore",
            y="FeatureLabel",
            orientation="h",
            color="AssociationScore",
            color_continuous_scale=["#312e81", VIOLET_ACCENT, LIME_PLACED],
            title=f"Relative Feature Influence — {inspected_model}",
            labels={"AssociationScore": "Normalized Association Weight", "FeatureLabel": "Feature"},
        )
        _style_plotly_dark(fig_imp, height=360)
        fig_imp.update_layout(yaxis={"categoryorder": "total ascending"}, coloraxis_showscale=False)
        st.plotly_chart(fig_imp, width="stretch")


def _render_model_comparison_tab(report: TrainingReport) -> None:
    """Display evaluation metrics and confusion matrices for the 3 classifiers."""
    st.markdown("### ⚖️ Model Comparison (Held-Out Test Set)")
    split_label = "stratified 80/20 train/test split" if report.stratified else "80/20 train/test split"
    st.info(
        f"Models were trained on **{report.train_size}** rows and evaluated on **{report.test_size}** "
        f"test rows using a **{split_label}**. Missing-value imputation, scaling, and one-hot encoding "
        "were fitted **only on the training data** inside a scikit-learn `Pipeline` to prevent data leakage."
    )

    rows = []
    for name, res in report.models.items():
        rows.append(
            {
                "Model": name + (" (Best F1)" if name == report.best_model_name else ""),
                "Accuracy": round(res.accuracy, 4),
                "Precision": round(res.precision, 4),
                "Recall": round(res.recall, 4),
                "F1-Score": round(res.f1, 4),
                "Supports Probability": "Yes" if res.supports_proba else "No",
            }
        )
    metrics_df = pd.DataFrame(rows)
    st.dataframe(metrics_df, width="stretch", hide_index=True)

    with st.container(border=True):
        melted = metrics_df.melt(
            id_vars=["Model"],
            value_vars=["Accuracy", "Precision", "Recall", "F1-Score"],
            var_name="Metric",
            value_name="Score",
        )
        fig_cmp = px.bar(
            melted,
            x="Model",
            y="Score",
            color="Metric",
            barmode="group",
            range_y=[0, 1.05],
            color_discrete_sequence=[LIME_PLACED, VIOLET_ACCENT, INDIGO_ALT, "#38bdf8"],
            title="Accuracy, Precision, Recall, and F1-Score Comparison",
        )
        _style_plotly_dark(fig_cmp, height=360)
        st.plotly_chart(fig_cmp, width="stretch")

    st.markdown("#### Confusion Matrices")
    cm_cols = st.columns(3)
    labels = ["Not Placed", "Placed"]
    for idx, (name, res) in enumerate(report.models.items()):
        with cm_cols[idx]:
            with st.container(border=True):
                fig_cm = px.imshow(
                    res.confusion_mat,
                    x=labels,
                    y=labels,
                    text_auto=True,
                    color_continuous_scale=["#161a29", VIOLET_ACCENT, LIME_PLACED],
                    title=name,
                    labels={"x": "Predicted", "y": "Actual", "color": "Count"},
                )
                _style_plotly_dark(fig_cm, height=290)
                fig_cm.update_layout(coloraxis_showscale=False)
                st.plotly_chart(fig_cm, width="stretch")

    st.caption(
        "**Note:** Model quality and evaluation metrics depend directly on the quality, size, and "
        "representativeness of the dataset. Predictions are estimates only and do not guarantee placement."
    )


def _render_dataset_tab(raw_df: pd.DataFrame, report: TrainingReport, is_synthetic: bool) -> None:
    """Display Dataset Quality Indicators, actual CSV columns, missing counts, and safe preview."""
    st.markdown("### 🗂️ Dataset Overview & Quality Indicators")
    if is_synthetic:
        st.caption("Dataset status: **Demo data** (260 simulated rows, not real student records; predictions are estimates only).")
    else:
        st.caption(f"Dataset status: **Custom CSV** (`{len(raw_df)}` uploaded rows; predictions are estimates only).")

    total_rows = len(raw_df)
    valid_rows = len(report.dataset_df)
    total_missing = int(raw_df.isna().sum().sum())
    placed = report.class_counts["Placed"]
    not_placed = report.class_counts["Not Placed"]
    placed_pct = (placed / valid_rows * 100.0) if valid_rows else 0.0
    not_placed_pct = 100.0 - placed_pct

    q1, q2, q3, q4 = st.columns(4)
    with q1:
        row_sub = f"{valid_rows} valid labeled" + (f" ({report.dropped_target_rows} dropped)" if report.dropped_target_rows else "")
        st.markdown(
            f'<div class="kpi-card navy"><div class="kpi-label">Row Count</div>'
            f'<div class="kpi-value">{total_rows}</div><div class="kpi-sub">{row_sub}</div></div>',
            unsafe_allow_html=True,
        )
    with q2:
        st.markdown(
            f'<div class="kpi-card violet"><div class="kpi-label">Missing Value Count</div>'
            f'<div class="kpi-value">{total_missing}</div><div class="kpi-sub">Total empty cells in CSV</div></div>',
            unsafe_allow_html=True,
        )
    with q3:
        st.markdown(
            f'<div class="kpi-card lime"><div class="kpi-label">Target Column</div>'
            f'<div class="kpi-value" style="font-size:1.0rem;">{report.target_column}</div>'
            f'<div class="kpi-sub">Binary outcome label</div></div>',
            unsafe_allow_html=True,
        )
    with q4:
        st.markdown(
            f'<div class="kpi-card rose"><div class="kpi-label">Placed / Not-Placed Balance</div>'
            f'<div class="kpi-value" style="font-size:1.2rem;">{placed_pct:.1f}% / {not_placed_pct:.1f}%</div>'
            f'<div class="kpi-sub">{placed} Placed vs. {not_placed} Not Placed</div></div>',
            unsafe_allow_html=True,
        )

    if report.excluded_columns:
        st.warning(
            "Excluded identifier/PII or non-predictive columns from modeling: "
            + ", ".join(f"`{c}`" for c in report.excluded_columns)
        )

    schema_rows = []
    for col in raw_df.columns:
        c_name = str(col).strip()
        role = (
            "Target Outcome"
            if c_name == report.target_column
            else ("Excluded" if c_name in report.excluded_columns else "Feature")
        )
        schema_rows.append(
            {
                "Column Name": c_name,
                "Role": role,
                "Data Type": str(raw_df[col].dtype),
                "Missing Values": int(raw_df[col].isna().sum()),
            }
        )
    st.markdown("#### Column Schema")
    st.dataframe(pd.DataFrame(schema_rows), width="stretch", hide_index=True)

    st.markdown("#### Preview (First 10 Rows, Modeling Columns)")
    st.dataframe(report.dataset_df.head(10), width="stretch", hide_index=True)


def _render_welcome_lock_screen(is_synthetic: bool) -> None:
    """
    Render the phone-lock-screen-inspired Welcome Intro with touch swipe-up,
    mouse drag-up, keyboard access, and a visible Open Dashboard button.
    """
    dataset_pill = (
        '<span class="demo-badge" title="Built-in synthetic demo data is selected (not real student records). Predictions are estimates only.">● Demo data</span>'
        if is_synthetic
        else '<span class="real-badge" title="Custom CSV dataset loaded. Predictions are estimates only.">● Custom CSV loaded</span>'
    )

    st.markdown(
        f"""
        <div class="lock-screen-card" id="lock-screen-card" role="region" aria-label="Welcome Lock Screen">
            <div class="lock-pill">🔒 ML Placement Lock Screen</div>
            <div class="lock-icon-ring">🎓</div>
            <h1 class="lock-title">Student Placement Prediction</h1>
            <p class="lock-subtitle">Explore your placement prediction dashboard</p>
            <div style="margin-bottom: 1rem;">{dataset_pill}</div>
            <div class="lock-chips">
                <span class="lock-chip">Placed / Not Placed</span>
                <span class="lock-chip">Quick Profile</span>
                <span class="lock-chip">Bulk Excel</span>
                <span class="lock-chip">3 ML Models</span>
            </div>
            <div class="swipe-cue">
                <div class="swipe-arrow">↑</div>
                <p class="swipe-text">Swipe up to open dashboard</p>
                <p class="swipe-sub">Touch swipe up, drag upward with mouse, or press Open Dashboard</p>
                <div class="swipe-bar"></div>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    _, btn_col, _ = st.columns([1.2, 1.4, 1.2])
    with btn_col:
        if st.button("Open Dashboard ↑", type="primary", width="stretch", key="unlock_dashboard_btn"):
            st.session_state["dashboard_unlocked"] = True
            st.rerun()

    # Attach touch swipe-up, mouse drag-up, and ArrowUp keyboard listeners via st.iframe (zero deprecation warnings)
    st.iframe(
        """
        <script>
        (function() {
            try {
                const doc = window.parent.document;
                const card = doc.getElementById('lock-screen-card');
                if (!card || card.dataset.swipeBound === '1') return;
                card.dataset.swipeBound = '1';

                let startY = null;
                let currentDelta = 0;
                let unlocked = false;

                const findUnlockButton = () => {
                    const buttons = Array.from(doc.querySelectorAll('button'));
                    return buttons.find((b) => (b.innerText || '').includes('Open Dashboard'));
                };

                const triggerUnlock = () => {
                    if (unlocked) return;
                    unlocked = true;
                    card.style.transition = 'transform 0.38s cubic-bezier(0.22, 1, 0.36, 1), opacity 0.32s ease';
                    card.style.transform = 'translateY(-130px)';
                    card.style.opacity = '0';
                    setTimeout(() => {
                        const btn = findUnlockButton();
                        if (btn) btn.click();
                    }, 320);
                };

                const resetCard = () => {
                    card.style.transition = 'transform 0.28s ease, opacity 0.28s ease';
                    card.style.transform = 'translateY(0px)';
                    card.style.opacity = '1';
                };

                const onStart = (y) => {
                    if (unlocked) return;
                    startY = y;
                    currentDelta = 0;
                    card.style.transition = 'none';
                };

                const onMove = (y) => {
                    if (startY === null || unlocked) return;
                    currentDelta = y - startY;
                    if (currentDelta < 0) {
                        const shift = Math.max(currentDelta * 0.65, -160);
                        const fade = Math.max(0.38, 1 + currentDelta / 260);
                        card.style.transform = 'translateY(' + shift + 'px)';
                        card.style.opacity = String(fade);
                    }
                };

                const onEnd = () => {
                    if (startY === null || unlocked) return;
                    if (currentDelta < -48) {
                        triggerUnlock();
                    } else {
                        resetCard();
                    }
                    startY = null;
                    currentDelta = 0;
                };

                card.addEventListener('touchstart', (e) => {
                    if (e.touches && e.touches.length) onStart(e.touches[0].clientY);
                }, { passive: true });
                card.addEventListener('touchmove', (e) => {
                    if (e.touches && e.touches.length) {
                        onMove(e.touches[0].clientY);
                        if (currentDelta < -8 && e.cancelable) e.preventDefault();
                    }
                }, { passive: false });
                card.addEventListener('touchend', onEnd);

                card.addEventListener('mousedown', (e) => {
                    onStart(e.clientY);
                });
                doc.addEventListener('mousemove', (e) => {
                    if (startY !== null) onMove(e.clientY);
                });
                doc.addEventListener('mouseup', onEnd);

                doc.addEventListener('keydown', (e) => {
                    if (unlocked) return;
                    const tag = (doc.activeElement && doc.activeElement.tagName) || '';
                    if (tag === 'INPUT' || tag === 'TEXTAREA' || tag === 'SELECT') return;
                    if (e.key === 'ArrowUp') {
                        e.preventDefault();
                        triggerUnlock();
                    }
                });
            } catch (err) {
                // Native Open Dashboard button remains available as fallback
            }
        })();
        </script>
        """,
        height=1,
        alt="Lock screen swipe gesture handler",
    )


def main() -> None:
    _configure_page()
    st.session_state.setdefault("dashboard_unlocked", False)

    raw_df, is_synthetic, target_col, load_error = _render_sidebar()

    if not st.session_state["dashboard_unlocked"]:
        _render_welcome_lock_screen(is_synthetic)
        return

    # Sidebar quick return control
    st.sidebar.divider()
    if st.sidebar.button("🔒 Back to Welcome", width="stretch", key="sidebar_back_welcome"):
        st.session_state["dashboard_unlocked"] = False
        st.rerun()

    dataset_badge_html = (
        '<span class="demo-badge" title="Synthetic demo data is active (not real student records). Predictions are model estimates only and do not guarantee placement.">● Demo data</span>'
        if is_synthetic
        else '<span class="real-badge" title="Custom user CSV dataset is active. Predictions are model estimates only and do not guarantee placement.">● Custom CSV loaded</span>'
    )

    hdr_col, back_col = st.columns([4.4, 1.4])
    with hdr_col:
        st.markdown(
            f"""
            <div class="campus-header">
                <div class="header-top-row">
                    <div style="display:flex; align-items:center; gap:0.5rem; flex-wrap:wrap;">
                        <span class="eyebrow">⚡ Placement Analytics & ML</span>
                        {dataset_badge_html}
                    </div>
                    <span class="status-pill">● 3 Models · Estimates Only</span>
                </div>
                <h1>🎓 Student Placement Prediction Using Machine Learning</h1>
                <p>
                    Predict whether a student is likely to be <strong>Placed</strong> or <strong>Not Placed</strong>
                    from academic and skill inputs, inspect training-data improvement plans, test What-If
                    scenarios, or run batch Excel predictions.
                </p>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with back_col:
        st.markdown("<div style='height:0.35rem;'></div>", unsafe_allow_html=True)
        if st.button("← Back to Welcome", width="stretch", key="header_back_welcome"):
            st.session_state["dashboard_unlocked"] = False
            st.rerun()

    if load_error:
        st.error(load_error)
        st.info("See `data/README.md` for expected CSV structure and binary target values like `PlacementStatus`.")
        return

    if raw_df is None:
        st.info("Upload a CSV dataset in the sidebar or select **SYNTHETIC DEMO DATA** to continue.")
        return

    try:
        report = _train_cached_models(raw_df, target_col)
    except DatasetValidationError as exc:
        st.error(f"Incompatible CSV dataset: {exc}")
        st.info(
            "Please check that your CSV includes student feature columns and a binary placement "
            "outcome column (such as `PlacementStatus` with `Placed` / `Not Placed`, `Yes` / `No`, or `1` / `0`)."
        )
        return
    except Exception:
        st.error(
            "Could not process the dataset or train models. Please verify that your CSV is properly "
            "formatted and contains valid feature and target columns."
        )
        return

    dataset_sig = _compute_dataset_signature(raw_df, target_col, is_synthetic)

    tab_predict, tab_quick, tab_bulk, tab_dash, tab_models, tab_data = st.tabs(
        [
            "🎯 Placement Prediction",
            "⚡ Quick Profile",
            "📊 Bulk Excel",
            "📈 Dashboard",
            "⚖️ Model Comparison",
            "🗂️ Dataset Overview",
        ]
    )

    with tab_predict:
        _render_prediction_tab(report, is_synthetic, dataset_sig)
    with tab_quick:
        _render_quick_profile_tab(report, is_synthetic, dataset_sig)
    with tab_bulk:
        _render_bulk_excel_tab(report, is_synthetic, dataset_sig)
    with tab_dash:
        _render_dashboard_tab(report, is_synthetic)
    with tab_models:
        _render_model_comparison_tab(report)
    with tab_data:
        _render_dataset_tab(raw_df, report, is_synthetic)


if __name__ == "__main__":
    main()
