"""Cloud FinOps Intelligence Platform — 10-Page Enterprise Streamlit Dashboard.

T.Y. B.Tech IT (Semester V) Data Analytics Mini Project (IT3107, Unit 4)
Zeal College of Engineering & Research, Pune
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from scipy import stats

PROJECT_ROOT = Path(__file__).resolve().parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.analytics import (
    build_html_executive_report,
    compute_data_quality_score,
    compute_finops_efficiency_score,
    detect_anomalies_and_waste,
    run_what_if_simulation,
)
from src.preprocess import (
    build_single_inference_row,
    clean_and_preprocess,
    lookup_hourly_rate,
    transform_features,
)
from src.recommendations import (
    DOWNSIZE_MAP,
    build_text_summary_report,
    enrich_dataframe_with_recommendations,
    generate_instance_recommendation,
)

DATA_PATH = PROJECT_ROOT / "data" / "cloud_metrics.csv"
MODELS_DIR = PROJECT_ROOT / "models"

STATUS_COLORS = {
    "Underutilized": "#f59e0b",
    "Optimal": "#10b981",
    "Overutilized": "#ef4444",
}

PROVIDER_COLORS = {
    "AWS": "#f97316",
    "Azure": "#0284c7",
    "GCP": "#10b981",
}

SEVERITY_COLORS = {
    "CRITICAL": "#dc2626",
    "WARNING": "#d97706",
    "INFO": "#2563eb",
}

PLOT_TEMPLATE = "plotly_white"

PAGES = [
    "🏠 Executive Dashboard",
    "📂 Data Ingestion & Quality",
    "📊 EDA & Feature Studio",
    "🧪 Statistical Lab",
    "🤖 ML Model Studio",
    "🔮 Live Predictor & Advisor",
    "📦 Batch Fleet Scoring",
    "💸 What-If & ROI Simulator",
    "🚨 Anomaly & Waste Monitor",
    "📥 Executive Reports & Audit",
]

st.set_page_config(
    page_title="Cloud FinOps Intelligence Platform",
    page_icon="☁️",
    layout="wide",
    initial_sidebar_state="expanded",
)

# =============================================================================
# ENTERPRISE DESIGN SYSTEM (CSS)
# =============================================================================
st.markdown(
    """
    <style>
    /* Global canvas adapts to Streamlit Light/Dark theme */
    .block-container {
        padding-top: 1.35rem;
        padding-bottom: 2.8rem;
        max-width: 1440px;
    }

    /* Dark Navy Executive Sidebar */
    [data-testid="stSidebar"] {
        background: linear-gradient(180deg, #0b1120 0%, #0f172a 55%, #172554 100%);
        border-right: 1px solid rgba(148, 163, 184, 0.16);
    }
    [data-testid="stSidebar"] * {
        color: #e2e8f0;
    }
    [data-testid="stSidebar"] hr {
        border-color: rgba(148, 163, 184, 0.22);
    }
    [data-testid="stSidebar"] .stRadio label {
        padding: 0.28rem 0.45rem;
        border-radius: 8px;
        transition: background 0.15s ease;
        font-size: 0.9rem;
    }
    [data-testid="stSidebar"] .stRadio label:hover {
        background: rgba(59, 130, 246, 0.18);
    }
    [data-testid="stSidebar"] [data-baseweb="select"] > div {
        background-color: rgba(15, 23, 42, 0.72) !important;
        border-color: rgba(148, 163, 184, 0.35) !important;
    }
    [data-testid="stSidebar"] [data-testid="stFileUploader"] section {
        background-color: rgba(15, 23, 42, 0.55);
        border: 1px dashed rgba(148, 163, 184, 0.4);
    }
    .sb-brand {
        background: rgba(255, 255, 255, 0.06);
        border: 1px solid rgba(148, 163, 184, 0.18);
        border-radius: 12px;
        padding: 0.85rem 0.95rem;
        margin-bottom: 0.4rem;
    }
    .sb-brand-title {
        font-size: 1.15rem;
        font-weight: 800;
        color: #ffffff !important;
        letter-spacing: -0.01em;
    }
    .sb-brand-sub {
        font-size: 0.74rem;
        color: #93c5fd !important;
        margin-top: 2px;
    }
    .sb-status-dot {
        display: inline-block;
        width: 8px;
        height: 8px;
        border-radius: 50%;
        background: #10b981;
        margin-right: 6px;
        box-shadow: 0 0 8px rgba(16, 185, 129, 0.8);
    }

    /* Hero Banner */
    .hero-banner {
        background: linear-gradient(125deg, #0b1120 0%, #1e3a8a 58%, #0284c7 100%);
        color: #f8fafc;
        padding: 1.65rem 2rem;
        border-radius: 16px;
        margin-bottom: 1.25rem;
        box-shadow: 0 12px 30px rgba(15, 23, 42, 0.16);
        border: 1px solid rgba(255, 255, 255, 0.08);
    }
    .hero-banner h1 {
        color: #ffffff;
        font-size: 1.9rem;
        margin: 0.15rem 0 0.35rem 0;
        font-weight: 800;
        letter-spacing: -0.02em;
    }
    .hero-banner p {
        color: #e2e8f0;
        font-size: 0.95rem;
        margin: 0;
        max-width: 900px;
    }
    .hero-meta {
        margin-top: 0.85rem;
        display: flex;
        gap: 0.65rem;
        flex-wrap: wrap;
    }
    .hero-chip {
        background: rgba(255, 255, 255, 0.14);
        border: 1px solid rgba(255, 255, 255, 0.22);
        color: #f8fafc;
        font-size: 0.74rem;
        font-weight: 600;
        padding: 0.24rem 0.7rem;
        border-radius: 999px;
    }

    /* Section Header Bar (theme-aware) */
    .page-header {
        background: var(--secondary-background-color);
        border: 1px solid rgba(148, 163, 184, 0.28);
        border-left: 5px solid #2563eb;
        border-radius: 12px;
        padding: 1rem 1.3rem;
        margin-bottom: 1.15rem;
        box-shadow: 0 2px 8px rgba(15, 23, 42, 0.08);
    }
    .page-header h2 {
        margin: 0;
        font-size: 1.4rem;
        font-weight: 700;
        color: var(--text-color);
    }
    .page-header p {
        margin: 0.2rem 0 0 0;
        font-size: 0.89rem;
        color: var(--text-color);
        opacity: 0.78;
    }

    /* KPI Cards (theme-aware) */
    .kpi-card {
        background: var(--secondary-background-color);
        border: 1px solid rgba(148, 163, 184, 0.28);
        border-top: 4px solid #2563eb;
        border-radius: 13px;
        padding: 1rem 1.12rem;
        box-shadow: 0 3px 12px rgba(15, 23, 42, 0.08);
        height: 100%;
    }
    .kpi-card.amber { border-top-color: #f59e0b; }
    .kpi-card.emerald { border-top-color: #10b981; }
    .kpi-card.rose { border-top-color: #ef4444; }
    .kpi-card.indigo { border-top-color: #4f46e5; }
    .kpi-card.cyan { border-top-color: #0284c7; }
    .kpi-label {
        font-size: 0.74rem;
        font-weight: 700;
        color: var(--text-color);
        opacity: 0.72;
        text-transform: uppercase;
        letter-spacing: 0.05em;
        margin-bottom: 0.28rem;
    }
    .kpi-value {
        font-size: 1.55rem;
        font-weight: 800;
        color: var(--text-color);
        line-height: 1.2;
        letter-spacing: -0.02em;
    }
    .kpi-sub {
        font-size: 0.78rem;
        color: var(--text-color);
        opacity: 0.72;
        margin-top: 0.28rem;
    }

    /* Status Pills & Recommendation Boxes (theme-aware) */
    .status-pill {
        display: inline-block;
        padding: 0.34rem 0.95rem;
        border-radius: 999px;
        font-size: 0.92rem;
        font-weight: 700;
        letter-spacing: 0.02em;
    }
    .pill-under { background: #fef3c7; color: #92400e; border: 1px solid #f59e0b; }
    .pill-opt   { background: #d1fae5; color: #065f46; border: 1px solid #10b981; }
    .pill-over  { background: #fee2e2; color: #991b1b; border: 1px solid #ef4444; }
    .rec-box {
        background: var(--secondary-background-color);
        border: 1px solid rgba(148, 163, 184, 0.32);
        border-left: 5px solid #2563eb;
        border-radius: 11px;
        padding: 1rem 1.2rem;
        margin-top: 0.75rem;
        color: var(--text-color);
        box-shadow: 0 2px 8px rgba(15, 23, 42, 0.08);
    }
    .stat-card {
        background: var(--secondary-background-color);
        border: 1px solid rgba(148, 163, 184, 0.28);
        border-left: 4px solid #0284c7;
        border-radius: 10px;
        padding: 0.9rem 1.1rem;
        margin-bottom: 0.65rem;
        color: var(--text-color);
        box-shadow: 0 2px 6px rgba(15, 23, 42, 0.06);
    }
    .stat-card.sig { border-left-color: #10b981; }
    .stage-card {
        background: var(--secondary-background-color);
        border: 1px solid rgba(148, 163, 184, 0.28);
        border-radius: 10px;
        padding: 0.75rem 0.95rem;
        margin-bottom: 0.55rem;
        font-size: 0.87rem;
        color: var(--text-color);
    }

    /* Crisp white bordered card around every Plotly chart (high-contrast in Light & Dark mode) */
    [data-testid="stPlotlyChart"] {
        background-color: #ffffff !important;
        border: 2px solid #94a3b8 !important;
        border-radius: 12px !important;
        padding: 16px 14px 12px 14px !important;
        box-shadow: 0 2px 8px rgba(15, 23, 42, 0.08) !important;
        margin-bottom: 18px !important;
        overflow: visible !important;
    }
    [data-testid="stPlotlyChart"] .xtick text,
    [data-testid="stPlotlyChart"] .ytick text,
    [data-testid="stPlotlyChart"] .cbtick text,
    [data-testid="stPlotlyChart"] .angularaxistick text,
    [data-testid="stPlotlyChart"] .radialaxistick text {
        fill: #0f172a !important;
    }
    [data-testid="stPlotlyChart"] .xtitle,
    [data-testid="stPlotlyChart"] .ytitle,
    [data-testid="stPlotlyChart"] .gtitle,
    [data-testid="stPlotlyChart"] .legendtext,
    [data-testid="stPlotlyChart"] .legendtitletext,
    [data-testid="stPlotlyChart"] .cbtitle {
        fill: #0f172a !important;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


# =============================================================================
# CACHED LOADERS & HELPERS
# =============================================================================
@st.cache_data(show_spinner=False)
def load_default_raw_data() -> pd.DataFrame:
    return pd.read_csv(DATA_PATH)


@st.cache_data(show_spinner=False)
def process_dataset(raw_df: pd.DataFrame, iqr_factor: float = 1.5):
    clean_df, report = clean_and_preprocess(raw_df, iqr_factor=iqr_factor)
    analyzed_df = enrich_dataframe_with_recommendations(clean_df)
    return analyzed_df, report


@st.cache_resource(show_spinner=False)
def load_model_bundle() -> dict[str, Any]:
    required_files = [
        "best_model.pkl",
        "best_cost_model.pkl",
        "preprocessor.pkl",
        "label_encoder.pkl",
        "metrics.json",
    ]
    missing = [f for f in required_files if not (MODELS_DIR / f).exists()]
    if missing:
        raise FileNotFoundError(
            f"Missing trained model artifacts: {', '.join(missing)}. Run `python3 src/train_model.py` first."
        )

    def _read_artifacts() -> dict[str, Any]:
        clf_model = joblib.load(MODELS_DIR / "best_model.pkl")
        reg_model = joblib.load(MODELS_DIR / "best_cost_model.pkl")
        preprocessor = joblib.load(MODELS_DIR / "preprocessor.pkl")
        label_encoder = joblib.load(MODELS_DIR / "label_encoder.pkl")
        with open(MODELS_DIR / "metrics.json", "r", encoding="utf-8") as f:
            metrics = json.load(f)
        return {
            "clf_model": clf_model,
            "reg_model": reg_model,
            "preprocessor": preprocessor,
            "label_encoder": label_encoder,
            "metrics": metrics,
        }

    try:
        return _read_artifacts()
    except (TypeError, ValueError, AttributeError) as err:
        print(
            f"Model artifact compatibility error ({type(err).__name__}: {err}). "
            "Regenerating model files for the current environment..."
        )
        from src.train_model import train_and_evaluate

        train_and_evaluate(regenerate_data=False)
        return _read_artifacts()


def render_page_header(title: str, subtitle: str) -> None:
    st.markdown(
        f'<div class="page-header"><h2>{title}</h2><p>{subtitle}</p></div>',
        unsafe_allow_html=True,
    )


def render_kpi_card(label: str, value: str, sub: str = "", accent: str = "") -> None:
    cls = f"kpi-card {accent}".strip()
    st.markdown(
        f"""
        <div class="{cls}">
            <div class="kpi-label">{label}</div>
            <div class="kpi-value">{value}</div>
            <div class="kpi-sub">{sub}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def style_and_label_chart(
    fig: go.Figure,
    title: str | None = None,
    x_title: str | None = None,
    y_title: str | None = None,
    height: int | None = None,
    margin: dict[str, int] | None = None,
) -> go.Figure:
    """Enforce white-card styling, explicit titles/labels, automargin, and sharp dark text."""
    chart_margin = margin if margin is not None else dict(l=60, r=55, t=70, b=60)

    resolved_title = title
    if resolved_title is None and fig.layout.title and fig.layout.title.text:
        resolved_title = str(fig.layout.title.text)

    layout_kwargs: dict[str, Any] = dict(
        template="plotly_white",
        paper_bgcolor="#ffffff",
        plot_bgcolor="#ffffff",
        font=dict(color="#0f172a", size=12, family="sans-serif"),
        legend=dict(
            font=dict(color="#0f172a", size=12),
            title_font=dict(color="#0f172a", size=12),
            bgcolor="rgba(255,255,255,0.95)",
            bordercolor="#cbd5e1",
            borderwidth=1,
        ),
        coloraxis_colorbar=dict(
            title_font=dict(color="#0f172a", size=12),
            tickfont=dict(color="#0f172a", size=11),
        ),
        margin=chart_margin,
    )
    if resolved_title:
        layout_kwargs["title"] = dict(
            text=resolved_title,
            y=0.95,
            x=0.02,
            xanchor="left",
            yanchor="top",
            font=dict(color="#0f172a", size=15),
        )
    if height is not None:
        layout_kwargs["height"] = height
    fig.update_layout(**layout_kwargs)

    xaxis_kwargs: dict[str, Any] = dict(
        automargin=True,
        showline=True,
        linecolor="#334155",
        linewidth=1.5,
        title_font=dict(color="#0f172a", size=13),
        tickfont=dict(color="#0f172a", size=12),
        gridcolor="rgba(100,116,139,0.22)",
    )
    yaxis_kwargs: dict[str, Any] = dict(
        automargin=True,
        showline=True,
        linecolor="#334155",
        linewidth=1.5,
        title_font=dict(color="#0f172a", size=13),
        tickfont=dict(color="#0f172a", size=12),
        gridcolor="rgba(100,116,139,0.22)",
    )
    if x_title is not None:
        xaxis_kwargs["title_text"] = x_title
    if y_title is not None:
        yaxis_kwargs["title_text"] = y_title

    fig.update_xaxes(**xaxis_kwargs)
    fig.update_yaxes(**yaxis_kwargs)

    # Ensure bar value labels are visible outside the bars and never clipped
    fig.update_traces(
        textposition="outside",
        cliponaxis=False,
        textfont=dict(color="#0f172a", size=11),
        selector=lambda t: t.type == "bar" and (getattr(t, "text", None) is not None or getattr(t, "texttemplate", None) is not None),
    )
    # Keep pie/donut labels horizontal, sharp, and dark
    fig.update_traces(
        textinfo="label+percent",
        textfont=dict(color="#0f172a", size=12),
        insidetextorientation="horizontal",
        selector=lambda t: t.type == "pie",
    )
    if fig.layout.annotations:
        fig.update_annotations(font=dict(color="#0f172a"))
    return fig


def style_plotly_block(
    fig: go.Figure,
    height: int | None = None,
    margin: dict[str, int] | None = None,
) -> go.Figure:
    return style_and_label_chart(fig, height=height, margin=margin)


def style_fig(
    fig: go.Figure,
    height: int = 360,
    margin: dict[str, int] | None = None,
) -> go.Figure:
    return style_and_label_chart(fig, height=height, margin=margin)


def compute_vm_monthly_summary(df: pd.DataFrame) -> pd.DataFrame:
    return (
        df.groupby(
            ["instance_id", "provider", "region", "instance_type", "workload_type"],
            as_index=False,
        )
        .agg(
            records=("timestamp", "count"),
            avg_cpu=("cpu_usage_pct", "mean"),
            avg_mem=("memory_usage_pct", "mean"),
            avg_uptime=("uptime_hours", "mean"),
            avg_hourly_cost=("hourly_cost_usd", "mean"),
            monthly_cost=("monthly_cost_est_usd", "mean"),
            monthly_savings=("estimated_monthly_savings_usd", "mean"),
            dominant_status=("status", lambda s: s.mode().iloc[0] if not s.empty else "Optimal"),
            top_action=("recommendation_action", lambda s: s.mode().iloc[0] if not s.empty else "Monitor"),
            priority=("optimization_priority", lambda s: s.mode().iloc[0] if not s.empty else "Low"),
        )
        .sort_values("monthly_savings", ascending=False)
        .reset_index(drop=True)
    )


def run_live_hypothesis_test(
    df: pd.DataFrame,
    test_type: str,
    metric_col: str,
    group_col: str,
    alpha: float = 0.05,
    metric_col_b: str | None = None,
) -> dict[str, Any] | None:
    if test_type in {"Pearson Correlation Test", "Spearman Rank Correlation"}:
        if not metric_col_b or metric_col_b == metric_col:
            return None
        sub = df[[metric_col, metric_col_b]].dropna()
        if len(sub) < 5:
            return None
        if test_type == "Pearson Correlation Test":
            stat_val, p_val = stats.pearsonr(sub[metric_col], sub[metric_col_b])
            stat_label = "Pearson r"
        else:
            stat_val, p_val = stats.spearmanr(sub[metric_col], sub[metric_col_b])
            stat_label = "Spearman ρ"
        sig = bool(p_val < alpha)
        return {
            "test_name": test_type,
            "stat_label": stat_label,
            "statistic": float(stat_val),
            "p_value": float(p_val),
            "significant": sig,
            "group_stats": pd.DataFrame(),
            "interpretation": (
                f"With {stat_label} = **{stat_val:.4f}** and p = `{p_val:.3e}` (< {alpha}), there is a "
                f"**statistically significant** {'positive' if stat_val > 0 else 'negative'} relationship "
                f"between `{metric_col}` and `{metric_col_b}`."
                if sig
                else f"With p = `{p_val:.4f}` (>= {alpha}), we fail to reject H₀ — no significant correlation detected."
            ),
        }

    grouped = [
        (str(name), grp[metric_col].dropna().to_numpy(dtype=float))
        for name, grp in df.groupby(group_col)
    ]
    non_empty = [(lbl, g) for lbl, g in grouped if len(g) >= 2]
    if len(non_empty) < 2:
        return None

    rows = []
    for lbl, g in non_empty:
        mean = float(np.mean(g))
        se = float(stats.sem(g)) if len(g) > 1 else 0.0
        rows.append(
            {
                "Group": lbl,
                "N": len(g),
                "Mean": round(mean, 4),
                "Median": round(float(np.median(g)), 4),
                "Std Dev": round(float(np.std(g, ddof=1)), 4),
                "CI95": round(1.96 * se, 4),
            }
        )
    group_stats_df = pd.DataFrame(rows).sort_values("Mean", ascending=False).reset_index(drop=True)

    if test_type == "One-Way ANOVA":
        f_stat, p_val = stats.f_oneway(*[g for _, g in non_empty])
        sig = bool(p_val < alpha)
        return {
            "test_name": "One-Way ANOVA",
            "stat_label": "F-statistic",
            "statistic": float(f_stat),
            "p_value": float(p_val),
            "significant": sig,
            "group_stats": group_stats_df,
            "interpretation": (
                f"With p = `{p_val:.3e}` (< {alpha}), **reject H₀**. Mean `{metric_col}` differs significantly across `{group_col}` groups."
                if sig
                else f"With p = `{p_val:.4f}` (>= {alpha}), **fail to reject H₀**. Differences in `{metric_col}` across `{group_col}` are not statistically significant."
            ),
        }
    if test_type == "Kruskal-Wallis (Non-Parametric)":
        h_stat, p_val = stats.kruskal(*[g for _, g in non_empty])
        sig = bool(p_val < alpha)
        return {
            "test_name": "Kruskal-Wallis H-Test",
            "stat_label": "H-statistic",
            "statistic": float(h_stat),
            "p_value": float(p_val),
            "significant": sig,
            "group_stats": group_stats_df,
            "interpretation": (
                f"With p = `{p_val:.3e}` (< {alpha}), **reject H₀**. Distributions of `{metric_col}` differ significantly across `{group_col}` (non-parametric)."
                if sig
                else f"With p = `{p_val:.4f}` (>= {alpha}), **fail to reject H₀**."
            ),
        }

    # Welch's t-test (first two groups)
    (lbl_a, g_a), (lbl_b, g_b) = non_empty[0], non_empty[1]
    t_stat, p_val = stats.ttest_ind(g_a, g_b, equal_var=False)
    sig = bool(p_val < alpha)
    return {
        "test_name": f"Welch's t-Test ({lbl_a} vs {lbl_b})",
        "stat_label": "t-statistic",
        "statistic": float(t_stat),
        "p_value": float(p_val),
        "significant": sig,
        "group_stats": group_stats_df.head(2),
        "interpretation": (
            f"With p = `{p_val:.3e}` (< {alpha}), **reject H₀**. Mean `{metric_col}` differs significantly between **{lbl_a}** ({np.mean(g_a):.3f}) and **{lbl_b}** ({np.mean(g_b):.3f})."
            if sig
            else f"With p = `{p_val:.4f}` (>= {alpha}), **fail to reject H₀** between **{lbl_a}** and **{lbl_b}**."
        ),
    }


# =============================================================================
# LOAD ARTIFACTS & SIDEBAR
# =============================================================================
try:
    bundle = load_model_bundle()
except FileNotFoundError as exc:
    st.error(str(exc))
    st.code("python3 src/train_model.py", language="bash")
    st.stop()

metrics_data = bundle["metrics"]
clf_model = bundle["clf_model"]
reg_model = bundle["reg_model"]
preprocessor = bundle["preprocessor"]
label_encoder = bundle["label_encoder"]

with st.sidebar:
    st.markdown(
        """
        <div class="sb-brand">
            <div class="sb-brand-title">☁️ Cloud FinOps AI</div>
            <div class="sb-brand-sub"><span class="sb-status-dot"></span>Models Online • v2.0 Enterprise</div>
            <div style="font-size:0.7rem;color:#cbd5e1;margin-top:4px;">IT3107 • Unit 4 • ZCOER, Pune</div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    page = st.radio("WORKSPACE NAVIGATION", PAGES, index=0, key="nav_page")

    st.divider()
    st.markdown("#### 📂 Data Source")
    uploaded_file = st.file_uploader(
        "Upload custom telemetry CSV",
        type=["csv"],
        help="Optional. Missing or aliased columns are auto-handled.",
    )
    iqr_factor = st.slider("IQR Outlier Fence", 1.0, 3.0, 1.5, 0.25)

data_source_label = "Default Dataset (data/cloud_metrics.csv)"
if uploaded_file is not None:
    try:
        raw_df = pd.read_csv(uploaded_file)
        if raw_df.empty:
            st.warning("Uploaded CSV is empty. Reverting to default dataset.")
            raw_df = load_default_raw_data()
        else:
            data_source_label = f"Uploaded CSV ({uploaded_file.name})"
    except Exception as err:
        st.error(f"Could not read CSV: {err}. Falling back to default dataset.")
        raw_df = load_default_raw_data()
else:
    if not DATA_PATH.exists():
        st.error("Default dataset not found. Run `python3 src/train_model.py`.")
        st.stop()
    raw_df = load_default_raw_data()

analyzed_df, cleaning_report = process_dataset(raw_df, iqr_factor=iqr_factor)

with st.sidebar:
    st.divider()
    st.markdown("#### 🔎 Fleet Filters")
    all_providers = sorted(analyzed_df["provider"].dropna().unique().tolist())
    sel_providers = st.multiselect("Cloud Provider", all_providers, default=all_providers)
    all_workloads = sorted(analyzed_df["workload_type"].dropna().unique().tolist())
    sel_workloads = st.multiselect("Workload Type", all_workloads, default=all_workloads)
    st.caption(f"Active: {data_source_label}")

filtered_df = analyzed_df[
    analyzed_df["provider"].isin(sel_providers)
    & analyzed_df["workload_type"].isin(sel_workloads)
].copy()

if filtered_df.empty:
    st.warning("No records match your sidebar filters. Select at least one Provider and Workload Type.")
    st.stop()

vm_summary_df = compute_vm_monthly_summary(filtered_df)
efficiency = compute_finops_efficiency_score(filtered_df)


# =============================================================================
# PAGE 1: EXECUTIVE DASHBOARD
# =============================================================================
if page == "🏠 Executive Dashboard":
    st.markdown(
        f"""
        <div class="hero-banner">
            <div class="hero-chip" style="display:inline-block;margin-bottom:0.45rem;">T.Y. B.TECH IT • SEMESTER V • IT3107 MINI PROJECT</div>
            <h1>Cloud Resource Utilization &amp; Cost Optimization Platform</h1>
            <p>Enterprise Multi-Cloud FinOps intelligence across AWS, Azure &amp; GCP — unifying automated telemetry cleaning, statistical hypothesis testing, dual ML models, anomaly monitoring, ROI simulation, and right-sizing governance.</p>
            <div class="hero-meta">
                <span class="hero-chip">Classifier: {metrics_data['best_classification_model']} (F1 {metrics_data['classification_models'][metrics_data['best_classification_model']]['test_metrics']['f1_weighted']:.3f})</span>
                <span class="hero-chip">Cost Model: {metrics_data['best_regression_model']} (R² {metrics_data['regression_models'][metrics_data['best_regression_model']]['test_metrics']['r2']:.3f})</span>
                <span class="hero-chip">Fleet Health: {efficiency['score']}/100 ({efficiency['grade']})</span>
                <span class="hero-chip">Records: {len(filtered_df):,}</span>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    total_monthly_cost = float(vm_summary_df["monthly_cost"].sum())
    total_monthly_savings = float(vm_summary_df["monthly_savings"].sum())
    savings_pct = (total_monthly_savings / total_monthly_cost * 100.0) if total_monthly_cost > 0 else 0.0
    avg_cpu = float(filtered_df["cpu_usage_pct"].mean())
    avg_mem = float(filtered_df["memory_usage_pct"].mean())
    idle_count = int((vm_summary_df["dominant_status"] == "Underutilized").sum())
    over_count = int((vm_summary_df["dominant_status"] == "Overutilized").sum())

    k1, k2, k3, k4, k5, k6 = st.columns(6)
    with k1:
        render_kpi_card("Monthly Spend", f"${total_monthly_cost:,.0f}", f"${total_monthly_cost*12:,.0f} annualized", "indigo")
    with k2:
        render_kpi_card("Est. Savings / Mo", f"${total_monthly_savings:,.0f}", f"{savings_pct:.1f}% reduction", "emerald")
    with k3:
        render_kpi_card("FinOps Score", f"{efficiency['score']}", f"Grade: {efficiency['grade']}", "cyan")
    with k4:
        render_kpi_card("Avg CPU Usage", f"{avg_cpu:.1f}%", f"{len(vm_summary_df)} active VMs", "")
    with k5:
        render_kpi_card("Avg Memory", f"{avg_mem:.1f}%", f"{len(filtered_df):,} records", "")
    with k6:
        render_kpi_card("Alerts (Idle / Hot)", f"{idle_count} / {over_count}", "Under / Overutilized VMs", "amber")

    st.markdown("### ")
    c1, c2, c3 = st.columns([1.25, 0.95, 0.85])
    with c1:
        prov_agg = (
            vm_summary_df.groupby("provider", as_index=False)[["monthly_cost", "monthly_savings"]]
            .sum()
            .melt(id_vars="provider", var_name="Metric", value_name="USD")
        )
        prov_agg["Metric"] = prov_agg["Metric"].map(
            {"monthly_cost": "Current Cost / Mo", "monthly_savings": "Potential Savings / Mo"}
        )
        fig_prov = px.bar(
            prov_agg,
            x="provider",
            y="USD",
            color="Metric",
            barmode="group",
            color_discrete_map={"Current Cost / Mo": "#1e3a8a", "Potential Savings / Mo": "#10b981"},
            title="Monthly Spend vs. Savings by Provider",
            text_auto=".2s",
        )
        st.plotly_chart(style_and_label_chart(fig_prov, x_title="Cloud Provider", y_title="Monthly Amount (USD)", height=340), use_container_width=True, theme=None, config={"displayModeBar": False})

    with c2:
        status_dist = (
            filtered_df["status"]
            .value_counts()
            .reindex(["Underutilized", "Optimal", "Overutilized"], fill_value=0)
            .reset_index()
        )
        status_dist.columns = ["Status", "Count"]
        fig_pie = px.pie(
            status_dist,
            names="Status",
            values="Count",
            hole=0.58,
            color="Status",
            color_discrete_map=STATUS_COLORS,
            title="Fleet Status Distribution",
        )
        st.plotly_chart(style_and_label_chart(fig_pie, height=340), use_container_width=True, theme=None, config={"displayModeBar": False})

    with c3:
        fig_gauge = go.Figure(
            go.Indicator(
                mode="gauge+number",
                value=efficiency["score"],
                domain=dict(x=[0.08, 0.92], y=[0.08, 0.82]),
                title={"text": "FinOps Efficiency Score", "font": {"size": 15, "color": "#0f172a"}},
                number={"font": {"size": 34, "color": "#0f172a"}},
                gauge={
                    "axis": {
                        "range": [0, 100],
                        "tickvals": [0, 25, 50, 75, 100],
                        "ticktext": ["0", "25", "50", "75", "100"],
                        "tickcolor": "#0f172a",
                        "tickfont": {"color": "#0f172a", "size": 12},
                    },
                    "bar": {"color": "#1e3a8a"},
                    "steps": [
                        {"range": [0, 45], "color": "#fee2e2"},
                        {"range": [45, 72], "color": "#fef3c7"},
                        {"range": [72, 100], "color": "#d1fae5"},
                    ],
                    "threshold": {"line": {"color": "#059669", "width": 3}, "thickness": 0.75, "value": 85},
                },
            )
        )
        st.plotly_chart(
            style_and_label_chart(fig_gauge, height=340, margin=dict(l=55, r=65, t=65, b=30)),
            use_container_width=True,
            theme=None,
            config={"displayModeBar": False},
        )

    r_l, r_r = st.columns([1.4, 1.0])
    with r_l:
        daily = (
            filtered_df.set_index("timestamp")
            .resample("D")
            .agg(cost=("total_cost_usd", "sum"), cpu=("cpu_usage_pct", "mean"))
            .reset_index()
        )
        fig_trend = px.area(
            daily,
            x="timestamp",
            y="cost",
            title="Daily Cloud Spend Trajectory (USD)",
            color_discrete_sequence=["#0284c7"],
        )
        st.plotly_chart(style_and_label_chart(fig_trend, x_title="Date", y_title="Daily Spend (USD)", height=290), use_container_width=True, theme=None, config={"displayModeBar": False})

    with r_r:
        prio_agg = (
            vm_summary_df.groupby("priority", as_index=False)["monthly_savings"]
            .sum()
            .sort_values("monthly_savings", ascending=False)
        )
        fig_prio = px.bar(
            prio_agg,
            x="priority",
            y="monthly_savings",
            color="priority",
            color_discrete_map={"High": "#ef4444", "Medium": "#f59e0b", "Low": "#10b981"},
            title="Savings Opportunity by Action Priority ($/mo)",
            text_auto=".2s",
        )
        fig_prio.update_layout(showlegend=False)
        st.plotly_chart(style_and_label_chart(fig_prio, x_title="Optimization Priority", y_title="Potential Savings (USD/mo)", height=290), use_container_width=True, theme=None, config={"displayModeBar": False})

    st.markdown("#### Priority Cost Optimization Queue (Top 10 Instances)")
    top_opps = vm_summary_df.head(10)[
        [
            "instance_id",
            "provider",
            "region",
            "instance_type",
            "workload_type",
            "dominant_status",
            "avg_cpu",
            "avg_mem",
            "monthly_cost",
            "monthly_savings",
            "top_action",
            "priority",
        ]
    ].copy()
    top_opps.columns = [
        "Instance ID",
        "Provider",
        "Region",
        "Type",
        "Workload",
        "Status",
        "CPU %",
        "Mem %",
        "Cost/Mo",
        "Savings/Mo",
        "Recommended Action",
        "Priority",
    ]
    st.dataframe(
        top_opps.style.format({"CPU %": "{:.1f}", "Mem %": "{:.1f}", "Cost/Mo": "${:,.2f}", "Savings/Mo": "${:,.2f}"}),
        width="stretch",
        hide_index=True,
    )

    with st.expander("View Complete 11-Stage Data Analytics Workflow Roadmap"):
        stages = [
            ("1. Problem Identification", "Quantify cloud waste, idle VMs, and SLA throttling across AWS/Azure/GCP."),
            ("2. Dataset Collection", "5,400+ realistic multi-cloud telemetry rows with noise, duplicates & outliers."),
            ("3. Data Cleaning & Preprocessing", "Deduplication, group-aware imputation, IQR winsorization, encoding & scaling."),
            ("4. Exploratory Data Analysis", "Distributions, box/violin plots, treemap, sunburst & hourly heatmaps."),
            ("5. Statistical Analysis", "One-Way ANOVA, Welch's t-test, Kruskal-Wallis & correlation significance tests."),
            ("6. Feature Engineering", "Utilization-to-cost ratio, idle waste flag, rolling averages & peak-hour flags."),
            ("7. Model Selection & Training", "4 classifiers & 3 leak-free regressors (auto-adds XGBoost if installed)."),
            ("8. Evaluation & Optimization", "Stratified CV, RandomizedSearchCV tuning, Radar chart, CM & residuals."),
            ("9. Interactive UI Dashboard", "10-page enterprise Streamlit FinOps platform with ROI & anomaly monitors."),
            ("10. Model Integration & Testing", "Joblib models powering real-time predictor & batch fleet scoring."),
            ("11. Actionable Recommendations", "Right-sizing, auto-shutdown, RI/CUD plans & HTML/CSV/TXT reports."),
        ]
        sc = st.columns(2)
        for idx, (t, d) in enumerate(stages):
            with sc[idx % 2]:
                st.markdown(f'<div class="stage-card"><strong>{t}</strong><br/>{d}</div>', unsafe_allow_html=True)


# =============================================================================
# PAGE 2: DATA INGESTION & QUALITY
# =============================================================================
elif page == "📂 Data Ingestion & Quality":
    render_page_header(
        "📂 Data Ingestion, Profiling & Quality Audit",
        "Upload custom cloud telemetry CSVs or audit the bundled dataset before & after cleaning, imputation, and IQR outlier capping.",
    )

    dq = compute_data_quality_score(raw_df, cleaning_report)
    if cleaning_report.warnings:
        for w in cleaning_report.warnings:
            st.warning(w)
    if cleaning_report.derived_status_created:
        st.info("Uploaded CSV lacked a `status` column — labels were auto-derived from utilization thresholds.")

    c1, c2, c3, c4, c5 = st.columns(5)
    with c1:
        render_kpi_card("Data Quality Score", f"{dq['overall']}%", f"Completeness {dq['completeness']}%", "emerald")
    with c2:
        render_kpi_card("Raw Rows × Cols", f"{cleaning_report.raw_rows:,}", f"{cleaning_report.raw_cols} columns", "")
    with c3:
        render_kpi_card("Duplicates Dropped", f"{cleaning_report.duplicates_removed:,}", f"Uniqueness {dq['uniqueness']}%", "amber")
    with c4:
        render_kpi_card("Missing Imputed", f"{cleaning_report.missing_before:,}", f"{cleaning_report.missing_after} remaining", "indigo")
    with c5:
        render_kpi_card("Outliers Capped", f"{cleaning_report.total_outliers_capped:,}", f"IQR × {iqr_factor}", "rose")

    al, ar = st.columns(2)
    with al:
        if cleaning_report.imputed_columns:
            imp_df = pd.DataFrame(
                [{"Column": k, "Imputed": v} for k, v in cleaning_report.imputed_columns.items()]
            ).sort_values("Imputed", ascending=False)
            fig_imp = px.bar(imp_df, x="Column", y="Imputed", title="Missing Values Imputed per Column", color_discrete_sequence=["#0284c7"], text_auto=True)
            st.plotly_chart(style_and_label_chart(fig_imp, x_title="Column", y_title="Missing Values Imputed", height=300), use_container_width=True, theme=None, config={"displayModeBar": False})
        else:
            st.success("Zero missing values detected in the raw dataset!")

    with ar:
        out_df = pd.DataFrame(
            [{"Column": k, "Outliers Capped": v} for k, v in cleaning_report.outliers_capped_by_col.items()]
        ).sort_values("Outliers Capped", ascending=False)
        fig_out = px.bar(out_df, x="Column", y="Outliers Capped", title=f"Outliers Winsorized (IQR × {iqr_factor})", color_discrete_sequence=["#f59e0b"], text_auto=True)
        st.plotly_chart(style_and_label_chart(fig_out, x_title="Column", y_title="Outliers Winsorized", height=300), use_container_width=True, theme=None, config={"displayModeBar": False})

    # Before vs After outlier visualization
    st.markdown("#### Before vs. After Outlier Capping Inspector")
    ov_col = st.selectbox("Inspect Column", ["total_cost_usd", "disk_io_mbps", "network_out_mbps", "network_in_mbps", "hourly_cost_usd"])
    if ov_col in raw_df.columns:
        raw_series = pd.to_numeric(raw_df[ov_col], errors="coerce").dropna()
        clean_series = analyzed_df[ov_col].dropna()
        comp_df = pd.concat(
            [
                pd.DataFrame({"Stage": "Raw (Before Cleaning)", "Value": raw_series}),
                pd.DataFrame({"Stage": "Cleaned (IQR Capped)", "Value": clean_series}),
            ],
            ignore_index=True,
        )
        fig_comp = px.box(
            comp_df,
            x="Stage",
            y="Value",
            color="Stage",
            color_discrete_map={"Raw (Before Cleaning)": "#ef4444", "Cleaned (IQR Capped)": "#10b981"},
            title=f"Distribution Comparison: {ov_col} (Before vs. After Winsorization)",
        )
        fig_comp.update_layout(showlegend=False)
        st.plotly_chart(style_and_label_chart(fig_comp, x_title="Cleaning Stage", y_title=ov_col, height=320), use_container_width=True, theme=None, config={"displayModeBar": False})

    t_clean, t_raw, t_prof, t_tpl = st.tabs(["Cleaned Data", "Raw Data", "Column Profiler", "Upload Template"])
    with t_clean:
        search_txt = st.text_input("Search by Instance ID, Region, or Instance Type", "")
        view_df = filtered_df
        if search_txt.strip():
            q = search_txt.strip().lower()
            mask = (
                view_df["instance_id"].astype(str).str.lower().str.contains(q)
                | view_df["region"].astype(str).str.lower().str.contains(q)
                | view_df["instance_type"].astype(str).str.lower().str.contains(q)
            )
            view_df = view_df[mask]
        st.dataframe(view_df.head(250), width="stretch")
        st.caption(f"Showing {min(250, len(view_df))} of {len(view_df):,} matching cleaned records.")

    with t_raw:
        st.dataframe(raw_df.head(250), width="stretch")

    with t_prof:
        prof_rows = []
        for col in analyzed_df.columns:
            s = analyzed_df[col]
            is_num = pd.api.types.is_numeric_dtype(s)
            prof_rows.append(
                {
                    "Column": col,
                    "Dtype": str(s.dtype),
                    "Unique": int(s.nunique()),
                    "Missing": int(s.isna().sum()),
                    "Min": f"{float(s.min()):,.3f}" if is_num else "—",
                    "Median": f"{float(s.median()):,.3f}" if is_num else "—",
                    "Max": f"{float(s.max()):,.3f}" if is_num else "—",
                }
            )
        st.dataframe(pd.DataFrame(prof_rows), width="stretch", hide_index=True)

    with t_tpl:
        template_df = raw_df.head(15)
        st.write("Download a sample CSV template matching the expected schema to test custom uploads:")
        st.download_button(
            "⬇️ Download Sample CSV Template",
            data=template_df.to_csv(index=False).encode("utf-8"),
            file_name="cloud_metrics_template.csv",
            mime="text/csv",
        )


# =============================================================================
# PAGE 3: EDA & FEATURE STUDIO
# =============================================================================
elif page == "📊 EDA & Feature Studio":
    render_page_header(
        "📊 Exploratory Data Analysis & Feature Engineering Studio",
        "Interactive visual analytics, multi-cloud cost hierarchies, temporal heatmaps, and engineered FinOps feature diagnostics.",
    )

    tab1, tab2, tab3, tab4 = st.tabs(
        ["Distributions & Scatter", "Cost Hierarchy (Sunburst / Treemap)", "Time-Series & Usage Heatmap", "Feature Engineering & Correlation"]
    )

    with tab1:
        c1, c2 = st.columns(2)
        with c1:
            metric = st.selectbox(
                "Metric",
                ["cpu_usage_pct", "memory_usage_pct", "total_cost_usd", "disk_io_mbps", "network_total_mbps", "utilization_to_cost_ratio", "resource_intensity_score"],
            )
            plot_kind = st.radio("Chart Style", ["Histogram", "Violin Plot", "Box Plot"], horizontal=True)
            grp = st.selectbox("Group / Color By", ["status", "provider", "workload_type", "region"])
            if plot_kind == "Histogram":
                fig = px.histogram(filtered_df, x=metric, color=grp, barmode="overlay", nbins=35, opacity=0.72, title=f"{metric} Histogram by {grp}", color_discrete_map=STATUS_COLORS if grp == "status" else None)
            elif plot_kind == "Violin Plot":
                fig = px.violin(filtered_df, x=grp, y=metric, color=grp, box=True, title=f"{metric} Violin Plot by {grp}", color_discrete_map=STATUS_COLORS if grp == "status" else None)
            else:
                fig = px.box(filtered_df, x=grp, y=metric, color=grp, title=f"{metric} Box Plot by {grp}", color_discrete_map=STATUS_COLORS if grp == "status" else None)
            st.plotly_chart(style_and_label_chart(fig, height=390), use_container_width=True, theme=None, config={"displayModeBar": False})

        with c2:
            samp = filtered_df.sample(min(1500, len(filtered_df)), random_state=42)
            fig_sc = px.scatter(
                samp,
                x="cpu_usage_pct",
                y="memory_usage_pct",
                color="status",
                size="total_cost_usd",
                hover_data=["instance_id", "provider", "instance_type", "workload_type"],
                color_discrete_map=STATUS_COLORS,
                opacity=0.72,
                title="CPU vs. Memory Utilization (Size = Slice Cost USD)",
            )
            st.plotly_chart(style_and_label_chart(fig_sc, x_title="CPU Usage (%)", y_title="Memory Usage (%)", height=455), use_container_width=True, theme=None, config={"displayModeBar": False})

    with tab2:
        hier_df = filtered_df.groupby(["provider", "region", "workload_type", "instance_type"], as_index=False)["total_cost_usd"].sum()
        c1, c2 = st.columns(2)
        with c1:
            fig_sun = px.sunburst(
                hier_df,
                path=["provider", "workload_type", "instance_type"],
                values="total_cost_usd",
                color="provider",
                color_discrete_map=PROVIDER_COLORS,
                title="Interactive Cost Sunburst (Provider → Workload → Type)",
            )
            st.plotly_chart(style_and_label_chart(fig_sun, height=450), use_container_width=True, theme=None, config={"displayModeBar": False})
        with c2:
            fig_tree = px.treemap(
                hier_df,
                path=["provider", "region", "workload_type"],
                values="total_cost_usd",
                color="total_cost_usd",
                color_continuous_scale="Blues",
                title="Cost Treemap (Provider → Region → Workload)",
            )
            st.plotly_chart(style_and_label_chart(fig_tree, height=450), use_container_width=True, theme=None, config={"displayModeBar": False})

        wl_stats = (
            filtered_df.groupby("workload_type", as_index=False)
            .agg(CPU=("cpu_usage_pct", "mean"), Memory=("memory_usage_pct", "mean"), Cost=("monthly_cost_est_usd", "mean"))
            .melt(id_vars="workload_type", value_vars=["CPU", "Memory"], var_name="Metric", value_name="Pct")
        )
        fig_wl = px.bar(wl_stats, x="workload_type", y="Pct", color="Metric", barmode="group", title="Avg CPU & Memory by Workload Type", color_discrete_sequence=["#1e3a8a", "#0ea5e9"])
        st.plotly_chart(style_and_label_chart(fig_wl, x_title="Workload Type", y_title="Average Utilization (%)", height=350), use_container_width=True, theme=None, config={"displayModeBar": False})

    with tab3:
        ts_df = (
            filtered_df.set_index("timestamp")
            .resample("D")
            .agg(cpu=("cpu_usage_pct", "mean"), mem=("memory_usage_pct", "mean"), cost=("total_cost_usd", "sum"))
            .reset_index()
        )
        c1, c2 = st.columns(2)
        with c1:
            fig_u = go.Figure()
            fig_u.add_trace(go.Scatter(x=ts_df["timestamp"], y=ts_df["cpu"], name="Avg CPU %", line=dict(color="#1d4ed8", width=2)))
            fig_u.add_trace(go.Scatter(x=ts_df["timestamp"], y=ts_df["mem"], name="Avg Memory %", line=dict(color="#10b981", width=2)))
            fig_u.update_layout(title="Daily Mean CPU & Memory Trend", yaxis_title="Utilization (%)")
            st.plotly_chart(style_and_label_chart(fig_u, x_title="Date", y_title="Utilization (%)", height=340), use_container_width=True, theme=None, config={"displayModeBar": False})
        with c2:
            fig_c = px.area(ts_df, x="timestamp", y="cost", title="Daily Cloud Spend Trend (USD)", color_discrete_sequence=["#0284c7"])
            st.plotly_chart(style_and_label_chart(fig_c, x_title="Date", y_title="Daily Spend (USD)", height=340), use_container_width=True, theme=None, config={"displayModeBar": False})

        # Day-of-Week x Hour-of-Day CPU Utilization Heatmap
        day_map = {0: "Mon", 1: "Tue", 2: "Wed", 3: "Thu", 4: "Fri", 5: "Sat", 6: "Sun"}
        hm_df = filtered_df.copy()
        hm_df["day_name"] = hm_df["day_of_week"].map(day_map)
        pivot = hm_df.pivot_table(index="day_name", columns="hour_of_day", values="cpu_usage_pct", aggfunc="mean")
        pivot = pivot.reindex([d for d in ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"] if d in pivot.index])
        fig_hm = px.imshow(
            pivot,
            color_continuous_scale="YlOrRd",
            aspect="auto",
            labels=dict(x="Hour of Day (0–23)", y="Day of Week", color="Avg CPU %"),
            title="Peak Traffic Heatmap: Mean CPU Utilization (Day of Week × Hour)",
        )
        st.plotly_chart(style_and_label_chart(fig_hm, x_title="Hour of Day (0–23)", y_title="Day of Week", height=330), use_container_width=True, theme=None, config={"displayModeBar": False})

    with tab4:
        c1, c2 = st.columns([1.15, 0.95])
        with c1:
            corr_cols = [
                "cpu_usage_pct",
                "memory_usage_pct",
                "disk_io_mbps",
                "network_in_mbps",
                "network_out_mbps",
                "uptime_hours",
                "hourly_cost_usd",
                "total_cost_usd",
                "utilization_to_cost_ratio",
                "resource_intensity_score",
            ]
            fig_corr = px.imshow(
                filtered_df[corr_cols].corr().round(2),
                text_auto=True,
                color_continuous_scale="RdBu_r",
                zmin=-1,
                zmax=1,
                title="Pearson Correlation Matrix",
            )
            st.plotly_chart(style_and_label_chart(fig_corr, x_title="Metric", y_title="Metric", height=460), use_container_width=True, theme=None, config={"displayModeBar": False})
        with c2:
            feat_sel = st.selectbox(
                "Inspect Engineered Feature Separation",
                ["utilization_to_cost_ratio", "resource_intensity_score", "avg_utilization_pct", "cpu_mem_ratio", "cpu_rolling_mean_3", "mem_rolling_mean_3"],
            )
            fig_f = px.box(filtered_df, x="status", y=feat_sel, color="status", color_discrete_map=STATUS_COLORS, title=f"Engineered Feature: {feat_sel} vs Status")
            fig_f.update_layout(showlegend=False)
            st.plotly_chart(style_and_label_chart(fig_f, x_title="Resource Status", y_title=feat_sel, height=385), use_container_width=True, theme=None, config={"displayModeBar": False})


# =============================================================================
# PAGE 4: STATISTICAL LAB
# =============================================================================
elif page == "🧪 Statistical Lab":
    render_page_header(
        "🧪 Statistical Analysis & Hypothesis Testing Lab",
        "Run parametric (One-Way ANOVA, Welch's t-Test, Pearson r) and non-parametric (Kruskal-Wallis, Spearman ρ) tests with confidence intervals and automated decisions.",
    )

    c1, c2, c3, c4 = st.columns([1.3, 1.0, 1.0, 0.7])
    with c1:
        test_type = st.selectbox(
            "Hypothesis Test",
            [
                "One-Way ANOVA",
                "Welch's t-Test",
                "Kruskal-Wallis (Non-Parametric)",
                "Pearson Correlation Test",
                "Spearman Rank Correlation",
            ],
        )
    with c2:
        metric_col = st.selectbox(
            "Primary Metric",
            ["total_cost_usd", "cpu_usage_pct", "memory_usage_pct", "utilization_to_cost_ratio", "uptime_hours", "disk_io_mbps"],
        )
    with c3:
        if "Correlation" in test_type:
            metric_col_b = st.selectbox(
                "Second Metric",
                ["uptime_hours", "memory_usage_pct", "hourly_cost_usd", "cpu_usage_pct", "network_total_mbps"],
            )
            group_col = "provider"
        else:
            metric_col_b = None
            group_col = st.selectbox(
                "Grouping Variable",
                ["provider", "region", "workload_type", "status", "is_peak_hour", "is_weekend", "idle_waste_flag"],
            )
    with c4:
        alpha = st.selectbox("Alpha (α)", [0.01, 0.05, 0.10], index=1)

    res = run_live_hypothesis_test(filtered_df, test_type, metric_col, group_col, alpha=alpha, metric_col_b=metric_col_b)
    if res is None:
        st.warning("Insufficient groups/samples or identical correlation variables. Adjust selections or sidebar filters.")
    else:
        p_txt = f"{res['p_value']:.3e}" if res["p_value"] < 0.001 else f"{res['p_value']:.4f}"
        m1, m2, m3 = st.columns(3)
        with m1:
            render_kpi_card(res["stat_label"], f"{res['statistic']:.4f}", res["test_name"], "indigo")
        with m2:
            render_kpi_card("p-value", p_txt, f"Threshold α = {alpha}", "emerald" if res["significant"] else "amber")
        with m3:
            render_kpi_card("Decision", "Reject H₀" if res["significant"] else "Fail to Reject H₀", "Statistically Significant" if res["significant"] else "Not Significant", "emerald" if res["significant"] else "")

        st.markdown(f"**Interpretation:** {res['interpretation']}")

        if not res["group_stats"].empty:
            cl, cr = st.columns([1.2, 1.0])
            with cl:
                gs = res["group_stats"]
                fig_ci = go.Figure(
                    go.Bar(
                        x=gs["Group"],
                        y=gs["Mean"],
                        error_y=dict(type="data", array=gs["CI95"], visible=True),
                        marker_color="#1e3a8a",
                    )
                )
                fig_ci.update_layout(title=f"Group Means with 95% Confidence Intervals ({metric_col})", yaxis_title=metric_col)
                st.plotly_chart(style_and_label_chart(fig_ci, x_title=group_col, y_title=f"Mean {metric_col}", height=350), use_container_width=True, theme=None, config={"displayModeBar": False})
            with cr:
                st.markdown("##### Group Summary Statistics")
                st.dataframe(gs, width="stretch", hide_index=True)

    st.divider()
    st.markdown("#### Normality & Shape Diagnostics (Skewness / Kurtosis / Shapiro-Wilk Sample)")
    norm_rows = []
    for col in ["cpu_usage_pct", "memory_usage_pct", "disk_io_mbps", "total_cost_usd", "utilization_to_cost_ratio"]:
        s = filtered_df[col].dropna()
        sample = s.sample(min(500, len(s)), random_state=42)
        sw_stat, sw_p = stats.shapiro(sample)
        norm_rows.append(
            {
                "Metric": col,
                "Skewness": round(float(s.skew()), 3),
                "Kurtosis": round(float(s.kurtosis()), 3),
                "Shapiro-Wilk W": round(float(sw_stat), 4),
                "Shapiro p-value": f"{sw_p:.3e}" if sw_p < 0.001 else f"{sw_p:.4f}",
                "Approx Normal?": "Yes" if sw_p >= 0.05 else "No (use non-parametric too)",
            }
        )
    st.dataframe(pd.DataFrame(norm_rows), width="stretch", hide_index=True)

    st.markdown("#### Pre-Computed Benchmark Hypothesis Suite")
    for item in metrics_data.get("statistical_tests", {}).values():
        p_str = f"{item['p_value']:.3e}" if item["p_value"] < 0.001 else f"{item['p_value']:.4f}"
        cls = "stat-card sig" if item["significant_005"] else "stat-card"
        st.markdown(
            f"""
            <div class="{cls}">
                <strong>{item['test']}</strong> — <code>{item['metric']}</code> by <code>{item.get('group_by', item.get('group_a','') + ' vs ' + item.get('group_b',''))}</code>
                &nbsp;|&nbsp; Stat: <strong>{item['statistic']:.4f}</strong> &nbsp;|&nbsp; p-value: <strong>{p_str}</strong><br/>
                <span style="color:var(--text-color); opacity:0.78; font-size:0.86rem;">{item['conclusion']}</span>
            </div>
            """,
            unsafe_allow_html=True,
        )


# =============================================================================
# PAGE 5: ML MODEL STUDIO
# =============================================================================
elif page == "🤖 ML Model Studio":
    render_page_header(
        "🤖 ML Model Studio & Evaluation Governance",
        "Compare tuned classification & leak-free regression models across Radar charts, confusion matrices, residuals, and feature importances.",
    )

    best_clf_name = metrics_data["best_classification_model"]
    best_reg_name = metrics_data["best_regression_model"]
    ds_info = metrics_data["dataset_summary"]
    st.success(metrics_data["model_justification"])

    m1, m2, m3, m4 = st.columns(4)
    with m1:
        render_kpi_card("Winning Classifier", best_clf_name, "models/best_model.pkl", "emerald")
    with m2:
        cm_best = metrics_data["classification_models"][best_clf_name]["test_metrics"]
        render_kpi_card("Classifier F1 / AUC", f"{cm_best['f1_weighted']:.4f}", f"ROC-AUC {cm_best['roc_auc_ovr']:.4f}", "indigo")
    with m3:
        render_kpi_card("Winning Regressor", best_reg_name, "models/best_cost_model.pkl", "emerald")
    with m4:
        rm_best = metrics_data["regression_models"][best_reg_name]["test_metrics"]
        render_kpi_card("Regressor R² / RMSE", f"{rm_best['r2']:.4f}", f"RMSE ${rm_best['rmse']:.4f}", "indigo")

    t_clf, t_reg, t_gov = st.tabs(["🎯 Status Classification", "💰 Cost Regression (Leak-Free)", "🧾 Governance Metadata"])

    with t_clf:
        clf_models = metrics_data["classification_models"]
        rows = []
        for name, info in clf_models.items():
            tm = info["test_metrics"]
            rows.append(
                {
                    "Model": f"{'🏆 ' if name == best_clf_name else ''}{name}",
                    "CV F1 Base": info["baseline_cv_f1_mean"],
                    "CV F1 Tuned": info["tuned_cv_f1_mean"],
                    "Accuracy": tm["accuracy"],
                    "Precision": tm["precision_weighted"],
                    "Recall": tm["recall_weighted"],
                    "F1-Score": tm["f1_weighted"],
                    "ROC-AUC": tm["roc_auc_ovr"],
                    "Best Params": json.dumps(info["best_params"]),
                }
            )
        clf_table = pd.DataFrame(rows).sort_values("F1-Score", ascending=False)
        st.dataframe(clf_table, width="stretch", hide_index=True)

        cl, cr = st.columns([1.2, 1.0])
        with cl:
            bar_df = clf_table[["Model", "Accuracy", "Precision", "Recall", "F1-Score", "ROC-AUC"]].melt(id_vars="Model", var_name="Metric", value_name="Score")
            fig_b = px.bar(bar_df, x="Model", y="Score", color="Metric", barmode="group", title="Classification Metrics Comparison")
            fig_b.update_layout(yaxis=dict(range=[0.85, 1.01]))
            st.plotly_chart(style_and_label_chart(fig_b, x_title="Model", y_title="Score", height=350), use_container_width=True, theme=None, config={"displayModeBar": False})

        with cr:
            cats = ["Accuracy", "Precision", "Recall", "F1-Score", "ROC-AUC"]
            fig_radar = go.Figure()
            for name, info in clf_models.items():
                tm = info["test_metrics"]
                vals = [tm["accuracy"], tm["precision_weighted"], tm["recall_weighted"], tm["f1_weighted"], tm["roc_auc_ovr"]]
                fig_radar.add_trace(
                    go.Scatterpolar(r=vals + [vals[0]], theta=cats + [cats[0]], fill="toself", opacity=0.45, name=name)
                )
            fig_radar.update_layout(
                polar=dict(
                    bgcolor="#ffffff",
                    angularaxis=dict(
                        tickfont=dict(color="#0f172a", size=11),
                        gridcolor="rgba(148,163,184,0.25)",
                        linecolor="#94a3b8",
                    ),
                    radialaxis=dict(
                        visible=True,
                        range=[0.90, 1.0],
                        tickfont=dict(color="#1e293b", size=10),
                        gridcolor="rgba(148,163,184,0.25)",
                        linecolor="#94a3b8",
                    ),
                ),
                title="Multi-Metric Model Radar Chart",
            )
            st.plotly_chart(style_and_label_chart(fig_radar, height=360, margin=dict(l=55, r=55, t=72, b=40)), use_container_width=True, theme=None, config={"displayModeBar": False})

        inspect_clf = st.selectbox("Inspect Diagnostics For:", list(clf_models.keys()), index=list(clf_models.keys()).index(best_clf_name))
        dl, dr = st.columns(2)
        with dl:
            cm_arr = np.array(clf_models[inspect_clf]["confusion_matrix"])
            labels = ds_info["class_names"]
            fig_cm = px.imshow(cm_arr, text_auto=True, x=labels, y=labels, color_continuous_scale="Blues", labels=dict(x="Predicted", y="Actual"), title=f"Confusion Matrix — {inspect_clf}")
            st.plotly_chart(style_and_label_chart(fig_cm, x_title="Predicted Status", y_title="Actual Status", height=370), use_container_width=True, theme=None, config={"displayModeBar": False})
        with dr:
            fi_df = pd.DataFrame(clf_models[inspect_clf]["feature_importances"]).sort_values("importance", ascending=True)
            fig_fi = px.bar(fi_df, x="importance", y="feature", orientation="h", title=f"Top Feature Importances — {inspect_clf}", color_discrete_sequence=["#1e3a8a"])
            st.plotly_chart(style_and_label_chart(fig_fi, x_title="Normalized Importance", y_title="Feature", height=370), use_container_width=True, theme=None, config={"displayModeBar": False})

        # Per-class report table
        cr_dict = clf_models[inspect_clf].get("classification_report", {})
        pc_rows = [
            {"Class": lbl, "Precision": round(cr_dict[lbl]["precision"], 4), "Recall": round(cr_dict[lbl]["recall"], 4), "F1-Score": round(cr_dict[lbl]["f1-score"], 4), "Support": int(cr_dict[lbl]["support"])}
            for lbl in labels
            if lbl in cr_dict
        ]
        if pc_rows:
            st.markdown(f"##### Per-Class Classification Report — {inspect_clf}")
            st.dataframe(pd.DataFrame(pc_rows), width="stretch", hide_index=True)

    with t_reg:
        st.info("Leak-free guarantee: `hourly_cost_usd` and `total_cost_usd` are strictly excluded from regression features.")
        reg_models = metrics_data["regression_models"]
        reg_rows = []
        for name, info in reg_models.items():
            tm = info["test_metrics"]
            reg_rows.append(
                {
                    "Model": f"{'🏆 ' if name == best_reg_name else ''}{name}",
                    "CV R² Base": info["baseline_cv_r2_mean"],
                    "CV R² Tuned": info["tuned_cv_r2_mean"],
                    "Test R²": tm["r2"],
                    "MAE ($)": tm["mae"],
                    "RMSE ($)": tm["rmse"],
                    "MAPE (%)": tm["mape_pct"],
                    "Best Params": json.dumps(info["best_params"]),
                }
            )
        st.dataframe(pd.DataFrame(reg_rows).sort_values("Test R²", ascending=False), width="stretch", hide_index=True)

        inspect_reg = st.selectbox("Inspect Regression Diagnostics For:", list(reg_models.keys()), index=list(reg_models.keys()).index(best_reg_name))
        rl, rr = st.columns(2)
        avp_df = pd.DataFrame(reg_models[inspect_reg]["actual_vs_predicted_sample"])
        avp_df["residual"] = avp_df["actual"] - avp_df["predicted"]
        with rl:
            max_val = float(max(avp_df["actual"].max(), avp_df["predicted"].max()))
            fig_avp = px.scatter(avp_df, x="actual", y="predicted", opacity=0.68, title=f"Actual vs. Predicted Cost — {inspect_reg}", color_discrete_sequence=["#0284c7"])
            fig_avp.add_trace(go.Scatter(x=[0, max_val], y=[0, max_val], mode="lines", name="Ideal Fit (y=x)", line=dict(color="#ef4444", dash="dash")))
            st.plotly_chart(style_and_label_chart(fig_avp, x_title="Actual Cost (USD)", y_title="Predicted Cost (USD)", height=370), use_container_width=True, theme=None, config={"displayModeBar": False})
        with rr:
            fig_res = px.histogram(avp_df, x="residual", nbins=30, marginal="box", color_discrete_sequence=["#10b981"], title=f"Residual Error Distribution — {inspect_reg}")
            fig_res.add_vline(x=0, line_dash="dash", line_color="#ef4444")
            st.plotly_chart(style_and_label_chart(fig_res, x_title="Residual Error (USD)", y_title="Count", height=370), use_container_width=True, theme=None, config={"displayModeBar": False})

    with t_gov:
        g1, g2 = st.columns(2)
        with g1:
            st.json(ds_info)
        with g2:
            st.markdown(f"**Last Trained:** `{metrics_data['generated_at']}`")
            st.download_button(
                "⬇️ Download Model Governance Metrics (JSON)",
                data=json.dumps(metrics_data, indent=2).encode("utf-8"),
                file_name="model_governance_metrics.json",
                mime="application/json",
            )


# =============================================================================
# PAGE 6: LIVE PREDICTOR & ADVISOR
# =============================================================================
elif page == "🔮 Live Predictor & Advisor":
    render_page_header(
        "🔮 Real-Time VM Predictor & Right-Sizing Advisor",
        "Try one-click demo presets or tune VM telemetry manually to see dual-ML predictions, confidence bars, and before/after cost impact.",
    )

    provider_regions = preprocessor["provider_regions"]
    provider_instances = preprocessor["provider_instances"]
    workload_types = preprocessor["workload_types"]

    # Quick demo preset buttons
    presets = {
        "💤 Idle Dev/Test VM": dict(provider="AWS", cpu=11.0, mem=16.0, disk=18.0, uptime=22.0, net_in=25.0, net_out=18.0, wl="Dev/Test"),
        "⚖️ Balanced Web Server": dict(provider="Azure", cpu=51.0, mem=56.0, disk=85.0, uptime=24.0, net_in=170.0, net_out=220.0, wl="Web Server"),
        "🔥 Saturated ML Node": dict(provider="GCP", cpu=91.0, mem=88.0, disk=270.0, uptime=21.0, net_in=320.0, net_out=190.0, wl="ML Training"),
        "🗄️ Steady Database": dict(provider="AWS", cpu=58.0, mem=66.0, disk=230.0, uptime=24.0, net_in=210.0, net_out=185.0, wl="Database"),
    }
    st.markdown("**Quick Demo Scenarios:**")
    pcols = st.columns(len(presets))
    for col, (label, cfg) in zip(pcols, presets.items()):
        with col:
            if st.button(label, width="stretch"):
                st.session_state["preset_cfg"] = cfg

    active_p = st.session_state.get("preset_cfg", presets["💤 Idle Dev/Test VM"])
    default_prov = active_p["provider"] if active_p["provider"] in provider_regions else sorted(provider_regions.keys())[0]

    col_form, col_out = st.columns([1.05, 1.0])
    with col_form:
        st.markdown("### VM Telemetry Profile")
        fc1, fc2 = st.columns(2)
        with fc1:
            prov_list = sorted(provider_regions.keys())
            provider = st.selectbox("Cloud Provider", prov_list, index=prov_list.index(default_prov))
            region = st.selectbox("Region", provider_regions[provider])
            inst_list = provider_instances[provider]
            instance_type = st.selectbox("Instance Type", inst_list, index=min(2, len(inst_list) - 1))
            wl_idx = workload_types.index(active_p["wl"]) if active_p["wl"] in workload_types else 0
            workload_type = st.selectbox("Workload Type", workload_types, index=wl_idx)
        with fc2:
            cpu = st.slider("CPU Usage (%)", 1.0, 100.0, float(active_p["cpu"]), 0.5)
            mem = st.slider("Memory Usage (%)", 1.0, 100.0, float(active_p["mem"]), 0.5)
            disk_io = st.slider("Disk I/O (MB/s)", 1.0, 600.0, float(active_p["disk"]), 1.0)
            uptime = st.slider("Daily Uptime (hrs)", 1.0, 24.0, float(active_p["uptime"]), 0.5)

        nc1, nc2, nc3 = st.columns(3)
        with nc1:
            net_in = st.number_input("Network In (MB/s)", 1.0, 2000.0, float(active_p["net_in"]), 5.0)
        with nc2:
            net_out = st.number_input("Network Out (MB/s)", 1.0, 2000.0, float(active_p["net_out"]), 5.0)
        with nc3:
            hour_of_day = st.slider("Hour", 0, 23, 14)

        day_names = ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"]
        day_of_week = day_names.index(st.selectbox("Day of Week", day_names, index=2))
        est_rate = lookup_hourly_rate(provider, region, instance_type, preprocessor)
        custom_chk = st.checkbox("Override baseline hourly rate", value=False)
        hourly_cost = (
            st.number_input("Hourly Rate (USD)", 0.005, 50.0, round(est_rate, 4), 0.01, format="%.4f")
            if custom_chk
            else est_rate
        )
        st.caption(f"Catalog baseline for `{provider} / {region} / {instance_type}`: **${est_rate:.4f}/hr**")

    with col_out:
        st.markdown("### Dual-ML Prediction & Action Plan")
        payload = {
            "provider": provider,
            "region": region,
            "instance_type": instance_type,
            "workload_type": workload_type,
            "cpu_usage_pct": cpu,
            "memory_usage_pct": mem,
            "disk_io_mbps": disk_io,
            "network_in_mbps": net_in,
            "network_out_mbps": net_out,
            "uptime_hours": uptime,
            "hourly_cost_usd": hourly_cost,
            "hour_of_day": hour_of_day,
            "day_of_week": day_of_week,
        }
        s_df = build_single_inference_row(payload, preprocessor)
        X_c = transform_features(s_df, preprocessor, "classification")
        X_r = transform_features(s_df, preprocessor, "regression")

        pred_idx = int(clf_model.predict(X_c)[0])
        pred_status = str(label_encoder.inverse_transform([pred_idx])[0])
        proba = clf_model.predict_proba(X_c)[0]
        confidence = float(np.max(proba) * 100.0)
        pred_cost_day = float(max(0.01, reg_model.predict(X_r)[0]))

        rec = generate_instance_recommendation(pred_status, cpu, mem, uptime, hourly_cost, instance_type, workload_type)
        pill_cls = {"Underutilized": "pill-under", "Optimal": "pill-opt", "Overutilized": "pill-over"}.get(pred_status, "pill-opt")
        st.markdown(f'<span class="status-pill {pill_cls}">Predicted: {pred_status} ({confidence:.1f}% confidence)</span>', unsafe_allow_html=True)
        st.markdown("### ")

        p1, p2, p3 = st.columns(3)
        with p1:
            render_kpi_card("ML Cost / Day", f"${pred_cost_day:,.2f}", f"~${pred_cost_day*30:,.2f}/mo", "indigo")
        with p2:
            render_kpi_card("Current / Mo", f"${rec['estimated_monthly_cost_usd']:,.2f}", f"${rec['estimated_monthly_cost_usd']*12:,.0f}/yr", "")
        with p3:
            render_kpi_card("Est. Savings / Mo", f"${rec['estimated_monthly_savings_usd']:,.2f}", f"${rec['estimated_monthly_savings_usd']*12:,.0f}/yr ({rec['savings_pct']:.0f}%)", "emerald")

        prob_df = pd.DataFrame({"Status": list(label_encoder.classes_), "Probability (%)": np.round(proba * 100.0, 2)}).sort_values("Probability (%)", ascending=True)
        fig_p = px.bar(prob_df, x="Probability (%)", y="Status", orientation="h", color="Status", color_discrete_map=STATUS_COLORS, text_auto=".1f", title="Prediction Confidence Breakdown")
        fig_p.update_layout(showlegend=False, xaxis=dict(range=[0, 105]))
        st.plotly_chart(style_and_label_chart(fig_p, x_title="Probability (%)", y_title="Resource Status", height=230), use_container_width=True, theme=None, config={"displayModeBar": False})

        # Current vs Optimized Annual comparison
        comp_cost = pd.DataFrame(
            {
                "Plan": ["Current Annual Spend", "Optimized Annual Spend"],
                "USD": [rec["estimated_monthly_cost_usd"] * 12.0, rec["optimized_monthly_cost_usd"] * 12.0],
            }
        )
        fig_cc = px.bar(comp_cost, x="Plan", y="USD", color="Plan", color_discrete_map={"Current Annual Spend": "#64748b", "Optimized Annual Spend": "#10b981"}, text_auto=".2s", title="Annual Cost Impact: Before vs. After Recommendation")
        fig_cc.update_layout(showlegend=False)
        st.plotly_chart(style_and_label_chart(fig_cc, x_title="Cost Plan", y_title="Annual Spend (USD)", height=235), use_container_width=True, theme=None, config={"displayModeBar": False})

        target_vm = DOWNSIZE_MAP.get(instance_type, "optimized tier") if pred_status == "Underutilized" else instance_type
        actions_html = "".join(f"<li>{a}</li>" for a in rec["actions"])
        st.markdown(
            f"""
            <div class="rec-box">
                <strong>Primary Action: {rec['primary_action']}</strong> &nbsp;<span style="color:var(--text-color);opacity:0.75;font-size:0.84rem;">(Priority: {rec['priority']} • Target: {target_vm})</span>
                <ul style="margin:0.45rem 0 0.25rem 1.2rem;padding:0;">{actions_html}</ul>
            </div>
            """,
            unsafe_allow_html=True,
        )


# =============================================================================
# PAGE 7: BATCH FLEET SCORING
# =============================================================================
elif page == "📦 Batch Fleet Scoring":
    render_page_header(
        "📦 Batch Fleet ML Scoring & Confidence Review",
        "Run serialized production models across the entire filtered fleet to audit predictions, spot borderline low-confidence VMs, and export scored results.",
    )

    conf_threshold = st.slider("Human-Review Confidence Threshold (%)", 50.0, 95.0, 75.0, 1.0)
    scored = filtered_df.copy()
    X_clf_all = transform_features(scored, preprocessor, "classification")
    X_reg_all = transform_features(scored, preprocessor, "regression")

    preds = clf_model.predict(X_clf_all)
    probas = clf_model.predict_proba(X_clf_all)
    scored["ml_predicted_status"] = label_encoder.inverse_transform(preds)
    scored["ml_confidence_pct"] = np.round(np.max(probas, axis=1) * 100.0, 2)
    scored["ml_predicted_cost_usd"] = np.round(np.maximum(0.01, reg_model.predict(X_reg_all)), 4)
    scored["cost_variance_usd"] = np.round(scored["total_cost_usd"] - scored["ml_predicted_cost_usd"], 4)
    scored["status_match"] = scored["ml_predicted_status"] == scored["status"]

    low_conf = scored[scored["ml_confidence_pct"] < conf_threshold]
    agreement = float(scored["status_match"].mean() * 100.0)
    mean_conf = float(scored["ml_confidence_pct"].mean())
    mae_fleet = float(np.abs(scored["cost_variance_usd"]).mean())

    b1, b2, b3, b4 = st.columns(4)
    with b1:
        render_kpi_card("Scored Records", f"{len(scored):,}", "Batch inference complete", "indigo")
    with b2:
        render_kpi_card("Model Agreement", f"{agreement:.2f}%", "Predicted vs. labeled status", "emerald")
    with b3:
        render_kpi_card("Mean Confidence", f"{mean_conf:.1f}%", f"{len(low_conf):,} below {conf_threshold:.0f}%", "cyan")
    with b4:
        render_kpi_card("Fleet Cost MAE", f"${mae_fleet:.4f}", "Actual vs. ML forecast", "amber")

    cl, cr = st.columns(2)
    with cl:
        fig_ch = px.histogram(scored, x="ml_confidence_pct", color="ml_predicted_status", nbins=25, color_discrete_map=STATUS_COLORS, title="Prediction Confidence Distribution (%)")
        fig_ch.add_vline(x=conf_threshold, line_dash="dash", line_color="#ef4444", annotation_text="Review Threshold")
        st.plotly_chart(style_and_label_chart(fig_ch, x_title="Prediction Confidence (%)", y_title="Record Count", height=340), use_container_width=True, theme=None, config={"displayModeBar": False})
    with cr:
        fig_cv = px.histogram(scored, x="cost_variance_usd", nbins=30, color_discrete_sequence=["#4f46e5"], title="Actual − Predicted Cost Variance Distribution ($)")
        fig_cv.add_vline(x=0, line_dash="dash", line_color="#10b981")
        st.plotly_chart(style_and_label_chart(fig_cv, x_title="Cost Variance: Actual − Predicted (USD)", y_title="Record Count", height=340), use_container_width=True, theme=None, config={"displayModeBar": False})

    tab_all, tab_low = st.tabs([f"All Scored Records ({len(scored):,})", f"Borderline Review Queue ({len(low_conf):,})"])
    show_cols = ["timestamp", "instance_id", "provider", "instance_type", "cpu_usage_pct", "memory_usage_pct", "status", "ml_predicted_status", "ml_confidence_pct", "total_cost_usd", "ml_predicted_cost_usd"]
    with tab_all:
        st.dataframe(scored[show_cols].head(300), width="stretch")
    with tab_low:
        if low_conf.empty:
            st.success(f"Zero records fell below {conf_threshold:.0f}% confidence!")
        else:
            st.dataframe(low_conf[show_cols].sort_values("ml_confidence_pct").head(200), width="stretch")

    st.download_button(
        "⬇️ Download Full Batch-Scored Fleet CSV",
        data=scored[show_cols + ["cost_variance_usd", "recommendation_action", "estimated_monthly_savings_usd"]].to_csv(index=False).encode("utf-8"),
        file_name="batch_scored_cloud_fleet.csv",
        mime="text/csv",
    )


# =============================================================================
# PAGE 8: WHAT-IF & ROI SIMULATOR
# =============================================================================
elif page == "💸 What-If & ROI Simulator":
    render_page_header(
        "💸 FinOps What-If & 12-Month ROI Simulator",
        "Model strategic cloud optimization levers — Reserved Instances, off-hours auto-shutdown, right-sizing, and region migration — with growth-adjusted 12-month projections.",
    )

    sl, sr = st.columns([0.95, 1.55])
    with sl:
        st.markdown("### Optimization Levers")
        ri_pct = st.slider("Reserved Instance / CUD Adoption (%)", 0, 100, 75, 5, help="Applies ~28% savings on Optimal steady-state VMs.")
        shutdown_pct = st.slider("Off-Hours Auto-Shutdown Coverage (%)", 0, 100, 80, 5, help="Applies ~35% runtime reduction on idle Dev/Test & Batch VMs.")
        rightsize_pct = st.slider("Right-Sizing Adoption (%)", 0, 100, 70, 5, help="Captures ~26% downsize savings on underutilized VMs.")
        opt_region = st.checkbox("Simulate High-Cost Region Migration (EU/AP → US)", value=True)
        growth_pct = st.slider("Projected Annual Traffic Growth (%)", 0, 60, 12, 2)

    sim = run_what_if_simulation(vm_summary_df, ri_pct, shutdown_pct, rightsize_pct, opt_region, growth_pct)

    with sr:
        r1, r2, r3, r4 = st.columns(4)
        with r1:
            render_kpi_card("Annual Baseline", f"${sim['annual_baseline']:,.0f}", f"${sim['baseline_monthly']:,.0f}/mo start", "")
        with r2:
            render_kpi_card("Annual Optimized", f"${sim['annual_optimized']:,.0f}", f"${sim['optimized_monthly']:,.0f}/mo start", "indigo")
        with r3:
            render_kpi_card("12-Mo Total Savings", f"${sim['annual_savings']:,.0f}", f"{sim['savings_pct']:.1f}% net savings", "emerald")
        with r4:
            render_kpi_card("Savings Run-Rate", f"${sim['monthly_savings']:,.0f}", "Per month (Day 1)", "cyan")

        proj = sim["projection_df"]
        fig_proj = go.Figure()
        fig_proj.add_trace(go.Scatter(x=proj["Month"], y=proj["Baseline Spend ($)"], name="Baseline Spend", line=dict(color="#64748b", width=2.5, dash="dash")))
        fig_proj.add_trace(go.Scatter(x=proj["Month"], y=proj["Optimized Spend ($)"], name="Optimized Spend", line=dict(color="#10b981", width=3)))
        fig_proj.add_trace(go.Bar(x=proj["Month"], y=proj["Monthly Savings ($)"], name="Monthly Savings", marker_color="rgba(16,185,129,0.28)"))
        fig_proj.update_layout(title=f"12-Month Cost Projection ({growth_pct}% Annual Growth)", yaxis_title="USD / Month", barmode="overlay")
        st.plotly_chart(style_and_label_chart(fig_proj, x_title="Projection Month", y_title="USD / Month", height=340), use_container_width=True, theme=None, config={"displayModeBar": False})

    bl, br = st.columns(2)
    with bl:
        bd = pd.DataFrame([{"Optimization Lever": k, "Annual Savings ($)": v} for k, v in sim["breakdown_annual"].items()]).sort_values("Annual Savings ($)", ascending=True)
        fig_bd = px.bar(bd, x="Annual Savings ($)", y="Optimization Lever", orientation="h", color="Annual Savings ($)", color_continuous_scale="Emrld", text_auto=".2s", title="Annual Savings Contribution by Lever")
        fig_bd.update_layout(coloraxis_showscale=False)
        st.plotly_chart(style_and_label_chart(fig_bd, x_title="Annual Savings (USD)", y_title="Optimization Lever", height=310), use_container_width=True, theme=None, config={"displayModeBar": False})
    with br:
        pc = sim["provider_compare"].melt(id_vars="provider", value_vars=["monthly_cost", "optimized_monthly_cost"], var_name="Scenario", value_name="Monthly USD")
        pc["Scenario"] = pc["Scenario"].map({"monthly_cost": "Baseline", "optimized_monthly_cost": "Optimized"})
        fig_pc = px.bar(pc, x="provider", y="Monthly USD", color="Scenario", barmode="group", color_discrete_map={"Baseline": "#64748b", "Optimized": "#10b981"}, text_auto=".2s", title="Before vs. After Monthly Cost by Provider")
        st.plotly_chart(style_and_label_chart(fig_pc, x_title="Cloud Provider", y_title="Monthly Spend (USD)", height=310), use_container_width=True, theme=None, config={"displayModeBar": False})

    st.dataframe(proj, width="stretch", hide_index=True)


# =============================================================================
# PAGE 9: ANOMALY & WASTE MONITOR
# =============================================================================
elif page == "🚨 Anomaly & Waste Monitor":
    render_page_header(
        "🚨 Anomaly Detection & Zombie VM Waste Monitor",
        "Automated Z-score burst detection across cost, CPU, disk & network paired with chronically idle zombie VM identification.",
    )

    c1, c2, c3, c4 = st.columns(4)
    with c1:
        z_thresh = st.slider("Z-Score Alert Threshold", 1.5, 4.0, 2.5, 0.1)
    with c2:
        idle_cpu = st.slider("Idle VM Max CPU (%)", 10.0, 40.0, 25.0, 1.0)
    with c3:
        idle_mem = st.slider("Idle VM Max Mem (%)", 15.0, 50.0, 35.0, 1.0)
    with c4:
        idle_hrs = st.slider("Min Daily Uptime (hrs)", 4.0, 22.0, 12.0, 1.0)

    alerts_df, zombies_df = detect_anomalies_and_waste(filtered_df, z_thresh, idle_cpu, idle_mem, idle_hrs)
    crit_cnt = int((alerts_df["Severity"] == "CRITICAL").sum()) if not alerts_df.empty else 0
    monthly_waste = float(zombies_df["monthly_waste_usd"].sum()) if not zombies_df.empty else 0.0

    k1, k2, k3, k4 = st.columns(4)
    with k1:
        render_kpi_card("Active Anomalies", f"{len(alerts_df):,}", f"{crit_cnt} CRITICAL alerts", "rose")
    with k2:
        render_kpi_card("Zombie / Idle VMs", f"{len(zombies_df)}", f"CPU≤{idle_cpu:.0f}%, Mem≤{idle_mem:.0f}%", "amber")
    with k3:
        render_kpi_card("Monthly Idle Waste", f"${monthly_waste:,.2f}", "Est. 50% avoidable spend", "indigo")
    with k4:
        render_kpi_card("Annualized Waste", f"${monthly_waste*12:,.0f}", "Savings if remediated", "emerald")

    tab_a, tab_z = st.tabs([f"🚨 Alert Feed ({len(alerts_df):,})", f"💤 Zombie / Idle VMs ({len(zombies_df)})"])
    with tab_a:
        if alerts_df.empty:
            st.success(f"No anomalies detected at Z-score threshold >= {z_thresh}.")
        else:
            al_l, al_r = st.columns([1.0, 1.4])
            with al_l:
                inc_cnt = alerts_df.groupby(["Incident Type", "Severity"], as_index=False).size()
                fig_inc = px.bar(inc_cnt, x="Incident Type", y="size", color="Severity", barmode="group", color_discrete_map=SEVERITY_COLORS, title="Anomalies by Incident Type & Severity", text_auto=True)
                st.plotly_chart(style_and_label_chart(fig_inc, x_title="Incident Type", y_title="Alert Count", height=320), use_container_width=True, theme=None, config={"displayModeBar": False})
            with al_r:
                fig_tl = px.scatter(alerts_df.head(400), x="Timestamp", y="Z-Score", color="Severity", hover_data=["Instance ID", "Incident Type", "Observed Value"], color_discrete_map=SEVERITY_COLORS, title="Anomaly Z-Score Timeline")
                st.plotly_chart(style_and_label_chart(fig_tl, x_title="Timestamp", y_title="Z-Score", height=320), use_container_width=True, theme=None, config={"displayModeBar": False})
            st.dataframe(alerts_df.head(200), width="stretch", hide_index=True)

    with tab_z:
        if zombies_df.empty:
            st.success("No chronically idle zombie VMs found under the selected thresholds!")
        else:
            fig_z = px.bar(zombies_df.head(15), x="instance_id", y="monthly_waste_usd", color="provider", color_discrete_map=PROVIDER_COLORS, title="Top Zombie / Idle VMs by Avoidable Monthly Waste ($)", text_auto=".2s")
            st.plotly_chart(style_and_label_chart(fig_z, x_title="Instance ID", y_title="Avoidable Waste (USD/mo)", height=340), use_container_width=True, theme=None, config={"displayModeBar": False})
            st.dataframe(zombies_df, width="stretch", hide_index=True)


# =============================================================================
# PAGE 10: EXECUTIVE REPORTS & AUDIT
# =============================================================================
elif page == "📥 Executive Reports & Audit":
    render_page_header(
        "📥 Executive Reports & Governance Export Center",
        "Generate presentation-ready standalone HTML briefs (print to PDF), executive text summaries, VM action CSVs, and model audit JSON.",
    )

    fc1, fc2 = st.columns(2)
    with fc1:
        sel_status = st.multiselect("Include Statuses", ["Underutilized", "Optimal", "Overutilized"], default=["Underutilized", "Optimal", "Overutilized"])
    with fc2:
        sel_prio = st.multiselect("Include Priorities", ["High", "Medium", "Low"], default=["High", "Medium", "Low"])

    export_df = filtered_df[filtered_df["status"].isin(sel_status) & filtered_df["optimization_priority"].isin(sel_prio)].copy()
    if export_df.empty:
        st.warning("No records match your selected Status / Priority filters.")
        st.stop()

    export_vm_df = compute_vm_monthly_summary(export_df)
    export_eff = compute_finops_efficiency_score(export_df)

    k1, k2, k3 = st.columns(3)
    with k1:
        render_kpi_card("Scoped Records", f"{len(export_df):,}", f"{len(export_vm_df)} unique VMs", "indigo")
    with k2:
        render_kpi_card("Scoped Monthly Cost", f"${export_vm_df['monthly_cost'].sum():,.2f}", f"Efficiency {export_eff['score']}/100", "")
    with k3:
        render_kpi_card("Scoped Est. Savings", f"${export_vm_df['monthly_savings'].sum():,.2f}", "Per month", "emerald")

    summary_txt = build_text_summary_report(export_df, metrics_data=metrics_data)
    html_report = build_html_executive_report(export_df, export_vm_df, metrics_data, export_eff)

    d1, d2, d3, d4 = st.columns(4)
    with d1:
        st.download_button(
            "⬇️ Executive Brief (.html)",
            data=html_report.encode("utf-8"),
            file_name="cloud_finops_executive_brief.html",
            mime="text/html",
            width="stretch",
        )
    with d2:
        st.download_button(
            "⬇️ Summary Report (.txt)",
            data=summary_txt.encode("utf-8"),
            file_name="cloud_optimization_report.txt",
            mime="text/plain",
            width="stretch",
        )
    with d3:
        st.download_button(
            "⬇️ VM Action Plan (.csv)",
            data=export_vm_df.to_csv(index=False).encode("utf-8"),
            file_name="cloud_vm_action_plan.csv",
            mime="text/csv",
            width="stretch",
        )
    with d4:
        st.download_button(
            "⬇️ Full Detailed Data (.csv)",
            data=export_df.to_csv(index=False).encode("utf-8"),
            file_name="cloud_optimization_detailed.csv",
            mime="text/csv",
            width="stretch",
        )

    tab_vm, tab_txt, tab_html = st.tabs(["VM Action Plan Table", "Executive Text Preview", "HTML Brief Preview"])
    with tab_vm:
        st.dataframe(export_vm_df, width="stretch", hide_index=True)
    with tab_txt:
        st.code(summary_txt, language="text")
    with tab_html:
        st.caption("Tip: Download the `.html` brief and open it in any browser to save/print as a polished PDF report!")
        st.iframe(html_report, height=680, width="stretch")
