"""Reusable data cleaning, validation, preprocessing, and feature engineering pipeline."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any
import numpy as np
import pandas as pd
from sklearn.preprocessing import OneHotEncoder, StandardScaler

REQUIRED_CORE_COLUMNS = [
    "provider",
    "region",
    "instance_type",
    "cpu_usage_pct",
    "memory_usage_pct",
    "disk_io_mbps",
    "network_in_mbps",
    "network_out_mbps",
    "uptime_hours",
    "hourly_cost_usd",
    "total_cost_usd",
    "workload_type",
]

OPTIONAL_COLUMNS = ["timestamp", "instance_id", "status"]

NUMERIC_CLEAN_COLS = [
    "cpu_usage_pct",
    "memory_usage_pct",
    "disk_io_mbps",
    "network_in_mbps",
    "network_out_mbps",
    "uptime_hours",
    "hourly_cost_usd",
    "total_cost_usd",
]

OUTLIER_IQR_COLS = [
    "disk_io_mbps",
    "network_in_mbps",
    "network_out_mbps",
    "hourly_cost_usd",
    "total_cost_usd",
]

CATEGORICAL_FEATURES = [
    "provider",
    "region",
    "instance_type",
    "workload_type",
]

CLASSIFICATION_NUMERIC_FEATURES = [
    "cpu_usage_pct",
    "memory_usage_pct",
    "disk_io_mbps",
    "network_in_mbps",
    "network_out_mbps",
    "uptime_hours",
    "hourly_cost_usd",
    "avg_utilization_pct",
    "network_total_mbps",
    "utilization_to_cost_ratio",
    "cpu_mem_ratio",
    "idle_waste_flag",
    "resource_intensity_score",
    "cpu_rolling_mean_3",
    "mem_rolling_mean_3",
    "hour_of_day",
    "day_of_week",
    "is_weekend",
    "is_peak_hour",
]

# Cost regression intentionally excludes hourly_cost_usd and total_cost_usd to prevent target leakage
REGRESSION_NUMERIC_FEATURES = [
    "cpu_usage_pct",
    "memory_usage_pct",
    "disk_io_mbps",
    "network_in_mbps",
    "network_out_mbps",
    "uptime_hours",
    "avg_utilization_pct",
    "network_total_mbps",
    "cpu_mem_ratio",
    "idle_waste_flag",
    "resource_intensity_score",
    "hour_of_day",
    "day_of_week",
    "is_weekend",
    "is_peak_hour",
]

FALLBACK_INSTANCE_RATES = {
    "AWS": 0.1920,
    "Azure": 0.1920,
    "GCP": 0.1942,
}


@dataclass
class CleaningReport:
    """Summary of transformations applied during data cleaning."""

    raw_rows: int = 0
    raw_cols: int = 0
    duplicates_removed: int = 0
    missing_before: int = 0
    missing_after: int = 0
    outliers_capped_by_col: dict[str, int] = field(default_factory=dict)
    total_outliers_capped: int = 0
    clean_rows: int = 0
    clean_cols: int = 0
    imputed_columns: dict[str, int] = field(default_factory=dict)
    derived_status_created: bool = False
    warnings: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "raw_rows": self.raw_rows,
            "raw_cols": self.raw_cols,
            "duplicates_removed": self.duplicates_removed,
            "missing_before": self.missing_before,
            "missing_after": self.missing_after,
            "outliers_capped_by_col": self.outliers_capped_by_col,
            "total_outliers_capped": self.total_outliers_capped,
            "clean_rows": self.clean_rows,
            "clean_cols": self.clean_cols,
            "imputed_columns": self.imputed_columns,
            "derived_status_created": self.derived_status_created,
            "warnings": self.warnings,
        }


def validate_and_standardize_columns(df: pd.DataFrame) -> tuple[pd.DataFrame, list[str]]:
    """Standardize column names and gracefully handle missing columns on uploaded CSVs."""
    warnings: list[str] = []
    out = df.copy()
    out.columns = [str(c).strip().lower().replace(" ", "_") for c in out.columns]

    # Common column alias mapping for user-uploaded CSVs
    alias_map = {
        "cpu": "cpu_usage_pct",
        "cpu_pct": "cpu_usage_pct",
        "cpu_utilization": "cpu_usage_pct",
        "memory": "memory_usage_pct",
        "mem_usage_pct": "memory_usage_pct",
        "memory_pct": "memory_usage_pct",
        "memory_utilization": "memory_usage_pct",
        "disk_io": "disk_io_mbps",
        "network_in": "network_in_mbps",
        "network_out": "network_out_mbps",
        "uptime": "uptime_hours",
        "hourly_cost": "hourly_cost_usd",
        "total_cost": "total_cost_usd",
        "cost": "total_cost_usd",
        "cloud_provider": "provider",
        "workload": "workload_type",
        "target": "status",
        "resource_status": "status",
    }
    rename_needed = {
        src: dst
        for src, dst in alias_map.items()
        if src in out.columns and dst not in out.columns
    }
    if rename_needed:
        out = out.rename(columns=rename_needed)
        warnings.append(f"Mapped column aliases: {rename_needed}")

    missing_core = [c for c in REQUIRED_CORE_COLUMNS if c not in out.columns]
    if missing_core:
        defaults = {
            "provider": "AWS",
            "region": "us-east-1",
            "instance_type": "m5.large",
            "workload_type": "Web Server",
            "cpu_usage_pct": 50.0,
            "memory_usage_pct": 50.0,
            "disk_io_mbps": 80.0,
            "network_in_mbps": 120.0,
            "network_out_mbps": 110.0,
            "uptime_hours": 18.0,
            "hourly_cost_usd": 0.0960,
            "total_cost_usd": np.nan,
        }
        for col in missing_core:
            out[col] = defaults[col]
        warnings.append(
            "Uploaded dataset was missing columns filled with sensible defaults: "
            + ", ".join(missing_core)
        )

    if "timestamp" not in out.columns:
        out["timestamp"] = pd.date_range(
            start="2025-07-01", periods=len(out), freq="h"
        )
        warnings.append("Missing 'timestamp' column; synthesized sequential hourly timestamps.")

    if "instance_id" not in out.columns:
        out["instance_id"] = [f"vm-{i:04d}" for i in range(1, len(out) + 1)]
        warnings.append("Missing 'instance_id' column; assigned sequential IDs.")

    return out, warnings


def derive_status_from_metrics(df: pd.DataFrame) -> pd.Series:
    """Fallback rule-based status labeling when uploaded CSV lacks a status column."""
    weighted = (
        0.52 * df["cpu_usage_pct"].astype(float)
        + 0.38 * df["memory_usage_pct"].astype(float)
        + 0.05 * np.minimum(df["disk_io_mbps"].astype(float) / 4.0, 100.0)
        + 0.05
        * np.minimum(
            (df["network_in_mbps"].astype(float) + df["network_out_mbps"].astype(float))
            / 8.0,
            100.0,
        )
    )
    return pd.Series(
        np.where(
            weighted < 33.0,
            "Underutilized",
            np.where(weighted > 71.0, "Overutilized", "Optimal"),
        ),
        index=df.index,
        name="status",
    )


def engineer_features(df: pd.DataFrame) -> pd.DataFrame:
    """Create domain-specific cloud utilization and cost optimization features."""
    out = df.copy()

    # Parse timestamp safely
    ts = pd.to_datetime(out["timestamp"], errors="coerce")
    if ts.isna().all():
        ts = pd.date_range(start="2025-07-01", periods=len(out), freq="h")
    else:
        median_ts = ts.dropna().sort_values().iloc[len(ts.dropna()) // 2]
        ts = ts.fillna(median_ts)
    out["timestamp"] = ts

    # Sort for meaningful rolling averages per instance
    out = out.sort_values(["instance_id", "timestamp"]).reset_index(drop=True)

    # Core derived metrics
    out["avg_utilization_pct"] = (
        0.5 * out["cpu_usage_pct"] + 0.5 * out["memory_usage_pct"]
    ).round(2)
    out["network_total_mbps"] = (
        out["network_in_mbps"] + out["network_out_mbps"]
    ).round(2)
    out["utilization_to_cost_ratio"] = (
        out["avg_utilization_pct"] / (out["hourly_cost_usd"] + 0.01)
    ).round(2)
    out["cpu_mem_ratio"] = (
        out["cpu_usage_pct"] / (out["memory_usage_pct"] + 1.0)
    ).round(3)
    out["idle_waste_flag"] = (
        (out["cpu_usage_pct"] < 25.0)
        & (out["memory_usage_pct"] < 35.0)
        & (out["uptime_hours"] >= 8.0)
    ).astype(int)
    out["resource_intensity_score"] = (
        0.45 * out["cpu_usage_pct"]
        + 0.35 * out["memory_usage_pct"]
        + 0.10 * np.minimum(out["disk_io_mbps"] / 5.0, 100.0)
        + 0.10 * np.minimum(out["network_total_mbps"] / 10.0, 100.0)
    ).round(2)

    # Rolling 3-period moving averages per instance
    out["cpu_rolling_mean_3"] = (
        out.groupby("instance_id")["cpu_usage_pct"]
        .transform(lambda s: s.rolling(window=3, min_periods=1).mean())
        .round(2)
    )
    out["mem_rolling_mean_3"] = (
        out.groupby("instance_id")["memory_usage_pct"]
        .transform(lambda s: s.rolling(window=3, min_periods=1).mean())
        .round(2)
    )
    out["cost_rolling_mean_3"] = (
        out.groupby("instance_id")["total_cost_usd"]
        .transform(lambda s: s.rolling(window=3, min_periods=1).mean())
        .round(4)
    )

    # Temporal indicators
    out["hour_of_day"] = out["timestamp"].dt.hour.astype(int)
    out["day_of_week"] = out["timestamp"].dt.dayofweek.astype(int)
    out["is_weekend"] = (out["day_of_week"] >= 5).astype(int)
    out["is_peak_hour"] = (
        (out["hour_of_day"] >= 9)
        & (out["hour_of_day"] <= 18)
        & (out["is_weekend"] == 0)
    ).astype(int)

    # Monthly cost projection (normalized from uptime window to ~30 days)
    daily_equivalent_cost = out["hourly_cost_usd"] * 24.0 * (
        np.clip(out["uptime_hours"], 1.0, 24.0) / 24.0
    )
    out["estimated_monthly_cost_usd"] = (daily_equivalent_cost * 30.0).round(2)

    # Re-sort chronologically for clean visualization
    out = out.sort_values("timestamp").reset_index(drop=True)
    return out


def clean_and_preprocess(
    raw_df: pd.DataFrame,
    iqr_factor: float = 1.5,
) -> tuple[pd.DataFrame, CleaningReport]:
    """Run full cleaning & feature engineering pipeline on a raw cloud metrics DataFrame."""
    report = CleaningReport(raw_rows=int(len(raw_df)), raw_cols=int(raw_df.shape[1]))

    df, warnings = validate_and_standardize_columns(raw_df)
    report.warnings.extend(warnings)
    report.missing_before = int(df.isna().sum().sum())

    # 1. Remove exact duplicate rows (ignoring synthesized sequential keys if originally missing)
    orig_cols_present = {
        str(c).strip().lower().replace(" ", "_") for c in raw_df.columns
    }
    dedup_subset = [
        c
        for c in df.columns
        if not (
            (c == "timestamp" and "timestamp" not in orig_cols_present)
            or (c == "instance_id" and "instance_id" not in orig_cols_present)
        )
    ]
    before_dedup = len(df)
    df = df.drop_duplicates(subset=dedup_subset if dedup_subset else None).reset_index(
        drop=True
    )
    report.duplicates_removed = int(before_dedup - len(df))

    # 2. Enforce numeric dtypes
    for col in NUMERIC_CLEAN_COLS:
        df[col] = pd.to_numeric(df[col], errors="coerce")

    # 3. Clean categorical text columns and fill missing values with mode
    for col in CATEGORICAL_FEATURES:
        missing_count = int(df[col].isna().sum())
        df[col] = df[col].astype("object")
        mode_vals = df[col].dropna().mode()
        fill_val = str(mode_vals.iloc[0]) if not mode_vals.empty else "Unknown"
        if missing_count > 0:
            report.imputed_columns[col] = missing_count
        df[col] = df[col].fillna(fill_val).astype(str).str.strip()

    # 4. Impute numeric columns with group-aware median (fallback to global median)
    for col in NUMERIC_CLEAN_COLS:
        missing_count = int(df[col].isna().sum())
        if missing_count > 0:
            report.imputed_columns[col] = missing_count
            if col == "total_cost_usd":
                computed = df["hourly_cost_usd"] * df["uptime_hours"]
                df[col] = df[col].fillna(computed)
            if col == "hourly_cost_usd":
                group_med = df.groupby(["provider", "instance_type"])[col].transform(
                    "median"
                )
                df[col] = df[col].fillna(group_med)
            else:
                group_med = df.groupby("workload_type")[col].transform("median")
                df[col] = df[col].fillna(group_med)
            global_med = df[col].median()
            if pd.isna(global_med):
                global_med = 0.0
            df[col] = df[col].fillna(global_med)

    # Ensure valid physical bounds on utilization and uptime
    df["cpu_usage_pct"] = df["cpu_usage_pct"].clip(0.5, 100.0)
    df["memory_usage_pct"] = df["memory_usage_pct"].clip(0.5, 100.0)
    df["uptime_hours"] = df["uptime_hours"].clip(0.5, 24.0)
    df["disk_io_mbps"] = df["disk_io_mbps"].clip(0.1, None)
    df["network_in_mbps"] = df["network_in_mbps"].clip(0.1, None)
    df["network_out_mbps"] = df["network_out_mbps"].clip(0.1, None)
    df["hourly_cost_usd"] = df["hourly_cost_usd"].clip(0.005, None)
    df["total_cost_usd"] = df["total_cost_usd"].clip(0.01, None)

    # 5. Cap extreme outliers using IQR winsorization
    for col in OUTLIER_IQR_COLS:
        q1 = float(df[col].quantile(0.25))
        q3 = float(df[col].quantile(0.75))
        iqr = q3 - q1
        if iqr <= 0:
            report.outliers_capped_by_col[col] = 0
            continue
        lower = max(0.0, q1 - iqr_factor * iqr)
        upper = q3 + iqr_factor * iqr
        n_outliers = int(((df[col] < lower) | (df[col] > upper)).sum())
        df[col] = df[col].clip(lower=lower, upper=upper)
        report.outliers_capped_by_col[col] = n_outliers
        report.total_outliers_capped += n_outliers

    # 6. Clean or derive target status column
    valid_statuses = {"Underutilized", "Optimal", "Overutilized"}
    if "status" not in df.columns or df["status"].isna().all():
        df["status"] = derive_status_from_metrics(df)
        report.derived_status_created = True
    else:
        df["status"] = df["status"].astype(str).str.strip().str.title()
        invalid_mask = ~df["status"].isin(valid_statuses)
        if invalid_mask.any():
            derived = derive_status_from_metrics(df.loc[invalid_mask])
            df.loc[invalid_mask, "status"] = derived
            report.warnings.append(
                f"Filled {int(invalid_mask.sum())} missing/unknown status labels using utilization rules."
            )

    # 7. Feature engineering
    df = engineer_features(df)

    report.missing_after = int(df.isna().sum().sum())
    report.clean_rows = int(len(df))
    report.clean_cols = int(df.shape[1])
    return df, report


def build_feature_artifacts(
    clean_df: pd.DataFrame,
) -> dict[str, Any]:
    """Fit encoders, scalers, and pricing lookup tables on the cleaned dataset."""
    ohe = OneHotEncoder(handle_unknown="ignore", sparse_output=False)
    ohe.fit(clean_df[CATEGORICAL_FEATURES])

    clf_scaler = StandardScaler()
    clf_scaler.fit(clean_df[CLASSIFICATION_NUMERIC_FEATURES])

    reg_scaler = StandardScaler()
    reg_scaler.fit(clean_df[REGRESSION_NUMERIC_FEATURES])

    # Build lookup table for typical hourly rates during live inference
    rate_by_exact = (
        clean_df.groupby(["provider", "region", "instance_type"])["hourly_cost_usd"]
        .median()
        .to_dict()
    )
    rate_by_type = (
        clean_df.groupby(["provider", "instance_type"])["hourly_cost_usd"]
        .median()
        .to_dict()
    )
    rate_by_provider = (
        clean_df.groupby("provider")["hourly_cost_usd"].median().to_dict()
    )

    cat_feature_names = list(ohe.get_feature_names_out(CATEGORICAL_FEATURES))

    # Provider -> region & instance mappings for UI dropdowns
    provider_regions = (
        clean_df.groupby("provider")["region"]
        .unique()
        .apply(lambda x: sorted(list(x)))
        .to_dict()
    )
    provider_instances = (
        clean_df.groupby("provider")["instance_type"]
        .unique()
        .apply(lambda x: sorted(list(x)))
        .to_dict()
    )
    workload_types = sorted(clean_df["workload_type"].unique().tolist())

    return {
        "encoder": ohe,
        "clf_scaler": clf_scaler,
        "reg_scaler": reg_scaler,
        "categorical_features": CATEGORICAL_FEATURES,
        "encoded_cat_names": cat_feature_names,
        "clf_numeric_features": CLASSIFICATION_NUMERIC_FEATURES,
        "reg_numeric_features": REGRESSION_NUMERIC_FEATURES,
        "clf_feature_names": CLASSIFICATION_NUMERIC_FEATURES + cat_feature_names,
        "reg_feature_names": REGRESSION_NUMERIC_FEATURES + cat_feature_names,
        "rate_by_exact": {f"{k[0]}|{k[1]}|{k[2]}": float(v) for k, v in rate_by_exact.items()},
        "rate_by_type": {f"{k[0]}|{k[1]}": float(v) for k, v in rate_by_type.items()},
        "rate_by_provider": {str(k): float(v) for k, v in rate_by_provider.items()},
        "provider_regions": provider_regions,
        "provider_instances": provider_instances,
        "workload_types": workload_types,
    }


def transform_features(
    df: pd.DataFrame,
    artifacts: dict[str, Any],
    task: str = "classification",
) -> pd.DataFrame:
    """Transform a feature-engineered DataFrame using saved encoder & scaler artifacts."""
    if task == "classification":
        num_cols = artifacts["clf_numeric_features"]
        scaler = artifacts["clf_scaler"]
        feat_names = artifacts["clf_feature_names"]
    elif task == "regression":
        num_cols = artifacts["reg_numeric_features"]
        scaler = artifacts["reg_scaler"]
        feat_names = artifacts["reg_feature_names"]
    else:
        raise ValueError(f"Unsupported task: {task}")

    num_scaled = scaler.transform(df[num_cols])
    cat_encoded = artifacts["encoder"].transform(df[artifacts["categorical_features"]])
    combined = np.hstack([num_scaled, cat_encoded])
    return pd.DataFrame(combined, columns=feat_names, index=df.index)


def lookup_hourly_rate(
    provider: str,
    region: str,
    instance_type: str,
    artifacts: dict[str, Any],
) -> float:
    """Estimate baseline hourly USD cost from fitted dataset lookup tables."""
    exact_key = f"{provider}|{region}|{instance_type}"
    if exact_key in artifacts["rate_by_exact"]:
        return float(artifacts["rate_by_exact"][exact_key])
    type_key = f"{provider}|{instance_type}"
    if type_key in artifacts["rate_by_type"]:
        return float(artifacts["rate_by_type"][type_key])
    if provider in artifacts["rate_by_provider"]:
        return float(artifacts["rate_by_provider"][provider])
    return float(FALLBACK_INSTANCE_RATES.get(provider, 0.15))


def build_single_inference_row(
    payload: dict[str, Any],
    artifacts: dict[str, Any],
) -> pd.DataFrame:
    """Construct a single feature-engineered row from Streamlit live predictor inputs."""
    provider = str(payload["provider"])
    region = str(payload["region"])
    instance_type = str(payload["instance_type"])
    workload_type = str(payload["workload_type"])

    cpu = float(payload["cpu_usage_pct"])
    mem = float(payload["memory_usage_pct"])
    disk_io = float(payload["disk_io_mbps"])
    net_in = float(payload["network_in_mbps"])
    net_out = float(payload["network_out_mbps"])
    uptime = float(payload["uptime_hours"])

    hourly_cost = payload.get("hourly_cost_usd")
    if hourly_cost is None or float(hourly_cost) <= 0:
        hourly_cost = lookup_hourly_rate(provider, region, instance_type, artifacts)
    else:
        hourly_cost = float(hourly_cost)

    hour_of_day = int(payload.get("hour_of_day", 14))
    day_of_week = int(payload.get("day_of_week", 2))
    is_weekend = int(day_of_week >= 5)
    is_peak_hour = int(9 <= hour_of_day <= 18 and is_weekend == 0)

    avg_util = 0.5 * cpu + 0.5 * mem
    net_total = net_in + net_out
    util_to_cost = avg_util / (hourly_cost + 0.01)
    cpu_mem_ratio = cpu / (mem + 1.0)
    idle_waste_flag = int(cpu < 25.0 and mem < 35.0 and uptime >= 8.0)
    resource_intensity = (
        0.45 * cpu
        + 0.35 * mem
        + 0.10 * min(disk_io / 5.0, 100.0)
        + 0.10 * min(net_total / 10.0, 100.0)
    )

    row = {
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
        "avg_utilization_pct": avg_util,
        "network_total_mbps": net_total,
        "utilization_to_cost_ratio": util_to_cost,
        "cpu_mem_ratio": cpu_mem_ratio,
        "idle_waste_flag": idle_waste_flag,
        "resource_intensity_score": resource_intensity,
        # Single-point inference uses current readings as moving-average proxy
        "cpu_rolling_mean_3": cpu,
        "mem_rolling_mean_3": mem,
        "hour_of_day": hour_of_day,
        "day_of_week": day_of_week,
        "is_weekend": is_weekend,
        "is_peak_hour": is_peak_hour,
    }
    return pd.DataFrame([row])
