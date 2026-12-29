"""Actionable cloud cost-optimization recommendation engine and report builder."""

from __future__ import annotations

from typing import Any
import numpy as np
import pandas as pd


DOWNSIZE_MAP = {
    # AWS
    "g4dn.xlarge": "c5.2xlarge",
    "c5.2xlarge": "m5.xlarge",
    "r5.xlarge": "m5.large",
    "m5.xlarge": "m5.large",
    "m5.large": "t3.medium",
    "t3.medium": "t3.small (or consolidate)",
    # Azure
    "NC4as_T4_v3": "F8s_v2",
    "F8s_v2": "D4s_v3",
    "E4s_v3": "D2s_v3",
    "D4s_v3": "D2s_v3",
    "D2s_v3": "B2ms",
    "B2ms": "B1ms (or consolidate)",
    # GCP
    "g2-standard-4": "c2-standard-8",
    "c2-standard-8": "n2-standard-4",
    "n2-highmem-4": "n2-standard-2",
    "n2-standard-4": "n2-standard-2",
    "n2-standard-2": "e2-medium",
    "e2-medium": "e2-small (or consolidate)",
}

UPSIZE_MAP = {
    # AWS
    "t3.medium": "m5.large",
    "m5.large": "m5.xlarge",
    "m5.xlarge": "c5.2xlarge",
    "r5.xlarge": "r5.2xlarge",
    "c5.2xlarge": "c5.4xlarge",
    "g4dn.xlarge": "g4dn.2xlarge",
    # Azure
    "B2ms": "D2s_v3",
    "D2s_v3": "D4s_v3",
    "D4s_v3": "F8s_v2",
    "E4s_v3": "E8s_v3",
    "F8s_v2": "F16s_v2",
    "NC4as_T4_v3": "NC8as_T4_v3",
    # GCP
    "e2-medium": "n2-standard-2",
    "n2-standard-2": "n2-standard-4",
    "n2-standard-4": "c2-standard-8",
    "n2-highmem-4": "n2-highmem-8",
    "c2-standard-8": "c2-standard-16",
    "g2-standard-4": "g2-standard-8",
}


def generate_instance_recommendation(
    status: str,
    cpu_pct: float,
    mem_pct: float,
    uptime_hours: float,
    hourly_cost_usd: float,
    instance_type: str,
    workload_type: str,
) -> dict[str, Any]:
    """Generate concrete optimization action, rationale, and estimated monthly savings."""
    monthly_cost = hourly_cost_usd * uptime_hours * 30.0
    actions: list[str] = []
    priority = "Low"
    savings_pct = 0.0

    if status == "Underutilized":
        if cpu_pct < 20.0 and mem_pct < 30.0 and workload_type in {"Dev/Test", "Batch Job"}:
            priority = "High"
            savings_pct = 0.55
            actions.append(
                f"Schedule auto-shutdown during off-hours/weekends (target ~{max(4.0, uptime_hours * 0.45):.0f} hrs/day)."
            )
            target_vm = DOWNSIZE_MAP.get(instance_type, "next smaller tier")
            actions.append(f"Downsize instance from `{instance_type}` to `{target_vm}`.")
            summary = "Auto-Shutdown + Downsize"
        elif cpu_pct < 25.0 and mem_pct < 35.0:
            priority = "High"
            savings_pct = 0.45
            target_vm = DOWNSIZE_MAP.get(instance_type, "next smaller tier")
            actions.append(f"Downsize instance from `{instance_type}` to `{target_vm}`.")
            actions.append("Evaluate workload consolidation or serverless/container migration.")
            summary = "Downsize Instance"
        else:
            priority = "Medium"
            savings_pct = 0.30
            target_vm = DOWNSIZE_MAP.get(instance_type, "next smaller tier")
            actions.append(
                f"Right-size compute from `{instance_type}` to `{target_vm}` to improve CPU/memory efficiency."
            )
            if uptime_hours >= 18.0:
                actions.append("Apply 1-year Savings Plan / Spot mix for non-critical replicas.")
            summary = "Right-Size Instance"
    elif status == "Overutilized":
        priority = "High"
        # Overutilized instances risk SLA breaches; proactive scaling reduces burst/overage fees
        savings_pct = 0.12 if uptime_hours >= 16.0 else 0.08
        target_vm = UPSIZE_MAP.get(instance_type, "next larger compute tier")
        actions.append(
            f"Scale horizontally with Auto Scaling Groups (2+ replicas) or upsize `{instance_type}` -> `{target_vm}`."
        )
        actions.append(
            "Enable caching (Redis/CDN) and set CPU/memory alerts at 75% to avoid throttling."
        )
        if uptime_hours >= 20.0:
            actions.append(
                "Pair upgraded baseline capacity with a Reserved Instance commitment (~25% lower hourly rate vs. burst On-Demand)."
            )
        summary = "Auto-Scale / Upsize"
    else:  # Optimal
        if uptime_hours >= 18.0 and workload_type in {"Web Server", "Database", "API Gateway", "Analytics"}:
            priority = "Medium"
            savings_pct = 0.28
            actions.append(
                "Switch steady-state workload from On-Demand to 1-Year Reserved Instance / Committed Use Discount."
            )
            actions.append("Maintain current instance sizing; utilization is well balanced.")
            summary = "Switch to Reserved Instance"
        else:
            priority = "Low"
            savings_pct = 0.10
            actions.append(
                "Maintain current right-sized configuration and monitor weekly drift."
            )
            if workload_type == "Batch Job":
                actions.append("Consider Spot/Preemptible capacity for fault-tolerant batch runs.")
            summary = "Maintain & Monitor"

    est_savings = round(monthly_cost * savings_pct, 2)
    return {
        "status": status,
        "priority": priority,
        "primary_action": summary,
        "actions": actions,
        "estimated_monthly_cost_usd": round(monthly_cost, 2),
        "estimated_monthly_savings_usd": est_savings,
        "savings_pct": round(savings_pct * 100.0, 1),
        "optimized_monthly_cost_usd": round(max(0.0, monthly_cost - est_savings), 2),
    }


def enrich_dataframe_with_recommendations(df: pd.DataFrame) -> pd.DataFrame:
    """Attach recommendation action, priority, and estimated savings to every row."""
    out = df.copy()

    # Vectorized monthly cost estimate matching single-row logic
    monthly_cost = (
        out["hourly_cost_usd"].astype(float)
        * out["uptime_hours"].astype(float)
        * 30.0
    )

    actions = []
    priorities = []
    savings_pcts = []
    details = []

    for status, cpu, mem, uptime, inst_type, workload in zip(
        out["status"].astype(str),
        out["cpu_usage_pct"].astype(float),
        out["memory_usage_pct"].astype(float),
        out["uptime_hours"].astype(float),
        out["instance_type"].astype(str),
        out["workload_type"].astype(str),
    ):
        rec = generate_instance_recommendation(
            status=status,
            cpu_pct=cpu,
            mem_pct=mem,
            uptime_hours=uptime,
            hourly_cost_usd=0.0,
            instance_type=inst_type,
            workload_type=workload,
        )
        actions.append(rec["primary_action"])
        priorities.append(rec["priority"])
        savings_pcts.append(rec["savings_pct"] / 100.0)
        details.append(" | ".join(rec["actions"]))

    out["monthly_cost_est_usd"] = np.round(monthly_cost, 2)
    out["recommendation_action"] = actions
    out["optimization_priority"] = priorities
    out["savings_pct_est"] = np.round(np.array(savings_pcts) * 100.0, 1)
    out["estimated_monthly_savings_usd"] = np.round(
        monthly_cost.to_numpy() * np.array(savings_pcts), 2
    )
    out["recommendation_detail"] = details
    return out


def build_text_summary_report(
    analyzed_df: pd.DataFrame,
    metrics_data: dict[str, Any] | None = None,
) -> str:
    """Build a crisp downloadable plain-text executive summary report."""
    # Aggregate to unique instances for realistic fleet-level monthly cost summary
    vm_summary = (
        analyzed_df.groupby(
            ["instance_id", "provider", "region", "instance_type", "workload_type"],
            as_index=False,
        )
        .agg(
            avg_cpu=("cpu_usage_pct", "mean"),
            avg_mem=("memory_usage_pct", "mean"),
            monthly_cost=("monthly_cost_est_usd", "mean"),
            monthly_savings=("estimated_monthly_savings_usd", "mean"),
            top_action=(
                "recommendation_action",
                lambda s: s.mode().iloc[0] if not s.empty else "Monitor",
            ),
            dominant_status=(
                "status",
                lambda s: s.mode().iloc[0] if not s.empty else "Optimal",
            ),
        )
        .sort_values("monthly_savings", ascending=False)
    )

    total_monthly_cost = float(vm_summary["monthly_cost"].sum())
    total_monthly_savings = float(vm_summary["monthly_savings"].sum())
    savings_ratio = (
        (total_monthly_savings / total_monthly_cost * 100.0)
        if total_monthly_cost > 0
        else 0.0
    )

    status_counts = analyzed_df["status"].value_counts().to_dict()
    provider_cost = (
        vm_summary.groupby("provider")[["monthly_cost", "monthly_savings"]]
        .sum()
        .round(2)
    )

    lines = [
        "=" * 72,
        "CLOUD RESOURCE UTILIZATION & COST OPTIMIZATION SYSTEM",
        "Executive Summary Report | T.Y. B.Tech IT (Sem V) | ZCOER, Pune",
        "Course: IT3107 - Data Analytics Mini Project (Unit 4)",
        "=" * 72,
        "",
        "1. FLEET OVERVIEW",
        f"   Analyzed Records        : {len(analyzed_df):,}",
        f"   Unique Cloud Instances  : {len(vm_summary):,}",
        f"   Average CPU Utilization : {analyzed_df['cpu_usage_pct'].mean():.2f}%",
        f"   Average Memory Usage    : {analyzed_df['memory_usage_pct'].mean():.2f}%",
        f"   Est. Total Monthly Cost : ${total_monthly_cost:,.2f}",
        f"   Est. Monthly Savings    : ${total_monthly_savings:,.2f} ({savings_ratio:.1f}%)",
        "",
        "2. UTILIZATION STATUS DISTRIBUTION (RECORDS)",
    ]
    for st in ["Underutilized", "Optimal", "Overutilized"]:
        cnt = status_counts.get(st, 0)
        pct = (cnt / len(analyzed_df) * 100.0) if len(analyzed_df) > 0 else 0.0
        lines.append(f"   - {st:<15}: {cnt:,} ({pct:.1f}%)")

    lines.extend(["", "3. PROVIDER-WISE MONTHLY COST & SAVINGS"])
    for prov, row in provider_cost.iterrows():
        lines.append(
            f"   - {prov:<8}: Cost ${row['monthly_cost']:>10,.2f} | Potential Savings ${row['monthly_savings']:>9,.2f}"
        )

    if metrics_data:
        best_clf = metrics_data.get("best_classification_model", "N/A")
        best_reg = metrics_data.get("best_regression_model", "N/A")
        clf_scores = (
            metrics_data.get("classification_models", {})
            .get(best_clf, {})
            .get("test_metrics", {})
        )
        reg_scores = (
            metrics_data.get("regression_models", {})
            .get(best_reg, {})
            .get("test_metrics", {})
        )
        lines.extend(
            [
                "",
                "4. MACHINE LEARNING MODEL SUMMARY",
                f"   Best Status Classifier  : {best_clf}",
                f"     Accuracy={clf_scores.get('accuracy', 0):.4f}, F1={clf_scores.get('f1_weighted', 0):.4f}, ROC-AUC={clf_scores.get('roc_auc_ovr', 0):.4f}",
                f"   Best Cost Regressor     : {best_reg}",
                f"     R2={reg_scores.get('r2', 0):.4f}, MAE=${reg_scores.get('mae', 0):.4f}, RMSE=${reg_scores.get('rmse', 0):.4f}",
            ]
        )

    lines.extend(["", "5. TOP 10 INSTANCES BY POTENTIAL MONTHLY SAVINGS"])
    lines.append(
        f"   {'Instance':<12} {'Provider':<7} {'Type':<14} {'Status':<14} {'Cost/Mo':>10} {'Save/Mo':>10}  Action"
    )
    lines.append("   " + "-" * 92)
    for _, r in vm_summary.head(10).iterrows():
        lines.append(
            f"   {r['instance_id']:<12} {r['provider']:<7} {r['instance_type']:<14} "
            f"{r['dominant_status']:<14} ${r['monthly_cost']:>9,.2f} ${r['monthly_savings']:>9,.2f}  {r['top_action']}"
        )

    lines.extend(["", "=" * 72, "End of Report", "=" * 72])
    return "\n".join(lines)
