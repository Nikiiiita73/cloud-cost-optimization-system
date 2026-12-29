"""Advanced FinOps analytics helpers: scoring, anomaly detection, ROI simulation, and HTML reporting."""

from __future__ import annotations

from datetime import datetime
from typing import Any

import numpy as np
import pandas as pd


def compute_finops_efficiency_score(df: pd.DataFrame) -> dict[str, Any]:
    """Compute a composite 0-100 Cloud FinOps Efficiency Score from fleet telemetry."""
    if df.empty:
        return {"score": 0.0, "grade": "N/A", "breakdown": {}}

    status_counts = df["status"].value_counts(normalize=True)
    optimal_share = float(status_counts.get("Optimal", 0.0))
    under_share = float(status_counts.get("Underutilized", 0.0))
    over_share = float(status_counts.get("Overutilized", 0.0))
    idle_rate = float(df["idle_waste_flag"].mean()) if "idle_waste_flag" in df.columns else 0.0

    # Score components (weighted to 100)
    rightsize_score = optimal_share * 45.0 + (1.0 - min(1.0, under_share * 1.3)) * 15.0
    reliability_score = (1.0 - min(1.0, over_share * 1.8)) * 20.0
    waste_control_score = (1.0 - min(1.0, idle_rate * 2.0)) * 20.0

    total = float(np.clip(rightsize_score + reliability_score + waste_control_score, 0.0, 100.0))

    if total >= 85:
        grade = "A (Optimized)"
    elif total >= 72:
        grade = "B (Good)"
    elif total >= 58:
        grade = "C (Needs Tuning)"
    elif total >= 45:
        grade = "D (High Waste)"
    else:
        grade = "F (Critical)"

    return {
        "score": round(total, 1),
        "grade": grade,
        "breakdown": {
            "Right-Sizing (60 pts)": round(rightsize_score, 1),
            "SLA Headroom (20 pts)": round(reliability_score, 1),
            "Idle Waste Control (20 pts)": round(waste_control_score, 1),
        },
    }


def compute_data_quality_score(raw_df: pd.DataFrame, cleaning_report: Any) -> dict[str, Any]:
    """Compute a 0-100 data quality score on the raw ingested dataset."""
    total_cells = max(1, int(raw_df.shape[0] * raw_df.shape[1]))
    missing_ratio = float(cleaning_report.missing_before) / total_cells
    dup_ratio = float(cleaning_report.duplicates_removed) / max(1, int(cleaning_report.raw_rows))
    outlier_ratio = float(cleaning_report.total_outliers_capped) / max(1, int(cleaning_report.clean_rows) * 5)

    completeness = max(0.0, (1.0 - missing_ratio * 3.0) * 100.0)
    uniqueness = max(0.0, (1.0 - dup_ratio * 4.0) * 100.0)
    consistency = max(0.0, (1.0 - outlier_ratio * 3.0) * 100.0)

    overall = round(0.40 * completeness + 0.30 * uniqueness + 0.30 * consistency, 1)
    return {
        "overall": overall,
        "completeness": round(completeness, 1),
        "uniqueness": round(uniqueness, 1),
        "consistency": round(consistency, 1),
    }


def detect_anomalies_and_waste(
    df: pd.DataFrame,
    z_threshold: float = 2.5,
    idle_cpu_max: float = 25.0,
    idle_mem_max: float = 35.0,
    idle_min_uptime: float = 12.0,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Detect statistical metric anomalies (Z-score) and chronically idle zombie VMs."""
    work = df.copy()

    def _safe_z(series: pd.Series) -> pd.Series:
        std = float(series.std())
        if std <= 1e-9 or np.isnan(std):
            return pd.Series(0.0, index=series.index)
        return (series - float(series.mean())) / std

    work["z_cost"] = _safe_z(work["total_cost_usd"])
    work["z_cpu"] = _safe_z(work["cpu_usage_pct"])
    work["z_disk"] = _safe_z(work["disk_io_mbps"])
    work["z_net"] = _safe_z(work["network_total_mbps"])

    alert_rows = []
    for _, r in work.iterrows():
        checks = [
            ("Cost Surge", r["z_cost"], f"${r['total_cost_usd']:.2f} slice cost", "Audit egress/IOPS burst & review instance class"),
            ("CPU Spike", r["z_cpu"], f"{r['cpu_usage_pct']:.1f}% CPU", "Enable auto-scaling or check runaway processes"),
            ("Disk I/O Burst", r["z_disk"], f"{r['disk_io_mbps']:.1f} MB/s Disk", "Tune storage throughput / add read cache"),
            ("Network Burst", r["z_net"], f"{r['network_total_mbps']:.1f} MB/s Net", "Inspect traffic spike or enable CDN offloading"),
        ]
        for inc_type, z_val, metric_text, action in checks:
            if abs(float(z_val)) >= z_threshold and (inc_type != "CPU Spike" or z_val > 0):
                sev = "CRITICAL" if abs(float(z_val)) >= (z_threshold + 1.0) else "WARNING"
                alert_rows.append(
                    {
                        "Timestamp": r["timestamp"],
                        "Instance ID": r["instance_id"],
                        "Provider": r["provider"],
                        "Region": r["region"],
                        "Workload": r["workload_type"],
                        "Incident Type": inc_type,
                        "Severity": sev,
                        "Observed Value": metric_text,
                        "Z-Score": round(float(z_val), 2),
                        "Remediation": action,
                    }
                )

    alerts_df = pd.DataFrame(alert_rows)
    if not alerts_df.empty:
        sev_order = {"CRITICAL": 0, "WARNING": 1, "INFO": 2}
        alerts_df["_ord"] = alerts_df["Severity"].map(sev_order).fillna(3)
        alerts_df = (
            alerts_df.sort_values(["_ord", "Z-Score"], ascending=[True, False])
            .drop(columns=["_ord"])
            .reset_index(drop=True)
        )

    # Identify Zombie / Idle Waste VMs
    vm_agg = (
        work.groupby(
            ["instance_id", "provider", "region", "instance_type", "workload_type"],
            as_index=False,
        )
        .agg(
            avg_cpu=("cpu_usage_pct", "mean"),
            avg_mem=("memory_usage_pct", "mean"),
            avg_uptime=("uptime_hours", "mean"),
            avg_hourly=("hourly_cost_usd", "mean"),
            monthly_cost=("monthly_cost_est_usd", "mean"),
            records=("timestamp", "count"),
        )
    )
    zombie_mask = (
        (vm_agg["avg_cpu"] <= idle_cpu_max)
        & (vm_agg["avg_mem"] <= idle_mem_max)
        & (vm_agg["avg_uptime"] >= idle_min_uptime)
    )
    zombies_df = vm_agg.loc[zombie_mask].copy()
    if not zombies_df.empty:
        # Assume conservative 50% avoidable waste via auto-shutdown/downsize
        zombies_df["daily_waste_usd"] = (zombies_df["monthly_cost"] / 30.0 * 0.50).round(2)
        zombies_df["monthly_waste_usd"] = (zombies_df["monthly_cost"] * 0.50).round(2)
        zombies_df["annual_waste_usd"] = (zombies_df["monthly_cost"] * 12.0 * 0.50).round(2)
        zombies_df = zombies_df.sort_values("monthly_waste_usd", ascending=False).reset_index(drop=True)

    return alerts_df, zombies_df


def run_what_if_simulation(
    vm_summary_df: pd.DataFrame,
    ri_adoption_pct: float,
    autoshutdown_pct: float,
    rightsize_pct: float,
    optimize_region: bool,
    annual_growth_pct: float,
) -> dict[str, Any]:
    """Simulate FinOps cost-optimization levers and produce a 12-month projection."""
    sim = vm_summary_df.copy()

    high_cost_regions = {
        "eu-west-1": 0.08,
        "westeurope": 0.09,
        "europe-west1": 0.07,
        "ap-south-1": 0.05,
        "centralindia": 0.06,
        "asia-south1": 0.04,
    }

    ri_savings = np.where(
        sim["dominant_status"] == "Optimal",
        sim["monthly_cost"] * 0.28 * (ri_adoption_pct / 100.0),
        0.0,
    )
    shutdown_savings = np.where(
        sim["workload_type"].isin(["Dev/Test", "Batch Job"])
        & (sim["dominant_status"] == "Underutilized"),
        sim["monthly_cost"] * 0.35 * (autoshutdown_pct / 100.0),
        0.0,
    )
    rightsize_savings = np.where(
        sim["dominant_status"] == "Underutilized",
        sim["monthly_cost"] * 0.26 * (rightsize_pct / 100.0),
        0.0,
    )
    if optimize_region:
        reg_disc = sim["region"].map(high_cost_regions).fillna(0.0).to_numpy()
        region_savings = sim["monthly_cost"].to_numpy() * reg_disc
    else:
        region_savings = np.zeros(len(sim))

    # Cap combined savings per VM at 70% to avoid unrealistic double counting
    raw_total_save = ri_savings + shutdown_savings + rightsize_savings + region_savings
    capped_save = np.minimum(raw_total_save, sim["monthly_cost"].to_numpy() * 0.70)
    scale_factor = np.where(raw_total_save > 0, capped_save / np.maximum(raw_total_save, 1e-9), 0.0)

    sim["ri_savings"] = ri_savings * scale_factor
    sim["shutdown_savings"] = shutdown_savings * scale_factor
    sim["rightsize_savings"] = rightsize_savings * scale_factor
    sim["region_savings"] = region_savings * scale_factor
    sim["total_savings"] = capped_save
    sim["optimized_monthly_cost"] = np.maximum(0.0, sim["monthly_cost"] - capped_save)

    baseline_monthly = float(sim["monthly_cost"].sum())
    optimized_monthly = float(sim["optimized_monthly_cost"].sum())
    total_monthly_savings = float(sim["total_savings"].sum())

    # 12-month growth-adjusted projection
    monthly_growth = (1.0 + annual_growth_pct / 100.0) ** (1.0 / 12.0) - 1.0
    months = []
    cum_savings = 0.0
    for m in range(1, 13):
        factor = (1.0 + monthly_growth) ** (m - 1)
        b_cost = baseline_monthly * factor
        o_cost = optimized_monthly * factor
        m_save = b_cost - o_cost
        cum_savings += m_save
        months.append(
            {
                "Month": f"M{m}",
                "Baseline Spend ($)": round(b_cost, 2),
                "Optimized Spend ($)": round(o_cost, 2),
                "Monthly Savings ($)": round(m_save, 2),
                "Cumulative Savings ($)": round(cum_savings, 2),
            }
        )

    projection_df = pd.DataFrame(months)
    annual_baseline = float(projection_df["Baseline Spend ($)"].sum())
    annual_optimized = float(projection_df["Optimized Spend ($)"].sum())
    annual_savings = annual_baseline - annual_optimized

    breakdown = {
        "Reserved Instances / CUD": round(float(sim["ri_savings"].sum()) * 12.0, 2),
        "Off-Hours Auto-Shutdown": round(float(sim["shutdown_savings"].sum()) * 12.0, 2),
        "Instance Right-Sizing": round(float(sim["rightsize_savings"].sum()) * 12.0, 2),
        "Region Migration": round(float(sim["region_savings"].sum()) * 12.0, 2),
    }

    provider_compare = (
        sim.groupby("provider", as_index=False)[["monthly_cost", "optimized_monthly_cost", "total_savings"]]
        .sum()
        .round(2)
    )

    return {
        "baseline_monthly": round(baseline_monthly, 2),
        "optimized_monthly": round(optimized_monthly, 2),
        "monthly_savings": round(total_monthly_savings, 2),
        "savings_pct": round((total_monthly_savings / baseline_monthly * 100.0) if baseline_monthly > 0 else 0.0, 1),
        "annual_baseline": round(annual_baseline, 2),
        "annual_optimized": round(annual_optimized, 2),
        "annual_savings": round(annual_savings, 2),
        "breakdown_annual": breakdown,
        "projection_df": projection_df,
        "provider_compare": provider_compare,
    }


def build_html_executive_report(
    analyzed_df: pd.DataFrame,
    vm_summary_df: pd.DataFrame,
    metrics_data: dict[str, Any],
    efficiency: dict[str, Any],
) -> str:
    """Build a standalone, print-ready styled HTML Executive Report."""
    total_cost = float(vm_summary_df["monthly_cost"].sum())
    total_savings = float(vm_summary_df["monthly_savings"].sum())
    savings_pct = (total_savings / total_cost * 100.0) if total_cost > 0 else 0.0
    under_vms = int((vm_summary_df["dominant_status"] == "Underutilized").sum())
    over_vms = int((vm_summary_df["dominant_status"] == "Overutilized").sum())

    best_clf = metrics_data.get("best_classification_model", "N/A")
    best_reg = metrics_data.get("best_regression_model", "N/A")
    clf_m = metrics_data.get("classification_models", {}).get(best_clf, {}).get("test_metrics", {})
    reg_m = metrics_data.get("regression_models", {}).get(best_reg, {}).get("test_metrics", {})

    rows_html = []
    for _, r in vm_summary_df.head(15).iterrows():
        status_cls = (
            "st-under"
            if r["dominant_status"] == "Underutilized"
            else "st-over"
            if r["dominant_status"] == "Overutilized"
            else "st-opt"
        )
        rows_html.append(
            f"<tr>"
            f"<td><strong>{r['instance_id']}</strong></td>"
            f"<td>{r['provider']}</td>"
            f"<td>{r['region']}</td>"
            f"<td>{r['instance_type']}</td>"
            f"<td>{r['workload_type']}</td>"
            f"<td><span class='badge {status_cls}'>{r['dominant_status']}</span></td>"
            f"<td style='text-align:right'>{r['avg_cpu']:.1f}%</td>"
            f"<td style='text-align:right'>${r['monthly_cost']:,.2f}</td>"
            f"<td style='text-align:right;color:#059669;font-weight:600'>${r['monthly_savings']:,.2f}</td>"
            f"<td>{r['top_action']}</td>"
            f"</tr>"
        )

    prov_rows = []
    prov_agg = (
        vm_summary_df.groupby("provider", as_index=False)[["monthly_cost", "monthly_savings"]]
        .sum()
        .sort_values("monthly_cost", ascending=False)
    )
    for _, r in prov_agg.iterrows():
        pct = (r["monthly_savings"] / r["monthly_cost"] * 100.0) if r["monthly_cost"] > 0 else 0.0
        prov_rows.append(
            f"<tr><td><strong>{r['provider']}</strong></td>"
            f"<td style='text-align:right'>${r['monthly_cost']:,.2f}</td>"
            f"<td style='text-align:right;color:#059669;font-weight:600'>${r['monthly_savings']:,.2f}</td>"
            f"<td style='text-align:right'>{pct:.1f}%</td></tr>"
        )

    generated_ts = datetime.now().strftime("%Y-%m-%d %H:%M")
    return f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8">
<title>Cloud FinOps Executive Report — IT3107</title>
<style>
  body {{ font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif; color: #0f172a; background: #f8fafc; margin: 0; padding: 32px; }}
  .container {{ max-width: 1080px; margin: auto; background: #ffffff; border-radius: 14px; box-shadow: 0 10px 30px rgba(15,23,42,0.08); overflow: hidden; }}
  .header {{ background: linear-gradient(120deg, #0b1120 0%, #1e3a8a 60%, #0369a1 100%); color: #ffffff; padding: 34px 40px; }}
  .header h1 {{ margin: 6px 0; font-size: 26px; }}
  .header p {{ margin: 0; opacity: 0.88; font-size: 14px; }}
  .pill {{ display: inline-block; background: rgba(255,255,255,0.18); padding: 4px 12px; border-radius: 999px; font-size: 11px; letter-spacing: 0.05em; font-weight: 600; }}
  .section {{ padding: 26px 40px; border-bottom: 1px solid #e2e8f0; }}
  .kpi-grid {{ display: grid; grid-template-columns: repeat(4, 1fr); gap: 16px; margin-top: 10px; }}
  .kpi {{ border: 1px solid #e2e8f0; border-top: 4px solid #2563eb; border-radius: 10px; padding: 14px 16px; background: #f8fafc; }}
  .kpi.green {{ border-top-color: #10b981; }}
  .kpi.amber {{ border-top-color: #f59e0b; }}
  .kpi.indigo {{ border-top-color: #4f46e5; }}
  .kpi-label {{ font-size: 11px; text-transform: uppercase; color: #64748b; font-weight: 700; letter-spacing: 0.04em; }}
  .kpi-val {{ font-size: 24px; font-weight: 700; margin-top: 4px; color: #0f172a; }}
  .kpi-sub {{ font-size: 12px; color: #475569; margin-top: 2px; }}
  h2 {{ font-size: 17px; margin: 0 0 12px 0; color: #1e3a8a; }}
  table {{ width: 100%; border-collapse: collapse; font-size: 12.5px; margin-top: 8px; }}
  th {{ background: #f1f5f9; color: #334155; text-align: left; padding: 9px 10px; border-bottom: 2px solid #cbd5e1; }}
  td {{ padding: 8px 10px; border-bottom: 1px solid #e2e8f0; }}
  .badge {{ padding: 2px 8px; border-radius: 999px; font-size: 11px; font-weight: 700; }}
  .st-under {{ background: #fef3c7; color: #92400e; }}
  .st-opt {{ background: #d1fae5; color: #065f46; }}
  .st-over {{ background: #fee2e2; color: #991b1b; }}
  .footer {{ padding: 18px 40px; font-size: 12px; color: #64748b; background: #f8fafc; text-align: center; }}
  @media print {{ body {{ padding: 0; background: #fff; }} .container {{ box-shadow: none; }} }}
</style>
</head>
<body>
<div class="container">
  <div class="header">
    <span class="pill">IT3107 • DATA ANALYTICS MINI PROJECT • ZCOER PUNE</span>
    <h1>Cloud Resource Utilization &amp; Cost Optimization — Executive Brief</h1>
    <p>Generated on {generated_ts} | Scope: {len(analyzed_df):,} telemetry records across {len(vm_summary_df)} unique cloud VMs</p>
  </div>
  <div class="section">
    <h2>1. Executive KPIs</h2>
    <div class="kpi-grid">
      <div class="kpi indigo"><div class="kpi-label">Est. Monthly Spend</div><div class="kpi-val">${total_cost:,.0f}</div><div class="kpi-sub">Annualized: ${total_cost*12:,.0f}</div></div>
      <div class="kpi green"><div class="kpi-label">Potential Savings</div><div class="kpi-val">${total_savings:,.0f}</div><div class="kpi-sub">{savings_pct:.1f}% reduction / mo</div></div>
      <div class="kpi"><div class="kpi-label">FinOps Efficiency</div><div class="kpi-val">{efficiency['score']}/100</div><div class="kpi-sub">Grade: {efficiency['grade']}</div></div>
      <div class="kpi amber"><div class="kpi-label">Optimization Alerts</div><div class="kpi-val">{under_vms + over_vms}</div><div class="kpi-sub">{under_vms} idle • {over_vms} overutilized</div></div>
    </div>
  </div>
  <div class="section">
    <h2>2. Provider Spend &amp; Savings Summary</h2>
    <table>
      <thead><tr><th>Provider</th><th style='text-align:right'>Monthly Spend</th><th style='text-align:right'>Potential Savings</th><th style='text-align:right'>Savings %</th></tr></thead>
      <tbody>{''.join(prov_rows)}</tbody>
    </table>
  </div>
  <div class="section">
    <h2>3. Machine Learning Model Governance</h2>
    <p style="font-size:13px; color:#334155;">
      <strong>Production Status Classifier:</strong> {best_clf} — Accuracy <strong>{clf_m.get('accuracy',0):.4f}</strong>, Weighted F1 <strong>{clf_m.get('f1_weighted',0):.4f}</strong>, ROC-AUC <strong>{clf_m.get('roc_auc_ovr',0):.4f}</strong><br>
      <strong>Leak-Free Cost Regressor:</strong> {best_reg} — R² <strong>{reg_m.get('r2',0):.4f}</strong>, MAE <strong>${reg_m.get('mae',0):.4f}</strong>, RMSE <strong>${reg_m.get('rmse',0):.4f}</strong>
    </p>
  </div>
  <div class="section">
    <h2>4. Top 15 Priority Optimization Candidates</h2>
    <table>
      <thead><tr><th>Instance</th><th>Provider</th><th>Region</th><th>Type</th><th>Workload</th><th>Status</th><th style='text-align:right'>CPU</th><th style='text-align:right'>Cost/Mo</th><th style='text-align:right'>Save/Mo</th><th>Action</th></tr></thead>
      <tbody>{''.join(rows_html)}</tbody>
    </table>
  </div>
  <div class="footer">Cloud Resource Utilization &amp; Cost Optimization System | T.Y. B.Tech IT (Sem V) | Zeal College of Engineering &amp; Research, Pune</div>
</div>
</body>
</html>"""
