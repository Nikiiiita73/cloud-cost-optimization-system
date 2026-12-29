"""Synthetic cloud infrastructure metrics dataset generator.

Creates a realistic 5,400+ row multi-cloud VM monitoring dataset with:
- Temporal patterns (business hours vs. nights/weekends, seasonal drift)
- Multi-cloud pricing tiers across AWS, Azure, and GCP
- Distinct workload profiles (Web, Database, Analytics, Batch, ML Training, Dev/Test)
- Realistic data quality issues (missing values, duplicate rows, extreme outliers)
  so the preprocessing pipeline performs authentic cleaning.
"""

from pathlib import Path
import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_OUTPUT_PATH = PROJECT_ROOT / "data" / "cloud_metrics.csv"

PROVIDER_REGIONS = {
    "AWS": ["us-east-1", "us-west-2", "eu-west-1", "ap-south-1"],
    "Azure": ["eastus", "westus2", "westeurope", "centralindia"],
    "GCP": ["us-central1", "us-east1", "europe-west1", "asia-south1"],
}

REGION_COST_MULTIPLIER = {
    "us-east-1": 1.00,
    "us-west-2": 1.05,
    "eu-west-1": 1.12,
    "ap-south-1": 1.08,
    "eastus": 1.00,
    "westus2": 1.04,
    "westeurope": 1.14,
    "centralindia": 1.09,
    "us-central1": 0.98,
    "us-east1": 0.99,
    "europe-west1": 1.10,
    "asia-south1": 1.06,
}

# Canonical instance types mapped to base hourly rates (USD/hr)
INSTANCE_CATALOG = {
    "AWS": {
        "t3.medium": 0.0416,
        "m5.large": 0.0960,
        "m5.xlarge": 0.1920,
        "c5.2xlarge": 0.3400,
        "r5.xlarge": 0.2520,
        "g4dn.xlarge": 0.5260,
    },
    "Azure": {
        "B2ms": 0.0832,
        "D2s_v3": 0.0960,
        "D4s_v3": 0.1920,
        "F8s_v2": 0.3380,
        "E4s_v3": 0.2520,
        "NC4as_T4_v3": 0.5260,
    },
    "GCP": {
        "e2-medium": 0.0335,
        "n2-standard-2": 0.0971,
        "n2-standard-4": 0.1942,
        "c2-standard-8": 0.4176,
        "n2-highmem-4": 0.2619,
        "g2-standard-4": 0.5400,
    },
}

WORKLOAD_TYPES = [
    "Web Server",
    "Database",
    "Analytics",
    "Batch Job",
    "ML Training",
    "Dev/Test",
    "API Gateway",
]

# Base (cpu_mean, cpu_std, mem_mean, mem_std, disk_mean, net_in_mean, net_out_mean)
WORKLOAD_PROFILES = {
    "Web Server": (42, 16, 48, 15, 65, 180, 260),
    "Database": (58, 18, 72, 14, 240, 210, 195),
    "Analytics": (66, 20, 68, 17, 190, 240, 160),
    "Batch Job": (48, 28, 44, 22, 150, 95, 80),
    "ML Training": (80, 14, 78, 13, 210, 260, 130),
    "Dev/Test": (20, 14, 28, 14, 35, 45, 35),
    "API Gateway": (46, 17, 45, 14, 55, 290, 310),
}

PROVIDER_EFFICIENCY_FACTOR = {
    "AWS": 1.00,
    "Azure": 1.03,
    "GCP": 0.96,
}


def generate_cloud_metrics(
    n_rows: int = 5400,
    random_state: int = 42,
    output_path: Path | str = DEFAULT_OUTPUT_PATH,
) -> pd.DataFrame:
    """Generate a realistic synthetic cloud VM metrics dataset with imperfections."""
    rng = np.random.default_rng(random_state)

    # Create a fleet of 60 persistent VM instances across providers
    providers = ["AWS", "Azure", "GCP"]
    provider_probs = [0.45, 0.30, 0.25]

    fleet = []
    for idx in range(1, 61):
        provider = rng.choice(providers, p=provider_probs)
        region = rng.choice(PROVIDER_REGIONS[provider])
        instance_type = rng.choice(list(INSTANCE_CATALOG[provider].keys()))
        workload_type = rng.choice(
            WORKLOAD_TYPES,
            p=[0.20, 0.16, 0.14, 0.12, 0.10, 0.15, 0.13],
        )
        prefix = {"AWS": "aws", "Azure": "az", "GCP": "gcp"}[provider]
        instance_id = f"{prefix}-vm-{idx:03d}"
        fleet.append(
            {
                "instance_id": instance_id,
                "provider": provider,
                "region": region,
                "instance_type": instance_type,
                "workload_type": workload_type,
                "base_rate": INSTANCE_CATALOG[provider][instance_type],
                # Individual VM sizing habit: some VMs are chronically over-provisioned
                "load_bias": float(rng.normal(0.0, 14.0)),
            }
        )

    # Generate 90 hourly timestamps per instance (or uniform time grid covering ~3 months)
    start_ts = pd.Timestamp("2025-07-01 00:00:00")
    rows_per_vm = n_rows // len(fleet)
    remainder = n_rows % len(fleet)

    records = []
    for vm_idx, vm in enumerate(fleet):
        count = rows_per_vm + (1 if vm_idx < remainder else 0)
        # Step every 4 to 24 hours with jitter to span ~90 days realistically
        step_hours = rng.integers(12, 25, size=count)
        offsets = np.cumsum(step_hours) - step_hours[0]
        timestamps = [start_ts + pd.Timedelta(hours=int(h)) for h in offsets]

        cpu_m, cpu_s, mem_m, mem_s, disk_m, net_in_m, net_out_m = WORKLOAD_PROFILES[
            vm["workload_type"]
        ]
        base_rate = vm["base_rate"] * REGION_COST_MULTIPLIER[vm["region"]]
        eff = PROVIDER_EFFICIENCY_FACTOR[vm["provider"]]

        for ts in timestamps:
            hour = ts.hour
            is_weekend = ts.dayofweek >= 5
            is_peak = (9 <= hour <= 18) and (not is_weekend)

            # Time-of-day multiplier
            if is_peak:
                time_mult = float(rng.uniform(1.08, 1.28))
            elif is_weekend:
                time_mult = float(rng.uniform(0.62, 0.88))
            else:
                time_mult = float(rng.uniform(0.75, 0.98))

            # Dev/Test VMs idle heavily off-hours
            if vm["workload_type"] == "Dev/Test" and (is_weekend or hour < 8 or hour > 19):
                time_mult *= float(rng.uniform(0.35, 0.65))

            cpu = (
                rng.normal(cpu_m, cpu_s) * time_mult
                + vm["load_bias"] * 0.75
                + rng.normal(0, 4.0)
            )
            mem = (
                rng.normal(mem_m, mem_s) * (0.55 + 0.45 * time_mult)
                + vm["load_bias"] * 0.55
                + rng.normal(0, 3.5)
            )

            # Occasionally simulate sudden burst or underutilization shift
            regime_roll = rng.random()
            if regime_roll < 0.08:
                cpu *= float(rng.uniform(0.25, 0.50))
                mem *= float(rng.uniform(0.45, 0.70))
            elif regime_roll > 0.92:
                cpu *= float(rng.uniform(1.25, 1.55))
                mem *= float(rng.uniform(1.15, 1.40))

            cpu = float(np.clip(cpu, 1.5, 99.5))
            mem = float(np.clip(mem, 4.0, 99.2))

            util_factor = 0.5 + 0.85 * ((cpu + mem) / 200.0)
            disk_io = float(
                np.clip(rng.normal(disk_m * util_factor, disk_m * 0.25), 2.0, 950.0)
            )
            net_in = float(
                np.clip(rng.normal(net_in_m * util_factor, net_in_m * 0.28), 3.0, 1200.0)
            )
            net_out = float(
                np.clip(rng.normal(net_out_m * util_factor, net_out_m * 0.28), 2.0, 1200.0)
            )

            # Uptime hours for this reporting window (daily-to-monthly billing slice)
            uptime_hours = float(np.round(rng.uniform(4.0, 24.0), 2))
            if vm["workload_type"] in {"Database", "Web Server", "API Gateway"}:
                uptime_hours = float(np.round(rng.uniform(16.0, 24.0), 2))
            elif vm["workload_type"] == "Dev/Test" and is_weekend:
                uptime_hours = float(np.round(rng.uniform(2.0, 14.0), 2))

            # Realistic cost variation (egress, burst IOPS, spot/reserved discounts)
            discount_or_surge = float(rng.normal(1.0, 0.055)) * eff
            hourly_cost = max(0.012, base_rate * discount_or_surge)
            egress_fee = net_out * 0.00018 * (uptime_hours / 24.0)
            iops_fee = disk_io * 0.00009 * (uptime_hours / 24.0)
            total_cost = max(0.05, hourly_cost * uptime_hours + egress_fee + iops_fee)

            # Realistic status label based on weighted utilization + slight monitoring jitter
            weighted_util = (
                0.52 * cpu
                + 0.38 * mem
                + 0.05 * min(disk_io / 4.0, 100.0)
                + 0.05 * min((net_in + net_out) / 8.0, 100.0)
                + rng.normal(0.0, 2.8)
            )
            if weighted_util < 33.0:
                status = "Underutilized"
            elif weighted_util > 71.0:
                status = "Overutilized"
            else:
                status = "Optimal"

            records.append(
                {
                    "timestamp": ts.strftime("%Y-%m-%d %H:%M:%S"),
                    "instance_id": vm["instance_id"],
                    "provider": vm["provider"],
                    "region": vm["region"],
                    "instance_type": vm["instance_type"],
                    "cpu_usage_pct": round(cpu, 2),
                    "memory_usage_pct": round(mem, 2),
                    "disk_io_mbps": round(disk_io, 2),
                    "network_in_mbps": round(net_in, 2),
                    "network_out_mbps": round(net_out, 2),
                    "uptime_hours": uptime_hours,
                    "hourly_cost_usd": round(hourly_cost, 4),
                    "total_cost_usd": round(total_cost, 4),
                    "workload_type": vm["workload_type"],
                    "status": status,
                }
            )

    df = pd.DataFrame(records).sort_values("timestamp").reset_index(drop=True)

    # Inject realistic data anomalies for preprocessing demonstration
    n = len(df)

    # 1. Extreme outliers (~1.2% of rows)
    outlier_indices = rng.choice(n, size=int(n * 0.012), replace=False)
    for idx in outlier_indices[: len(outlier_indices) // 3]:
        df.loc[idx, "disk_io_mbps"] = round(float(rng.uniform(950, 2400)), 2)
    for idx in outlier_indices[
        len(outlier_indices) // 3 : 2 * len(outlier_indices) // 3
    ]:
        df.loc[idx, "network_out_mbps"] = round(float(rng.uniform(1300, 3200)), 2)
        df.loc[idx, "network_in_mbps"] = round(float(rng.uniform(1100, 2700)), 2)
    for idx in outlier_indices[2 * len(outlier_indices) // 3 :]:
        df.loc[idx, "total_cost_usd"] = round(
            float(df.loc[idx, "total_cost_usd"] * rng.uniform(3.5, 6.0)), 4
        )

    # 2. Missing values (~2% across selected numeric and categorical columns)
    miss_cols = {
        "cpu_usage_pct": 0.018,
        "memory_usage_pct": 0.018,
        "disk_io_mbps": 0.020,
        "network_in_mbps": 0.015,
        "network_out_mbps": 0.015,
        "uptime_hours": 0.012,
        "hourly_cost_usd": 0.010,
        "workload_type": 0.010,
    }
    for col, frac in miss_cols.items():
        miss_idx = rng.choice(n, size=int(n * frac), replace=False)
        df.loc[miss_idx, col] = np.nan

    # 3. Duplicate rows (~1.5% exact duplicates)
    dup_indices = rng.choice(n, size=int(n * 0.015), replace=False)
    df = pd.concat([df, df.iloc[dup_indices]], ignore_index=True)

    # Shuffle slightly before saving so duplicate rows aren't just at the end
    df = df.sample(frac=1.0, random_state=random_state).reset_index(drop=True)

    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(output_path, index=False)
    return df


if __name__ == "__main__":
    dataset = generate_cloud_metrics()
    print(f"Generated dataset: {DEFAULT_OUTPUT_PATH}")
    print(f"Shape: {dataset.shape}")
    print(f"Missing values: {int(dataset.isna().sum().sum())}")
    print(f"Duplicate rows: {int(dataset.duplicated().sum())}")
    print("Status distribution:")
    print(dataset["status"].value_counts(dropna=False))
