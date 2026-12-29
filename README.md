# Cloud Resource Utilization & Cost Optimization System

**T.Y. B.Tech Information Technology — Semester V**  
**Course:** IT3107 — Data Analytics Mini Project (Unit 4)  
**Institution:** Zeal College of Engineering and Research, Pune  
**Author:** Nikita Awari

---

## Project Overview

An end-to-end, production-ready **Multi-Cloud FinOps Data Analytics & Machine Learning System** that analyzes virtual machine telemetry across **AWS, Azure, and GCP** to:

1. Clean, validate, and preprocess noisy multi-cloud monitoring data (missing values, duplicate rows, IQR outliers).
2. Uncover cost and utilization patterns through interactive Exploratory Data Analysis (EDA) and statistical hypothesis testing (One-Way ANOVA & Welch's t-tests).
3. Engineer high-signal FinOps features (`utilization_to_cost_ratio`, `idle_waste_flag`, rolling 3-period averages, peak-hour flags, resource intensity score).
4. Train, tune (`RandomizedSearchCV`), and compare multiple ML models for:
   - **Resource Status Classification** (`Underutilized`, `Optimal`, `Overutilized`)
   - **Leak-Free Cloud Cost Forecasting** (`total_cost_usd`, excluding `hourly_cost_usd` from inputs)
5. Serve real-time predictions, confidence probabilities, and actionable cost-optimization recommendations (Downsize, Auto-Shutdown, Auto-Scale, Switch to Reserved Instance) via a 6-page **Streamlit** dashboard.

---

## 11-Stage Data Analytics Workflow

| Stage | Implementation |
| --- | --- |
| 1. Problem Identification & Objectives | Mitigate cloud waste, idle resources, and SLA throttling across AWS/Azure/GCP |
| 2. Dataset Collection | `src/generate_dataset.py` creates `data/cloud_metrics.csv` (5,400+ rows with realistic noise) |
| 3. Data Cleaning & Preprocessing | `src/preprocess.py` handles deduplication, imputation, IQR capping, encoding & scaling |
| 4. Exploratory Data Analysis (EDA) | Interactive Plotly charts in `app.py` and Matplotlib/Seaborn visuals in Jupyter Notebook |
| 5. Statistical Analysis | Descriptive stats, Pearson correlation matrix, One-Way ANOVA & Welch's t-test |
| 6. Feature Engineering & Selection | Utilization-to-cost ratio, idle waste flag, rolling means, peak-hour indicators, importances |
| 7. Model Selection & Training | Logistic/Linear Regression, Random Forest, Gradient Boosting, HistGradientBoosting (+ optional XGBoost) |
| 8. Model Evaluation & Optimization | Stratified CV, `RandomizedSearchCV`, Accuracy/Precision/Recall/F1/ROC-AUC, R²/MAE/RMSE/MAPE |
| 9. Interactive UI Dashboard | Multi-page Streamlit app (`app.py`) with filters, CSV upload, and live hypothesis testing |
| 10. Model Integration & Testing | Joblib-serialized models (`models/best_model.pkl`, `models/best_cost_model.pkl`) loaded into UI |
| 11. Actionable Recommendations | `src/recommendations.py` outputs concrete actions, priorities, savings & downloadable reports |

---

## Directory Structure

```text
IT3107_NikitaAwari_Unit4_CloudOptimization/
├── data/
│   └── cloud_metrics.csv                 # Synthetic multi-cloud telemetry (5,481 raw rows -> 5,400 clean)
├── models/
│   ├── best_model.pkl                    # Best tuned Resource Status classifier
│   ├── best_cost_model.pkl               # Best tuned leak-free Cost Regressor
│   ├── preprocessor.pkl                  # Fitted OneHotEncoder, StandardScalers & pricing lookups
│   ├── label_encoder.pkl                 # Fitted LabelEncoder for status classes
│   └── metrics.json                      # Full metrics, CV scores, CMs, importances & stats tests
├── notebooks/
│   └── analysis_and_training.ipynb       # Complete step-by-step documented Jupyter Notebook
├── src/
│   ├── __init__.py
│   ├── analytics.py                      # FinOps efficiency score, anomaly monitor, ROI simulator & HTML report
│   ├── generate_dataset.py               # Realistic dataset generator with noise/outliers
│   ├── preprocess.py                     # Reusable cleaning, validation & feature engineering
│   ├── recommendations.py                # Actionable FinOps recommendation & report engine
│   └── train_model.py                    # End-to-end training, tuning, testing & persistence
├── app.py                                # 10-page enterprise Streamlit Cloud FinOps dashboard
├── requirements.txt                      # Python dependencies
└── README.md                             # Project documentation
```

---

## Dataset Schema (`data/cloud_metrics.csv`)

- `timestamp` — Observation timestamp
- `instance_id` — Persistent VM identifier (60 VMs across 3 clouds)
- `provider` — `AWS`, `Azure`, or `GCP`
- `region` — Cloud deployment region
- `instance_type` — VM sizing tier (e.g., `m5.xlarge`, `D4s_v3`, `n2-standard-4`)
- `cpu_usage_pct` — CPU utilization (%)
- `memory_usage_pct` — Memory utilization (%)
- `disk_io_mbps` — Disk I/O throughput (MB/s)
- `network_in_mbps` / `network_out_mbps` — Inbound/outbound network traffic (MB/s)
- `uptime_hours` — Active hours during the billing slice
- `hourly_cost_usd` — Hourly compute rate (USD/hr)
- `total_cost_usd` — Billing slice total cost including egress/IOPS (USD)
- `workload_type` — `Web Server`, `Database`, `Analytics`, `Batch Job`, `ML Training`, `Dev/Test`, `API Gateway`
- `status` — Target label (`Underutilized`, `Optimal`, `Overutilized`)

---

## Setup & Execution

```bash
# 1. Navigate to the project folder
cd IT3107_NikitaAwari_Unit4_CloudOptimization

# 2. (Optional) Create & activate a virtual environment
python3 -m venv .venv
source .venv/bin/activate   # Windows: .venv\Scripts\activate

# 3. Install dependencies
pip install -r requirements.txt

# 4. Generate dataset & train/save all ML models (already pre-generated in this repo)
python3 src/train_model.py --regenerate

# 5. Launch the interactive Streamlit dashboard
streamlit run app.py
```

To inspect the full step-by-step analysis notebook:

```bash
jupyter notebook notebooks/analysis_and_training.ipynb
```

---

## Streamlit Dashboard Pages (10 Enterprise Modules)

1. **Executive Dashboard** — Monthly spend, savings opportunity, FinOps Efficiency Score gauge (0–100), fleet status donut, daily spend trend, priority savings breakdown, and top optimization queue.
2. **Data Ingestion & Quality** — Custom CSV upload (with alias/missing-column handling), Data Quality Score, before-vs-after IQR outlier box plot comparison, searchable cleaned data, column profiler, and downloadable CSV template.
3. **EDA & Feature Studio** — Histograms, violin/box plots, CPU vs. Memory bubble scatter, interactive Sunburst & Treemap cost hierarchies, Day-of-Week × Hour-of-Day peak traffic heatmap, Pearson correlation matrix, and engineered feature diagnostics.
4. **Statistical Lab** — One-Way ANOVA, Welch's t-Test, Kruskal-Wallis (non-parametric), Pearson & Spearman correlation significance tests, 95% confidence-interval bar charts, normality diagnostics (Skewness, Kurtosis, Shapiro-Wilk), and benchmark suite.
5. **ML Model Studio** — Classification & leak-free regression leaderboards, multi-metric Radar chart, confusion matrices, per-class metrics, residual error distributions, feature importances, and downloadable governance JSON.
6. **Live Predictor & Advisor** — One-click demo scenario presets, dual-ML live inference (Status + Cost), confidence breakdown, annual before-vs-after cost comparison, and right-sizing recommendations.
7. **Batch Fleet Scoring** — Score the entire fleet (or uploaded CSV) with serialized models, review low-confidence borderline VMs, inspect cost variance histograms, and export batch-scored CSV.
8. **What-If & ROI Simulator** — Interactive sliders for Reserved Instance adoption, off-hours auto-shutdown, right-sizing, region migration, and annual growth with 12-month cost/savings projections and lever contribution charts.
9. **Anomaly & Waste Monitor** — Adjustable Z-score burst detection (cost surges, CPU spikes, disk/network bursts), severity-ranked alert feed, timeline scatter, and Zombie/Idle VM waste calculator.
10. **Executive Reports & Audit** — Standalone styled HTML Executive Brief (print to PDF), formatted `.txt` summary report, VM-level action plan CSV, and full detailed CSV exports.

---

## Note on XGBoost

The training pipeline automatically detects and benchmarks **XGBoost** (`XGBClassifier` and `XGBRegressor`) if `xgboost` is installed in your environment. Otherwise, it seamlessly compares scikit-learn's `LogisticRegression`/`LinearRegression`, `RandomForest`, `GradientBoosting`, and `HistGradientBoosting` with zero native-library compatibility issues on macOS/Linux/Windows.
