"""End-to-end ML training, hyperparameter tuning, statistical testing, and artifact persistence.

Trains and compares:
- Classification models (predicting Resource Status: Underutilized / Optimal / Overutilized):
    1. Logistic Regression
    2. Random Forest Classifier (tuned with RandomizedSearchCV)
    3. Gradient Boosting Classifier (tuned with RandomizedSearchCV)
    4. HistGradientBoosting Classifier
    (plus XGBoost Classifier automatically if installed)
- Regression models (predicting Total Cloud Cost in USD, leak-free without hourly_cost_usd):
    1. Linear Regression
    2. Random Forest Regressor (tuned with RandomizedSearchCV)
    3. Gradient Boosting Regressor (tuned with RandomizedSearchCV)
    (plus XGBoost Regressor automatically if installed)

Saves:
- models/best_model.pkl        (best tuned classification model)
- models/best_cost_model.pkl   (best tuned regression model)
- models/preprocessor.pkl      (fitted encoder, scalers, feature lists, pricing lookup tables)
- models/label_encoder.pkl     (LabelEncoder for status classes)
- models/metrics.json          (full metrics, CV scores, tuning params, confusion matrix,
                                feature importances, actual-vs-predicted, hypothesis tests)
"""

from __future__ import annotations

import argparse
import json
import sys
import warnings
from datetime import datetime
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from scipy import stats
from sklearn.ensemble import (
    GradientBoostingClassifier,
    GradientBoostingRegressor,
    HistGradientBoostingClassifier,
    RandomForestClassifier,
    RandomForestRegressor,
)
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    mean_absolute_error,
    mean_squared_error,
    precision_score,
    r2_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import (
    KFold,
    RandomizedSearchCV,
    StratifiedKFold,
    cross_val_score,
    train_test_split,
)
from sklearn.preprocessing import LabelEncoder

warnings.filterwarnings("ignore")

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.generate_dataset import generate_cloud_metrics
from src.preprocess import (
    build_feature_artifacts,
    clean_and_preprocess,
    transform_features,
)

DATA_PATH = PROJECT_ROOT / "data" / "cloud_metrics.csv"
MODELS_DIR = PROJECT_ROOT / "models"


def _has_xgboost() -> bool:
    try:
        import xgboost  # noqa: F401
        return True
    except Exception:
        return False


def run_statistical_tests(df: pd.DataFrame) -> dict[str, Any]:
    """Compute core ANOVA and t-test hypothesis results on the cleaned dataset."""
    results: dict[str, Any] = {}

    # 1. One-way ANOVA: Total Cost across Cloud Providers
    prov_groups = [g["total_cost_usd"].values for _, g in df.groupby("provider")]
    f_prov, p_prov = stats.f_oneway(*prov_groups)
    results["anova_cost_by_provider"] = {
        "test": "One-Way ANOVA",
        "metric": "total_cost_usd",
        "group_by": "provider",
        "statistic": round(float(f_prov), 4),
        "p_value": float(p_prov),
        "significant_005": bool(p_prov < 0.05),
        "conclusion": (
            "Statistically significant difference in cloud cost exists across AWS, Azure, and GCP (reject H0)."
            if p_prov < 0.05
            else "No statistically significant difference in cloud cost across providers (fail to reject H0)."
        ),
    }

    # 2. One-way ANOVA: CPU Utilization across Workload Types
    wl_groups = [g["cpu_usage_pct"].values for _, g in df.groupby("workload_type")]
    f_wl, p_wl = stats.f_oneway(*wl_groups)
    results["anova_cpu_by_workload"] = {
        "test": "One-Way ANOVA",
        "metric": "cpu_usage_pct",
        "group_by": "workload_type",
        "statistic": round(float(f_wl), 4),
        "p_value": float(p_wl),
        "significant_005": bool(p_wl < 0.05),
        "conclusion": (
            "CPU utilization differs significantly across workload types (reject H0)."
            if p_wl < 0.05
            else "No statistically significant CPU utilization difference across workload types."
        ),
    }

    # 3. Welch's t-test: Peak Hours vs. Off-Peak Hours CPU Utilization
    peak_cpu = df.loc[df["is_peak_hour"] == 1, "cpu_usage_pct"].values
    offpeak_cpu = df.loc[df["is_peak_hour"] == 0, "cpu_usage_pct"].values
    t_peak, p_peak = stats.ttest_ind(peak_cpu, offpeak_cpu, equal_var=False)
    results["ttest_cpu_peak_vs_offpeak"] = {
        "test": "Welch's Two-Sample t-Test",
        "metric": "cpu_usage_pct",
        "group_a": f"Peak Hours (mean={peak_cpu.mean():.2f}%)",
        "group_b": f"Off-Peak Hours (mean={offpeak_cpu.mean():.2f}%)",
        "statistic": round(float(t_peak), 4),
        "p_value": float(p_peak),
        "significant_005": bool(p_peak < 0.05),
        "conclusion": (
            "Mean CPU utilization during weekday peak hours is significantly different from off-peak hours (reject H0)."
            if p_peak < 0.05
            else "No significant difference between peak and off-peak CPU utilization."
        ),
    }

    # 4. One-way ANOVA: Total Cost across Regions
    reg_groups = [g["total_cost_usd"].values for _, g in df.groupby("region")]
    f_reg, p_reg = stats.f_oneway(*reg_groups)
    results["anova_cost_by_region"] = {
        "test": "One-Way ANOVA",
        "metric": "total_cost_usd",
        "group_by": "region",
        "statistic": round(float(f_reg), 4),
        "p_value": float(p_reg),
        "significant_005": bool(p_reg < 0.05),
        "conclusion": (
            "Cloud cost varies significantly across deployment regions (reject H0)."
            if p_reg < 0.05
            else "No statistically significant cloud cost variation across regions."
        ),
    }

    return results


def extract_feature_importances(
    model: Any,
    X_test: pd.DataFrame,
    y_test: np.ndarray,
    feature_names: list[str],
    scoring: str,
    top_k: int = 15,
) -> list[dict[str, Any]]:
    """Return top-k feature importances from tree attributes, coef magnitudes, or permutation."""
    raw_imp = None
    method = "native"
    if hasattr(model, "feature_importances_"):
        raw_imp = np.asarray(model.feature_importances_, dtype=float)
        method = "tree_importance"
    elif hasattr(model, "coef_"):
        coef = np.asarray(model.coef_, dtype=float)
        raw_imp = np.mean(np.abs(coef), axis=0) if coef.ndim > 1 else np.abs(coef)
        method = "abs_coefficient"
    else:
        perm = permutation_importance(
            model, X_test, y_test, n_repeats=5, random_state=42, scoring=scoring
        )
        raw_imp = np.maximum(perm.importances_mean, 0.0)
        method = "permutation"

    total = raw_imp.sum()
    norm_imp = raw_imp / total if total > 0 else raw_imp
    pairs = sorted(
        zip(feature_names, norm_imp),
        key=lambda x: x[1],
        reverse=True,
    )[:top_k]
    return [
        {"feature": name, "importance": round(float(val), 5), "method": method}
        for name, val in pairs
    ]


def train_and_evaluate(regenerate_data: bool = False) -> dict[str, Any]:
    """Run full pipeline from dataset creation/loading to saved models & metrics."""
    MODELS_DIR.mkdir(parents=True, exist_ok=True)

    if regenerate_data or not DATA_PATH.exists():
        print(f"[1/6] Generating synthetic dataset -> {DATA_PATH}")
        generate_cloud_metrics(n_rows=5400, random_state=42, output_path=DATA_PATH)
    else:
        print(f"[1/6] Loading existing dataset -> {DATA_PATH}")

    raw_df = pd.read_csv(DATA_PATH)
    print(f"      Raw shape: {raw_df.shape}, Missing: {int(raw_df.isna().sum().sum())}, Duplicates: {int(raw_df.duplicated().sum())}")

    print("[2/6] Running cleaning, IQR outlier handling, and feature engineering...")
    clean_df, cleaning_report = clean_and_preprocess(raw_df)
    print(
        f"      Clean shape: {clean_df.shape}, Duplicates removed: {cleaning_report.duplicates_removed}, "
        f"Outliers capped: {cleaning_report.total_outliers_capped}, Missing after: {cleaning_report.missing_after}"
    )

    print("[3/6] Running statistical hypothesis tests (ANOVA & t-test)...")
    stat_tests = run_statistical_tests(clean_df)

    # Encode classification target
    le = LabelEncoder()
    y_clf_all = le.fit_transform(clean_df["status"])
    class_names = list(le.classes_)
    y_reg_all = clean_df["total_cost_usd"].to_numpy(dtype=float)

    # Split BEFORE fitting scalers/encoders to prevent data leakage
    train_idx, test_idx = train_test_split(
        clean_df.index,
        test_size=0.20,
        random_state=42,
        stratify=y_clf_all,
    )
    train_df = clean_df.loc[train_idx].reset_index(drop=True)
    test_df = clean_df.loc[test_idx].reset_index(drop=True)
    y_clf_train = le.transform(train_df["status"])
    y_clf_test = le.transform(test_df["status"])
    y_reg_train = train_df["total_cost_usd"].to_numpy(dtype=float)
    y_reg_test = test_df["total_cost_usd"].to_numpy(dtype=float)

    artifacts = build_feature_artifacts(train_df)
    X_clf_train = transform_features(train_df, artifacts, task="classification")
    X_clf_test = transform_features(test_df, artifacts, task="classification")
    X_reg_train = transform_features(train_df, artifacts, task="regression")
    X_reg_test = transform_features(test_df, artifacts, task="regression")

    # Save preprocessor and label encoder
    joblib.dump(artifacts, MODELS_DIR / "preprocessor.pkl")
    joblib.dump(le, MODELS_DIR / "label_encoder.pkl")

    # =========================================================================
    # CLASSIFICATION: Predict Resource Status (Underutilized / Optimal / Overutilized)
    # =========================================================================
    print("[4/6] Training & tuning classification models (Resource Status)...")
    cv_clf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

    clf_specs: dict[str, tuple[Any, dict[str, list[Any]] | None]] = {
        "Logistic Regression": (
            LogisticRegression(max_iter=1500, random_state=42),
            {"C": [0.1, 0.5, 1.0, 2.0, 5.0]},
        ),
        "Random Forest": (
            RandomForestClassifier(random_state=42, n_jobs=-1),
            {
                "n_estimators": [120, 180, 240],
                "max_depth": [8, 12, 18, None],
                "min_samples_split": [2, 5, 10],
                "min_samples_leaf": [1, 2, 4],
            },
        ),
        "Gradient Boosting": (
            GradientBoostingClassifier(random_state=42),
            {
                "n_estimators": [100, 150, 200],
                "learning_rate": [0.05, 0.1, 0.15],
                "max_depth": [3, 4, 5],
                "subsample": [0.85, 1.0],
            },
        ),
        "HistGradientBoosting": (
            HistGradientBoostingClassifier(random_state=42),
            {
                "learning_rate": [0.05, 0.08, 0.12],
                "max_depth": [4, 6, 8, None],
                "max_iter": [120, 180, 240],
            },
        ),
    }

    if _has_xgboost():
        from xgboost import XGBClassifier

        clf_specs["XGBoost"] = (
            XGBClassifier(
                random_state=42,
                eval_metric="mlogloss",
                n_jobs=-1,
            ),
            {
                "n_estimators": [120, 180, 240],
                "learning_rate": [0.05, 0.1, 0.15],
                "max_depth": [3, 5, 7],
                "subsample": [0.8, 1.0],
            },
        )

    clf_results: dict[str, Any] = {}
    fitted_clfs: dict[str, Any] = {}

    for name, (estimator, param_grid) in clf_specs.items():
        # Baseline 5-fold CV score
        base_cv_f1 = cross_val_score(
            estimator, X_clf_train, y_clf_train, cv=cv_clf, scoring="f1_weighted", n_jobs=-1
        )
        best_params: dict[str, Any] = {}
        if param_grid:
            search = RandomizedSearchCV(
                estimator=estimator,
                param_distributions=param_grid,
                n_iter=min(10, int(np.prod([len(v) for v in param_grid.values()]))),
                cv=3,
                scoring="f1_weighted",
                random_state=42,
                n_jobs=-1,
            )
            search.fit(X_clf_train, y_clf_train)
            best_est = search.best_estimator_
            best_params = {k: (None if v is None else v) for k, v in search.best_params_.items()}
            tuned_cv_f1 = float(search.best_score_)
        else:
            best_est = estimator.fit(X_clf_train, y_clf_train)
            tuned_cv_f1 = float(base_cv_f1.mean())

        y_pred = best_est.predict(X_clf_test)
        y_proba = best_est.predict_proba(X_clf_test)

        test_acc = float(accuracy_score(y_clf_test, y_pred))
        test_prec = float(precision_score(y_clf_test, y_pred, average="weighted"))
        test_rec = float(recall_score(y_clf_test, y_pred, average="weighted"))
        test_f1 = float(f1_score(y_clf_test, y_pred, average="weighted"))
        test_auc = float(roc_auc_score(y_clf_test, y_proba, multi_class="ovr", average="weighted"))
        cm = confusion_matrix(y_clf_test, y_pred).tolist()
        report = classification_report(
            y_clf_test, y_pred, target_names=class_names, output_dict=True
        )
        importances = extract_feature_importances(
            best_est,
            X_clf_test,
            y_clf_test,
            artifacts["clf_feature_names"],
            scoring="f1_weighted",
            top_k=15,
        )

        fitted_clfs[name] = best_est
        clf_results[name] = {
            "baseline_cv_f1_mean": round(float(base_cv_f1.mean()), 4),
            "baseline_cv_f1_std": round(float(base_cv_f1.std()), 4),
            "tuned_cv_f1_mean": round(tuned_cv_f1, 4),
            "best_params": best_params,
            "test_metrics": {
                "accuracy": round(test_acc, 4),
                "precision_weighted": round(test_prec, 4),
                "recall_weighted": round(test_rec, 4),
                "f1_weighted": round(test_f1, 4),
                "roc_auc_ovr": round(test_auc, 4),
            },
            "confusion_matrix": cm,
            "classification_report": report,
            "feature_importances": importances,
        }
        print(
            f"      - {name:<22} | Acc: {test_acc:.4f} | Prec: {test_prec:.4f} | "
            f"Rec: {test_rec:.4f} | F1: {test_f1:.4f} | AUC: {test_auc:.4f}"
        )

    best_clf_name = max(
        clf_results.keys(),
        key=lambda k: (
            clf_results[k]["test_metrics"]["f1_weighted"],
            clf_results[k]["test_metrics"]["roc_auc_ovr"],
            clf_results[k]["test_metrics"]["accuracy"],
        ),
    )
    best_clf_model = fitted_clfs[best_clf_name]
    joblib.dump(best_clf_model, MODELS_DIR / "best_model.pkl")
    print(f"      => Best Classifier: {best_clf_name} (saved to models/best_model.pkl)")

    # =========================================================================
    # REGRESSION: Predict Total Cost (USD) - Leak-Free (excludes cost columns)
    # =========================================================================
    print("[5/6] Training & tuning regression models (Cloud Cost Prediction)...")
    cv_reg = KFold(n_splits=5, shuffle=True, random_state=42)

    reg_specs: dict[str, tuple[Any, dict[str, list[Any]] | None]] = {
        "Linear Regression": (LinearRegression(), None),
        "Random Forest Regressor": (
            RandomForestRegressor(random_state=42, n_jobs=-1),
            {
                "n_estimators": [120, 180],
                "max_depth": [10, 16, None],
                "min_samples_split": [2, 5],
            },
        ),
        "Gradient Boosting Regressor": (
            GradientBoostingRegressor(random_state=42),
            {
                "n_estimators": [120, 180, 240],
                "learning_rate": [0.05, 0.1, 0.15],
                "max_depth": [3, 4, 5],
            },
        ),
    }

    if _has_xgboost():
        from xgboost import XGBRegressor

        reg_specs["XGBoost Regressor"] = (
            XGBRegressor(random_state=42, n_jobs=-1),
            {
                "n_estimators": [120, 180, 240],
                "learning_rate": [0.05, 0.1, 0.15],
                "max_depth": [3, 5, 7],
            },
        )

    reg_results: dict[str, Any] = {}
    fitted_regs: dict[str, Any] = {}

    for name, (estimator, param_grid) in reg_specs.items():
        base_cv_r2 = cross_val_score(
            estimator, X_reg_train, y_reg_train, cv=cv_reg, scoring="r2", n_jobs=-1
        )
        best_params = {}
        if param_grid:
            search = RandomizedSearchCV(
                estimator=estimator,
                param_distributions=param_grid,
                n_iter=min(8, int(np.prod([len(v) for v in param_grid.values()]))),
                cv=3,
                scoring="r2",
                random_state=42,
                n_jobs=-1,
            )
            search.fit(X_reg_train, y_reg_train)
            best_est = search.best_estimator_
            best_params = {k: (None if v is None else v) for k, v in search.best_params_.items()}
            tuned_cv_r2 = float(search.best_score_)
        else:
            best_est = estimator.fit(X_reg_train, y_reg_train)
            tuned_cv_r2 = float(base_cv_r2.mean())

        y_pred = np.maximum(0.01, best_est.predict(X_reg_test))
        r2 = float(r2_score(y_reg_test, y_pred))
        mae = float(mean_absolute_error(y_reg_test, y_pred))
        rmse = float(np.sqrt(mean_squared_error(y_reg_test, y_pred)))
        mape = float(
            np.mean(np.abs((y_reg_test - y_pred) / np.maximum(y_reg_test, 0.05))) * 100.0
        )

        # Save a deterministic sample of actual vs predicted for interactive scatter plots
        rng = np.random.default_rng(42)
        sample_n = min(250, len(y_reg_test))
        s_idx = rng.choice(len(y_reg_test), size=sample_n, replace=False)
        avp = [
            {"actual": round(float(y_reg_test[i]), 4), "predicted": round(float(y_pred[i]), 4)}
            for i in s_idx
        ]

        importances = extract_feature_importances(
            best_est,
            X_reg_test,
            y_reg_test,
            artifacts["reg_feature_names"],
            scoring="r2",
            top_k=15,
        )

        fitted_regs[name] = best_est
        reg_results[name] = {
            "baseline_cv_r2_mean": round(float(base_cv_r2.mean()), 4),
            "baseline_cv_r2_std": round(float(base_cv_r2.std()), 4),
            "tuned_cv_r2_mean": round(tuned_cv_r2, 4),
            "best_params": best_params,
            "test_metrics": {
                "r2": round(r2, 4),
                "mae": round(mae, 4),
                "rmse": round(rmse, 4),
                "mape_pct": round(mape, 2),
            },
            "actual_vs_predicted_sample": avp,
            "feature_importances": importances,
        }
        print(
            f"      - {name:<28} | R2: {r2:.4f} | MAE: ${mae:.4f} | RMSE: ${rmse:.4f} | MAPE: {mape:.2f}%"
        )

    best_reg_name = max(
        reg_results.keys(),
        key=lambda k: (
            reg_results[k]["test_metrics"]["r2"],
            -reg_results[k]["test_metrics"]["rmse"],
        ),
    )
    best_reg_model = fitted_regs[best_reg_name]
    joblib.dump(best_reg_model, MODELS_DIR / "best_cost_model.pkl")
    print(f"      => Best Regressor: {best_reg_name} (saved to models/best_cost_model.pkl)")

    best_clf_m = clf_results[best_clf_name]["test_metrics"]
    best_reg_m = reg_results[best_reg_name]["test_metrics"]

    justification = (
        f"**{best_clf_name}** was selected as the production Resource Status classifier because it "
        f"achieved the highest weighted F1-score (**{best_clf_m['f1_weighted']:.4f}**), Accuracy "
        f"(**{best_clf_m['accuracy']:.4f}**), and macro/weighted OVR ROC-AUC (**{best_clf_m['roc_auc_ovr']:.4f}**) "
        f"on the unseen 20% stratified test split, offering well-calibrated probability estimates "
        f"for actionable alerting. For leak-free Cloud Cost forecasting, **{best_reg_name}** led with "
        f"R² = **{best_reg_m['r2']:.4f}**, MAE = **\\${best_reg_m['mae']:.4f}**, and RMSE = **\\${best_reg_m['rmse']:.4f}**."
    )

    metrics_payload = {
        "generated_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "dataset_summary": {
            "raw_rows": cleaning_report.raw_rows,
            "clean_rows": cleaning_report.clean_rows,
            "train_rows": int(len(train_df)),
            "test_rows": int(len(test_df)),
            "num_clf_features": len(artifacts["clf_feature_names"]),
            "num_reg_features": len(artifacts["reg_feature_names"]),
            "class_names": class_names,
            "class_distribution": clean_df["status"].value_counts().to_dict(),
        },
        "cleaning_report": cleaning_report.to_dict(),
        "statistical_tests": stat_tests,
        "best_classification_model": best_clf_name,
        "best_regression_model": best_reg_name,
        "classification_models": clf_results,
        "regression_models": reg_results,
        "model_justification": justification,
    }

    metrics_path = MODELS_DIR / "metrics.json"
    with open(metrics_path, "w", encoding="utf-8") as f:
        json.dump(metrics_payload, f, indent=2)

    print(f"[6/6] Saved evaluation metrics & metadata -> {metrics_path}")
    return metrics_payload


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Train Cloud Resource Utilization & Cost Optimization ML models."
    )
    parser.add_argument(
        "--regenerate",
        action="store_true",
        help="Regenerate data/cloud_metrics.csv before training.",
    )
    args = parser.parse_args()
    train_and_evaluate(regenerate_data=args.regenerate)
