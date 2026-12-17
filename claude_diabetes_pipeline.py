"""
Claude-Generated End-to-End Machine Learning Pipeline
=====================================================
Dataset : MLNN_assignment_data_2026A.xlsx (Diabetes Prediction)
Models  : Random Forest Classifier & XGBoost Classifier
Tasks   : Data cleaning, Exploratory Data Analysis (EDA), Pipeline-based
          imputation, Stratified 5-Fold GridSearchCV (80/20 & 70/30 splits),
          Model Evaluation (ROC-AUC, Recall, F1, Confusion Matrices,
          Log-Loss Convergence Curves, Feature Importance).

Usage:
    Place MLNN_assignment_data_2026A.xlsx in the same directory and run:
        python claude_diabetes_pipeline.py
"""

import os
import warnings
import matplotlib
matplotlib.use("Agg")  # Non-interactive backend so script runs cleanly anywhere
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    accuracy_score,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import (
    GridSearchCV,
    StratifiedKFold,
    train_test_split,
)
from sklearn.pipeline import Pipeline
from xgboost import XGBClassifier

warnings.filterwarnings("ignore")

# ---------------------------------------------------------------------------
# 1. Configuration and Constants
# ---------------------------------------------------------------------------
RAW_FILE = "MLNN_assignment_data_2026A.xlsx"
OUTPUT_DIR = "claude_outputs"
os.makedirs(OUTPUT_DIR, exist_ok=True)

SEED = 42
COLUMN_NAMES = [
    "Pregnancies", "Glucose", "BloodPressure", "SkinThickness",
    "Insulin", "BMI", "DiabetesPedigree", "Age", "Outcome"
]
# Columns where a value of 0 is physiologically impossible and represents missing data
ZERO_IS_MISSING = ["Glucose", "BloodPressure", "SkinThickness", "Insulin", "BMI"]

# Mapping to standardise inconsistent target labels into binary (0 / 1)
OUTCOME_LABELS = {
    "1": 1, "yes": 1, "true": 1, "pos": 1, "positive": 1,
    "0": 0, "no": 0, "false": 0, "neg": 0, "negative": 0,
}


# ---------------------------------------------------------------------------
# 2. Data Cleaning and Preprocessing
# ---------------------------------------------------------------------------
def parse_numeric_column(series: pd.Series) -> pd.Series:
    """Clean string-formatted numeric values (quotes, units, decimal commas,
    and text 'zero') and coerce invalid placeholders ('?', 'missing') to NaN."""
    cleaned_text = (
        series.astype(str)
        .str.strip()
        .str.strip('"')
        .str.replace(r"\s*(mg/dL|mmHg|kg/m2)$", "", regex=True)
        .str.replace(",", ".", regex=False)
        .replace("zero", "0")
    )
    return pd.to_numeric(cleaned_text, errors="coerce")


def load_and_clean_data(filepath: str) -> pd.DataFrame:
    """Load raw Excel file, standardise all feature and target formats,
    flag invalid zeros/outliers as NaN, and remove exact duplicate rows."""
    # Row 1 contains the actual column headers in the provided Excel workbook
    df = pd.read_excel(filepath, header=1)
    df.columns = COLUMN_NAMES

    # Parse all 8 numeric predictor columns without dropping salvageable rows
    for col in COLUMN_NAMES[:-1]:
        df[col] = parse_numeric_column(df[col])

    # Standardise mixed target labels ('Positive', 'Yes', '1', etc.) to 0/1
    df["Outcome"] = (
        df["Outcome"].astype(str).str.strip().str.lower().map(OUTCOME_LABELS)
    )
    assert df["Outcome"].notna().all(), "Unrecognised label found in Outcome column."
    df["Outcome"] = df["Outcome"].astype(int)

    # Replace physiologically impossible zeros and implausible outliers with NaN
    df[ZERO_IS_MISSING] = df[ZERO_IS_MISSING].replace(0, np.nan)
    df.loc[df["BloodPressure"] < 0, "BloodPressure"] = np.nan
    df.loc[~df["Age"].between(18, 100), "Age"] = np.nan

    # Remove duplicate patient records
    rows_before = len(df)
    df = df.drop_duplicates().reset_index(drop=True)
    print(f"[Claude] Rows before deduplication: {rows_before} | After: {len(df)}")
    print("\n[Claude] Missing values per column after cleaning:\n", df.isna().sum())
    print("\n[Claude] Class distribution:\n", df["Outcome"].value_counts())

    # Save cleaned dataset for reference
    df.to_csv(os.path.join(OUTPUT_DIR, "cleaned_data.csv"), index=False)
    return df


# ---------------------------------------------------------------------------
# 3. Exploratory Data Analysis (EDA) Plots
# ---------------------------------------------------------------------------
def generate_eda_plots(df: pd.DataFrame) -> None:
    """Generate and save 3 formatted EDA plots: class balance, feature
    histograms split by outcome, and Pearson correlation heatmap."""
    # Plot 1: Class Distribution
    fig, ax = plt.subplots(figsize=(5, 4))
    counts = df["Outcome"].value_counts().sort_index()
    bars = ax.bar(["No diabetes (0)", "Diabetes (1)"], counts, color=["#1f77b4", "#ff7f0e"])
    ax.bar_label(bars)
    ax.set(title="Class Distribution", ylabel="Number of Patients")
    fig.tight_layout()
    fig.savefig(os.path.join(OUTPUT_DIR, "eda_class_distribution.png"), dpi=200)
    plt.close(fig)

    # Plot 2: Feature Distributions by Outcome
    fig, axes = plt.subplots(2, 4, figsize=(14, 7))
    for ax, col in zip(axes.flat, COLUMN_NAMES[:-1]):
        bins = np.histogram_bin_edges(df[col].dropna(), bins=25)
        for label, text in [(0, "No diabetes"), (1, "Diabetes")]:
            ax.hist(
                df.loc[df["Outcome"] == label, col].dropna(),
                bins=bins,
                alpha=0.6,
                label=text,
            )
        ax.set(title=col, xlabel=col, ylabel="Count")
    axes[0, 0].legend()
    fig.tight_layout()
    fig.savefig(os.path.join(OUTPUT_DIR, "eda_feature_distributions.png"), dpi=200)
    plt.close(fig)

    # Plot 3: Correlation Matrix Heatmap
    corr = df.corr()
    fig, ax = plt.subplots(figsize=(8, 7))
    im = ax.imshow(corr, cmap="coolwarm", vmin=-1, vmax=1)
    ax.set_xticks(range(len(corr)), corr.columns, rotation=45, ha="right")
    ax.set_yticks(range(len(corr)), corr.columns)
    for i in range(len(corr)):
        for j in range(len(corr)):
            ax.text(j, i, f"{corr.iloc[i, j]:.2f}", ha="center", va="center", fontsize=8)
    ax.set_title("Correlation Matrix")
    fig.colorbar(im, shrink=0.8)
    fig.tight_layout()
    fig.savefig(os.path.join(OUTPUT_DIR, "eda_correlation.png"), dpi=200)
    plt.close(fig)


# ---------------------------------------------------------------------------
# 4. Model Training, Hyperparameter Tuning, and Evaluation
# ---------------------------------------------------------------------------
def train_and_evaluate_models(df: pd.DataFrame) -> pd.DataFrame:
    """Train Random Forest and XGBoost across 80/20 and 70/30 stratified splits
    using median imputation inside a Pipeline and 5-fold GridSearchCV on ROC-AUC."""
    X = df.drop(columns="Outcome")
    y = df["Outcome"]
    cv_folds = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)

    # Define models and hyperparameter grids (including class-imbalance weights)
    models_and_grids = {
        "RandomForest": (
            RandomForestClassifier(random_state=SEED),
            {
                "model__n_estimators": [200, 500],
                "model__max_depth": [4, 6, None],
                "model__min_samples_leaf": [1, 5, 10],
                "model__class_weight": [None, "balanced"],
            },
        ),
        "XGBoost": (
            XGBClassifier(random_state=SEED, eval_metric="logloss"),
            {
                "model__n_estimators": [100, 300],
                "model__max_depth": [2, 3, 4],
                "model__learning_rate": [0.01, 0.05, 0.1],
                "model__subsample": [0.8, 1.0],
                "model__scale_pos_weight": [1, 1.87],
            },
        ),
    }

    results = []
    feature_importances = {}

    for test_size in (0.2, 0.3):
        split_label = f"{round((1 - test_size) * 100)}-{round(test_size * 100)}"
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=test_size, stratify=y, random_state=SEED
        )

        # Prepare side-by-side confusion matrix figure for this split
        cm_fig, cm_axes = plt.subplots(1, 2, figsize=(9, 4))

        for ax, (model_name, (estimator, param_grid)) in zip(cm_axes, models_and_grids.items()):
            # Median imputation inside Pipeline prevents test-set data leakage
            pipeline = Pipeline([
                ("impute", SimpleImputer(strategy="median")),
                ("model", estimator),
            ])

            grid_search = GridSearchCV(
                pipeline, param_grid, scoring="roc_auc", cv=cv_folds, n_jobs=-1
            )
            grid_search.fit(X_train, y_train)
            best_pipeline = grid_search.best_estimator_

            # Evaluate on held-out test set
            y_pred = best_pipeline.predict(X_test)
            y_prob = best_pipeline.predict_proba(X_test)[:, 1]
            train_prob = best_pipeline.predict_proba(X_train)[:, 1]

            results.append({
                "split": split_label,
                "model": model_name,
                "cv_auc": grid_search.best_score_,
                "train_auc": roc_auc_score(y_train, train_prob),
                "test_auc": roc_auc_score(y_test, y_prob),
                "accuracy": accuracy_score(y_test, y_pred),
                "precision": precision_score(y_test, y_pred),
                "recall": recall_score(y_test, y_pred),
                "f1": f1_score(y_test, y_pred),
            })
            print(f"[Claude] {split_label} {model_name} Best Params: {grid_search.best_params_}")

            # Store feature importances for 70-30 split analysis
            if split_label == "70-30":
                feature_importances[model_name] = best_pipeline.named_steps["model"].feature_importances_

            # Plot Confusion Matrix
            ConfusionMatrixDisplay.from_predictions(y_test, y_pred, ax=ax, colorbar=False)
            ax.set_title(f"{model_name} ({split_label})")

            # Plot XGBoost Log-Loss Convergence Curve across boosting rounds
            if model_name == "XGBoost":
                imputer = best_pipeline.named_steps["impute"]
                X_tr_imp = imputer.transform(X_train)
                X_te_imp = imputer.transform(X_test)

                xgb_curve = XGBClassifier(**best_pipeline.named_steps["model"].get_params())
                xgb_curve.fit(
                    X_tr_imp, y_train,
                    eval_set=[(X_tr_imp, y_train), (X_te_imp, y_test)],
                    verbose=False,
                )
                evals = xgb_curve.evals_result()
                loss_fig, loss_ax = plt.subplots(figsize=(6, 4))
                loss_ax.plot(evals["validation_0"]["logloss"], label="Train")
                loss_ax.plot(evals["validation_1"]["logloss"], label="Test")
                loss_ax.set(
                    title=f"XGBoost Log Loss ({split_label})",
                    xlabel="Boosting Round",
                    ylabel="Log Loss",
                )
                loss_ax.legend()
                loss_fig.tight_layout()
                loss_fig.savefig(os.path.join(OUTPUT_DIR, f"xgb_loss_{split_label}.png"), dpi=200)
                plt.close(loss_fig)

        cm_fig.tight_layout()
        cm_fig.savefig(os.path.join(OUTPUT_DIR, f"confusion_{split_label}.png"), dpi=200)
        plt.close(cm_fig)

    # Plot Feature Importances (70-30 split) to link input features with predictions
    fi_fig, fi_axes = plt.subplots(1, 2, figsize=(11, 4.5))
    for ax, (model_name, importances) in zip(fi_axes, feature_importances.items()):
        order = np.argsort(importances)
        ax.barh(X.columns[order], importances[order], color="#2a7b9b")
        ax.set(title=f"{model_name} Feature Importance (70-30)", xlabel="Importance")
    fi_fig.tight_layout()
    fi_fig.savefig(os.path.join(OUTPUT_DIR, "feature_importance_70-30.png"), dpi=200)
    plt.close(fi_fig)

    # Save and print summary table
    results_df = pd.DataFrame(results).round(3)
    results_df.to_csv(os.path.join(OUTPUT_DIR, "claude_model_results.csv"), index=False)
    print("\n[Claude] Final Model Performance Summary:")
    print(results_df.to_string(index=False))

    fi_df = pd.DataFrame(feature_importances, index=X.columns).round(3)
    print("\n[Claude] Feature Importances (70-30):")
    print(fi_df.sort_values("XGBoost", ascending=False).to_string())
    return results_df


if __name__ == "__main__":
    cleaned_df = load_and_clean_data(RAW_FILE)
    generate_eda_plots(cleaned_df)
    train_and_evaluate_models(cleaned_df)
