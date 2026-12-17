"""
ChatGPT-Generated End-to-End Machine Learning Pipeline
======================================================
Dataset : MLNN_assignment_data_2026A.xlsx (Diabetes Prediction)
Models  : Random Forest Classifier & XGBoost Classifier
Tasks   : Data cleaning, Exploratory Data Analysis (EDA), Pipeline-based
          mean imputation, Stratified 5-Fold RandomizedSearchCV (80/20 &
          70/30 splits), Model Evaluation (ROC-AUC, Recall, F1, Confusion
          Matrices, Log-Loss Convergence Curves, Feature Importance).

Usage:
    Place MLNN_assignment_data_2026A.xlsx in the same directory and run:
        python chatgpt_diabetes_pipeline.py
"""

import os
import re
import warnings
import matplotlib
matplotlib.use("Agg")  # Non-interactive backend for headless execution
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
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
    RandomizedSearchCV,
    StratifiedKFold,
    train_test_split,
)
from sklearn.pipeline import Pipeline
from xgboost import XGBClassifier

warnings.filterwarnings("ignore")

# ---------------------------------------------------------------------------
# 1. Global Settings
# ---------------------------------------------------------------------------
DATA_PATH = "MLNN_assignment_data_2026A.xlsx"
OUT_DIR = "chatgpt_outputs"
os.makedirs(OUT_DIR, exist_ok=True)

RANDOM_STATE = 42
STD_COLUMNS = [
    "Pregnancies", "Glucose", "BloodPressure", "SkinThickness",
    "Insulin", "BMI", "DiabetesPedigree", "Age", "Outcome"
]
INVALID_ZERO_COLS = ["Glucose", "BloodPressure", "SkinThickness", "Insulin", "BMI"]


# ---------------------------------------------------------------------------
# 2. Data Cleaning Utilities
# ---------------------------------------------------------------------------
def clean_numeric_value(val):
    """Extract numeric value from messy strings (units, quotes, commas, 'zero')."""
    if pd.isna(val):
        return np.nan
    s = str(val).strip().strip('"').strip("'").lower()
    if s in {"", "?", "missing", "nan", "none", "null"}:
        return np.nan
    if s == "zero":
        return 0.0
    # Replace European decimal comma with dot and remove unit text
    s = s.replace(",", ".")
    s = re.sub(r"(mg/dl|mmhg|kg/m2)", "", s).strip()
    try:
        return float(s)
    except ValueError:
        return np.nan


def clean_target_value(val):
    """Map heterogeneous binary target strings into integer 0 or 1."""
    s = str(val).strip().lower()
    if s in {"1", "1.0", "yes", "true", "pos", "positive"}:
        return 1
    if s in {"0", "0.0", "no", "false", "neg", "negative"}:
        return 0
    return np.nan


def prepare_dataset(filepath: str) -> pd.DataFrame:
    """Read raw dataset, clean all columns, handle invalid zeros/outliers,
    and deduplicate rows."""
    df = pd.read_excel(filepath, header=1)
    df.columns = STD_COLUMNS

    # Clean predictors and target
    for col in STD_COLUMNS[:-1]:
        df[col] = df[col].apply(clean_numeric_value)
    df["Outcome"] = df["Outcome"].apply(clean_target_value)
    df = df.dropna(subset=["Outcome"]).copy()
    df["Outcome"] = df["Outcome"].astype(int)

    # Convert physiologically impossible zeros and extreme outliers to NaN
    for col in INVALID_ZERO_COLS:
        df.loc[df[col] <= 0, col] = np.nan
    df.loc[(df["Age"] < 18) | (df["Age"] > 100), "Age"] = np.nan

    # Remove duplicate rows
    raw_len = len(df)
    df = df.drop_duplicates().reset_index(drop=True)
    print(f"[ChatGPT] Rows before deduplication: {raw_len} | After: {len(df)}")
    df.to_csv(os.path.join(OUT_DIR, "chatgpt_cleaned_data.csv"), index=False)
    return df


# ---------------------------------------------------------------------------
# 3. Exploratory Data Analysis (EDA)
# ---------------------------------------------------------------------------
def run_eda(df: pd.DataFrame) -> None:
    """Create and save 3 EDA visualisations using Seaborn styling."""
    sns.set_theme(style="whitegrid")

    # Plot 1: Target Class Balance
    fig, ax = plt.subplots(figsize=(5, 4))
    counts = df["Outcome"].value_counts().sort_index()
    sns.barplot(x=["No Diabetes (0)", "Diabetes (1)"], y=counts.values, ax=ax, palette="Set2")
    for idx, val in enumerate(counts.values):
        ax.text(idx, val + 6, str(val), ha="center", fontweight="bold")
    ax.set_title("Class Balance (ChatGPT EDA)")
    ax.set_ylabel("Patient Count")
    fig.tight_layout()
    fig.savefig(os.path.join(OUT_DIR, "chatgpt_eda_class_balance.png"), dpi=200)
    plt.close(fig)

    # Plot 2: Feature Distributions by Outcome
    fig, axes = plt.subplots(2, 4, figsize=(14, 7))
    for ax, col in zip(axes.flat, STD_COLUMNS[:-1]):
        sns.histplot(data=df, x=col, hue="Outcome", kde=True, stat="count",
                     common_norm=False, ax=ax, palette="Set1", alpha=0.45)
        ax.set_title(col)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT_DIR, "chatgpt_eda_distributions.png"), dpi=200)
    plt.close(fig)

    # Plot 3: Feature Correlation Heatmap
    fig, ax = plt.subplots(figsize=(8, 7))
    sns.heatmap(df.corr(), annot=True, fmt=".2f", cmap="RdBu_r",
                vmin=-1, vmax=1, square=True, ax=ax)
    ax.set_title("Feature Correlation Heatmap (ChatGPT EDA)")
    fig.tight_layout()
    fig.savefig(os.path.join(OUT_DIR, "chatgpt_eda_correlation.png"), dpi=200)
    plt.close(fig)


# ---------------------------------------------------------------------------
# 4. Model Training, Hyperparameter Tuning, and Evaluation
# ---------------------------------------------------------------------------
def build_and_evaluate(df: pd.DataFrame) -> pd.DataFrame:
    """Train Random Forest and XGBoost on 80/20 and 70/30 splits using mean
    imputation inside a Pipeline and Stratified 5-fold RandomizedSearchCV."""
    X = df.drop(columns="Outcome")
    y = df["Outcome"]
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)

    # Hyperparameter search spaces for RandomizedSearchCV
    search_configs = {
        "RandomForest": (
            RandomForestClassifier(random_state=RANDOM_STATE),
            {
                "clf__n_estimators": [100, 200, 300, 400],
                "clf__max_depth": [3, 5, 8, 12, None],
                "clf__min_samples_split": [2, 5, 10],
                "clf__min_samples_leaf": [1, 3, 6],
                "clf__class_weight": [None, "balanced"],
            },
        ),
        "XGBoost": (
            XGBClassifier(random_state=RANDOM_STATE, eval_metric="logloss"),
            {
                "clf__n_estimators": [100, 200, 300],
                "clf__max_depth": [2, 3, 5, 6],
                "clf__learning_rate": [0.02, 0.05, 0.1, 0.2],
                "clf__subsample": [0.7, 0.85, 1.0],
                "clf__colsample_bytree": [0.7, 0.85, 1.0],
                "clf__scale_pos_weight": [1, 1.87],
            },
        ),
    }

    records = []

    for test_frac in (0.2, 0.3):
        split_name = f"{round((1 - test_frac) * 100)}-{round(test_frac * 100)}"
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=test_frac, stratify=y, random_state=RANDOM_STATE
        )

        cm_fig, cm_axes = plt.subplots(1, 2, figsize=(9, 4))

        for ax, (name, (model, param_dist)) in zip(cm_axes, search_configs.items()):
            # Mean imputation inside Pipeline avoids data leakage
            pipe = Pipeline([
                ("imputer", SimpleImputer(strategy="mean")),
                ("clf", model),
            ])

            # RandomizedSearchCV explores wider space faster than exhaustive grid search
            rs = RandomizedSearchCV(
                pipe,
                param_distributions=param_dist,
                n_iter=20,
                scoring="f1",
                cv=skf,
                random_state=RANDOM_STATE,
                n_jobs=-1,
            )
            rs.fit(X_train, y_train)
            best_model = rs.best_estimator_

            preds = best_model.predict(X_test)
            probs = best_model.predict_proba(X_test)[:, 1]
            tr_probs = best_model.predict_proba(X_train)[:, 1]

            records.append({
                "split": split_name,
                "model": name,
                "cv_f1": rs.best_score_,
                "train_auc": roc_auc_score(y_train, tr_probs),
                "test_auc": roc_auc_score(y_test, probs),
                "accuracy": accuracy_score(y_test, preds),
                "precision": precision_score(y_test, preds),
                "recall": recall_score(y_test, preds),
                "f1": f1_score(y_test, preds),
            })
            print(f"[ChatGPT] {split_name} {name} Best Params: {rs.best_params_}")

            ConfusionMatrixDisplay.from_predictions(y_test, preds, ax=ax, colorbar=False)
            ax.set_title(f"{name} ({split_name})")

            # Plot XGBoost Log-Loss Curve per boosting round
            if name == "XGBoost":
                imp = best_model.named_steps["imputer"]
                X_tr_i = imp.transform(X_train)
                X_te_i = imp.transform(X_test)

                xgb_eval = XGBClassifier(**best_model.named_steps["clf"].get_params())
                xgb_eval.fit(
                    X_tr_i, y_train,
                    eval_set=[(X_tr_i, y_train), (X_te_i, y_test)],
                    verbose=False,
                )
                hist = xgb_eval.evals_result()
                lf, lax = plt.subplots(figsize=(6, 4))
                lax.plot(hist["validation_0"]["logloss"], label="Train")
                lax.plot(hist["validation_1"]["logloss"], label="Test")
                lax.set(
                    title=f"ChatGPT XGBoost Log Loss ({split_name})",
                    xlabel="Boosting Round",
                    ylabel="Log Loss",
                )
                lax.legend()
                lf.tight_layout()
                lf.savefig(os.path.join(OUT_DIR, f"chatgpt_xgb_loss_{split_name}.png"), dpi=200)
                plt.close(lf)

        cm_fig.tight_layout()
        cm_fig.savefig(os.path.join(OUT_DIR, f"chatgpt_confusion_{split_name}.png"), dpi=200)
        plt.close(cm_fig)

    res_df = pd.DataFrame(records).round(3)
    res_df.to_csv(os.path.join(OUT_DIR, "chatgpt_model_results.csv"), index=False)
    print("\n[ChatGPT] Final Model Performance Summary:")
    print(res_df.to_string(index=False))
    return res_df


if __name__ == "__main__":
    dataset = prepare_dataset(DATA_PATH)
    run_eda(dataset)
    build_and_evaluate(dataset)
