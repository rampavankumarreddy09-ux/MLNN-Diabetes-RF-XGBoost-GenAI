# Diabetes classification with Random Forest and XGBoost

Two standalone Python versions of the ChatGPT and Claude coursework notebooks compare baseline and tuned models. Each script uses seed 42, stratified 80:20 and 70:30 splits, and 20 random search candidates per model and split with five-fold ROC-AUC scoring.

## Run locally

Use Python 3.12 in a virtual environment. Place the original coursework workbook beside the scripts or supply its path as shown. The workbook is not bundled.

```bash
python -m pip install -r requirements.txt
python ChatGPT_Diabetes_RF_XGBoost.py "MLNN_assignment_data_2026A.xlsx"
python Claude_Diabetes_RF_XGBoost.py "MLNN_assignment_data_2026A.xlsx"
```

If the workbook has a different name, substitute its actual path. Use the original Excel workbook with headers on the second row and the Data sheet. Both scripts retrain the models. Random Forest searches and bootstrap calculations may take several minutes.

## Results

Each script saves PNG figures and CSV tables in its own directory, ChatGPT_results or Claude_results. Open all_model_metrics.csv in each folder to compare the eight rows. Use --output with a different folder to preserve earlier runs.

The ChatGPT workflow includes fold-based convergence diagnostics and paired bootstrap comparisons. The Claude workflow includes feature rankings, a training-only validation split for boosting curves and out-of-bag forest accuracy. The search spaces and indicator column order differ. The test sets overlap across split ratios, so comparisons describe the two workflows on related samples.

## Report figures

| Figure | Output |
|---|---|
| 1 | ChatGPT_results/missing_and_classes.png |
| 2 | ChatGPT_results/distributions.png |
| 3 | Claude_results/correlations.png |
| 4 | ChatGPT_results/confusion_matrices.png (bottom row, XGBoost 70:30) |
| 5 | Claude_results/xgboost_loss.png |

Keep the workbook private unless you have permission to distribute it. Give the examiner access through the approved coursework channel.
