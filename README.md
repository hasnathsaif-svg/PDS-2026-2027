# Lab: Effect of Additional Preprocessing on Model Performance

## Overview
This lab applies a machine learning model to the cleaned midterm dataset, adds extra preprocessing
techniques, and compares model performance before and after.

- **Dataset:** `cleaned_midterm_dataset.csv` (cleaned midterm data)
- **Target:** `<target column>`  |  **Task:** `<classification / regression>`
- **Model:** `<your model>` (different from teammate's: `<teammate model>`)
- **Notebook:** `lab_model_preprocessing.ipynb`

## Method
1. **Baseline (before):** median/mode imputation + one-hot encoding only.
2. **Additional preprocessing (after):** scaling, IQR outlier clipping, Yeo-Johnson skew transform,
   feature selection (top 75% by F-score), class balancing (classification only).
3. Each technique was tested individually and all combined, on the same 80/20 train/test split
   (`random_state=42`). All steps live in a scikit-learn `Pipeline` and are fitted on training data
   only, so there is no data leakage. 5-fold cross-validation confirms the before/after comparison.

## Results
Paste the table from `results_comparison.csv` here.

| Setup | Metric 1 | Metric 2 | ... |
|---|---|---|---|
| Baseline (before) | | | |
| All combined (after) | | | |

![comparison](comparison_chart.png)

## Discussion
Write 3-5 sentences: which technique helped most, which hurt or did nothing and why,
and the final before/after numbers.

## How to run
```bash
pip install pandas numpy scikit-learn matplotlib jupyter
jupyter notebook lab_model_preprocessing.ipynb
```
