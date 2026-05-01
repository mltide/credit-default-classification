# Credit Default Classification

## Project Overview

This repository contains a final Machine Learning project focused on borrower default prediction in consumer lending. The task is formulated as a supervised binary classification problem, where the model estimates whether a borrower is likely to enter default status based on historical credit product data.

The project follows a full applied ML workflow: exploratory data analysis, borrower-level aggregation, feature engineering, model training, evaluation and interpretation of results. The modeling stage applies three gradient boosting algorithms: LightGBM, XGBoost and CatBoost.

## Problem Statement

### Business Context

Credit default prediction is a core task in credit risk management. A default event represents a borrower's failure to meet contractual debt obligations, including missed payments of principal or interest. In banking practice, a credit exposure is commonly treated as defaulted when delinquency reaches 90 days or more.

Accurate default prediction helps financial institutions estimate borrower risk, reduce expected credit losses and improve portfolio quality. In operational settings, such models support credit approval, limit assignment, risk-based pricing and early risk monitoring.

### Project Objective

The objective of this project is to build a machine learning model that estimates the probability of borrower default. The target variable is binary:

- `0` - non-default borrower;
- `1` - default borrower.

The primary model quality metric is ROC-AUC, since the business goal is to rank borrowers by risk rather than optimize a single fixed classification threshold. Precision, Recall, F1-score and the Confusion Matrix are used as complementary metrics.

### Scope

This project focuses only on default prediction. In a real credit risk ecosystem, such a model would usually be part of a broader analytical framework that may also include credit limit assignment, behavioral scoring, collection prioritization, PD, EAD and LGD estimation.

## Dataset Description

The source dataset contains historical credit product records. Each row in the raw data corresponds to a single credit product, not to a unique borrower. Therefore, one borrower may have multiple loan-level records.

The features include:

- borrower and loan sequence identifiers;
- binned temporal features;
- binned financial and utilization features;
- delinquency count features;
- binary zero-delinquency indicators;
- encoded payment history features;
- encoded categorical loan attributes;
- closure-related flags.

Numerical variables are mostly represented as ordinal bins. Categorical variables are anonymized through integer encoding and do not necessarily preserve semantic ordering.

## Project Structure

```text
credit-default-classification/
├── README.md
├── data/
│   ├── interim/
│   │   └── aggregated_dataset.pq
│   ├── processed/
│   │   └── processed_dataset.pq
│   └── raw/
│       ├── description.xlsx
│       ├── train_target.csv
│       └── train_data/
│           ├── train_data_0.pq
│           ├── train_data_1.pq
│           ├── train_data_2.pq
│           ├── train_data_3.pq
│           ├── train_data_4.pq
│           ├── train_data_5.pq
│           ├── train_data_6.pq
│           ├── train_data_7.pq
│           ├── train_data_8.pq
│           ├── train_data_9.pq
│           ├── train_data_10.pq
│           └── train_data_11.pq
└── notebooks/
    ├── 01_exploratory data analysis.ipynb
    ├── 02_feature_engineering.ipynb
    └── 03_modeling.ipynb
```

## Methodology

The project follows the CRISP-DM structure:

| Stage | Notebook | Description |
|---|---|---|
| Business Understanding | `README.md` | Problem definition, business context and project objective |
| Data Understanding | `notebooks/01_exploratory data analysis.ipynb` | Dataset inspection, target analysis and feature diagnostics |
| Data Preparation | `notebooks/02_feature_engineering.ipynb` | Borrower-level feature construction, feature pruning and preprocessing |
| Modeling and Evaluation | `notebooks/03_modeling.ipynb` | Model training, cross-validation and final evaluation |

## Exploratory Data Analysis

The raw dataset is stored as 12 parquet partitions. Initial inspection confirmed consistent schema across partitions, no missing values and no duplicate `(id, rn)` pairs. Since the raw data is loan-level, it was aggregated to borrower-level before modeling.

The borrower-level dataset contains 3,000,000 borrowers and 60 columns after merging with the target variable. The target distribution is strongly imbalanced: non-default borrowers represent 96.45% of observations, while default borrowers represent 3.55%. The imbalance ratio is approximately 27:1.

EDA showed that individual features have weak standalone predictive power. Payment history features and binary indicators related to the absence of delinquencies provide the strongest individual signals, while most numerical features demonstrate weak linear association with the target. Correlation analysis did not reveal severe multicollinearity and outliers were treated as valid borrower behavior rather than noise.

The main conclusion from EDA is that model performance is expected to depend primarily on non-linear interactions and engineered behavioral features rather than raw individual variables.

## Feature Engineering

Feature engineering transforms the aggregated borrower-level dataset into a compact model-ready representation. The feature construction process includes:

- delinquency aggregation features;
- financial stress features;
- temporal dynamics features;
- payment behavior features;
- interaction features;
- binary risk indicators.

The original dataset was expanded from 60 to 86 columns during feature construction. Then feature selection was applied to remove identifiers, raw delinquency variables, raw monthly payment history features, weak categorical encodings and redundant financial features. The final processed dataset contains 3,000,000 rows and 50 columns.

Additional preprocessing included log transformations for skewed engineered features, memory optimization through type downcasting and conversion of selected categorical variables to compact representations. The final processed dataset was saved to `data/processed/processed_dataset.pq`.

## Modeling Strategy

The modeling stage uses three gradient boosting algorithms:

- LightGBM;
- XGBoost;
- CatBoost.

The data is split into training and test sets using an 80/20 stratified split. Class imbalance is handled by applying `RandomUnderSampler` only to the training set. The test set remains untouched to provide an unbiased hold-out evaluation.

Each model is evaluated using 5-fold stratified cross-validation on the resampled training data. The final metrics are computed on the original hold-out test set using a fixed classification threshold of 0.5.

## Results

| Model | CV ROC-AUC Mean | CV ROC-AUC Std | Train ROC-AUC | Test ROC-AUC | Precision | Recall | F1-score |
|---|---:|---:|---:|---:|---:|---:|---:|
| LightGBM | 0.7160 | 0.0019 | 0.743433 | 0.717865 | 0.197309 | 0.053035 | 0.083599 |
| XGBoost | 0.7158 | 0.0016 | 0.735584 | 0.717496 | 0.184987 | 0.055336 | 0.085189 |
| CatBoost | 0.7144 | 0.0019 | 0.733962 | 0.716806 | 0.190128 | 0.052471 | 0.082244 |

LightGBM achieves the highest Test ROC-AUC, although the difference between the three models is minimal. XGBoost shows a slightly higher Recall and F1-score at the fixed threshold, while CatBoost demonstrates comparable ranking quality.

All models generalize consistently: the Train vs Test ROC-AUC gap is moderate and does not indicate severe overfitting. However, Recall remains low, which means that the fixed-threshold classifier identifies only a small share of default borrowers. This reflects limited class separability in the current feature space.

## Final Conclusion

All three gradient boosting models demonstrate highly consistent performance. LightGBM achieves the highest Test ROC-AUC of 0.7179, while XGBoost and CatBoost produce nearly identical results. The narrow spread in ROC-AUC indicates that model choice is no longer the main limiting factor.

The current feature space has been effectively saturated. The models extract almost the same predictive signal from the available features and further hyperparameter tuning or switching between similar algorithms is unlikely to produce a substantial ROC-AUC improvement.

To improve performance meaningfully, the next step should focus on increasing the informational content of the feature space. In particular, count-based and frequency-based aggregations should be added to preserve more temporal structure from the original loan-level data. Examples include counts of delinquency events by time window, frequency of payment status transitions, number of credit utilization spikes, recency-weighted event counts and behavioral stability indicators.

Such features provide a practical compromise between static aggregation and full sequence modeling. They can capture recurrence, intensity and regime shifts without requiring a dedicated time-series or deep learning architecture.

## Reproducibility

### Environment

The project was developed in Python using the following main libraries:

```text
pandas
numpy
matplotlib
seaborn
scipy
tqdm
scikit-learn
imbalanced-learn
lightgbm
xgboost
catboost
pyarrow
```

### Running the Project

Run the notebooks in the following order:

1. `notebooks/01_exploratory data analysis.ipynb`
2. `notebooks/02_feature_engineering.ipynb`
3. `notebooks/03_modeling.ipynb`

The intermediate and processed datasets are saved as parquet files to support efficient reloading and reproducible experimentation.

## Limitations and Future Work

The final ROC-AUC is above the random baseline and confirms the presence of predictive signal, but it remains below a strong production-level credit scoring target. The main limitation is not the choice of boosting algorithm, but the compressed static representation of borrower history.

Future improvements should focus on richer feature construction from the original loan-level records, including count-based temporal aggregations, rolling-window statistics, recency-weighted indicators and sequence-aware representations. Additional gains may also come from external credit bureau data, calibration, threshold optimization and segment-level model validation.
