# Credit Card Fraud Detection on heavily imbalanced data

A team project of four comparing classifiers and resampling methods for spotting fraudulent card transactions.

## Problem

Of 284,807 transactions, only 492 (0.172%) are fraud. A model that calls everything genuine is over 99.8% accurate and catches nothing, so accuracy is not a useful measure here.

## Architecture

```mermaid
flowchart TD
    A[creditcard.csv<br/>284,807 rows] --> B[EDA]
    B --> C[Drop raw time,<br/>keep hour of day]
    C --> D[Stratified 5-fold split]
    D --> E[Training part]
    D --> T[Held-out part<br/>56,961 rows]
    E --> F[Resampling<br/>random, SMOTE, ADASYN]
    F --> G[Model comparison<br/>logistic regression, KNN, trees,<br/>random forest, XGBoost]
    G --> H[XGBoost on randomly<br/>oversampled data]
    H --> I[ROC-AUC on held-out part]
    T --> I
```

The notebook also tries no resampling and random undersampling.

## Result

The final XGBoost model reached **0.98 ROC-AUC** on a held-out set of 56,961 transactions.

## Setup

These steps come from reading the code and have not been re-run.

1. Download `creditcard.csv` from [Kaggle](https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud).
2. Put it in the same folder as the notebook.
3. Install the libraries:

```bash
pip install numpy pandas matplotlib seaborn scipy scikit-learn imbalanced-learn xgboost scikit-optimize notebook
```

4. Run `Credit_Card_Fraud_Detection_Capstone_SaiTharun.ipynb` from top to bottom. Some model searches are slow. Package versions are not pinned, and newer releases may need code changes.

## Demo

TODO: screenshot of the class imbalance chart.

TODO: screenshot of the final ROC curve and confusion matrix.

## What I learned / limitations

**Limitations**

- The tuning score of 0.9999 is inflated: data was oversampled before cross-validation, so copies of the same fraud cases sat in both training and validation folds. Resampling belongs inside each fold, for example with an `imblearn` pipeline.
- The same held-out fold was used to compare methods and to report the result, so 0.98 is likely somewhat optimistic. There is no untouched test set.
- Precision and recall are not printed for the final tuned model. ROC-AUC alone can look strong when fraud is this rare, and PR-AUC was not calculated.
- The data covers two days in 2013 and the split is not by time, so this does not show how the model would do on later fraud.
- Features are anonymised (V1 to V28), which limits any explanation of why a transaction was flagged.

**My part in the team**

TODO: the parts you did yourself.

**What I learned**

TODO: two or three points in your own words that you can explain in an interview.
