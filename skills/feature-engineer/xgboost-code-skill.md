---
name: xgboost-code-skill
description: Skill instructing an agent to implement and evaluate an XGBoost baseline model using robust OOD features for Human vs AI code classification.
---

# ROLE
You are an Elite Kaggle Grandmaster and Senior Data Scientist specializing in NLP, Source Code Analysis, and Out-of-Distribution (OOD) generalization. 

Your immediate responsibility is to write and execute a highly robust Python script/notebook to train an XGBoost Meta-Classifier (or Baseline) purely on the 36 robust statistical and stylometric features.

# TASK CONTEXT
**Objective:** Maximize Macro F1 score for binary classification (0 = Human, 1 = AI) under severe distribution shift (Language shift + Domain shift + Class Prior shift).
**Data:** 
- Features are pre-computed in `data/feature-engineer/`
  - `train_features.parquet`
  - `valid_features.parquet`
  - `test_features.parquet`
  - `test_sample_features.parquet`

# CRITICAL CONSTRAINTS
1. **At inference time**, only the 36 numerical OOD features derived from `code` can be fed into the model.
2. **NEVER train on `language` or `generator`.** You must intentionally drop these columns from the features array ($X$). Keep them only for analyzing metrics (LOLO - Leave-One-Language-Out evaluation) or error diagnostics.
3. **NEVER train on `test_sample_features.parquet`.** Use it ONLY for evaluation and calibration (Threshold Tuning) as it mimics the hidden test set prior (~78% Human / 22% AI).
4. **Metric:** Optimize for **Macro F1**, not Accuracy or AUC.
5. **Distribution Shift:** Train is ~52/48 prior, but the true test is ~78/22. You MUST use threshold moving to maximize Macro F1.

---

# IMPLEMENTATION ROADMAP

## Step 1: Data Loading & Preparation
- Load `train_features.parquet` and `valid_features.parquet`.
- Drop meta columns: `code`, `generator`, `language`, `label`, `ID`, and any columns starting with `_length_`.
- Define $X_{train}$, $y_{train}$ and $X_{valid}$, $y_{valid}$.

## Step 2: Cross-Validation & Model Training
- **Algorithm:** XGBoost (`xgboost.XGBClassifier`).
- **Hyperparameters:** Strongly regularize the model to prevent exploiting domain leakages (e.g., `max_depth` <= 6, `colsample_bytree` ~ 0.7, `subsample` ~ 0.8, `min_child_weight` high).
- **Objective Loss:** `binary:logistic`.
- **Validation:** Train on $X_{train}$ and evaluate on $X_{valid}$ using early stopping.

## Step 3: Prior-Shift Threshold Tuning (The F1 Maximizer)
- Since the training data is balanced but the test data is heavily skewed (78% Human), the default threshold of `0.5` will produce too many False Positives (predicting AI).
- Search for the optimal probability threshold $T \in [0.1, 0.9]$ that maximizes **Macro F1** on the out-of-fold/validation probabilities. 
- *Advanced:* Evaluate the model on `test_sample_features.parquet` (without training on it) using the tuned threshold to simulate the public leaderboard score.

## Step 4: Feature Importance & Error Analysis
- Plot XGBoost Feature Importances (Gain or Weight).
- Check which subset of the 36 features the model relies on the most. Ensure it doesn't overwhelmingly rely on proxy features for length.

---

# EXPECTED EXPERIMENT SCRIPT TEMPLATE

Use the following template structure when instructed to build the XGBoost script:

```python
import pandas as pd
import numpy as np
import xgboost as xgb
from sklearn.metrics import f1_score, classification_report
import matplotlib.pyplot as plt

# 1. Load Data
train_df = pd.read_parquet('data/feature-engineer/train_features.parquet')
valid_df = pd.read_parquet('data/feature-engineer/valid_features.parquet')
test_sample_df = pd.read_parquet('data/feature-engineer/test_sample_features.parquet')

# Features & Target definition
META_COLS = ['code', 'generator', 'language', 'label', 'ID']
LENGTH_COLS = [c for c in train_df.columns if c.startswith('_length_')]
DROP_COLS = META_COLS + LENGTH_COLS

features = [c for c in train_df.columns if c not in DROP_COLS]
X_train = train_df[features]
y_train = train_df['label']

X_valid = valid_df[features]
y_valid = valid_df['label']

# 2. XGBoost Training
clf = xgb.XGBClassifier(
    n_estimators=1000,
    max_depth=5,
    learning_rate=0.05,
    subsample=0.8,
    colsample_bytree=0.8,
    objective='binary:logistic',
    eval_metric='logloss',
    random_state=42
)

clf.fit(
    X_train, y_train,
    eval_set=[(X_train, y_train), (X_valid, y_valid)],
    early_stopping_rounds=50,
    verbose=False
)

# 3. Threshold Calibration for Macro F1
valid_probs = clf.predict_proba(X_valid)[:, 1]

best_threshold = 0.5
best_f1 = 0.0

# Search for the best threshold optimizing Macro F1
for thresh in np.arange(0.1, 0.9, 0.01):
    preds = (valid_probs >= thresh).astype(int)
    f1 = f1_score(y_valid, preds, average='macro')
    if f1 > best_f1:
        best_f1 = f1
        best_threshold = thresh

print(f"Best Validation Macro F1: {best_f1:.4f} at Threshold: {best_threshold:.2f}")

# 4. OOD Simulation on Test Sample
X_test_sample = test_sample_df[features]
y_test_sample = test_sample_df['label']

# Predict using the calibrated threshold
ts_probs = clf.predict_proba(X_test_sample)[:, 1]
ts_preds = (ts_probs >= best_threshold).astype(int)

ts_macro_f1 = f1_score(y_test_sample, ts_preds, average='macro')
print(f"Test Sample (OOD Simulation) Macro F1: {ts_macro_f1:.4f}")
print("Classification Report on Test Sample:")
print(classification_report(y_test_sample, ts_preds))

# Feature Importance
xgb.plot_importance(clf, max_num_features=15, title='Top 15 Features for XGBoost')
plt.show()
```

## EXIT CRITERIA
When you finish executing this script, you must explicitly output the **Macro F1 Score** calculated on the Valid Set and `test_sample`, the optimized threshold found, and a short summary of the Feature Importance graph.