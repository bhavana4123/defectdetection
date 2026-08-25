# Alpha Defect Detection in Hot Rolling Mills

Binary classification model that predicts whether a steel coil develops an **Alpha defect** (`Y=1`) or comes out defect-free (`Y=0`) after passing through a hot rolling mill, using anonymized process-sensor data.

## Problem Statement

- **Task:** Binary classification on 49 anonymous continuous features (`X1`–`X49`)
- **Training set:** 1,352 samples, 66 positives (**4.88% defect rate** — highly imbalanced)
- **Test set:** 339 samples (unlabeled)
- **Evaluation criteria:**
  - Primary — **Recall = 100%** (zero tolerated false negatives; a missed defect causes downstream failures)
  - Secondary — **Precision > 90%** (minimize false alarms, but they're acceptable relative to misses)

## Approach

```
Raw data (49 features)
      │
      ▼
Median imputation (fit on train only)
      │
      ▼
Domain feature engineering (49 → 136 features)
      │  stage-to-stage diffs · rule-based flags · cross-group ratios
      │  per-group z-score anomalies · log/polynomial transforms
      ▼
Class imbalance handling
      │  SMOTE · scale_pos_weight ≈ 19.5x
      ▼
Ensemble training (5-fold StratifiedKFold CV)
      │  XGBoost · LightGBM · Random Forest
      ▼
Probability calibration (isotonic regression)
      │
      ▼
Threshold optimization (sweep for recall = 1.0 / 0.97)
      │
      ▼
Submission
```

### Key EDA finding

Alpha defects occur when furnace exit temperature (`X13`) spikes **while** rolling force/speed metrics (`X34`–`X38`) drop simultaneously — consistent with the physical intuition that insufficient rolling pressure at elevated temperature leaves the alpha phase un-transformed. The engineered feature `temp_force_ratio = X13 / (X35/1e6 + 1)` gives the strongest single-feature separation (~20x between classes).

### Final model

A soft-vote ensemble of isotonic-calibrated **XGBoost** and **LightGBM** (each weighted 50%), trained on 136 engineered features with SMOTE-balanced data.

| Metric (5-fold OOF) | Value |
|---|---|
| AUC | 0.876 |
| Recall (at threshold) | 1.000 |
| Precision (at recall=1.0) | 0.061 |

The precision/recall tension is architectural: at ~4.88% prevalence and AUC≈0.88, the theoretical best-case precision at recall=1.0 is only ~6–8%, so guaranteeing zero missed defects means accepting a large number of false-positive flags.

## Repository Contents

| File/Folder | Description |
|---|---|
| `solution.ipynb` | Main notebook — EDA, feature engineering, model training |
| `domain_features.py` | Domain/engineered feature construction |
| `rule_based_features.py` | Threshold-based rule flags derived from EDA |
| `optimize_model.py` | Hyperparameter tuning (Optuna) |
| `submission_variants.py` | Generates submissions at different recall/threshold targets |
| `approach.txt` | Full write-up: EDA findings, feature list, models tried, challenges |
| `*.pkl` | Saved models, scaler, imputer, and calibrated thresholds |
| `train.csv` / `test.csv` | Competition datasets |
| `sub_recall*.csv`, `expected_submission.csv` | Submission files at different recall targets |
| `catboost_info/`, `plots/`, `submissions/` | Training logs, EDA plots, submission history |

## Tools & Stack

- **Language:** Python 3.11
- **ML:** scikit-learn, XGBoost, LightGBM
- **Imbalance handling:** imbalanced-learn (SMOTE)
- **Tuning:** Optuna (TPE sampler)
- **Calibration:** `CalibratedClassifierCV` (isotonic)
- **Data/stats:** pandas, numpy, scipy.stats

## Challenges

- Three "hard" defect coils sit in a probability range indistinguishable from normal coils, forcing an extremely low decision threshold (and ~1,000 false positives) to guarantee full recall.
- Severe class imbalance (4.88% positive rate) caps achievable precision at recall=1.0 well below the 90% target regardless of threshold tuning.
- Features are anonymized; physical meaning (temperature, force, speed, tension, roll gap) was inferred from value ranges and validated via feature-importance rankings.

See `approach.txt` for the full methodology write-up, including detailed EDA tables and every modeling approach tried.
