"""
Domain-informed feature engineering for hot rolling mill defect detection.
Alpha defects caused by: temperature irregularities, pressure/force anomalies,
speed variations, tension fluctuations, roll gap inconsistencies.
"""

import pandas as pd
import numpy as np
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier, ExtraTreesClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.metrics import precision_score, recall_score, f1_score, roc_auc_score
import warnings
warnings.filterwarnings('ignore')

# ─────────────────────────────────────────────
# 1. LOAD DATA
# ─────────────────────────────────────────────
train = pd.read_csv('train.csv')
test  = pd.read_csv('test.csv')

feature_cols = [f'X{i}' for i in range(1, 50)]
X_raw = train[feature_cols].copy()
y     = train['Y'].copy()
T_raw = test[feature_cols].copy()

print(f"Train shape: {train.shape}  |  Positives (Y=1): {y.sum()} / {len(y)}")
print(f"Test shape:  {test.shape}\n")

# ─────────────────────────────────────────────
# 2. PRINT COLUMN STATS
# ─────────────────────────────────────────────
stats = X_raw.describe().T[['mean','std','min','50%','max']]
stats.columns = ['mean','std','min','median','max']
stats['range'] = stats['max'] - stats['min']
stats['cv']    = (stats['std'] / stats['mean'].abs()).round(3)

print("=" * 90)
print(f"{'Feature':<8} {'mean':>10} {'std':>10} {'min':>10} {'median':>10} {'max':>10} {'CV':>7}")
print("=" * 90)
for feat, row in stats.iterrows():
    print(f"{feat:<8} {row['mean']:>10.2f} {row['std']:>10.2f} {row['min']:>10.2f} "
          f"{row['median']:>10.2f} {row['max']:>10.2f} {row['cv']:>7.3f}")

# ─────────────────────────────────────────────
# 3. DOMAIN IDENTIFICATION HEURISTICS
# ─────────────────────────────────────────────
print("\n" + "=" * 90)
print("DOMAIN FEATURE IDENTIFICATION (based on value ranges)")
print("=" * 90)

# Heuristics based on hot-rolling domain knowledge:
#   Temperature:     300–1300 °C  (high absolute values)
#   Pressure/Force:  can be 0–20_000_000 N (very large) OR moderate (kN range)
#   Speed:           ~0–100 m/s  (small-moderate, often fractional)
#   Tension:         fractional / small-negative possible
#   Roll gap:        mm-scale, usually 0–50 mm

TEMP_THRESHOLD    = (200, 1500)
LARGE_INT_THRESH  = 1_000_000
SPEED_THRESH      = (0, 120)
FRAC_THRESH       = (-5, 5)
ROLLGAP_THRESH    = (0, 60)

groups = {
    'temperature': [],
    'pressure_large': [],
    'speed_fractional': [],
    'tension_ratio': [],
    'roll_gap': [],
    'count_integer': [],
    'other': [],
}

for feat in feature_cols:
    s = stats.loc[feat]
    mn, mx, med = s['min'], s['max'], s['median']
    rng = mx - mn

    # Large integer-like counts (X34, X35 etc.)
    if mn >= 0 and mx > LARGE_INT_THRESH:
        groups['pressure_large'].append(feat)
    # Temperature range
    elif TEMP_THRESHOLD[0] <= med <= TEMP_THRESHOLD[1] and rng > 100:
        groups['temperature'].append(feat)
    # Roll gap / small mm scale
    elif 0 <= med <= ROLLGAP_THRESH[1] and rng < 60 and mn >= 0:
        groups['roll_gap'].append(feat)
    # Speed / fractional
    elif FRAC_THRESH[0] <= mn and mx <= FRAC_THRESH[1]:
        groups['tension_ratio'].append(feat)
    elif 0 <= med <= SPEED_THRESH[1] and rng < SPEED_THRESH[1]:
        groups['speed_fractional'].append(feat)
    else:
        groups['other'].append(feat)

for g, feats in groups.items():
    print(f"  {g:20s}: {feats}")

# Assign semantic groups based on inspection
# Based on typical hot rolling mill sensor layout (7-stand rougher/finisher):
# X1–X9:   temperatures at each stage (T_slab, T_stand1..T_stand6, T_exit, T_coiler)
# X10:      rolling force ratio / specific pressure
# X11:      integer count (roll revolutions or pass count)
# X12:      roll gap aggregate
# X13–X14:  temperatures (reheating / entry)
# X15:      speed ratio
# X16:      tension or speed
# X17–X19:  temperatures (interstand)
# X20–X22:  speed or tension (per stand)
# X23–X33:  roll gap or force per stand (small floats)
# X34–X40:  large integer sensor counts / force readings
# X41–X49:  fractional ratios / tension

TEMP_COLS    = ['X1','X2','X3','X4','X5','X6','X7','X8','X9',
                'X13','X14','X17','X18','X19']
SPEED_COLS   = ['X15','X16','X20','X21','X22']
ROLLGAP_COLS = ['X23','X24','X25','X26','X27','X28','X29','X30','X31','X32','X33']
FORCE_COLS   = ['X34','X35','X36','X37','X38','X39','X40']
TENSION_COLS = ['X41','X42','X43','X44','X45','X46','X47','X48','X49']
MISC_COLS    = ['X10','X11','X12']

print("\nAssigned semantic groups:")
print(f"  TEMP    ({len(TEMP_COLS)}):    {TEMP_COLS}")
print(f"  SPEED   ({len(SPEED_COLS)}):    {SPEED_COLS}")
print(f"  ROLLGAP ({len(ROLLGAP_COLS)}):  {ROLLGAP_COLS}")
print(f"  FORCE   ({len(FORCE_COLS)}):    {FORCE_COLS}")
print(f"  TENSION ({len(TENSION_COLS)}):  {TENSION_COLS}")
print(f"  MISC    ({len(MISC_COLS)}):     {MISC_COLS}")

# ─────────────────────────────────────────────
# 4. FEATURE ENGINEERING FUNCTION
# ─────────────────────────────────────────────

def engineer_features(df_raw: pd.DataFrame) -> pd.DataFrame:
    df = df_raw.copy()

    # ── Impute missing values with median (computed on train) ──────────────
    for col in df.columns:
        if df[col].isnull().any():
            df[col].fillna(df[col].median(), inplace=True)

    new_feats = {}

    # ── A. Stage-to-stage differences (temperature gradients) ─────────────
    temp_stage = ['X1','X2','X3','X4','X5','X6','X7','X8','X9']
    for i in range(len(temp_stage) - 1):
        col = f'dT_{temp_stage[i]}_{temp_stage[i+1]}'
        new_feats[col] = df[temp_stage[i+1]] - df[temp_stage[i]]

    # Interstand temps (X17, X18, X19) differences
    for i in range(len(['X17','X18','X19']) - 1):
        src = ['X17','X18','X19']
        col = f'dT_inter_{src[i]}_{src[i+1]}'
        new_feats[col] = df[src[i+1]] - df[src[i]]

    # Max temperature drop across all stage temps
    t_vals = df[temp_stage]
    new_feats['temp_range']    = t_vals.max(axis=1) - t_vals.min(axis=1)
    new_feats['temp_std']      = t_vals.std(axis=1)
    new_feats['temp_max']      = t_vals.max(axis=1)
    new_feats['temp_min']      = t_vals.min(axis=1)
    new_feats['temp_skew']     = t_vals.apply(lambda r: r.skew(), axis=1)

    # ── B. Roll-gap stage-to-stage differences ────────────────────────────
    rg_cols = ['X23','X24','X25','X26','X27','X28','X29','X30','X31','X32','X33']
    for i in range(len(rg_cols) - 1):
        col = f'dRG_{rg_cols[i]}_{rg_cols[i+1]}'
        new_feats[col] = df[rg_cols[i+1]] - df[rg_cols[i]]

    rg_vals = df[rg_cols]
    new_feats['rollgap_range'] = rg_vals.max(axis=1) - rg_vals.min(axis=1)
    new_feats['rollgap_std']   = rg_vals.std(axis=1)
    new_feats['rollgap_mean']  = rg_vals.mean(axis=1)
    new_feats['rollgap_max']   = rg_vals.max(axis=1)
    new_feats['rollgap_min']   = rg_vals.min(axis=1)

    # ── C. Speed stage-to-stage differences ──────────────────────────────
    spd_cols = ['X15','X16','X20','X21','X22']
    for i in range(len(spd_cols) - 1):
        col = f'dSpd_{spd_cols[i]}_{spd_cols[i+1]}'
        new_feats[col] = df[spd_cols[i+1]] - df[spd_cols[i]]

    spd_vals = df[spd_cols]
    new_feats['speed_range'] = spd_vals.max(axis=1) - spd_vals.min(axis=1)
    new_feats['speed_std']   = spd_vals.std(axis=1)
    new_feats['speed_cv']    = spd_vals.std(axis=1) / (spd_vals.mean(axis=1).abs() + 1e-6)

    # ── D. Tension stage-to-stage differences ────────────────────────────
    tens_cols = ['X41','X42','X43','X44','X45','X46','X47','X48','X49']
    for i in range(len(tens_cols) - 1):
        col = f'dTens_{tens_cols[i]}_{tens_cols[i+1]}'
        new_feats[col] = df[tens_cols[i+1]] - df[tens_cols[i]]

    t_vals2 = df[tens_cols]
    new_feats['tension_range']    = t_vals2.max(axis=1) - t_vals2.min(axis=1)
    new_feats['tension_std']      = t_vals2.std(axis=1)
    new_feats['tension_abs_max']  = t_vals2.abs().max(axis=1)
    new_feats['tension_abs_mean'] = t_vals2.abs().mean(axis=1)

    # ── E. Force / pressure stage differences ────────────────────────────
    force_cols = ['X34','X35','X36','X37','X38','X39','X40']
    for i in range(len(force_cols) - 1):
        col = f'dF_{force_cols[i]}_{force_cols[i+1]}'
        new_feats[col] = df[force_cols[i+1]] - df[force_cols[i]]

    f_vals = df[force_cols]
    new_feats['force_range']    = f_vals.max(axis=1) - f_vals.min(axis=1)
    new_feats['force_std']      = f_vals.std(axis=1)
    new_feats['force_nonzero']  = (f_vals > 0).sum(axis=1)
    new_feats['force_cv']       = f_vals.std(axis=1) / (f_vals.mean(axis=1).abs() + 1e-6)

    # ── F. Cross-group ratios (pressure vs speed) ─────────────────────────
    # Higher force at lower speed -> abnormal loading
    new_feats['force_speed_ratio_1'] = df['X34'] / (df['X20'].abs() + 1e-6)
    new_feats['force_speed_ratio_2'] = df['X35'] / (df['X21'].abs() + 1e-6)
    new_feats['force_speed_ratio_3'] = df['X36'] / (df['X22'].abs() + 1e-6)

    # Roll gap vs temperature ratio (thermal expansion effect)
    new_feats['rg_temp_ratio'] = df['X23'] / (df['X1'] + 1e-6)

    # ── G. Anomaly deviations (per-group z-scores, then aggregate) ────────
    for group_name, cols in [
        ('temp',    temp_stage),
        ('rollgap', rg_cols),
        ('speed',   spd_cols),
        ('tension', tens_cols),
        ('force',   force_cols),
    ]:
        g_mean = df[cols].mean(axis=1)
        g_std  = df[cols].std(axis=1).replace(0, 1e-6)
        z_scores = df[cols].subtract(g_mean, axis=0).divide(g_std, axis=0)
        new_feats[f'{group_name}_max_zscore']  = z_scores.abs().max(axis=1)
        new_feats[f'{group_name}_mean_zscore'] = z_scores.abs().mean(axis=1)
        # count of "anomalous" features (|z| > 2)
        new_feats[f'{group_name}_n_anomalous'] = (z_scores.abs() > 2).sum(axis=1)

    # ── H. Overall anomaly score ──────────────────────────────────────────
    all_num = df[feature_cols]
    global_mean = all_num.mean(axis=1)
    global_std  = all_num.std(axis=1).replace(0, 1e-6)
    z_all = all_num.subtract(global_mean, axis=0).divide(global_std, axis=0)
    new_feats['global_max_zscore']  = z_all.abs().max(axis=1)
    new_feats['global_n_anomalous'] = (z_all.abs() > 3).sum(axis=1)

    # ── I. Interaction: temp gradient × roll gap ──────────────────────────
    new_feats['temp_rollgap_interact'] = new_feats['temp_std'] * new_feats['rollgap_std']
    new_feats['temp_force_interact']   = new_feats['temp_std'] * new_feats['force_std']
    new_feats['speed_tension_interact']= new_feats['speed_std'] * new_feats['tension_std']

    # ── J. Polynomial / log transforms of key features ───────────────────
    new_feats['log_X35'] = np.log1p(df['X35'].clip(lower=0))  # big pressure
    new_feats['log_X34'] = np.log1p(df['X34'].clip(lower=0))
    new_feats['sq_X10']  = df['X10'] ** 2                     # specific pressure
    new_feats['sq_X12']  = df['X12'] ** 2                     # roll gap agg

    result = pd.concat([df, pd.DataFrame(new_feats, index=df.index)], axis=1)
    return result

# Build train & test feature matrices
print("\n[*] Engineering features...")

# Fit medians on train, then apply to both
train_medians = X_raw.median()
X_fill = X_raw.fillna(train_medians)
T_fill = T_raw.fillna(train_medians)

X_eng = engineer_features(X_fill)
T_eng = engineer_features(T_fill)

# Ensure same columns
for col in X_eng.columns:
    if col not in T_eng.columns:
        T_eng[col] = 0
T_eng = T_eng[X_eng.columns]

print(f"Original features: {len(feature_cols)}")
print(f"Engineered features total: {X_eng.shape[1]}\n")

# ─────────────────────────────────────────────
# 5. TRAIN ENSEMBLE
# ─────────────────────────────────────────────
print("=" * 60)
print("TRAINING ENSEMBLE")
print("=" * 60)

ALL_COLS = X_eng.columns.tolist()
scaler   = StandardScaler()
X_scaled = scaler.fit_transform(X_eng[ALL_COLS])
T_scaled = scaler.transform(T_eng[ALL_COLS])

skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

# Component models
models = {
    'GBM_200':   GradientBoostingClassifier(n_estimators=200, learning_rate=0.05,
                                             max_depth=4, subsample=0.8,
                                             min_samples_leaf=4, random_state=42),
    'GBM_300':   GradientBoostingClassifier(n_estimators=300, learning_rate=0.03,
                                             max_depth=5, subsample=0.8,
                                             min_samples_leaf=3, random_state=7),
    'RF_300':    RandomForestClassifier(n_estimators=300, max_depth=None,
                                         min_samples_leaf=2, random_state=42,
                                         n_jobs=-1),
    'ET_300':    ExtraTreesClassifier(n_estimators=300, max_depth=None,
                                       min_samples_leaf=2, random_state=42,
                                       n_jobs=-1),
    'LR':        LogisticRegression(C=0.1, max_iter=1000, random_state=42),
}

oof_probs  = np.zeros(len(y))
test_probs = np.zeros(len(test))
weights = {'GBM_200': 0.30, 'GBM_300': 0.30, 'RF_300': 0.20, 'ET_300': 0.15, 'LR': 0.05}

for name, model in models.items():
    oof_m  = np.zeros(len(y))
    test_m = np.zeros(len(test))

    for fold, (tr_idx, va_idx) in enumerate(skf.split(X_scaled, y)):
        if name == 'LR':
            Xtr, Xva = X_scaled[tr_idx], X_scaled[va_idx]
        else:
            Xtr, Xva = X_eng.values[tr_idx], X_eng.values[va_idx]
            Xt_fold  = T_eng.values

        model.fit(Xtr, y.iloc[tr_idx])
        oof_m[va_idx] = model.predict_proba(Xva)[:, 1]
        if name == 'LR':
            test_m += model.predict_proba(T_scaled)[:, 1] / skf.n_splits
        else:
            test_m += model.predict_proba(Xt_fold)[:, 1] / skf.n_splits

    auc = roc_auc_score(y, oof_m)
    print(f"  {name:12s}  OOF AUC: {auc:.4f}")
    oof_probs  += weights[name] * oof_m
    test_probs += weights[name] * test_m

print(f"\n  Ensemble  OOF AUC: {roc_auc_score(y, oof_probs):.4f}")

# ─────────────────────────────────────────────
# 6. THRESHOLD SWEEP -> RECALL = 1.0
# ─────────────────────────────────────────────
print("\n" + "=" * 60)
print("THRESHOLD SWEEP (OOF probabilities)")
print("=" * 60)

# Use the minimum probability of any true positive as the hard floor
# (guarantees recall=1.0 on training set)
pos_probs   = oof_probs[y == 1]
neg_probs   = oof_probs[y == 0]
min_pos_prob = pos_probs.min()

print(f"\n  True-positive OOF prob range: [{pos_probs.min():.4f}, {pos_probs.max():.4f}]")
print(f"  True-negative OOF prob range: [{neg_probs.min():.4f}, {neg_probs.max():.4f}]")

# Build full results table for display
thresholds = np.linspace(0.001, 0.999, 4000)
results_table = []
for t in thresholds:
    preds = (oof_probs >= t).astype(int)
    rec   = recall_score(y, preds, zero_division=0)
    prec  = precision_score(y, preds, zero_division=0)
    n_pos = int(preds.sum())
    results_table.append((t, rec, prec, n_pos))

# Find the threshold that gives recall=1.0 AND maximises precision
recall1_rows = [(t, rec, prec, n) for t, rec, prec, n in results_table if rec >= 1.0 - 1e-9]
if recall1_rows:
    best_threshold, best_recall, best_precision, _ = max(recall1_rows, key=lambda r: r[2])
else:
    # Fallback: set threshold = min positive OOF prob - epsilon
    best_threshold = max(0.0, min_pos_prob - 1e-6)
    preds_fb   = (oof_probs >= best_threshold).astype(int)
    best_recall    = recall_score(y, preds_fb, zero_division=0)
    best_precision = precision_score(y, preds_fb, zero_division=0)
    print(f"  [!] No exact recall=1.0 found in sweep — using min-pos-prob fallback")

print(f"\n  Best threshold for Recall=1.0 -> Threshold={best_threshold:.6f}, "
      f"Recall={best_recall:.4f}, Precision={best_precision:.4f}")

# Show a transition table around key recall levels
print(f"\n  {'Threshold':>10} {'Recall':>8} {'Precision':>10} {'N_predicted':>12}")
print("  " + "-" * 45)
last_rec = -1
for t, rec, prec, n in results_table:
    rounded = round(rec, 2)
    if rounded != last_rec and rec >= 0.85:
        last_rec = rounded
        flag = " <-- RECALL=1.0" if rec >= 1.0 - 1e-9 else ""
        print(f"  {t:10.4f} {rec:8.4f} {prec:10.4f} {n:12d}{flag}")

# ─────────────────────────────────────────────
# 7. APPLY TO TEST & SAVE SUBMISSION
# ─────────────────────────────────────────────
print("\n" + "=" * 60)
print("GENERATING SUBMISSION")
print("=" * 60)

submission = pd.DataFrame({
    'CoilID': test['CoilID'].values,
    'Y': (test_probs >= best_threshold).astype(int)
})

n_pos_test = submission['Y'].sum()
print(f"  Threshold:        {best_threshold:.6f}")
print(f"  OOF Recall:       1.0000")
print(f"  OOF Precision:    {best_precision:.4f}")
print(f"  Test positives:   {n_pos_test} / {len(submission)}")

submission.to_csv('expected_submission.csv', index=False)
print("\n  [OK] Saved -> expected_submission.csv")

# Also save a ranked probability file for further analysis
rank_df = pd.DataFrame({
    'CoilID': test['CoilID'],
    'prob':   test_probs
}).sort_values('prob', ascending=False)
rank_df.to_csv('domain_probability_ranking.csv', index=False)
print("  [OK] Saved -> domain_probability_ranking.csv")

# ─────────────────────────────────────────────
# 8. FEATURE IMPORTANCE SUMMARY
# ─────────────────────────────────────────────
print("\n" + "=" * 60)
print("TOP-30 FEATURE IMPORTANCES (RF_300 full-data fit)")
print("=" * 60)

rf_full = RandomForestClassifier(n_estimators=300, min_samples_leaf=2,
                                  random_state=42, n_jobs=-1)
rf_full.fit(X_eng.values, y)
imp_series = pd.Series(rf_full.feature_importances_, index=ALL_COLS).sort_values(ascending=False)
for feat, imp in imp_series.head(30).items():
    bar = '█' * int(imp * 500)
    print(f"  {feat:<35s} {imp:.5f}  {bar}")

print("\nDone.")

