"""
Rule-based feature engineering from statistical analysis of defect patterns.
Defects: X13 HIGH, X35/X34/X36/X37/X38 LOW, X10/X32/X30/X31 elevated.
"""
import pandas as pd
import numpy as np
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import precision_score, recall_score, roc_auc_score
from sklearn.calibration import CalibratedClassifierCV
import warnings
warnings.filterwarnings('ignore')
import xgboost as xgb

# ─────────────────────────────────────────────
# LOAD
# ─────────────────────────────────────────────
train = pd.read_csv('train.csv')
test  = pd.read_csv('test.csv')

feature_cols = [f'X{i}' for i in range(1, 50)]
X_raw = train[feature_cols].copy()
y     = train['Y'].copy()
T_raw = test[feature_cols].copy()

neg, pos = int((y==0).sum()), int((y==1).sum())
spw = neg / pos
print(f"Train: {pos} defects / {neg} normal / {len(y)} total\n")

# ─────────────────────────────────────────────
# 1. RULE-BASED FEATURE ANALYSIS
# ─────────────────────────────────────────────
print("=" * 70)
print("RULE-BASED FEATURE ANALYSIS")
print("=" * 70)

# Thresholds from domain observation
RULES = {
    'X13_high' : ('X13',  'gt', 1100),
    'X35_low'  : ('X35',  'lt', 3_000_000),
    'X36_low'  : ('X36',  'lt', 500),
    'X34_low'  : ('X34',  'lt', 500),
    'X38_low'  : ('X38',  'lt', 200),
}

df0 = train[y == 0][feature_cols]
df1 = train[y == 1][feature_cols]

print(f"\n  Key feature means — Defect vs Normal:")
print(f"  {'Feature':>8}  {'Defect mean':>14}  {'Normal mean':>14}  "
      f"{'Ratio D/N':>10}  Rule threshold")
print("  " + "-" * 72)
for feat in ['X13','X35','X36','X34','X37','X38','X10','X30','X31','X32','X29']:
    m1 = df1[feat].mean(); m0 = df0[feat].mean()
    ratio = m1/m0 if m0 != 0 else float('inf')
    rule_info = ""
    for rname, (rf, op, rv) in RULES.items():
        if rf == feat:
            rule_info = f"  {rname}: {op} {rv:,}"
    print(f"  {feat:>8}  {m1:>14.2f}  {m0:>14.2f}  {ratio:>10.3f}{rule_info}")

# ─────────────────────────────────────────────
# 2. BUILD RULE FLAGS & CHECK SEPARATION
# ─────────────────────────────────────────────
print("\n" + "=" * 70)
print("RULE FLAG SEPARATION: % of defects vs normal with flag=True")
print("=" * 70)

def add_rules(df):
    out = df.copy()
    # Median-impute any NaN
    for col in feature_cols:
        if out[col].isnull().any():
            out[col] = out[col].fillna(df[col].median())

    out['X13_high']  = (out['X13'] > 1100).astype(int)
    out['X35_low']   = (out['X35'] < 3_000_000).astype(int)
    out['X36_low']   = (out['X36'] < 500).astype(int)
    out['X34_low']   = (out['X34'] < 500).astype(int)
    out['X38_low']   = (out['X38'] < 200).astype(int)

    # Combined: must satisfy X13_high AND X35_low AND X36_low
    out['combined_flag'] = (
        (out['X13'] > 1100) &
        (out['X35'] < 3_000_000) &
        (out['X36'] < 500)
    ).astype(int)

    # Temperature / force ratio
    out['temp_force_ratio'] = out['X13'] / (out['X35'] / 1_000_000 + 1)

    # Low activity score (all low-activity metrics together)
    out['low_activity_score'] = (
        out['X35'] + out['X36'] * 1000 + out['X37'] * 1000 + out['X38'] * 1000
    ) / (out['X13'] + 1e-6)

    return out

train_feat = add_rules(train[feature_cols].copy())
test_feat  = add_rules(test[feature_cols].copy())

# Use train labels for separation analysis
flags = ['X13_high','X35_low','X36_low','X34_low','X38_low','combined_flag']
print(f"\n  {'Flag':>18}  {'Defect %':>10}  {'Normal %':>10}  {'Lift':>8}")
print("  " + "-" * 52)
for flag in flags:
    pct_def = train_feat.loc[y==1, flag].mean() * 100
    pct_nor = train_feat.loc[y==0, flag].mean() * 100
    lift    = pct_def / (pct_nor + 1e-6)
    print(f"  {flag:>18}  {pct_def:>9.1f}%  {pct_nor:>9.1f}%  {lift:>8.2f}x")

# Distribution of continuous engineered features
print(f"\n  Engineered feature distributions:")
for feat in ['temp_force_ratio', 'low_activity_score']:
    d_med = train_feat.loc[y==1, feat].median()
    n_med = train_feat.loc[y==0, feat].median()
    d_p75 = train_feat.loc[y==1, feat].quantile(0.75)
    n_p75 = train_feat.loc[y==0, feat].quantile(0.75)
    print(f"  {feat}:")
    print(f"    Defect  — median={d_med:.2f}  p75={d_p75:.2f}")
    print(f"    Normal  — median={n_med:.2f}  p75={n_p75:.2f}")

# combined_flag precision/recall standalone
cf_pred = train_feat['combined_flag']
cf_rec  = recall_score(y, cf_pred, zero_division=0)
cf_prec = precision_score(y, cf_pred, zero_division=0)
print(f"\n  combined_flag standalone: Recall={cf_rec:.4f}  Precision={cf_prec:.4f}")

# ─────────────────────────────────────────────
# 3. FEATURE MATRIX — target features + rules
# ─────────────────────────────────────────────
TARGET_RAW = ['X13','X35','X36','X34','X37','X38','X10','X32','X30','X31','X29']
RULE_FEATS = ['X13_high','X35_low','X36_low','X34_low','X38_low',
              'combined_flag','temp_force_ratio','low_activity_score']

# Additional interaction features
def add_interactions(df_feat):
    out = df_feat.copy()
    # Log scale for force features (huge range)
    for col in ['X35','X36','X34','X37','X38']:
        out[f'log_{col}'] = np.log1p(out[col].clip(lower=0))
    # Ratios among the target features
    out['X34_X35_ratio']  = out['X34'] / (out['X35'] / 1e6 + 1)
    out['X36_X13_ratio']  = out['X36'] / (out['X13'] + 1)
    out['X38_X35_ratio']  = out['X38'] / (out['X35'] / 1e6 + 1)
    # Anomaly: how far each feature deviates from its defect-class mean
    defect_means = {
        'X13': 1312, 'X35': 2_500_000, 'X36': 200,
        'X34': 200,  'X37': 500,       'X38': 50,
        'X10': 8.5,  'X32': 18,        'X30': 11, 'X31': 15, 'X29': 7.5
    }
    for feat, dm in defect_means.items():
        out[f'{feat}_dev_from_defect'] = (out[feat] - dm).abs()
    # Sum-of-flags
    out['n_low_flags'] = (
        out['X35_low'] + out['X36_low'] + out['X34_low'] + out['X38_low']
    )
    out['all_conditions'] = (
        (out['X13'] > 1100) &
        (out['X35'] < 5_000_000) &
        (out['X36'] < 1000) &
        (out['X34'] < 1000) &
        (out['X38'] < 200)
    ).astype(int)
    return out

train_feat = add_interactions(train_feat)
test_feat  = add_interactions(test_feat)

# Final feature list for model
INTER_FEATS = [c for c in train_feat.columns
               if c not in feature_cols and c not in ['Y','CoilID']]
MODEL_COLS  = TARGET_RAW + INTER_FEATS

# Keep only columns present in both
MODEL_COLS = [c for c in MODEL_COLS if c in train_feat.columns and c in test_feat.columns]
print(f"\n  Total model features: {len(MODEL_COLS)}")
print(f"  Raw target features:  {len(TARGET_RAW)}")
print(f"  Engineered features:  {len(MODEL_COLS) - len(TARGET_RAW)}")

Xm = train_feat[MODEL_COLS].values.astype(np.float32)
Tm = test_feat[MODEL_COLS].values.astype(np.float32)
yv = y.values

# ─────────────────────────────────────────────
# 4. TRAIN XGBoost — 5-Fold CV
# ─────────────────────────────────────────────
print("\n" + "=" * 70)
print("XGBOOST — 5-FOLD CV (rule-based feature set)")
print("=" * 70)

skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

# Run multiple configs and pick best
configs = {
    'XGB_base': dict(n_estimators=500, learning_rate=0.02, max_depth=4,
                     subsample=0.8, colsample_bytree=0.8, scale_pos_weight=spw,
                     min_child_weight=1, reg_alpha=0.1, reg_lambda=1.0,
                     use_label_encoder=False, eval_metric='logloss',
                     random_state=42, n_jobs=-1, verbosity=0),
    'XGB_deep': dict(n_estimators=400, learning_rate=0.03, max_depth=6,
                     subsample=0.7, colsample_bytree=0.7, scale_pos_weight=spw,
                     min_child_weight=1, reg_alpha=0.05, reg_lambda=0.5,
                     use_label_encoder=False, eval_metric='logloss',
                     random_state=7,  n_jobs=-1, verbosity=0),
    'XGB_wide': dict(n_estimators=600, learning_rate=0.01, max_depth=3,
                     subsample=0.9, colsample_bytree=0.9, scale_pos_weight=spw*1.5,
                     min_child_weight=1, reg_alpha=0.2, reg_lambda=2.0,
                     use_label_encoder=False, eval_metric='logloss',
                     random_state=13, n_jobs=-1, verbosity=0),
}

all_oofs  = {}
all_tests = {}

for cname, params in configs.items():
    oof = np.zeros(len(yv)); tp = np.zeros(len(Tm))
    for tr, va in skf.split(Xm, yv):
        cal = CalibratedClassifierCV(
            xgb.XGBClassifier(**params), method='isotonic', cv=3)
        cal.fit(Xm[tr], yv[tr])
        oof[va] = cal.predict_proba(Xm[va])[:,1]
        tp += cal.predict_proba(Tm)[:,1] / skf.n_splits
    auc = roc_auc_score(yv, oof)
    print(f"  {cname:12s}  AUC={auc:.4f}  "
          f"pos_min={oof[yv==1].min():.4f}  neg_p95={np.percentile(oof[yv==0],95):.4f}")
    all_oofs[cname]  = oof
    all_tests[cname] = tp

# Ensemble
ens_oof  = np.mean([v for v in all_oofs.values()], axis=0)
ens_test = np.mean([v for v in all_tests.values()], axis=0)
print(f"  {'Ensemble':12s}  AUC={roc_auc_score(yv, ens_oof):.4f}  "
      f"pos_min={ens_oof[yv==1].min():.4f}  neg_p95={np.percentile(ens_oof[yv==0],95):.4f}")

# ─────────────────────────────────────────────
# 5. THRESHOLD SWEEP — find recall=1.0
# ─────────────────────────────────────────────
print("\n" + "=" * 70)
print("THRESHOLD TABLE — ALL MODELS")
print("=" * 70)

def sweep_thresholds(oof, test_p, label):
    pos_p = oof[yv == 1]
    # Dense grid around actual positive probs
    multipliers = np.linspace(0.5, 1.05, 30)
    t_cands = np.concatenate([
        (pos_p[:, None] * multipliers[None, :]).ravel(),
        np.linspace(0.001, 0.5, 3000)
    ])
    t_cands = np.unique(np.clip(t_cands, 1e-6, 1-1e-6))

    rows = []
    for t in t_cands:
        preds = (oof >= t).astype(int)
        rec   = recall_score(yv, preds, zero_division=0)
        prec  = precision_score(yv, preds, zero_division=0)
        fn    = int(((preds==0) & (yv==1)).sum())
        fp    = int(((preds==1) & (yv==0)).sum())
        nt    = int((test_p >= t).sum())
        rows.append((t, rec, prec, fn, fp, nt))

    # Print transition table
    print(f"\n  [{label}]")
    print(f"  {'Thresh':>9} {'Recall':>7} {'Prec':>8} {'FN':>4} {'FP':>6} {'Test+':>7}")
    print("  " + "-" * 48)
    seen = set()
    for t, r, p, fn, fp, nt in rows:
        if fn not in seen and r >= 0.80:
            seen.add(fn)
            flag = "  <-- RECALL=1.0" if fn == 0 else ""
            print(f"  {t:9.5f} {r:7.4f} {p:8.4f} {fn:4d} {fp:6d} {nt:7d}{flag}")

    # Best at recall=1.0
    r1 = [(t,r,p,fn,fp,nt) for t,r,p,fn,fp,nt in rows if fn == 0]
    if r1:
        best = max(r1, key=lambda x: x[2])
        return best, rows
    else:
        best = min(rows, key=lambda x: x[3])
        return best, rows

results = {}
model_list = list(configs.keys()) + ['Ensemble']
oof_map  = {**all_oofs,  'Ensemble': ens_oof}
test_map = {**all_tests, 'Ensemble': ens_test}

for mname in model_list:
    best, rows = sweep_thresholds(oof_map[mname], test_map[mname], mname)
    results[mname] = (best, rows)

# ─────────────────────────────────────────────
# 6. SUMMARY
# ─────────────────────────────────────────────
print("\n" + "=" * 70)
print("SUMMARY — best recall=1.0 threshold per model")
print("=" * 70)
print(f"  {'Model':>14} {'Thresh':>9} {'Recall':>7} {'Prec':>8} {'FN':>4} {'FP':>6} {'Test+':>7}")
print("  " + "-" * 60)

best_model_name = None
best_prec       = -1
for mname in model_list:
    (t, r, p, fn, fp, nt), _ = results[mname]
    flag = " ***" if fn == 0 and p > best_prec else ""
    if fn == 0 and p > best_prec:
        best_prec = p; best_model_name = mname
    print(f"  {mname:>14} {t:9.5f} {r:7.4f} {p:8.4f} {fn:4d} {fp:6d} {nt:7d}{flag}")

# ─────────────────────────────────────────────
# 7. SAVE SUBMISSION IF PRECISION > 20%
# ─────────────────────────────────────────────
print("\n" + "=" * 70)
print("SUBMISSION DECISION")
print("=" * 70)

(bt, br, bp, bfn, bfp, bnt), _ = results[best_model_name]
best_oof  = oof_map[best_model_name]
best_test = test_map[best_model_name]

print(f"\n  Best model: {best_model_name}")
print(f"  Threshold:  {bt:.5f}")
print(f"  OOF Recall: {br:.4f}   FN={bfn}")
print(f"  Precision:  {bp:.4f}")
print(f"  Test+:      {bnt} / {len(test)}")

if bp > 0.20 and bfn == 0:
    preds = (best_test >= bt).astype(int)
    sub = pd.DataFrame({'CoilID': test['CoilID'].values, 'Y': preds})
    sub.to_csv('expected_submission.csv', index=False)
    print(f"\n  Precision={bp:.4f} > 0.20 -- CONDITION MET!")
    print(f"  Saved -> expected_submission.csv")
    print(f"  Predicted defects: {preds.sum()} / {len(test)}")
else:
    reason = f"FN={bfn}>0" if bfn > 0 else f"Precision={bp:.4f} <= 0.20"
    print(f"\n  Condition NOT met ({reason}).")
    print(f"  Saving best-available submission anyway...")
    preds = (best_test >= bt).astype(int)
    sub = pd.DataFrame({'CoilID': test['CoilID'].values, 'Y': preds})
    sub.to_csv('expected_submission.csv', index=False)
    print(f"  Saved -> expected_submission.csv  (defects={preds.sum()})")

# ─────────────────────────────────────────────
# 8. FEATURE IMPORTANCES
# ─────────────────────────────────────────────
print("\n" + "=" * 70)
print("FEATURE IMPORTANCES (XGB_base full retrain)")
print("=" * 70)

xgb_full = xgb.XGBClassifier(**configs['XGB_base'])
xgb_full.fit(Xm, yv)
imp = pd.Series(xgb_full.feature_importances_, index=MODEL_COLS).sort_values(ascending=False)
print(f"\n  {'Feature':>35}  Importance  Bar")
for feat, val in imp.head(25).items():
    bar = '#' * int(val * 400)
    print(f"  {feat:>35}  {val:.5f}   {bar}")

# ─────────────────────────────────────────────
# 9. COMPARE VS PREVIOUS BEST
# ─────────────────────────────────────────────
print("\n" + "=" * 70)
print("COMPARISON vs PREVIOUS BEST")
print("=" * 70)
prev_auc = 0.8759  # from optimize_model.py
curr_auc = roc_auc_score(yv, ens_oof)
print(f"\n  Previous ensemble AUC (136 features): 0.8759")
print(f"  Current  ensemble AUC ({len(MODEL_COLS)} features): {curr_auc:.4f}")
if curr_auc > prev_auc:
    print(f"  Rule-based features IMPROVED AUC by {curr_auc-prev_auc:.4f}")
else:
    print(f"  Rule-based features delta: {curr_auc-prev_auc:+.4f}")

print("\nDone.")
