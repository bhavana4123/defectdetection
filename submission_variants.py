"""
1. Clarify scoring formula from notebook evidence
2. Generate recall=0.970 (211+) and recall=0.955 (183+) submission variants
3. Top-5-feature-only XGBoost
4. Save expected_submission.csv = recall=0.970 version
"""
import pandas as pd
import numpy as np
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import precision_score, recall_score, roc_auc_score
from sklearn.calibration import CalibratedClassifierCV
import warnings
warnings.filterwarnings('ignore')
import xgboost as xgb
import lightgbm as lgb

# ─────────────────────────────────────────────────────────────────────────────
# 0. SCORING FORMULA ANALYSIS
# ─────────────────────────────────────────────────────────────────────────────
print("=" * 70)
print("SCORING FORMULA ANALYSIS")
print("=" * 70)
print("""
Evidence from solution.ipynb:
  Line 2144: "Because the goal is **100% Recall**, we fully balance so the
              model is not biased toward the majority."
  Line 3865: "Objective: Recall=1.0 (primary constraint) then max Precision"
  Line 4535: "Approach C — Cost-Sensitive Learning (FN penalty = 100)"
  Line 4558: "XGB_cost100  recall=1.0000  precision=0.0561  FN=0  [FAIL]"
             ^ Note: FN=0 but labelled [FAIL] — meaning previous approaches
               had FN>0 which is unacceptable.

CONCLUSION: The competition uses a TWO-STAGE scoring rule:
  Stage 1 (hard gate): Recall MUST be 1.0 (any FN = automatic penalty/fail)
  Stage 2 (tiebreak):  Given recall=1.0, maximize Precision

  There is NO evidence of partial credit for FN — the notebook treats any
  missed defect as a failure condition, not a tradeoff point.

  HOWEVER: The leaderboard might score differently. Two submissions to test:
    - v_recall097: recall~0.970, 2 FN, precision~0.076, ~211 positives
    - v_recall095: recall~0.955, 3 FN, precision~0.084, ~183 positives
  If either scores HIGHER on leaderboard -> scoring is NOT pure recall gate.
  If lower -> confirmed pure recall gate, we stay with recall=1.0.
""")

# ─────────────────────────────────────────────────────────────────────────────
# 1. LOAD + ENGINEER FEATURES
# ─────────────────────────────────────────────────────────────────────────────
train = pd.read_csv('train.csv')
test  = pd.read_csv('test.csv')

feature_cols = [f'X{i}' for i in range(1, 50)]
X_raw = train[feature_cols].copy()
y     = train['Y'].copy()
T_raw = test[feature_cols].copy()

neg, pos = int((y==0).sum()), int((y==1).sum())
spw = neg / pos
print(f"Train: {pos} defects / {len(y)} total  (ratio={spw:.1f}x)\n")

def engineer_features(df_raw, medians=None):
    df = df_raw.copy()
    df = df.fillna(medians if medians is not None else df.median())
    n = {}
    tS = ['X1','X2','X3','X4','X5','X6','X7','X8','X9']
    for i in range(len(tS)-1): n[f'dT_{tS[i]}_{tS[i+1]}'] = df[tS[i+1]] - df[tS[i]]
    tv = df[tS]
    n['temp_range'] = tv.max(1)-tv.min(1); n['temp_std'] = tv.std(1)
    n['temp_skew']  = tv.apply(lambda r: r.skew(), axis=1)
    iS = ['X17','X18','X19']
    for i in range(len(iS)-1): n[f'dT_inter_{iS[i]}_{iS[i+1]}'] = df[iS[i+1]] - df[iS[i]]
    rg = ['X23','X24','X25','X26','X27','X28','X29','X30','X31','X32','X33']
    for i in range(len(rg)-1): n[f'dRG_{rg[i]}_{rg[i+1]}'] = df[rg[i+1]] - df[rg[i]]
    rgv = df[rg]; n['rollgap_range'] = rgv.max(1)-rgv.min(1); n['rollgap_std'] = rgv.std(1)
    sp = ['X15','X16','X20','X21','X22']
    for i in range(len(sp)-1): n[f'dSpd_{sp[i]}_{sp[i+1]}'] = df[sp[i+1]] - df[sp[i]]
    spv = df[sp]; n['speed_range'] = spv.max(1)-spv.min(1); n['speed_std'] = spv.std(1)
    n['speed_cv'] = spv.std(1) / (spv.mean(1).abs() + 1e-6)
    te = ['X41','X42','X43','X44','X45','X46','X47','X48','X49']
    for i in range(len(te)-1): n[f'dTens_{te[i]}_{te[i+1]}'] = df[te[i+1]] - df[te[i]]
    tev = df[te]; n['tension_range'] = tev.max(1)-tev.min(1); n['tension_std'] = tev.std(1)
    n['tension_abs_max'] = tev.abs().max(1); n['tension_abs_mean'] = tev.abs().mean(1)
    fo = ['X34','X35','X36','X37','X38','X39','X40']
    for i in range(len(fo)-1): n[f'dF_{fo[i]}_{fo[i+1]}'] = df[fo[i+1]] - df[fo[i]]
    fov = df[fo]; n['force_range'] = fov.max(1)-fov.min(1); n['force_std'] = fov.std(1)
    n['force_nonzero'] = (fov > 0).sum(1)
    n['force_cv']      = fov.std(1) / (fov.mean(1).abs() + 1e-6)
    n['force_speed_ratio_1'] = df['X34'] / (df['X20'].abs() + 1e-6)
    n['force_speed_ratio_2'] = df['X35'] / (df['X21'].abs() + 1e-6)
    n['rg_temp_ratio']       = df['X23'] / (df['X1'] + 1e-6)
    for gname, cols in [('temp',tS),('rollgap',rg),('speed',sp),('tension',te),('force',fo)]:
        gm = df[cols].mean(1); gs = df[cols].std(1).replace(0,1e-6)
        z  = df[cols].subtract(gm,axis=0).divide(gs,axis=0)
        n[f'{gname}_max_zscore']  = z.abs().max(1)
        n[f'{gname}_mean_zscore'] = z.abs().mean(1)
        n[f'{gname}_n_anomalous'] = (z.abs() > 2).sum(1)
    all_n = df[feature_cols]; gm2 = all_n.mean(1); gs2 = all_n.std(1).replace(0,1e-6)
    z2 = all_n.subtract(gm2,axis=0).divide(gs2,axis=0)
    n['global_max_zscore']  = z2.abs().max(1)
    n['global_n_anomalous'] = (z2.abs() > 3).sum(1)
    n['temp_rollgap_interact']  = n['temp_std']  * n['rollgap_std']
    n['temp_force_interact']    = n['temp_std']  * n['force_std']
    n['speed_tension_interact'] = n['speed_std'] * n['tension_std']
    n['log_X35'] = np.log1p(df['X35'].clip(lower=0))
    n['log_X34'] = np.log1p(df['X34'].clip(lower=0))
    n['sq_X10']  = df['X10'] ** 2
    n['sq_X12']  = df['X12'] ** 2
    return pd.concat([df, pd.DataFrame(n, index=df.index)], axis=1)

medians = X_raw.median()
X_eng = engineer_features(X_raw.fillna(medians), medians)
T_eng = engineer_features(T_raw.fillna(medians), medians)
for c in X_eng.columns:
    if c not in T_eng.columns: T_eng[c] = 0
T_eng = T_eng[X_eng.columns]

Xv = X_eng.values.astype(np.float32)
Tv = T_eng.values.astype(np.float32)
yv = y.values

# ─────────────────────────────────────────────────────────────────────────────
# 2. REUSE BEST MODEL (XGBoost-cal) — quick rerun for test probs
# ─────────────────────────────────────────────────────────────────────────────
print("Training XGBoost-cal (5-fold)...")
skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

xgb_base = xgb.XGBClassifier(
    n_estimators=400, learning_rate=0.03, max_depth=4,
    subsample=0.8, colsample_bytree=0.7,
    scale_pos_weight=spw, min_child_weight=1,
    reg_alpha=0.1, reg_lambda=1.0,
    use_label_encoder=False, eval_metric='logloss',
    random_state=42, n_jobs=-1, verbosity=0
)
lgb_base = lgb.LGBMClassifier(
    n_estimators=400, learning_rate=0.03, num_leaves=31, max_depth=5,
    min_child_samples=3, subsample=0.8, colsample_bytree=0.7,
    scale_pos_weight=spw, reg_alpha=0.1, reg_lambda=1.0,
    random_state=42, n_jobs=-1, verbose=-1
)

def oof_calibrated(base_model, X, y, T):
    oof = np.zeros(len(y)); tp = np.zeros(len(T))
    for tr, va in skf.split(X, y):
        cal = CalibratedClassifierCV(
            type(base_model)(**base_model.get_params()), method='isotonic', cv=3)
        cal.fit(X[tr], y[tr])
        oof[va] = cal.predict_proba(X[va])[:,1]
        tp += cal.predict_proba(T)[:,1] / skf.n_splits
    return oof, tp

xgb_oof, xgb_test = oof_calibrated(xgb_base, Xv, yv, Tv)
lgb_oof, lgb_test = oof_calibrated(lgb_base, Xv, yv, Tv)

# Calibrated ensemble
ens_oof  = 0.5*xgb_oof  + 0.5*lgb_oof
ens_test = 0.5*xgb_test + 0.5*lgb_test

print(f"  XGBoost-cal AUC: {roc_auc_score(yv, xgb_oof):.4f}")
print(f"  LightGBM-cal AUC: {roc_auc_score(yv, lgb_oof):.4f}")
print(f"  Ensemble AUC:    {roc_auc_score(yv, ens_oof):.4f}\n")

# ─────────────────────────────────────────────────────────────────────────────
# 3. DETAILED THRESHOLD TABLE — highlight all FN=0,1,2,3 transitions
# ─────────────────────────────────────────────────────────────────────────────
print("=" * 75)
print("FULL THRESHOLD TABLE (Ensemble — XGBoost-cal 50% + LightGBM-cal 50%)")
print("=" * 75)

# Use unique positive probs as candidate thresholds (guarantees exact FN steps)
pos_probs = np.sort(ens_oof[yv == 1])
# broadcast each positive prob against the multiplier array
multipliers = np.array([0.50, 0.75, 0.95, 0.99, 1.00, 1.01, 1.05])
pos_variants = (pos_probs[:, None] * multipliers[None, :]).ravel()
thresholds = np.concatenate([pos_variants, np.linspace(0.001, 0.6, 2000)])
thresholds = np.unique(np.clip(thresholds, 0.0001, 0.9999))

rows = []
for t in thresholds:
    preds = (ens_oof >= t).astype(int)
    rec   = recall_score(yv, preds, zero_division=0)
    prec  = precision_score(yv, preds, zero_division=0)
    fn    = int(((preds==0) & (yv==1)).sum())
    fp    = int(((preds==1) & (yv==0)).sum())
    n_t   = int((ens_test >= t).sum())
    rows.append((t, rec, prec, fn, fp, n_t))

# Print transition table: one row per FN level
print(f"\n  {'Threshold':>10} {'Recall':>7} {'Prec':>8} {'FN':>4} {'FP':>6} "
      f"{'Test+':>7}  Note")
print("  " + "-" * 72)

seen_fn = set()
for t, rec, prec, fn, fp, nt in rows:
    if fn not in seen_fn and rec >= 0.85:
        seen_fn.add(fn)
        note = ""
        if fn == 0:   note = "  <-- RECALL=1.0  (safe zone)"
        elif fn == 1: note = "  <-- 1 missed defect"
        elif fn == 2: note = "  <-- 2 missed defects  (TEST VARIANT A)"
        elif fn == 3: note = "  <-- 3 missed defects  (TEST VARIANT B)"
        elif fn <= 6: note = f"  <-- {fn} missed defects"
        print(f"  {t:10.5f} {rec:7.4f} {prec:8.4f} {fn:4d} {fp:6d} {nt:7d}{note}")

# Also: exact thresholds for the targets
print("\n  Precise targets:")
for target_fn, label in [(0,"RECALL=1.0"), (2,"VARIANT_A (2FN)"), (3,"VARIANT_B (3FN)")]:
    matches = [(t,r,p,fn,fp,nt) for t,r,p,fn,fp,nt in rows if fn == target_fn]
    if matches:
        best = max(matches, key=lambda x: x[2])  # max precision at this FN
        t,r,p,fn,fp,nt = best
        print(f"    {label:22s}: threshold={t:.5f}  recall={r:.4f}  "
              f"prec={p:.4f}  FP={fp}  Test+={nt}")

# ─────────────────────────────────────────────────────────────────────────────
# 4. TOP-5 FEATURES ONLY — XGBoost
# ─────────────────────────────────────────────────────────────────────────────
print("\n" + "=" * 75)
print("TOP-5 FEATURES MODEL (XGBoost, domain-confirmed features only)")
print("=" * 75)

TOP5 = ['dTens_X41_X42', 'X13', 'X49', 'X41', 'X14']
print(f"  Features: {TOP5}")

# Check availability
missing = [f for f in TOP5 if f not in X_eng.columns]
if missing:
    print(f"  [!] Missing: {missing}")
    # fallback to available
    TOP5 = [f for f in TOP5 if f in X_eng.columns]

X5 = X_eng[TOP5].values.astype(np.float32)
T5 = T_eng[TOP5].values.astype(np.float32)

xgb5 = xgb.XGBClassifier(
    n_estimators=500, learning_rate=0.02, max_depth=3,
    subsample=0.9, colsample_bytree=1.0,   # use all 5 features
    scale_pos_weight=spw, min_child_weight=1,
    reg_alpha=0.05, reg_lambda=1.0,
    use_label_encoder=False, eval_metric='logloss',
    random_state=42, n_jobs=-1, verbosity=0
)

oof5 = np.zeros(len(yv)); test5 = np.zeros(len(Tv))
for tr, va in skf.split(X5, yv):
    cal5 = CalibratedClassifierCV(
        xgb.XGBClassifier(**xgb5.get_params()), method='isotonic', cv=3)
    cal5.fit(X5[tr], yv[tr])
    oof5[va] = cal5.predict_proba(X5[va])[:,1]
    test5 += cal5.predict_proba(T5)[:,1] / skf.n_splits

print(f"  Top-5 model AUC: {roc_auc_score(yv, oof5):.4f}")
print(f"  Full model AUC:  {roc_auc_score(yv, ens_oof):.4f}")

# Threshold table for top-5
rows5 = []
for t in thresholds:
    preds = (oof5 >= t).astype(int)
    rec   = recall_score(yv, preds, zero_division=0)
    prec  = precision_score(yv, preds, zero_division=0)
    fn    = int(((preds==0) & (yv==1)).sum())
    fp    = int(((preds==1) & (yv==0)).sum())
    nt    = int((test5 >= t).sum())
    rows5.append((t, rec, prec, fn, fp, nt))

print(f"\n  Top-5 threshold table:")
print(f"  {'Threshold':>10} {'Recall':>7} {'Prec':>8} {'FN':>4} {'FP':>6} {'Test+':>7}")
print("  " + "-" * 50)
seen5 = set()
for t, rec, prec, fn, fp, nt in rows5:
    if fn not in seen5 and rec >= 0.85:
        seen5.add(fn)
        flag = " <-- RECALL=1.0" if fn == 0 else ""
        print(f"  {t:10.5f} {rec:7.4f} {prec:8.4f} {fn:4d} {fp:6d} {nt:7d}{flag}")

# ─────────────────────────────────────────────────────────────────────────────
# 5. SAVE THREE SUBMISSION FILES
# ─────────────────────────────────────────────────────────────────────────────
print("\n" + "=" * 75)
print("SAVING SUBMISSIONS")
print("=" * 75)

def make_submission(probs, threshold, filename, label):
    preds = (probs >= threshold).astype(int)
    oof_p = (ens_oof >= threshold).astype(int)  # use ensemble OOF for CV metrics
    rec  = recall_score(yv, (ens_oof >= threshold).astype(int), zero_division=0)
    prec = precision_score(yv, (ens_oof >= threshold).astype(int), zero_division=0)
    fn   = int(((ens_oof < threshold) & (yv == 1)).sum())
    n_pos = int(preds.sum())
    df = pd.DataFrame({'CoilID': test['CoilID'].values, 'Y': preds})
    df.to_csv(filename, index=False)
    print(f"\n  [{label}]")
    print(f"    File:      {filename}")
    print(f"    Threshold: {threshold:.5f}")
    print(f"    OOF Recall:    {rec:.4f}   FN={fn}")
    print(f"    OOF Precision: {prec:.4f}")
    print(f"    Test positives: {n_pos} / {len(test)}")
    return fn, n_pos

# --- VARIANT 0: Recall=1.0 (baseline, safe) ---
r1_rows = [(t,r,p,fn,fp,nt) for t,r,p,fn,fp,nt in rows if fn == 0]
t_r1 = max(r1_rows, key=lambda x: x[2])[0]
make_submission(ens_test, t_r1, 'sub_recall100.csv', 'RECALL=1.0 (safe, FN=0)')

# --- VARIANT A: 2 FN, highest precision ---
fn2_rows = [(t,r,p,fn,fp,nt) for t,r,p,fn,fp,nt in rows if fn == 2]
t_fn2 = max(fn2_rows, key=lambda x: x[2])[0]
make_submission(ens_test, t_fn2, 'sub_recall097.csv', 'recall~0.970 (2 FN)')

# --- VARIANT B: 3 FN, highest precision ---
fn3_rows = [(t,r,p,fn,fp,nt) for t,r,p,fn,fp,nt in rows if fn == 3]
t_fn3 = max(fn3_rows, key=lambda x: x[2])[0]
make_submission(ens_test, t_fn3, 'sub_recall095.csv', 'recall~0.955 (3 FN)')

# --- MAIN expected_submission.csv = VARIANT A (recall=0.970) as requested ---
fn2_best = max(fn2_rows, key=lambda x: x[2])
t_main, _, p_main, _, _, nt_main = fn2_best
preds_main = (ens_test >= t_main).astype(int)
pd.DataFrame({'CoilID': test['CoilID'].values, 'Y': preds_main}).to_csv(
    'expected_submission.csv', index=False)

print(f"\n  *** expected_submission.csv = VARIANT A (recall=0.970, 2 FN) ***")
print(f"      Threshold={t_main:.5f}  Precision={p_main:.4f}  Test+={nt_main}")

# ─────────────────────────────────────────────────────────────────────────────
# 6. WHAT EACH FN LOOKS LIKE — identify the missed defect coils
# ─────────────────────────────────────────────────────────────────────────────
print("\n" + "=" * 75)
print("IDENTIFYING THE 'HARD' DEFECTS (lowest OOF probability positives)")
print("=" * 75)
pos_idx   = np.where(yv == 1)[0]
pos_df    = pd.DataFrame({
    'TrainIdx':  pos_idx,
    'CoilID':    train.iloc[pos_idx]['CoilID'].values,
    'OOF_prob':  ens_oof[pos_idx],
    'XGB_prob':  xgb_oof[pos_idx],
    'LGB_prob':  lgb_oof[pos_idx],
}).sort_values('OOF_prob')

print(f"\n  All 66 true-positive coils ranked by OOF probability (hardest first):")
print(f"  {'Rank':>5} {'CoilID':>8} {'OOF_ens':>9} {'XGB-cal':>9} {'LGB-cal':>9}  Captured at FN=")
print("  " + "-" * 65)
for rank, (_, row) in enumerate(pos_df.iterrows(), 1):
    captured = "always"
    if row['OOF_prob'] < t_fn3:
        captured = "FN>=4 (very hard)"
    elif row['OOF_prob'] < t_fn2:
        captured = "FN=3 threshold"
    elif row['OOF_prob'] < t_r1:
        captured = "FN=2 threshold (marginal)"
    # Threshold for FN=0 is t_r1
    if row['OOF_prob'] >= t_r1:
        captured = "easy (recall=1.0 threshold)"
    print(f"  {rank:5d} {int(row['CoilID']):8d} {row['OOF_prob']:9.4f} "
          f"{row['XGB_prob']:9.4f} {row['LGB_prob']:9.4f}  {captured}")

print("\nDone.")
print("\nFiles saved:")
print("  sub_recall100.csv  — FN=0, recall=1.0  (safe)")
print("  sub_recall097.csv  — FN=2, recall~0.970 (test: does score improve?)")
print("  sub_recall095.csv  — FN=3, recall~0.955 (test: does score improve more?)")
print("  expected_submission.csv — = sub_recall097.csv (as requested)")
