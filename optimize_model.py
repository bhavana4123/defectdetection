"""
Optimized model: XGBoost + LightGBM + calibration.
Goal: recall=1.0, maximize precision, aim for 15-30 test positives.
"""
import pandas as pd
import numpy as np
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import precision_score, recall_score, roc_auc_score
from sklearn.calibration import CalibratedClassifierCV
import warnings, sys
warnings.filterwarnings('ignore')

# ── install check ──────────────────────────────────────────────────────────
try:
    import xgboost as xgb
except ImportError:
    import subprocess; subprocess.run([sys.executable,'-m','pip','install','xgboost','-q'])
    import xgboost as xgb

try:
    import lightgbm as lgb
except ImportError:
    import subprocess; subprocess.run([sys.executable,'-m','pip','install','lightgbm','-q'])
    import lightgbm as lgb

# ─────────────────────────────────────────────
# 1. LOAD + ENGINEER FEATURES (same as domain_features.py)
# ─────────────────────────────────────────────
train = pd.read_csv('train.csv')
test  = pd.read_csv('test.csv')

feature_cols = [f'X{i}' for i in range(1, 50)]
X_raw = train[feature_cols].copy()
y     = train['Y'].copy()
T_raw = test[feature_cols].copy()

neg, pos = int((y==0).sum()), int((y==1).sum())
spw = neg / pos   # scale_pos_weight
print(f"Train: {len(y)} samples  |  pos={pos}  neg={neg}  ratio={spw:.1f}x")

def engineer_features(df_raw, medians=None):
    df = df_raw.copy()
    if medians is not None:
        df = df.fillna(medians)
    else:
        df = df.fillna(df.median())

    n = {}

    # Temperature stage diffs
    tS = ['X1','X2','X3','X4','X5','X6','X7','X8','X9']
    for i in range(len(tS)-1):
        n[f'dT_{tS[i]}_{tS[i+1]}'] = df[tS[i+1]] - df[tS[i]]
    tv = df[tS]
    n['temp_range'] = tv.max(1) - tv.min(1)
    n['temp_std']   = tv.std(1)
    n['temp_skew']  = tv.apply(lambda r: r.skew(), axis=1)

    iS = ['X17','X18','X19']
    for i in range(len(iS)-1):
        n[f'dT_inter_{iS[i]}_{iS[i+1]}'] = df[iS[i+1]] - df[iS[i]]

    # Roll gap diffs
    rg = ['X23','X24','X25','X26','X27','X28','X29','X30','X31','X32','X33']
    for i in range(len(rg)-1):
        n[f'dRG_{rg[i]}_{rg[i+1]}'] = df[rg[i+1]] - df[rg[i]]
    rgv = df[rg]
    n['rollgap_range'] = rgv.max(1) - rgv.min(1)
    n['rollgap_std']   = rgv.std(1)

    # Speed diffs
    sp = ['X15','X16','X20','X21','X22']
    for i in range(len(sp)-1):
        n[f'dSpd_{sp[i]}_{sp[i+1]}'] = df[sp[i+1]] - df[sp[i]]
    spv = df[sp]
    n['speed_range'] = spv.max(1) - spv.min(1)
    n['speed_std']   = spv.std(1)
    n['speed_cv']    = spv.std(1) / (spv.mean(1).abs() + 1e-6)

    # Tension diffs
    te = ['X41','X42','X43','X44','X45','X46','X47','X48','X49']
    for i in range(len(te)-1):
        n[f'dTens_{te[i]}_{te[i+1]}'] = df[te[i+1]] - df[te[i]]
    tev = df[te]
    n['tension_range']    = tev.max(1) - tev.min(1)
    n['tension_std']      = tev.std(1)
    n['tension_abs_max']  = tev.abs().max(1)
    n['tension_abs_mean'] = tev.abs().mean(1)

    # Force diffs
    fo = ['X34','X35','X36','X37','X38','X39','X40']
    for i in range(len(fo)-1):
        n[f'dF_{fo[i]}_{fo[i+1]}'] = df[fo[i+1]] - df[fo[i]]
    fov = df[fo]
    n['force_range']   = fov.max(1) - fov.min(1)
    n['force_std']     = fov.std(1)
    n['force_nonzero'] = (fov > 0).sum(1)
    n['force_cv']      = fov.std(1) / (fov.mean(1).abs() + 1e-6)

    # Cross ratios
    n['force_speed_ratio_1'] = df['X34'] / (df['X20'].abs() + 1e-6)
    n['force_speed_ratio_2'] = df['X35'] / (df['X21'].abs() + 1e-6)
    n['rg_temp_ratio']       = df['X23'] / (df['X1'] + 1e-6)

    # Per-group z-scores
    for gname, cols in [('temp',tS),('rollgap',rg),('speed',sp),('tension',te),('force',fo)]:
        gm = df[cols].mean(1); gs = df[cols].std(1).replace(0, 1e-6)
        z  = df[cols].subtract(gm, axis=0).divide(gs, axis=0)
        n[f'{gname}_max_zscore']  = z.abs().max(1)
        n[f'{gname}_mean_zscore'] = z.abs().mean(1)
        n[f'{gname}_n_anomalous'] = (z.abs() > 2).sum(1)

    # Global anomaly
    all_n = df[feature_cols]; gm2 = all_n.mean(1); gs2 = all_n.std(1).replace(0,1e-6)
    z2 = all_n.subtract(gm2, axis=0).divide(gs2, axis=0)
    n['global_max_zscore']  = z2.abs().max(1)
    n['global_n_anomalous'] = (z2.abs() > 3).sum(1)

    # Interactions
    n['temp_rollgap_interact']  = n['temp_std']    * n['rollgap_std']
    n['temp_force_interact']    = n['temp_std']    * n['force_std']
    n['speed_tension_interact'] = n['speed_std']   * n['tension_std']

    # Log/poly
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
print(f"Feature matrix: {Xv.shape[1]} features\n")

# ─────────────────────────────────────────────
# 2. MODEL DEFINITIONS
# ─────────────────────────────────────────────
xgb_base = xgb.XGBClassifier(
    n_estimators=400, learning_rate=0.03, max_depth=4,
    subsample=0.8, colsample_bytree=0.7,
    scale_pos_weight=spw,
    min_child_weight=1, gamma=0,
    reg_alpha=0.1, reg_lambda=1.0,
    use_label_encoder=False, eval_metric='logloss',
    random_state=42, n_jobs=-1, verbosity=0
)

lgb_base = lgb.LGBMClassifier(
    n_estimators=400, learning_rate=0.03,
    num_leaves=31, max_depth=5,
    min_child_samples=3,           # very low -> catches rare defects
    subsample=0.8, colsample_bytree=0.7,
    scale_pos_weight=spw,
    reg_alpha=0.1, reg_lambda=1.0,
    random_state=42, n_jobs=-1, verbose=-1
)

# ─────────────────────────────────────────────
# 3. 5-FOLD CV: OOF PROBABILITIES
# ─────────────────────────────────────────────
skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

def oof_predict(model, X, y, T):
    oof = np.zeros(len(y))
    test_p = np.zeros(len(T))
    for tr, va in skf.split(X, y):
        m = type(model)(**model.get_params())
        m.fit(X[tr], y[tr])
        oof[va] = m.predict_proba(X[va])[:,1]
        test_p += m.predict_proba(T)[:,1] / skf.n_splits
    return oof, test_p

def oof_calibrated(base_model, X, y, T, method='isotonic'):
    """CV-safe calibrated predictions."""
    oof = np.zeros(len(y))
    test_p = np.zeros(len(T))
    for tr, va in skf.split(X, y):
        cal = CalibratedClassifierCV(
            type(base_model)(**base_model.get_params()),
            method=method, cv=3
        )
        cal.fit(X[tr], y[tr])
        oof[va] = cal.predict_proba(X[va])[:,1]
        test_p += cal.predict_proba(T)[:,1] / skf.n_splits
    return oof, test_p

print("Running 5-fold CV (this takes ~60s)...")
print("-" * 50)

print("  XGBoost (raw)...")
xgb_oof, xgb_test = oof_predict(xgb_base, Xv, yv, Tv)
print(f"  XGBoost AUC: {roc_auc_score(yv, xgb_oof):.4f}")

print("  LightGBM (raw)...")
lgb_oof, lgb_test = oof_predict(lgb_base, Xv, yv, Tv)
print(f"  LightGBM AUC: {roc_auc_score(yv, lgb_oof):.4f}")

print("  XGBoost + isotonic calibration...")
xgb_cal_oof, xgb_cal_test = oof_calibrated(xgb_base, Xv, yv, Tv, 'isotonic')
print(f"  XGBoost-Cal AUC: {roc_auc_score(yv, xgb_cal_oof):.4f}")

print("  LightGBM + isotonic calibration...")
lgb_cal_oof, lgb_cal_test = oof_calibrated(lgb_base, Xv, yv, Tv, 'isotonic')
print(f"  LightGBM-Cal AUC: {roc_auc_score(yv, lgb_cal_oof):.4f}")

# Ensemble: weighted average
ens_oof  = 0.45*xgb_cal_oof  + 0.45*lgb_cal_oof  + 0.05*xgb_oof  + 0.05*lgb_oof
ens_test = 0.45*xgb_cal_test + 0.45*lgb_cal_test + 0.05*xgb_test + 0.05*lgb_test
print(f"  Ensemble AUC:    {roc_auc_score(yv, ens_oof):.4f}")

# ─────────────────────────────────────────────
# 4. PROBABILITY HISTOGRAM (text-based)
# ─────────────────────────────────────────────
print("\n" + "=" * 70)
print("TEST SET PROBABILITY HISTOGRAM (ensemble probabilities)")
print("=" * 70)
bins = np.linspace(0, 1, 21)
hist, edges = np.histogram(ens_test, bins=bins)
print(f"  {'Range':>14}  {'Count':>6}  Bar")
for i in range(len(hist)):
    bar = '#' * int(hist[i] / max(hist) * 40)
    print(f"  [{edges[i]:.2f} – {edges[i+1]:.2f})  {hist[i]:>6}  {bar}")

# Positive/negative separation on OOF
pos_p = ens_oof[yv == 1]
neg_p = ens_oof[yv == 0]
print(f"\n  OOF POSITIVE probs: min={pos_p.min():.4f}  p5={np.percentile(pos_p,5):.4f}"
      f"  median={np.median(pos_p):.4f}  max={pos_p.max():.4f}")
print(f"  OOF NEGATIVE probs: min={neg_p.min():.4f}  p95={np.percentile(neg_p,95):.4f}"
      f"  p99={np.percentile(neg_p,99):.4f}  max={neg_p.max():.4f}")

# ─────────────────────────────────────────────
# 5. THRESHOLD TABLE (per model)
# ─────────────────────────────────────────────
def threshold_table(name, oof, y, test_probs, verbose=True):
    """Return best (threshold, precision) at recall=1.0"""
    # Hard floor: min positive prob
    min_pos = oof[y == 1].min()

    rows = []
    thresholds = np.unique(np.concatenate([
        np.linspace(max(0, min_pos*0.5), min_pos*1.5, 500),
        np.linspace(0.001, 0.5, 1000)
    ]))
    thresholds = np.sort(thresholds)

    for t in thresholds:
        preds = (oof >= t).astype(int)
        rec  = recall_score(y, preds, zero_division=0)
        prec = precision_score(y, preds, zero_division=0)
        fn   = int(((preds==0) & (y==1)).sum())
        fp   = int(((preds==1) & (y==0)).sum())
        rows.append((t, rec, prec, fn, fp))

    recall1 = [(t,r,p,fn,fp) for t,r,p,fn,fp in rows if r >= 1.0 - 1e-9]
    if recall1:
        best = max(recall1, key=lambda x: x[2])
    else:
        best = min(rows, key=lambda x: x[3])  # min FN

    if verbose:
        print(f"\n  {name}")
        print(f"  {'Threshold':>10} {'Recall':>7} {'Precision':>10} {'FN':>5} {'FP':>6} {'Test+':>7}")
        print("  " + "-" * 55)
        # Print rows where recall transitions
        last_fn = -1
        for t, r, p, fn, fp in rows:
            if fn != last_fn and r >= 0.85:
                last_fn = fn
                n_test = int((test_probs >= t).sum())
                flag = " <<< RECALL=1.0" if r >= 1.0 - 1e-9 and fn == 0 else ""
                print(f"  {t:10.5f} {r:7.4f} {p:10.4f} {fn:5d} {fp:6d} {n_test:7d}{flag}")

    return best, rows

all_models = [
    ("XGBoost-raw",     xgb_oof,     xgb_test),
    ("LightGBM-raw",    lgb_oof,     lgb_test),
    ("XGBoost-cal",     xgb_cal_oof, xgb_cal_test),
    ("LightGBM-cal",    lgb_cal_oof, lgb_cal_test),
    ("Ensemble",        ens_oof,     ens_test),
]

print("\n" + "=" * 70)
print("THRESHOLD ANALYSIS (rows = transitions in FN count)")
print("=" * 70)

summary = []
for name, oof, tp in all_models:
    best, _ = threshold_table(name, oof, yv, tp, verbose=True)
    bt, br, bp, bfn, bfp = best
    n_test = int((tp >= bt).sum())
    summary.append((name, bt, br, bp, bfn, bfp, n_test))

# ─────────────────────────────────────────────
# 6. SUMMARY TABLE
# ─────────────────────────────────────────────
print("\n" + "=" * 80)
print("SUMMARY: best threshold per model at recall=1.0")
print("=" * 80)
print(f"  {'Model':>20} {'Thresh':>8} {'Recall':>7} {'Prec':>8} {'FN':>4} {'FP':>6} {'Test+':>7}")
print("  " + "-" * 68)
best_overall = None
for row in summary:
    name, bt, br, bp, bfn, bfp, n_test = row
    flag = ""
    if bfn == 0:
        flag = " *"
        if best_overall is None or bp > best_overall[3]:
            best_overall = row
    print(f"  {name:>20} {bt:8.5f} {br:7.4f} {bp:8.4f} {bfn:4d} {bfp:6d} {n_test:7d}{flag}")

# ─────────────────────────────────────────────
# 7. GENERATE SUBMISSION WITH BEST MODEL
# ─────────────────────────────────────────────
print("\n" + "=" * 70)
print("GENERATING SUBMISSION")
print("=" * 70)

if best_overall is None:
    # No model achieved recall=1.0 — pick lowest FN
    best_overall = min(summary, key=lambda r: (r[4], -r[3]))
    print(f"  [!] No model hit recall=1.0 — picking min-FN model")

bname, bt, br, bp, bfn, bfp, n_test = best_overall
_, best_rows = threshold_table(bname,
    dict(zip([m[0] for m in all_models],[m[1] for m in all_models]))[bname],
    yv,
    dict(zip([m[0] for m in all_models],[m[2] for m in all_models]))[bname],
    verbose=False)

# Pick test probs for best model
test_probs_best = dict(zip([m[0] for m in all_models],[m[2] for m in all_models]))[bname]

submission = pd.DataFrame({
    'CoilID': test['CoilID'].values,
    'Y': (test_probs_best >= bt).astype(int)
})

n_pos = submission['Y'].sum()
print(f"\n  Best model:    {bname}")
print(f"  Threshold:     {bt:.5f}")
print(f"  OOF Recall:    {br:.4f}")
print(f"  OOF Precision: {bp:.4f}")
print(f"  OOF FN:        {bfn}")
print(f"  OOF FP:        {bfp}")
print(f"  Test positives:{n_pos} / {len(submission)}")

submission.to_csv('expected_submission.csv', index=False)
print("\n  Saved -> expected_submission.csv")

# Also save all model probs for reference
prob_df = pd.DataFrame({
    'CoilID':        test['CoilID'].values,
    'xgb_raw':       xgb_test,
    'lgb_raw':       lgb_test,
    'xgb_cal':       xgb_cal_test,
    'lgb_cal':       lgb_cal_test,
    'ensemble':      ens_test,
})
prob_df = prob_df.sort_values('ensemble', ascending=False)
prob_df.to_csv('all_model_probs.csv', index=False)
print("  Saved -> all_model_probs.csv")

# Print top-30 ranked test samples
print(f"\n  Top-30 most likely defects (ensemble score):")
print(f"  {'Rank':>5} {'CoilID':>8} {'XGB-cal':>9} {'LGB-cal':>9} {'Ensemble':>9}")
print("  " + "-" * 46)
for rank, (_, row) in enumerate(prob_df.head(30).iterrows(), 1):
    flag = " <<<" if row['ensemble'] >= bt else ""
    print(f"  {rank:5d} {int(row['CoilID']):8d} {row['xgb_cal']:9.4f} "
          f"{row['lgb_cal']:9.4f} {row['ensemble']:9.4f}{flag}")

print("\nDone.")
