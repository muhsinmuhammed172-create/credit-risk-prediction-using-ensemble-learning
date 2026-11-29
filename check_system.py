"""
Thorough system check script.
1. End-to-end prediction test: Safe / Risky / Borderline applicants
2. ANFIS diagnosis: threshold sweep + 6-input variant experiment
3. QP fix: prevent degenerate single-model solution
Run from project root: python check_system.py
"""
from __future__ import annotations
import os, sys, io
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "src"))
if hasattr(sys.stdout, "buffer"):
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")

import numpy as np
import pandas as pd
import joblib
from sklearn.metrics import roc_auc_score, accuracy_score, recall_score
from preprocessing import CreditDataPreprocessor, SAVINGS_ORDINAL_MAP, ACCOUNT_ORDINAL_MAP, CREDIT_HIST_ORDINAL_MAP
from ensemble import BaseModelsTrainer, WeightedEnsembleClassifier, compute_metrics
from aco_optimizer import ACOOptimizer
from anfis_system import ANFIS

SEP = "=" * 70

# ============================================================
# Load artifacts
# ============================================================
art = joblib.load("models/ensemble_artifacts.joblib")
anfis = ANFIS.load_model("models/anfis_model.json")
anfis.threshold = art["anfis_threshold"]

pre = CreditDataPreprocessor(data_path="data/german_credit_data.csv", random_state=42)
X_tr, X_te, y_tr, y_te, feat_names = pre.prepare_ml_data(test_size=0.2, stratify=False)
Xa_tr, Xa_te, ya_tr, ya_te, anfis_feats = pre.prepare_anfis_data(test_size=0.2, stratify=False, n_inputs=6)

trainer = BaseModelsTrainer(random_state=42)
trainer.fit(X_tr, y_tr)
lr_te, svm_te, nn_te = trainer.predict_probas(X_te)

# ============================================================
# HELPER: encode one applicant row -> ML vector + ANFIS vector
# ============================================================
def encode_ml(row):
    cols = art["feature_columns"]
    vec = pd.Series(0.0, index=cols)
    for c in art["numeric_cols"]:
        vec[c] = float(row[c])
    for c in art["cat_cols"]:
        key = f"{c}_{row[c]}"
        if key in vec.index:
            vec[key] = 1.0
    X = pd.DataFrame([vec.values], columns=cols)
    return art["ml_scaler"].transform(X)

def encode_anfis(row):
    n_inputs = art.get("anfis_n_inputs", 4)
    vals = [
        float(row["credit_amount"]),
        float(row["month_duration"]),
        float(row["payment_to_income_ratio"]),
        float(art.get("savings_ord_map", SAVINGS_ORDINAL_MAP).get(row.get("status_savings", ""), 0)),
    ]
    if n_inputs == 6:
        vals.append(float(art.get("account_ord_map", ACCOUNT_ORDINAL_MAP).get(row.get("status_account", ""), 1)))
        vals.append(float(art.get("credit_hist_ord_map", CREDIT_HIST_ORDINAL_MAP).get(row.get("credit_history", ""), 2)))
    raw = np.array([vals])
    return np.clip(art["anfis_scaler"].transform(raw), 0.0, 1.0)

def assess(label, row):
    X = encode_ml(row)
    p_lr  = float(art["lr"].predict_proba(X)[0,1])
    p_svm = float(art["svm"].predict_proba(X)[0,1])
    p_nn  = float(art["nn"].predict_proba(X)[0,1])
    w = art["aco_weights"]
    p_aco = w[0]*p_lr + w[1]*p_svm + w[2]*p_nn
    Xa = encode_anfis(row)
    anfis_score = float(anfis.predict_score(Xa)[0])
    q30, q50, q70 = art["anfis_band_cuts"]
    band = ("High Risk" if anfis_score < q30 else
            "Medium-High Risk" if anfis_score < q50 else
            "Medium Risk" if anfis_score < q70 else "Low Risk")
    decision = "GOOD" if p_aco >= 0.5 else "BAD"
    anfis_dec = "GOOD" if anfis_score >= anfis.threshold else "BAD"
    print(f"\n--- {label} ---")
    print(f"  LR={p_lr:.3f}  SVM={p_svm:.3f}  NN={p_nn:.3f}")
    print(f"  ACO-Ensemble P(Good)={p_aco:.3f}  =>  {decision}")
    print(f"  ANFIS score={anfis_score:.3f} (threshold={anfis.threshold:.3f})  => {band} / {anfis_dec}")
    return decision, band

# ============================================================
# TEST APPLICANTS
# ============================================================
print(SEP)
print("PART 1: END-TO-END APPLICANT TESTS")
print(SEP)

SAFE = {
    "status_account": "0 to 200 DM", "month_duration": 9, "credit_history": "existing credits paid back duly till now",
    "purpose": "car (new)", "credit_amount": 1500, "status_savings": ">= 1000 DM",
    "years_employment": ">= 7 years", "payment_to_income_ratio": 2,
    "status_and_sex": "male : single", "secondary_obligor": "none",
    "residence_since": 4, "collateral": "real estate", "age": 40,
    "other_installment_plans": "none", "housing": "own", "n_credits": 1,
    "job": "skilled employee / official", "n_guarantors": 1,
    "telephone": "yes, registered under the customers name", "is_foreign_worker": "yes",
}

RISKY = {
    "status_account": "< 0 DM", "month_duration": 60, "credit_history": "delay in paying off in the past",
    "purpose": "car (used)", "credit_amount": 15000, "status_savings": "< 100 DM",
    "years_employment": "unemployed", "payment_to_income_ratio": 4,
    "status_and_sex": "male : single", "secondary_obligor": "none",
    "residence_since": 1, "collateral": "no known property", "age": 25,
    "other_installment_plans": "bank", "housing": "free", "n_credits": 3,
    "job": "unskilled - non-resident", "n_guarantors": 1,
    "telephone": "none", "is_foreign_worker": "yes",
}

BORDERLINE = {
    "status_account": "no checking account", "month_duration": 24, "credit_history": "critical account/ other credits existing (not at this bank)",
    "purpose": "furniture/equipment", "credit_amount": 5000, "status_savings": "100 to < 500 DM",
    "years_employment": "1 to < 4 years", "payment_to_income_ratio": 3,
    "status_and_sex": "female : divorced/separated/married", "secondary_obligor": "none",
    "residence_since": 2, "collateral": "car or other", "age": 32,
    "other_installment_plans": "stores", "housing": "own", "n_credits": 2,
    "job": "skilled employee / official", "n_guarantors": 1,
    "telephone": "none", "is_foreign_worker": "yes",
}

d_safe,  b_safe  = assess("SAFE applicant (expect GOOD / Low Risk)",   SAFE)
d_risky, b_risky = assess("RISKY applicant (expect BAD / High Risk)",  RISKY)
d_bord,  b_bord  = assess("BORDERLINE applicant (expect uncertainty)", BORDERLINE)

# Validation
print("\n--- Sanity checks ---")
safe_ok  = d_safe == "GOOD"
risky_ok = d_risky == "BAD"
print(f"  Safe -> GOOD:  {'PASS' if safe_ok  else 'FAIL (encoding bug?)'}")
print(f"  Risky -> BAD:  {'PASS' if risky_ok else 'FAIL (encoding bug?)'}")
print(f"  Borderline:   {d_bord} / {b_bord} (inspect manually)")

# ============================================================
# PART 2: ANFIS DIAGNOSIS
# ============================================================
print(f"\n{SEP}")
print("PART 2: ANFIS THRESHOLD SWEEP (validation split)")
print(SEP)

cut = int(0.8 * len(Xa_tr))
Xa_v, ya_v = Xa_tr[cut:], ya_tr[cut:]
val_scores = anfis.predict_score(Xa_v)

print(f"\n  Val size: {len(ya_v)} | Bad: {(ya_v==0).sum()} | Good: {(ya_v==1).sum()}")
print(f"\n  {'Threshold':>10} {'Accuracy':>10} {'Bad Recall':>12} {'Good Recall':>12} {'Fitness':>10}")
print("  " + "-" * 60)

results = []
for t in np.linspace(0.3, 0.9, 61):
    preds = (val_scores >= t).astype(int)
    acc = float(np.mean(preds == ya_v))
    br  = float(recall_score(ya_v, preds, pos_label=0, zero_division=0))
    gr  = float(recall_score(ya_v, preds, pos_label=1, zero_division=0))
    fit = 0.4 * acc + 0.6 * br
    results.append((t, acc, br, gr, fit))

# Print key thresholds
for t, acc, br, gr, fit in results[::6]:
    print(f"  {t:>10.2f} {acc*100:>9.1f}% {br*100:>11.1f}% {gr*100:>11.1f}% {fit:>10.4f}")

# Find sweet spot: bad_recall >= 0.70, maximise accuracy
print("\n  --- Sweet spot: bad_recall >= 0.70, maximise accuracy ---")
candidates = [(t, acc, br, gr, fit) for t, acc, br, gr, fit in results if br >= 0.70]
if candidates:
    best = max(candidates, key=lambda x: x[1])
    print(f"  Best => threshold={best[0]:.3f}  acc={best[1]*100:.1f}%  bad-recall={best[2]*100:.1f}%")
else:
    print("  No threshold achieves bad_recall >= 0.70 on validation split")

# Find sweet spot: bad_recall >= 0.80
print("\n  --- Sweet spot: bad_recall >= 0.80, maximise accuracy ---")
candidates80 = [(t, acc, br, gr, fit) for t, acc, br, gr, fit in results if br >= 0.80]
if candidates80:
    best80 = max(candidates80, key=lambda x: x[1])
    print(f"  Best => threshold={best80[0]:.3f}  acc={best80[1]*100:.1f}%  bad-recall={best80[2]*100:.1f}%")
else:
    print("  No threshold achieves bad_recall >= 0.80 on validation split")

# ============================================================
# PART 3: 6-INPUT ANFIS (adds status_account ordinal + credit_history ordinal)
# ============================================================
print(f"\n{SEP}")
print("PART 3: 6-INPUT ANFIS EXPERIMENT")
print(SEP)

raw_df = pre.raw_df.copy()
y_all = raw_df["target"].map({"good": 1, "bad": 0}).values

ACCOUNT_MAP = {
    "< 0 DM": 0,
    "0 to 200 DM": 1,
    ">= 200 DM / salary assignments for at least 1 year": 2,
    "no checking account": 3,
}
CREDIT_HIST_MAP = {
    "delay in paying off in the past": 0,
    "critical account/ other credits existing (not at this bank)": 1,
    "no credits taken/ all credits paid back duly": 2,
    "all credits at this bank paid back duly": 3,
    "existing credits paid back duly till now": 4,
}

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import MinMaxScaler

df6 = pd.DataFrame()
df6["credit_amount"]          = raw_df["credit_amount"].astype(float)
df6["month_duration"]         = raw_df["month_duration"].astype(float)
df6["payment_to_income_ratio"]= raw_df["payment_to_income_ratio"].astype(float)
df6["status_savings_ord"]     = raw_df["status_savings"].map(SAVINGS_ORDINAL_MAP).fillna(0).astype(float)
df6["status_account_ord"]     = raw_df["status_account"].map(ACCOUNT_MAP).fillna(0).astype(float)
df6["credit_history_ord"]     = raw_df["credit_history"].map(CREDIT_HIST_MAP).fillna(2).astype(float)

X6_tr_raw, X6_te_raw, y6_tr, y6_te = train_test_split(
    df6.values, y_all, test_size=0.2, random_state=42
)
scaler6 = MinMaxScaler()
X6_tr = scaler6.fit_transform(X6_tr_raw)
X6_te = scaler6.transform(X6_te_raw)

print("\n  Training 6-input ANFIS (4 inputs x 2 MFs => 64 rules)...")
anfis6 = ANFIS(n_mfs_per_input=2, learning_rate=0.02, max_epochs=50,
               l2_reg=1e-3, threshold=0.5, random_state=42)
anfis6.fit(X6_tr, y6_tr, verbose=False)

# Calibrate threshold on training data
tr6_scores = anfis6.predict_score(X6_tr)
best_t6, best_f6 = 0.5, -1.0
for t in np.linspace(0.30, 0.90, 61):
    preds = (tr6_scores >= t).astype(int)
    acc = float(np.mean(preds == y6_tr))
    bad_mask = (y6_tr == 0)
    br = float(np.mean(preds[bad_mask] == 0)) if bad_mask.sum() > 0 else 0.0
    fit_t = 0.4 * acc + 0.6 * br
    if fit_t > best_f6:
        best_f6, best_t6 = fit_t, t
anfis6.threshold = float(best_t6)

m6 = anfis6.evaluate(X6_te, y6_te)
auc6 = float(roc_auc_score(y6_te, np.clip(anfis6.predict_score(X6_te), 0, 1)))

m4 = anfis.evaluate(Xa_te, ya_te)
auc4 = float(roc_auc_score(ya_te, np.clip(anfis.predict_score(Xa_te), 0, 1)))

print(f"\n  {'Model':<25} {'Accuracy':>10} {'Bad Recall':>12} {'AUC':>8}")
print("  " + "-" * 55)
print(f"  {'4-input ANFIS (current)':<25} {m4['accuracy']*100:>9.1f}% {m4['bad_recall']*100:>11.1f}% {auc4:>8.3f}")
print(f"  {'6-input ANFIS (new)':<25} {m6['accuracy']*100:>9.1f}% {m6['bad_recall']*100:>11.1f}% {auc6:>8.3f}")

# ============================================================
# PART 4: COMPARE ANFIS BAD RECALL vs ENSEMBLE AT SAME RECALL LEVEL
# ============================================================
print(f"\n{SEP}")
print("PART 4: ANFIS vs ENSEMBLE AT SAME BAD RECALL TARGET")
print(SEP)

# Ensemble probabilities
aco_w = art["aco_weights"]
ens_probs_te = aco_w[0]*lr_te + aco_w[1]*svm_te + aco_w[2]*nn_te
anfis_probs_te = np.clip(anfis.predict_score(Xa_te), 0, 1)

targets = [0.60, 0.70, 0.80]
print(f"\n  {'Bad Recall':>12} {'Ens Acc':>10} {'Ens Thresh':>12} {'ANFIS Acc':>10} {'ANFIS Thresh':>14}")
print("  " + "-" * 65)
for target_br in targets:
    # For ensemble: lower threshold -> more classified as Bad -> higher bad_recall
    best_ens = None
    for t in np.linspace(0.0, 1.0, 101):
        preds = (ens_probs_te >= t).astype(int)
        br  = float(recall_score(y_te, preds, pos_label=0, zero_division=0))
        acc = float(np.mean(preds == y_te))
        if br >= target_br:
            if best_ens is None or acc > best_ens[1]:
                best_ens = (t, acc, br)
    # For ANFIS: same scan
    best_af = None
    for t in np.linspace(0.0, 1.0, 101):
        preds = (anfis_probs_te >= t).astype(int)
        br  = float(recall_score(ya_te, preds, pos_label=0, zero_division=0))
        acc = float(np.mean(preds == ya_te))
        if br >= target_br:
            if best_af is None or acc > best_af[1]:
                best_af = (t, acc, br)
    ea = f"{best_ens[1]*100:.1f}%" if best_ens else "N/A"
    et = f"{best_ens[0]:.2f}"     if best_ens else "N/A"
    aa = f"{best_af[1]*100:.1f}%" if best_af  else "N/A"
    at = f"{best_af[0]:.2f}"      if best_af  else "N/A"
    print(f"  {target_br*100:>11.0f}% {ea:>10} {et:>12} {aa:>10} {at:>14}")

print(f"\n{SEP}")
print("SYSTEM CHECK COMPLETE")
print(SEP)
