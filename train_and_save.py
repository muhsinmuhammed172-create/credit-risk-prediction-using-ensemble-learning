"""
Train everything once and save the artifacts the web app needs.

Run from the project root:
    python train_and_save.py

Creates:
    models/ensemble_artifacts.joblib   (LR, SVM, NN, scalers, transformer, weights, metadata)
    models/anfis_model.json            (trained 16-rule Platt-calibrated ANFIS)

Methodology note
----------------
Every tuned quantity (ACO weights, QP weights, ANFIS Platt calibration, and
decision thresholds) is chosen strictly from the training split (inner OOF /
validation split) WITHOUT looking at the 200-sample final test set.
"""

from __future__ import annotations

import os
import sys
import io

if hasattr(sys.stdout, "buffer"):
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold, StratifiedShuffleSplit, train_test_split
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "src"))

from preprocessing import ANFISFeatureTransformer
from ensemble import BaseModelsTrainer, compute_metrics
from aco_optimizer import ACOOptimizer
from qp_optimizer import QPWeightOptimizer
from anfis_system import ANFIS
from evaluation import compute_fold_metrics, select_threshold_oof


ANFIS_NUMERIC_COLS = ["credit_amount", "month_duration"]
ANFIS_CAT_COLS = ["status_account", "credit_history", "status_savings", "years_employment"]
ANFIS_LOG1P_COLS = ["credit_amount", "month_duration"]
ANFIS_MFS = [2, 2, 2, 2, 1, 1]  # 16 rules
ANFIS_L2_REG = 0.001


def main():
    os.makedirs("models", exist_ok=True)

    df = pd.read_csv("data/german_credit_data.csv")
    y_all = df["target"].map({"good": 1, "bad": 0}).values
    X_ml_all = pd.get_dummies(df.drop(columns=["target"]), drop_first=True)
    feature_names = X_ml_all.columns.tolist()

    # Keep the original 80/20 split (random_state=42) as final one-time check
    idx_tr, idx_te = train_test_split(np.arange(len(df)), test_size=0.2, random_state=42)
    df_tr, df_te = df.iloc[idx_tr], df.iloc[idx_te]
    X_ml_tr_raw, X_ml_te_raw = X_ml_all.values[idx_tr], X_ml_all.values[idx_te]
    y_tr, y_te = y_all[idx_tr], y_all[idx_te]

    # ------------------------------------------------- ML scaler & base models
    ml_scaler = StandardScaler()
    X_tr = ml_scaler.fit_transform(X_ml_tr_raw)
    X_te = ml_scaler.transform(X_ml_te_raw)

    trainer = BaseModelsTrainer(random_state=42)
    trainer.fit(X_tr, y_tr)
    lr_te, svm_te, nn_te = trainer.predict_probas(X_te)

    # ---------------------------------- ACO & QP tuned on validation split of train
    sss = StratifiedShuffleSplit(n_splits=1, test_size=0.2, random_state=42)
    wtr_i, wval_i = next(sss.split(X_ml_tr_raw, y_tr))
    sc_w = StandardScaler()
    sub = BaseModelsTrainer(random_state=42)
    sub.fit(sc_w.fit_transform(X_ml_tr_raw[wtr_i]), y_tr[wtr_i])
    lr_v, svm_v, nn_v = sub.predict_probas(sc_w.transform(X_ml_tr_raw[wval_i]))
    y_val = y_tr[wval_i]

    aco = ACOOptimizer(n_iterations=20, n_ants=15, n_tokens=20, rho=0.15, random_state=42)
    aco_w, *_ = aco.optimize(lr_v, svm_v, nn_v, y_val, verbose=False)

    # True QP (no artificial w_min floor)
    qp = QPWeightOptimizer(alpha=2.0, w_min=0.0, random_state=42)
    qp_w, *_ = qp.solve(lr_v, svm_v, nn_v, y_val, n_starts=15, verbose=False)

    print(f"ACO weights (LR, SVM, NN): {tuple(round(w, 3) for w in aco_w)}")
    print(f"QP  weights (LR, SVM, NN): {tuple(round(w, 3) for w in qp_w)}")

    # ----------------------- Inner 5-fold OOF on train split for thresholds & Platt
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    n_tr = len(idx_tr)
    oof_lr = np.zeros(n_tr)
    oof_svm = np.zeros(n_tr)
    oof_nn = np.zeros(n_tr)
    oof_anfis_raw = np.zeros(n_tr)

    for fold_i, (itr_i, ival_i) in enumerate(skf.split(df_tr, y_tr)):
        sc_in = StandardScaler()
        tr_in = BaseModelsTrainer(random_state=42)
        tr_in.fit(sc_in.fit_transform(X_ml_tr_raw[itr_i]), y_tr[itr_i])
        p_lr, p_svm, p_nn = tr_in.predict_probas(sc_in.transform(X_ml_tr_raw[ival_i]))
        oof_lr[ival_i], oof_svm[ival_i], oof_nn[ival_i] = p_lr, p_svm, p_nn

        tf_in = ANFISFeatureTransformer(
            numeric_cols=ANFIS_NUMERIC_COLS,
            cat_cols=ANFIS_CAT_COLS,
            log1p_cols=ANFIS_LOG1P_COLS,
            smoothing=10.0,
        )
        X_itr_a = tf_in.fit_transform(df_tr.iloc[itr_i], y_tr[itr_i])
        X_ival_a = tf_in.transform(df_tr.iloc[ival_i])
        anf_in = ANFIS(
            n_mfs_per_input=ANFIS_MFS,
            learning_rate=0.02,
            max_epochs=40,
            l2_reg=ANFIS_L2_REG,
            bad_weight="balanced",
            early_stopping=True,
            init_mode="quantile",
            random_state=42 + fold_i,
        )
        anf_in.fit(X_itr_a, y_tr[itr_i], verbose=False)
        oof_anfis_raw[ival_i] = anf_in.predict_raw(X_ival_a)

    # ------------------------------------------------------------ Outer ANFIS
    anfis_tf = ANFISFeatureTransformer(
        numeric_cols=ANFIS_NUMERIC_COLS,
        cat_cols=ANFIS_CAT_COLS,
        log1p_cols=ANFIS_LOG1P_COLS,
        smoothing=10.0,
    )
    Xa_tr = anfis_tf.fit_transform(df_tr, y_tr)
    Xa_te = anfis_tf.transform(df_te)
    anfis_features = anfis_tf.get_feature_names()

    anfis = ANFIS(
        n_mfs_per_input=ANFIS_MFS,
        learning_rate=0.02,
        max_epochs=40,
        l2_reg=ANFIS_L2_REG,
        bad_weight="balanced",
        early_stopping=True,
        init_mode="quantile",
        random_state=42,
    )
    anfis.fit(Xa_tr, y_tr, verbose=False)
    anfis.fit_platt(oof_anfis_raw, y_tr)

    z_oof = np.clip(anfis.platt_coef_ * oof_anfis_raw + anfis.platt_intercept_, -30.0, 30.0)
    oof_anfis_probs = 1.0 / (1.0 + np.exp(-z_oof))
    anfis_thresh, _ = select_threshold_oof(oof_anfis_probs, y_tr, 0.70, 0.80)
    anfis.threshold = float(anfis_thresh)
    anfis.save_model("models/anfis_model.json")

    # Risk-band cuts from OOF calibrated probabilities (training rows only)
    q30, q50, q70 = np.percentile(oof_anfis_probs, [30, 50, 70])

    # OOF thresholds for ML models using the same protocol
    equal_w = (1 / 3, 1 / 3, 1 / 3)
    oof_eq = (oof_lr + oof_svm + oof_nn) / 3.0
    oof_aco = aco_w[0] * oof_lr + aco_w[1] * oof_svm + aco_w[2] * oof_nn
    oof_qp = qp_w[0] * oof_lr + qp_w[1] * oof_svm + qp_w[2] * oof_nn

    t_lr, _ = select_threshold_oof(oof_lr, y_tr, 0.70, 0.80)
    t_svm, _ = select_threshold_oof(oof_svm, y_tr, 0.70, 0.80)
    t_nn, _ = select_threshold_oof(oof_nn, y_tr, 0.70, 0.80)
    t_eq, _ = select_threshold_oof(oof_eq, y_tr, 0.70, 0.80)
    t_aco, _ = select_threshold_oof(oof_aco, y_tr, 0.70, 0.80)
    t_qp, _ = select_threshold_oof(oof_qp, y_tr, 0.70, 0.80)

    eq_te = (lr_te + svm_te + nn_te) / 3.0
    aco_te = aco_w[0] * lr_te + aco_w[1] * svm_te + aco_w[2] * nn_te
    qp_te = qp_w[0] * lr_te + qp_w[1] * svm_te + qp_w[2] * nn_te
    anfis_te = anfis.predict_score(Xa_te)

    n_good = int(y_te.sum())
    baseline_acc = n_good / len(y_te)

    test_metrics = {
        "Approve Everyone (baseline)": {
            "accuracy": baseline_acc,
            "balanced_accuracy": 0.5,
            "good_recall": 1.0,
            "bad_recall": 0.0,
            "precision": baseline_acc,
            "f1": 2 * baseline_acc / (1 + baseline_acc),
            "auc": 0.5,
        },
        "Logistic Regression": compute_fold_metrics(y_te, lr_te, t_lr),
        "SVM (RBF)": compute_fold_metrics(y_te, svm_te, t_svm),
        "Neural Network (MLP)": compute_fold_metrics(y_te, nn_te, t_nn),
        "Direct Ensemble (Equal)": compute_fold_metrics(y_te, eq_te, t_eq),
        "ACO-Optimized Ensemble": compute_fold_metrics(y_te, aco_te, t_aco),
        "QP-Optimized Ensemble": compute_fold_metrics(y_te, qp_te, t_qp),
        "ANFIS (Neuro-Fuzzy)": compute_fold_metrics(y_te, anfis_te, anfis.threshold),
    }

    # --------------------------------------------------------------- metadata
    feature_raw_cols = [c for c in df.columns if c != "target"]
    numeric_cols = [c for c in feature_raw_cols if pd.api.types.is_numeric_dtype(df[c])]
    cat_cols = [c for c in feature_raw_cols if c not in numeric_cols]
    categories = {c: sorted(df[c].unique().tolist()) for c in cat_cols}
    num_info = {
        c: {"min": float(df[c].min()), "max": float(df[c].max()), "median": float(df[c].median())}
        for c in numeric_cols
    }
    cat_default = {c: df[c].mode().iloc[0] for c in cat_cols}

    artifacts = {
        "lr": trainer.lr,
        "svm": trainer.svm,
        "nn": trainer.nn,
        "ml_scaler": ml_scaler,
        "feature_columns": list(feature_names),
        "numeric_cols": numeric_cols,
        "cat_cols": cat_cols,
        "categories": categories,
        "num_info": num_info,
        "cat_default": cat_default,
        "aco_weights": [float(w) for w in aco_w],
        "qp_weights": [float(w) for w in qp_w],
        "aco_threshold": float(t_aco),
        "qp_threshold": float(t_qp),
        # Artifact-driven ANFIS feature config (no hard-coded 4 or 6 inputs)
        "anfis_transformer": anfis_tf,
        "anfis_features": list(anfis_features),
        "anfis_n_inputs": len(anfis_features),
        "anfis_threshold": float(anfis.threshold),
        "anfis_band_cuts": [float(q30), float(q50), float(q70)],
        "test_metrics": test_metrics,
    }
    joblib.dump(artifacts, "models/ensemble_artifacts.joblib")

    print("\nSaved models/ensemble_artifacts.joblib and models/anfis_model.json")
    print(f"ANFIS inputs ({len(anfis_features)}): {anfis_features}, rules={anfis.rule_base.n_rules}")
    print(f"ANFIS threshold: {anfis.threshold:.3f} | risk-band cuts: {q30:.3f}/{q50:.3f}/{q70:.3f}")
    print(f"Ensemble thresholds: ACO={t_aco:.3f}, QP={t_qp:.3f}")
    print("\nTop 5 ANFIS rules (average firing strength on train):")
    print(anfis.format_rules(Xa_tr, feature_names=anfis_features, top_k=5))

    print("\nOne-time 80/20 test-split check (OOF-selected thresholds):")
    for name, m in test_metrics.items():
        print(
            f"  {name:<30} acc={m['accuracy']*100:5.1f}%  bal={m['balanced_accuracy']*100:5.1f}%  "
            f"good-rec={m['good_recall']*100:5.1f}%  bad-rec={m['bad_recall']*100:5.1f}%  auc={m['auc']:.3f}"
        )


if __name__ == "__main__":
    main()
