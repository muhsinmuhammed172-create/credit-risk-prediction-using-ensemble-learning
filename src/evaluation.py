"""
Leak-Free Repeated Stratified Cross-Validation Evaluation Module.

Implements:
1. select_threshold_oof: chooses the decision threshold from out-of-fold
   probabilities only, maximising Balanced Accuracy = (Good recall + Bad recall)/2
   subject to Good recall in [0.70, 0.80] (or closest feasible if unreachable).
2. evaluate_anfis_cv: evaluates an ANFIS configuration under repeated stratified
   k-fold CV (for hyperparameter / feature-set / ablation experiments).
3. run_full_cv_comparison: evaluates LR, SVM, MLP, Equal Ensemble, ACO Ensemble,
   QP Ensemble, ANFIS, and the Approve-Everyone baseline under the exact same
   5x5 repeated stratified CV protocol and threshold rule.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import RepeatedStratifiedKFold, StratifiedKFold, StratifiedShuffleSplit
from sklearn.preprocessing import StandardScaler

from aco_optimizer import ACOOptimizer
from anfis_system import ANFIS
from ensemble import BaseModelsTrainer
from preprocessing import (
    ANFISFeatureTransformer,
    ACCOUNT_ORDINAL_MAP,
    CREDIT_HIST_ORDINAL_MAP,
    SAVINGS_ORDINAL_MAP,
)
from qp_optimizer import QPWeightOptimizer


def select_threshold_oof(
    probs: np.ndarray,
    y_true: np.ndarray,
    good_recall_min: float = 0.70,
    good_recall_max: float = 0.80,
) -> tuple[float, bool]:
    """
    Select decision threshold on out-of-fold probabilities:
      maximise Balanced Accuracy = (Good recall + Bad recall) / 2
      subject to good_recall_min <= Good recall <= good_recall_max.

    If no threshold satisfies the Good recall constraint, returns the threshold
    closest to [good_recall_min, good_recall_max] (breaking ties by balanced
    accuracy) and feasible=False.
    """
    p = np.asarray(probs, dtype=float).flatten()
    y = np.asarray(y_true, dtype=int).flatten()

    best_t = 0.5
    best_bal = -1.0
    feasible = False

    for t in np.linspace(0.05, 0.95, 181):
        preds = (p >= t).astype(int)
        gr = float(recall_score(y, preds, pos_label=1, zero_division=0))
        br = float(recall_score(y, preds, pos_label=0, zero_division=0))
        bal = 0.5 * (gr + br)
        if good_recall_min <= gr <= good_recall_max:
            feasible = True
            if bal > best_bal:
                best_bal = bal
                best_t = float(t)

    if feasible:
        return best_t, True

    # Fallback: closest to [good_recall_min, good_recall_max], tie-break by bal acc
    best_dist = float("inf")
    best_bal = -1.0
    for t in np.linspace(0.05, 0.95, 181):
        preds = (p >= t).astype(int)
        gr = float(recall_score(y, preds, pos_label=1, zero_division=0))
        br = float(recall_score(y, preds, pos_label=0, zero_division=0))
        bal = 0.5 * (gr + br)
        if gr < good_recall_min:
            dist = good_recall_min - gr
        elif gr > good_recall_max:
            dist = gr - good_recall_max
        else:
            dist = 0.0
        if dist < best_dist - 1e-9 or (abs(dist - best_dist) <= 1e-9 and bal > best_bal):
            best_dist = dist
            best_bal = bal
            best_t = float(t)

    return best_t, False


def compute_fold_metrics(y_true: np.ndarray, probs: np.ndarray, threshold: float) -> dict[str, float]:
    """Compute all evaluation metrics at a fixed threshold."""
    y = np.asarray(y_true, dtype=int).flatten()
    p = np.asarray(probs, dtype=float).flatten()
    preds = (p >= threshold).astype(int)

    acc = float(accuracy_score(y, preds))
    gr = float(recall_score(y, preds, pos_label=1, zero_division=0))
    br = float(recall_score(y, preds, pos_label=0, zero_division=0))
    bal = 0.5 * (gr + br)
    prec = float(precision_score(y, preds, pos_label=1, zero_division=0))
    f1 = float(f1_score(y, preds, pos_label=1, zero_division=0))
    auc = float(roc_auc_score(y, np.clip(p, 0.0, 1.0)))

    return {
        "accuracy": acc,
        "balanced_accuracy": bal,
        "good_recall": gr,
        "bad_recall": br,
        "precision": prec,
        "f1": f1,
        "auc": auc,
    }


def _build_legacy_anfis_features(df: pd.DataFrame, n_inputs: int = 4) -> np.ndarray:
    """Helper for ablation baseline (legacy hand-ordered ordinals)."""
    df_a = pd.DataFrame(index=df.index)
    df_a["credit_amount"] = df["credit_amount"].astype(float)
    df_a["month_duration"] = df["month_duration"].astype(float)
    df_a["payment_to_income_ratio"] = df["payment_to_income_ratio"].astype(float)
    df_a["status_savings_ord"] = df["status_savings"].map(SAVINGS_ORDINAL_MAP).fillna(0).astype(float)
    if n_inputs == 6:
        df_a["status_account_ord"] = df["status_account"].map(ACCOUNT_ORDINAL_MAP).fillna(1).astype(float)
        df_a["credit_history_ord"] = df["credit_history"].map(CREDIT_HIST_ORDINAL_MAP).fillna(2).astype(float)
    return df_a.values


def evaluate_anfis_cv(
    df: pd.DataFrame,
    y: np.ndarray,
    n_splits: int = 5,
    n_repeats: int = 5,
    inner_splits: int = 3,
    random_state: int = 42,
    use_target_encoding: bool = True,
    numeric_cols: list[str] | None = None,
    cat_cols: list[str] | None = None,
    log1p_cols: list[str] | None = None,
    legacy_n_inputs: int = 4,
    n_mfs_per_input: list[int] | int = 2,
    l2_reg: float = 1.0,
    bad_weight: float | str = "balanced",
    learning_rate: float = 0.02,
    max_epochs: int = 30,
    early_stopping: bool = True,
    init_mode: str = "quantile",
    use_platt: bool = True,
    smoothing: float = 10.0,
) -> dict[str, float]:
    """
    Evaluate an ANFIS configuration using leak-free RepeatedStratifiedKFold CV.
    Threshold (and Platt calibration if enabled) is fit strictly on inner OOF predictions.
    """
    rskf = RepeatedStratifiedKFold(
        n_splits=n_splits, n_repeats=n_repeats, random_state=random_state
    )
    fold_metrics = []
    feasible_count = 0

    for fold_idx, (tr_idx, te_idx) in enumerate(rskf.split(df, y)):
        df_tr, df_te = df.iloc[tr_idx], df.iloc[te_idx]
        y_tr, y_te = y[tr_idx], y[te_idx]

        # Inner CV to collect OOF raw scores for Platt + threshold selection
        inner_skf = StratifiedKFold(
            n_splits=inner_splits, shuffle=True, random_state=random_state + fold_idx
        )
        oof_raw = np.zeros(len(tr_idx), dtype=float)

        for itr_i, ival_i in inner_skf.split(df_tr, y_tr):
            df_itr, df_ival = df_tr.iloc[itr_i], df_tr.iloc[ival_i]
            y_itr = y_tr[itr_i]

            if use_target_encoding:
                tf = ANFISFeatureTransformer(
                    numeric_cols=numeric_cols,
                    cat_cols=cat_cols,
                    log1p_cols=log1p_cols,
                    smoothing=smoothing,
                )
                X_itr = tf.fit_transform(df_itr, y_itr)
                X_ival = tf.transform(df_ival)
            else:
                from sklearn.preprocessing import MinMaxScaler
                sc = MinMaxScaler()
                X_itr = sc.fit_transform(_build_legacy_anfis_features(df_itr, legacy_n_inputs))
                X_ival = np.clip(sc.transform(_build_legacy_anfis_features(df_ival, legacy_n_inputs)), 0.0, 1.0)

            m_in = ANFIS(
                n_mfs_per_input=n_mfs_per_input,
                learning_rate=learning_rate,
                max_epochs=max_epochs,
                l2_reg=l2_reg,
                bad_weight=bad_weight,
                early_stopping=early_stopping,
                init_mode=init_mode,
                random_state=random_state + fold_idx,
            )
            m_in.fit(X_itr, y_itr, verbose=False)
            oof_raw[ival_i] = m_in.predict_raw(X_ival)

        # Fit outer transformer & ANFIS on full training fold
        if use_target_encoding:
            tf_out = ANFISFeatureTransformer(
                numeric_cols=numeric_cols,
                cat_cols=cat_cols,
                log1p_cols=log1p_cols,
                smoothing=smoothing,
            )
            X_tr_a = tf_out.fit_transform(df_tr, y_tr)
            X_te_a = tf_out.transform(df_te)
        else:
            from sklearn.preprocessing import MinMaxScaler
            sc_out = MinMaxScaler()
            X_tr_a = sc_out.fit_transform(_build_legacy_anfis_features(df_tr, legacy_n_inputs))
            X_te_a = np.clip(sc_out.transform(_build_legacy_anfis_features(df_te, legacy_n_inputs)), 0.0, 1.0)

        model = ANFIS(
            n_mfs_per_input=n_mfs_per_input,
            learning_rate=learning_rate,
            max_epochs=max_epochs,
            l2_reg=l2_reg,
            bad_weight=bad_weight,
            early_stopping=early_stopping,
            init_mode=init_mode,
            random_state=random_state + fold_idx,
        )
        model.fit(X_tr_a, y_tr, verbose=False)

        if use_platt:
            model.fit_platt(oof_raw, y_tr)
            z = np.clip(model.platt_coef_ * oof_raw + model.platt_intercept_, -30.0, 30.0)
            oof_probs = 1.0 / (1.0 + np.exp(-z))
            te_probs = model.predict_score(X_te_a)
        else:
            oof_probs = np.clip(oof_raw, 0.0, 1.0)
            te_probs = np.clip(model.predict_raw(X_te_a), 0.0, 1.0)

        t_star, feas = select_threshold_oof(oof_probs, y_tr, 0.70, 0.80)
        if feas:
            feasible_count += 1

        m = compute_fold_metrics(y_te, te_probs, t_star)
        fold_metrics.append(m)

    summary: dict[str, float] = {"feasible_folds": float(feasible_count)}
    for k in fold_metrics[0].keys():
        vals = [fm[k] for fm in fold_metrics]
        summary[f"{k}_mean"] = float(np.mean(vals))
        summary[f"{k}_std"] = float(np.std(vals, ddof=1))
    return summary


def run_full_cv_comparison(
    data_path: str = "data/german_credit_data.csv",
    n_splits: int = 5,
    n_repeats: int = 5,
    inner_splits: int = 3,
    random_state: int = 42,
    anfis_numeric_cols: list[str] | None = None,
    anfis_cat_cols: list[str] | None = None,
    anfis_log1p_cols: list[str] | None = None,
    anfis_mfs: list[int] | int = 2,
    anfis_l2_reg: float = 1.0,
    anfis_bad_weight: float | str = "balanced",
) -> tuple[pd.DataFrame, dict]:
    """
    Run leak-free RepeatedStratifiedKFold CV across all models:
      - Approve Everyone (baseline)
      - Logistic Regression
      - SVM (RBF)
      - Neural Network (MLP)
      - Direct Ensemble (Equal)
      - ACO-Optimized Ensemble
      - QP-Optimized Ensemble
      - ANFIS (Neuro-Fuzzy)

    Returns (summary_df, details_dict).
    """
    df = pd.read_csv(data_path)
    y = df["target"].map({"good": 1, "bad": 0}).values
    X_raw_ml = pd.get_dummies(df.drop(columns=["target"]), drop_first=True).values

    rskf = RepeatedStratifiedKFold(
        n_splits=n_splits, n_repeats=n_repeats, random_state=random_state
    )

    model_names = [
        "Approve Everyone (baseline)",
        "Logistic Regression",
        "SVM (RBF)",
        "Neural Network (MLP)",
        "Direct Ensemble (Equal)",
        "ACO-Optimized Ensemble",
        "QP-Optimized Ensemble",
        "ANFIS (Neuro-Fuzzy)",
    ]
    per_model_folds: dict[str, list[dict[str, float]]] = {m: [] for m in model_names}
    aco_weights_list: list[tuple[float, float, float]] = []
    qp_weights_list: list[tuple[float, float, float]] = []

    for fold_idx, (tr_idx, te_idx) in enumerate(rskf.split(df, y)):
        df_tr, df_te = df.iloc[tr_idx], df.iloc[te_idx]
        X_ml_tr_raw, X_ml_te_raw = X_raw_ml[tr_idx], X_raw_ml[te_idx]
        y_tr, y_te = y[tr_idx], y[te_idx]

        # Inner CV on tr_idx to get leak-free OOF predictions for threshold & Platt
        inner_skf = StratifiedKFold(
            n_splits=inner_splits, shuffle=True, random_state=random_state + fold_idx
        )
        n_tr = len(tr_idx)
        oof_lr = np.zeros(n_tr)
        oof_svm = np.zeros(n_tr)
        oof_nn = np.zeros(n_tr)
        oof_anfis_raw = np.zeros(n_tr)

        for itr_i, ival_i in inner_skf.split(df_tr, y_tr):
            sc_in = StandardScaler()
            X_itr_ml = sc_in.fit_transform(X_ml_tr_raw[itr_i])
            X_ival_ml = sc_in.transform(X_ml_tr_raw[ival_i])

            tr_in = BaseModelsTrainer(random_state=random_state)
            tr_in.fit(X_itr_ml, y_tr[itr_i])
            p_lr, p_svm, p_nn = tr_in.predict_probas(X_ival_ml)
            oof_lr[ival_i] = p_lr
            oof_svm[ival_i] = p_svm
            oof_nn[ival_i] = p_nn

            tf_in = ANFISFeatureTransformer(
                numeric_cols=anfis_numeric_cols,
                cat_cols=anfis_cat_cols,
                log1p_cols=anfis_log1p_cols,
            )
            X_itr_a = tf_in.fit_transform(df_tr.iloc[itr_i], y_tr[itr_i])
            X_ival_a = tf_in.transform(df_tr.iloc[ival_i])
            anf_in = ANFIS(
                n_mfs_per_input=anfis_mfs,
                learning_rate=0.02,
                max_epochs=30,
                l2_reg=anfis_l2_reg,
                bad_weight=anfis_bad_weight,
                early_stopping=True,
                init_mode="quantile",
                random_state=random_state + fold_idx,
            )
            anf_in.fit(X_itr_a, y_tr[itr_i], verbose=False)
            oof_anfis_raw[ival_i] = anf_in.predict_raw(X_ival_a)

        # Tune ACO and QP weights on an inner stratified validation split of tr_idx
        sss = StratifiedShuffleSplit(n_splits=1, test_size=0.2, random_state=random_state + fold_idx)
        wtr_i, wval_i = next(sss.split(X_ml_tr_raw, y_tr))
        sc_w = StandardScaler()
        X_wtr = sc_w.fit_transform(X_ml_tr_raw[wtr_i])
        X_wval = sc_w.transform(X_ml_tr_raw[wval_i])
        tr_w = BaseModelsTrainer(random_state=random_state)
        tr_w.fit(X_wtr, y_tr[wtr_i])
        wlr_v, wsvm_v, wnn_v = tr_w.predict_probas(X_wval)

        aco = ACOOptimizer(n_iterations=20, n_ants=15, n_tokens=20, rho=0.15, random_state=random_state)
        aco_w, *_ = aco.optimize(wlr_v, wsvm_v, wnn_v, y_tr[wval_i], verbose=False)
        qp = QPWeightOptimizer(alpha=2.0, w_min=0.0, random_state=random_state)
        qp_w, *_ = qp.solve(wlr_v, wsvm_v, wnn_v, y_tr[wval_i], n_starts=10, verbose=False)

        aco_weights_list.append(aco_w)
        qp_weights_list.append(qp_w)

        oof_eq = (oof_lr + oof_svm + oof_nn) / 3.0
        oof_aco = aco_w[0] * oof_lr + aco_w[1] * oof_svm + aco_w[2] * oof_nn
        oof_qp = qp_w[0] * oof_lr + qp_w[1] * oof_svm + qp_w[2] * oof_nn

        # Fit outer ML models on full training fold
        sc_out = StandardScaler()
        X_tr_ml = sc_out.fit_transform(X_ml_tr_raw)
        X_te_ml = sc_out.transform(X_ml_te_raw)
        tr_out = BaseModelsTrainer(random_state=random_state)
        tr_out.fit(X_tr_ml, y_tr)
        te_lr, te_svm, te_nn = tr_out.predict_probas(X_te_ml)

        te_eq = (te_lr + te_svm + te_nn) / 3.0
        te_aco = aco_w[0] * te_lr + aco_w[1] * te_svm + aco_w[2] * te_nn
        te_qp = qp_w[0] * te_lr + qp_w[1] * te_svm + qp_w[2] * te_nn

        # Fit outer ANFIS + Platt calibration
        tf_out = ANFISFeatureTransformer(
            numeric_cols=anfis_numeric_cols,
            cat_cols=anfis_cat_cols,
            log1p_cols=anfis_log1p_cols,
        )
        X_tr_a = tf_out.fit_transform(df_tr, y_tr)
        X_te_a = tf_out.transform(df_te)
        anf_out = ANFIS(
            n_mfs_per_input=anfis_mfs,
            learning_rate=0.02,
            max_epochs=30,
            l2_reg=anfis_l2_reg,
            bad_weight=anfis_bad_weight,
            early_stopping=True,
            init_mode="quantile",
            random_state=random_state + fold_idx,
        )
        anf_out.fit(X_tr_a, y_tr, verbose=False)
        anf_out.fit_platt(oof_anfis_raw, y_tr)
        z_oof = np.clip(anf_out.platt_coef_ * oof_anfis_raw + anf_out.platt_intercept_, -30.0, 30.0)
        oof_anfis = 1.0 / (1.0 + np.exp(-z_oof))
        te_anfis = anf_out.predict_score(X_te_a)

        # Baseline: approve everyone (predict all 1)
        base_acc = float(np.mean(y_te == 1))
        per_model_folds["Approve Everyone (baseline)"].append({
            "accuracy": base_acc,
            "balanced_accuracy": 0.5,
            "good_recall": 1.0,
            "bad_recall": 0.0,
            "precision": base_acc,
            "f1": 2.0 * base_acc / (1.0 + base_acc),
            "auc": 0.5,
        })

        # Evaluate each model using OOF-selected threshold
        pairs = [
            ("Logistic Regression", oof_lr, te_lr),
            ("SVM (RBF)", oof_svm, te_svm),
            ("Neural Network (MLP)", oof_nn, te_nn),
            ("Direct Ensemble (Equal)", oof_eq, te_eq),
            ("ACO-Optimized Ensemble", oof_aco, te_aco),
            ("QP-Optimized Ensemble", oof_qp, te_qp),
            ("ANFIS (Neuro-Fuzzy)", oof_anfis, te_anfis),
        ]
        for name, oof_p, te_p in pairs:
            t_star, _ = select_threshold_oof(oof_p, y_tr, 0.70, 0.80)
            per_model_folds[name].append(compute_fold_metrics(y_te, te_p, t_star))

    rows = []
    for name in model_names:
        fms = per_model_folds[name]
        row = {"Model": name}
        for metric in ["accuracy", "balanced_accuracy", "good_recall", "bad_recall", "precision", "f1", "auc"]:
            vals = [m[metric] for m in fms]
            row[f"{metric}_mean"] = float(np.mean(vals))
            row[f"{metric}_std"] = float(np.std(vals, ddof=1))
        rows.append(row)

    summary_df = pd.DataFrame(rows)
    details = {
        "aco_weights_mean": tuple(np.mean(aco_weights_list, axis=0).tolist()),
        "qp_weights_mean": tuple(np.mean(qp_weights_list, axis=0).tolist()),
        "n_folds": n_splits * n_repeats,
    }
    return summary_df, details
