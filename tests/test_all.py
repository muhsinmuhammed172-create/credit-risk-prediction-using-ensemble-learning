"""
Full Test Suite for Credit Risk Assessment Project.
Tests every module: Preprocessing, Ensemble, ACO, QP, ANFIS, Visualization.
"""

from __future__ import annotations

import os
import sys
import json
import tempfile
import numpy as np
import pandas as pd

# ---------------------------------------------------------------------------
# Path setup
# ---------------------------------------------------------------------------
PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.join(PROJECT_ROOT, "src"))

from preprocessing import (CreditDataPreprocessor, ANFIS_FEATURE_NAMES,
                           ANFIS_FEATURE_NAMES_4, ANFIS_FEATURE_NAMES_6,
                           SAVINGS_ORDINAL_MAP, ACCOUNT_ORDINAL_MAP, CREDIT_HIST_ORDINAL_MAP)
from ensemble import BaseModelsTrainer, WeightedEnsembleClassifier, compute_metrics
from aco_optimizer import ACOOptimizer, GridSearchACOBaseline, Ant, Colony, evaluate_fitness
from qp_optimizer import QPWeightOptimizer, SmoothFitnessOptimizer, evaluate_fitness_qp
from anfis_system import (
    ANFIS,
    GaussianMembershipFunction,
    RuleBase,
    ANFISForwardPass,
    LeastSquaresSolver,
)


# ===========================================================================
# Helpers
# ===========================================================================

def _make_binary_data(n: int = 200, n_features: int = 10, seed: int = 0):
    """Generate a small synthetic binary classification dataset."""
    rng = np.random.default_rng(seed)
    X = rng.standard_normal((n, n_features))
    w = rng.standard_normal(n_features)
    logit = X @ w
    y = (logit > 0).astype(int)
    split = int(0.8 * n)
    return X[:split], X[split:], y[:split], y[split:]


PASSED: list[str] = []
FAILED: list[str] = []


def _run(test_fn):
    name = test_fn.__name__
    try:
        test_fn()
        PASSED.append(name)
        print(f"  [PASS] {name}")
    except Exception as exc:
        FAILED.append(name)
        print(f"  [FAIL] {name}: {exc}")


# ===========================================================================
# 1. PREPROCESSING
# ===========================================================================

def test_savings_ordinal_map():
    assert len(SAVINGS_ORDINAL_MAP) == 5
    assert SAVINGS_ORDINAL_MAP[">= 1000 DM"] == 4
    assert SAVINGS_ORDINAL_MAP["unknown/ no savings account"] == 0
    # New ordinal maps
    assert len(ACCOUNT_ORDINAL_MAP) == 4
    assert ACCOUNT_ORDINAL_MAP["< 0 DM"] == 0        # worst account
    assert ACCOUNT_ORDINAL_MAP["no checking account"] == 3
    assert len(CREDIT_HIST_ORDINAL_MAP) == 5
    assert CREDIT_HIST_ORDINAL_MAP["no credits taken/ all credits paid back duly"] == 0  # worst history


def test_preprocessor_ml_data():
    data_path = os.path.join(PROJECT_ROOT, "data", "german_credit_data.csv")
    if not os.path.exists(data_path):
        print("    [SKIP] CSV not found")
        return
    p = CreditDataPreprocessor(data_path=data_path, random_state=42)
    X_tr, X_te, y_tr, y_te, fnames = p.prepare_ml_data(test_size=0.2)
    assert X_tr.shape[0] > 0
    assert X_tr.shape[1] == X_te.shape[1]
    assert len(fnames) == X_tr.shape[1]
    assert set(np.unique(y_tr)) <= {0, 1}
    assert set(np.unique(y_te)) <= {0, 1}


def test_preprocessor_anfis_data():
    data_path = os.path.join(PROJECT_ROOT, "data", "german_credit_data.csv")
    if not os.path.exists(data_path):
        print("    [SKIP] CSV not found")
        return
    p = CreditDataPreprocessor(data_path=data_path, random_state=42)
    # Legacy 4-input mode
    X_tr4, X_te4, y_tr4, y_te4, fnames4 = p.prepare_anfis_data(
        test_size=0.2, n_inputs=4, use_target_encoding=False
    )
    assert X_tr4.shape[1] == 4, f"Expected 4 inputs, got {X_tr4.shape[1]}"
    assert len(fnames4) == 4
    assert X_tr4.min() >= -1e-6
    assert X_tr4.max() <= 1.0 + 1e-6
    # Target-encoded + log1p mode (5 default inputs)
    p2 = CreditDataPreprocessor(data_path=data_path, random_state=42)
    X_tr5, X_te5, y_tr5, y_te5, fnames5 = p2.prepare_anfis_data(test_size=0.2, use_target_encoding=True)
    assert X_tr5.shape[1] == 5, f"Expected 5 inputs, got {X_tr5.shape[1]}"
    assert len(fnames5) == 5
    assert X_tr5.min() >= -1e-6
    assert X_tr5.max() <= 1.0 + 1e-6


# ===========================================================================
# 2. ENSEMBLE & METRICS
# ===========================================================================

def test_compute_metrics():
    y_true = np.array([1, 1, 0, 0, 1, 0])
    y_pred = np.array([1, 0, 0, 1, 1, 0])
    m = compute_metrics(y_true, y_pred)
    assert 0.0 <= m["accuracy"] <= 1.0
    assert 0.0 <= m["precision"] <= 1.0
    assert 0.0 <= m["recall"] <= 1.0
    assert 0.0 <= m["f1"] <= 1.0
    assert 0.0 <= m["bad_recall"] <= 1.0
    assert "confusion_matrix" in m


def test_weighted_ensemble_classifier():
    rng = np.random.default_rng(7)
    lr = rng.uniform(0, 1, 50)
    sv = rng.uniform(0, 1, 50)
    nn = rng.uniform(0, 1, 50)
    y = rng.integers(0, 2, 50)

    ens = WeightedEnsembleClassifier(weights=(0.4, 0.3, 0.3))
    assert np.isclose(sum(ens.weights), 1.0, atol=1e-5)
    proba = ens.predict_proba(lr, sv, nn)
    assert proba.shape == (50,)
    preds = ens.predict(lr, sv, nn)
    assert set(np.unique(preds)) <= {0, 1}
    met = ens.evaluate(lr, sv, nn, y)
    assert "accuracy" in met


def test_base_models_trainer():
    X_tr, X_te, y_tr, y_te = _make_binary_data(n=200, n_features=10)
    trainer = BaseModelsTrainer(random_state=0)
    trainer.fit(X_tr, y_tr)
    assert trainer.fitted_
    lr_p, svm_p, nn_p = trainer.predict_probas(X_te)
    assert lr_p.shape == (X_te.shape[0],)
    mets = trainer.evaluate_individual_models(X_te, y_te)
    for name in ["Logistic Regression", "SVM", "Neural Network"]:
        assert name in mets
        assert 0.0 <= mets[name]["accuracy"] <= 1.0


# ===========================================================================
# 3. ANT COLONY OPTIMIZATION
# ===========================================================================

def test_evaluate_fitness():
    rng = np.random.default_rng(5)
    lr = rng.uniform(0, 1, 100)
    sv = rng.uniform(0, 1, 100)
    nn = rng.uniform(0, 1, 100)
    y = rng.integers(0, 2, 100)
    score, acc, bad_rec = evaluate_fitness((0.4, 0.3, 0.3), lr, sv, nn, y)
    assert 0.0 <= score <= 1.0
    assert 0.0 <= acc <= 1.0
    assert 0.0 <= bad_rec <= 1.0


def test_ant_construct_and_evaluate():
    rng = np.random.default_rng(1)
    n_tokens = 10
    pheromones = [np.ones(n_tokens + 1) for _ in range(3)]
    ant = Ant(n_tokens=n_tokens)
    ant.construct_solution(pheromones)
    assert len(ant.tokens_chosen) == 3
    assert abs(sum(ant.weights) - 1.0) < 1e-9
    # Evaluate
    lr = rng.uniform(0, 1, 50)
    sv = rng.uniform(0, 1, 50)
    nn = rng.uniform(0, 1, 50)
    y = rng.integers(0, 2, 50)
    ant.evaluate(lr, sv, nn, y)
    assert 0.0 <= ant.fitness <= 1.0


def test_aco_optimizer():
    X_tr, X_te, y_tr, y_te = _make_binary_data(n=200, n_features=8, seed=3)
    trainer = BaseModelsTrainer(random_state=0)
    trainer.fit(X_tr, y_tr)
    lr_p, sv_p, nn_p = trainer.predict_probas(X_te)

    aco = ACOOptimizer(n_iterations=5, n_ants=5, n_tokens=10, rho=0.1, random_state=42)
    best_w, best_s, best_acc, best_br = aco.optimize(lr_p, sv_p, nn_p, y_te, verbose=False)
    assert len(best_w) == 3
    assert abs(sum(best_w) - 1.0) < 1e-6
    assert 0.0 <= best_s <= 1.0
    assert len(aco.history) == 5


def test_grid_search_baseline():
    rng = np.random.default_rng(9)
    lr = rng.uniform(0, 1, 80)
    sv = rng.uniform(0, 1, 80)
    nn = rng.uniform(0, 1, 80)
    y = rng.integers(0, 2, 80)
    best_w, best_s, best_acc, best_br = GridSearchACOBaseline.run_grid_search(lr, sv, nn, y)
    assert best_w is not None
    assert abs(sum(best_w) - 1.0) < 1e-6


# ===========================================================================
# 4. QUADRATIC PROGRAMMING
# ===========================================================================

def test_evaluate_fitness_qp():
    rng = np.random.default_rng(2)
    lr = rng.uniform(0, 1, 100)
    sv = rng.uniform(0, 1, 100)
    nn = rng.uniform(0, 1, 100)
    y = rng.integers(0, 2, 100)
    fitness, acc, bad_rec = evaluate_fitness_qp(np.array([0.4, 0.3, 0.3]), lr, sv, nn, y)
    assert 0.0 <= fitness <= 1.0


def test_qp_weight_optimizer():
    X_tr, X_te, y_tr, y_te = _make_binary_data(n=200, n_features=8, seed=4)
    trainer = BaseModelsTrainer(random_state=0)
    trainer.fit(X_tr, y_tr)
    lr_p, sv_p, nn_p = trainer.predict_probas(X_te)

    qp = QPWeightOptimizer(alpha=2.0, random_state=42)
    best_w, fitness, acc, bad_rec = qp.solve(lr_p, sv_p, nn_p, y_te, n_starts=3, verbose=False)
    assert len(best_w) == 3
    assert abs(sum(best_w) - 1.0) < 1e-5
    assert 0.0 <= fitness <= 1.0


def test_smooth_fitness_optimizer():
    X_tr, X_te, y_tr, y_te = _make_binary_data(n=200, n_features=8, seed=5)
    trainer = BaseModelsTrainer(random_state=0)
    trainer.fit(X_tr, y_tr)
    lr_p, sv_p, nn_p = trainer.predict_probas(X_te)

    opt = SmoothFitnessOptimizer(random_state=42)
    best_w, fitness, acc, bad_rec = opt.solve(lr_p, sv_p, nn_p, y_te, n_starts=3)
    assert len(best_w) == 3
    assert abs(sum(best_w) - 1.0) < 1e-5
    assert 0.0 <= fitness <= 1.0


# ===========================================================================
# 5. ANFIS SYSTEM
# ===========================================================================

def test_gaussian_mf():
    mf = GaussianMembershipFunction(center=2.0, sigma=0.5)
    assert np.isclose(mf.compute(2.0), 1.0)
    assert np.isclose(mf.compute(1.7), mf.compute(2.3), atol=1e-5)   # Symmetry

    eps = 1e-6
    x = 2.4
    num_c = (GaussianMembershipFunction(2.0+eps, 0.5).compute(x) -
             GaussianMembershipFunction(2.0-eps, 0.5).compute(x)) / (2*eps)
    assert np.isclose(mf.gradient_center(x), num_c, atol=1e-5)

    num_s = (GaussianMembershipFunction(2.0, 0.5+eps).compute(x) -
             GaussianMembershipFunction(2.0, 0.5-eps).compute(x)) / (2*eps)
    assert np.isclose(mf.gradient_sigma(x), num_s, atol=1e-5)


def test_rule_base():
    rb = RuleBase([2, 2])
    assert rb.n_rules == 4
    assert rb.rules == [(0, 0), (0, 1), (1, 0), (1, 1)]

    rb3 = RuleBase([2, 3])
    assert rb3.n_rules == 6


def test_anfis_forward_pass():
    mfs = [
        [GaussianMembershipFunction(0.0, 0.5), GaussianMembershipFunction(1.0, 0.5)],
        [GaussianMembershipFunction(0.0, 0.5), GaussianMembershipFunction(1.0, 0.5)],
    ]
    rb = RuleBase([2, 2])
    X = np.array([[0.0, 0.0], [1.0, 1.0], [0.5, 0.5]])

    l1 = ANFISForwardPass.layer1_fuzzification(X, mfs)
    assert len(l1) == 2
    assert l1[0].shape == (3, 2)

    w = ANFISForwardPass.layer2_firing_strength(l1, rb)
    assert w.shape == (3, 4)
    assert np.all(w >= 0)

    w_bar, sum_w = ANFISForwardPass.layer3_normalization(w)
    assert np.allclose(w_bar.sum(axis=1), 1.0)

    consq = np.zeros((4, 3))
    consq[:, 2] = [0.1, 0.5, 0.3, 0.9]
    l4 = ANFISForwardPass.layer4_consequents(X, w_bar, consq)
    y_hat = ANFISForwardPass.layer5_output(l4)
    assert y_hat.shape == (3,)


def test_anfis_fit_and_predict():
    X = np.array([[0.1, 0.2], [0.4, 0.6], [0.7, 0.3], [0.9, 0.8],
                  [0.2, 0.9], [0.6, 0.1], [0.3, 0.5], [0.8, 0.4]])
    y = np.array([0, 1, 1, 1, 0, 0, 0, 1])

    anfis = ANFIS(n_mfs_per_input=2, learning_rate=0.05, max_epochs=20,
                  l2_reg=1e-4, threshold=0.5, random_state=0)
    anfis.fit(X, y)
    assert anfis.fitted_
    assert len(anfis.training_history) == 20

    scores = anfis.predict_score(X)
    assert scores.shape == (8,)

    preds = anfis.predict(X)
    assert set(np.unique(preds)) <= {0, 1}

    met = anfis.evaluate(X, y)
    assert 0.0 <= met["accuracy"] <= 1.0


def test_anfis_mse_decreases():
    rng = np.random.default_rng(10)
    X = rng.uniform(0, 1, (80, 2))
    y = (X[:, 0] + X[:, 1] > 1.0).astype(float)

    anfis = ANFIS(n_mfs_per_input=2, learning_rate=0.05, max_epochs=30,
                  l2_reg=1e-4, random_state=42)
    anfis.fit(X, y)
    assert anfis.training_history[-1] <= anfis.training_history[0] + 1e-4


def test_anfis_save_load():
    X = np.array([[0.1, 0.2], [0.8, 0.9], [0.4, 0.5], [0.6, 0.3]])
    y = np.array([0.1, 0.9, 0.4, 0.7])

    model = ANFIS(n_mfs_per_input=2, max_epochs=10, random_state=0)
    model.fit(X, y)
    preds_before = model.predict_score(X)

    with tempfile.NamedTemporaryFile(suffix=".json", delete=False, mode="w") as f:
        tmp_path = f.name
    try:
        model.save_model(tmp_path)
        loaded = ANFIS.load_model(tmp_path)
        preds_after = loaded.predict_score(X)
        assert np.allclose(preds_before, preds_after, atol=1e-8)
    finally:
        os.unlink(tmp_path)


# ===========================================================================
# 6. VISUALIZATION (smoke tests — just check files are created)
# ===========================================================================

def test_visualization_smoke():
    import matplotlib
    matplotlib.use("Agg")
    from visualization import (
        plot_model_comparison,
        plot_confusion_matrices,
        plot_aco_convergence,
        plot_anfis_training,
        plot_weight_comparison,
        plot_roc_curves,
    )
    import pandas as pd

    with tempfile.TemporaryDirectory() as tmpdir:
        # Fake summary df
        df = pd.DataFrame([
            {"Model": "LR",   "Accuracy": 0.75, "Precision": 0.72, "F1-Score": 0.71, "Bad Recall": 0.60, "Recall (Good)": 0.80},
            {"Model": "SVM",  "Accuracy": 0.78, "Precision": 0.76, "F1-Score": 0.74, "Bad Recall": 0.62, "Recall (Good)": 0.82},
        ])
        p1 = os.path.join(tmpdir, "cmp.png")
        plot_model_comparison(df, save_path=p1)
        assert os.path.exists(p1)

        # Confusion matrices
        cm_dict = {
            "LR":  {"confusion_matrix": [[10, 5], [3, 32]], "accuracy": 0.75},
            "SVM": {"confusion_matrix": [[12, 3], [4, 31]], "accuracy": 0.78},
        }
        p2 = os.path.join(tmpdir, "cm.png")
        plot_confusion_matrices(cm_dict, save_path=p2)
        assert os.path.exists(p2)

        # ACO convergence
        p3 = os.path.join(tmpdir, "aco.png")
        plot_aco_convergence([0.6, 0.65, 0.68, 0.70, 0.70], save_path=p3)
        assert os.path.exists(p3)

        # ANFIS training
        p4 = os.path.join(tmpdir, "anfis.png")
        plot_anfis_training([0.3, 0.2, 0.15, 0.12, 0.10], save_path=p4)
        assert os.path.exists(p4)

        # Weights
        p5 = os.path.join(tmpdir, "wt.png")
        plot_weight_comparison((1/3, 1/3, 1/3), (0.4, 0.3, 0.3), (0.35, 0.3, 0.35), save_path=p5)
        assert os.path.exists(p5)

        # ROC curves
        import numpy as _np
        fpr = _np.linspace(0, 1, 50)
        tpr = _np.sqrt(fpr)
        roc_data = {
            "LR":  {"fpr": fpr.tolist(), "tpr": tpr.tolist(), "auc": 0.80},
            "SVM": {"fpr": fpr.tolist(), "tpr": (tpr * 0.95).tolist(), "auc": 0.78},
        }
        p6 = os.path.join(tmpdir, "roc.png")
        plot_roc_curves(roc_data, save_path=p6)
        assert os.path.exists(p6)


# ===========================================================================
# 7. NEW TESTS: LEAKAGE, PLATT CALIBRATION, THRESHOLD RULE, PREDICTOR
# ===========================================================================

def test_no_leakage_target_encoder():
    from preprocessing import ANFISFeatureTransformer

    df_tr = pd.DataFrame({
        "credit_amount": [1000, 2000, 3000, 4000, 1500, 2500],
        "month_duration": [6, 12, 24, 36, 12, 18],
        "status_account": ["A", "A", "B", "B", "A", "B"],
    })
    y_tr = np.array([1, 1, 0, 0, 1, 0])

    df_te = pd.DataFrame({
        "credit_amount": [5000, 1200],
        "month_duration": [48, 9],
        "status_account": ["UNSEEN_CAT", "A"],
    })

    tf = ANFISFeatureTransformer(
        numeric_cols=["credit_amount", "month_duration"],
        cat_cols=["status_account"],
        log1p_cols=["credit_amount", "month_duration"],
        smoothing=10.0,
    )
    X_tr_out = tf.fit_transform(df_tr, y_tr)
    X_te_out = tf.transform(df_te)

    # Unseen category must map to train prior (0.5), never crash or leak
    assert abs(tf.target_encoder.prior_ - 0.5) < 1e-9
    # Fitting on df_tr alone means transforming df_tr again gives identical output
    assert np.allclose(X_tr_out, tf.transform(df_tr))
    assert X_te_out.shape == (2, 3)


def test_anfis_platt_score_in_unit_interval():
    rng = np.random.default_rng(11)
    X = rng.uniform(0, 1, (100, 3))
    y = (X[:, 0] + 0.5 * X[:, 1] > 0.75).astype(int)

    model = ANFIS(
        n_mfs_per_input=2, learning_rate=0.02, max_epochs=20,
        l2_reg=0.01, bad_weight="balanced", early_stopping=True,
        init_mode="quantile", random_state=42,
    )
    model.fit(X, y)
    raw = model.predict_raw(X)
    model.fit_platt(raw, y)

    scores = model.predict_score(X)
    assert np.all(scores > 0.0) and np.all(scores < 1.0), "Platt-calibrated scores must be in (0, 1)"
    probs = model.predict_proba(X)
    assert np.allclose(probs.sum(axis=1), 1.0)


def test_threshold_rule_oof():
    from evaluation import select_threshold_oof
    from sklearn.metrics import recall_score

    rng = np.random.default_rng(12)
    y = np.array([1] * 140 + [0] * 60)
    probs = np.where(y == 1, rng.uniform(0.45, 0.95, size=200), rng.uniform(0.05, 0.65, size=200))

    t_star, feasible = select_threshold_oof(probs, y, good_recall_min=0.70, good_recall_max=0.80)
    assert feasible is True
    preds = (probs >= t_star).astype(int)
    gr = recall_score(y, preds, pos_label=1)
    assert 0.70 <= gr <= 0.80, f"Expected Good recall in [0.70, 0.80], got {gr}"

    # Infeasible case (all identical probabilities) should return feasible=False without crashing
    t_inf, feas_inf = select_threshold_oof(np.full(20, 0.5), np.array([1] * 14 + [0] * 6), 0.70, 0.80)
    assert feas_inf is False
    assert 0.05 <= t_inf <= 0.95


def test_anfis_platt_save_load_roundtrip():
    rng = np.random.default_rng(13)
    X = rng.uniform(0, 1, (80, 3))
    y = (X[:, 0] + X[:, 1] > 1.0).astype(int)

    model = ANFIS(
        n_mfs_per_input=[2, 2, 1], learning_rate=0.02, max_epochs=15,
        l2_reg=0.01, bad_weight="balanced", early_stopping=True,
        init_mode="quantile", random_state=42,
    )
    model.fit(X, y)
    model.fit_platt(model.predict_raw(X), y)
    model.threshold = 0.62
    preds_before = model.predict_score(X)
    rules_before = model.get_top_rules(X, feature_names=["a", "b", "c"], top_k=3)
    assert len(rules_before) == 3

    with tempfile.NamedTemporaryFile(suffix=".json", delete=False, mode="w") as f:
        tmp_path = f.name
    try:
        model.save_model(tmp_path)
        loaded = ANFIS.load_model(tmp_path)
        assert loaded.platt_fitted_ is True
        assert np.isclose(loaded.threshold, 0.62)
        assert np.allclose(preds_before, loaded.predict_score(X), atol=1e-8)
    finally:
        os.unlink(tmp_path)


def test_predictor_end_to_end():
    models_dir = os.path.join(PROJECT_ROOT, "models")
    if not os.path.exists(os.path.join(models_dir, "ensemble_artifacts.joblib")):
        print("    [SKIP] Saved artifacts not found")
        return
    from predictor import CreditRiskPredictor

    pred = CreditRiskPredictor(models_dir=models_dir)
    safe = {
        "status_account": "no checking account", "month_duration": 9,
        "credit_history": "existing credits paid back duly till now",
        "purpose": "car (new)", "credit_amount": 1200, "status_savings": ">= 1000 DM",
        "years_employment": ">= 7 years", "payment_to_income_ratio": 2,
        "status_and_sex": "male : single", "secondary_obligor": "none",
        "residence_since": 4, "collateral": "real estate", "age": 40,
        "other_installment_plans": "none", "housing": "own", "n_credits": 1,
        "job": "skilled employee / official", "n_guarantors": 1,
        "telephone": "yes, registered under the customers name", "is_foreign_worker": "yes",
    }
    risky = {
        "status_account": "< 0 DM", "month_duration": 60,
        "credit_history": "no credits taken/ all credits paid back duly",
        "purpose": "car (used)", "credit_amount": 15000, "status_savings": "< 100 DM",
        "years_employment": "unemployed", "payment_to_income_ratio": 4,
        "status_and_sex": "male : single", "secondary_obligor": "none",
        "residence_since": 1, "collateral": "no known property", "age": 25,
        "other_installment_plans": "bank", "housing": "free", "n_credits": 3,
        "job": "unskilled - non-resident", "n_guarantors": 1,
        "telephone": "none", "is_foreign_worker": "yes",
    }
    res_safe = pred.predict(safe)
    res_risky = pred.predict(risky)
    assert 0.0 <= res_safe["anfis_score"] <= 1.0
    assert 0.0 <= res_risky["anfis_score"] <= 1.0
    assert res_safe["decision"] == "Good"
    assert res_risky["decision"] == "Bad"
    assert res_safe["anfis_score"] > res_risky["anfis_score"]


def test_predictor_batch_consistency():
    models_dir = os.path.join(PROJECT_ROOT, "models")
    data_path = os.path.join(PROJECT_ROOT, "data", "german_credit_data.csv")
    if not os.path.exists(os.path.join(models_dir, "ensemble_artifacts.joblib")):
        print("    [SKIP] Saved artifacts not found")
        return
    from predictor import CreditRiskPredictor

    df = pd.read_csv(data_path)
    sample_df = df.sample(n=50, random_state=42)
    pred = CreditRiskPredictor(models_dir=models_dir)
    art = pred.art

    X_all_ml = pd.get_dummies(df.drop(columns=["target"]), drop_first=True)
    X_sub_ml = X_all_ml.loc[sample_df.index, art["feature_columns"]].values
    X_sub_ml_sc = art["ml_scaler"].transform(X_sub_ml)
    b_lr = art["lr"].predict_proba(X_sub_ml_sc)[:, 1]
    b_svm = art["svm"].predict_proba(X_sub_ml_sc)[:, 1]
    b_nn = art["nn"].predict_proba(X_sub_ml_sc)[:, 1]
    w_aco = art["aco_weights"]
    w_qp = art["qp_weights"]
    b_aco = w_aco[0] * b_lr + w_aco[1] * b_svm + w_aco[2] * b_nn
    b_qp = w_qp[0] * b_lr + w_qp[1] * b_svm + w_qp[2] * b_nn

    Xa_sub = art["anfis_transformer"].transform(sample_df, clip=True)
    b_anfis = pred.anfis.predict_score(Xa_sub)

    for i, (_, row) in enumerate(sample_df.iterrows()):
        out = pred.predict(row.drop(labels=["target"]).to_dict())
        assert abs(out["p_models"]["Logistic Regression"] - b_lr[i]) < 1e-12
        assert abs(out["p_models"]["SVM (RBF)"] - b_svm[i]) < 1e-12
        assert abs(out["p_models"]["Neural Network"] - b_nn[i]) < 1e-12
        assert abs(out["p_ensemble"] - b_aco[i]) < 1e-12
        assert abs(out["p_qp"] - b_qp[i]) < 1e-12
        assert abs(out["anfis_score"] - b_anfis[i]) < 1e-12


def test_currency_roundtrip_grouping_and_clipping():
    from currency import (
        DM_MAX,
        DM_MIN,
        DM_PER_EUR,
        EUR_INR,
        INR_PER_DM,
        RATE_DATE,
        clip_dm,
        dm_to_inr,
        format_indian_number,
        format_inr,
        format_lakh_crore,
        inr_to_dm,
    )

    # Rate consistency (computed from constants, never hard-coded)
    assert isinstance(RATE_DATE, str) and len(RATE_DATE) == 10
    assert np.isclose(INR_PER_DM, EUR_INR / DM_PER_EUR, rtol=1e-12)

    # DM <-> INR round trip across training range
    for dm in [DM_MIN, 1200.0, 2319.5, 4000.0, 15000.0, DM_MAX]:
        inr = dm_to_inr(dm)
        assert np.isclose(inr, dm * INR_PER_DM, rtol=1e-12)
        assert np.isclose(inr_to_dm(inr), dm, rtol=1e-12)

    # Indian digit grouping & formatting
    assert format_indian_number(128009) == "1,28,009"
    assert format_indian_number(118340) == "1,18,340"
    assert format_indian_number(999) == "999"
    assert format_indian_number(1000) == "1,000"
    assert format_indian_number(12345678) == "1,23,45,678"
    assert format_inr(118340) == "Rs 1,18,340"
    assert format_lakh_crore(118340) == "1.18 lakh"
    assert format_inr(118340, with_lakh=True) == "Rs 1,18,340 (1.18 lakh)"
    assert format_lakh_crore(12500000) == "1.25 crore"

    # Clipping behaviour at 250 DM and 18,424 DM using dynamic INR constants
    too_low_inr = dm_to_inr(DM_MIN - 50.0)
    c_low, flag_low = clip_dm(inr_to_dm(too_low_inr), DM_MIN, DM_MAX)
    assert c_low == DM_MIN and flag_low is True

    too_high_inr = dm_to_inr(DM_MAX + 500.0)
    c_high, flag_high = clip_dm(inr_to_dm(too_high_inr), DM_MIN, DM_MAX)
    assert c_high == DM_MAX and flag_high is True

    inside_inr = dm_to_inr(2500.0)
    c_mid, flag_mid = clip_dm(inr_to_dm(inside_inr), DM_MIN, DM_MAX)
    assert np.isclose(c_mid, 2500.0, atol=1e-9) and flag_mid is False


def test_presets_regression_and_helpers():
    models_dir = os.path.join(PROJECT_ROOT, "models")
    if not os.path.exists(os.path.join(models_dir, "ensemble_artifacts.joblib")):
        print("    [SKIP] Saved artifacts not found")
        return
    sys.path.insert(0, PROJECT_ROOT)
    from app_pages.helpers import PRESETS, build_html_report, build_opinions_table
    from currency import dm_to_inr, format_inr
    from predictor import CreditRiskPredictor

    pred = CreditRiskPredictor(models_dir=models_dir)
    expected = {
        "Safe applicant": {
            "p_ensemble": 0.95390953604,
            "p_qp": 0.942386931395,
            "anfis_score": 0.848470205116,
            "decision": "Good",
            "decision_qp": "Good",
            "anfis_decision": "Good",
            "anfis_band": "Low Risk",
        },
        "Risky applicant": {
            "p_ensemble": 0.362198986833,
            "p_qp": 0.430294544646,
            "anfis_score": 0.657322601838,
            "decision": "Bad",
            "decision_qp": "Bad",
            "anfis_decision": "Good",
            "anfis_band": "Medium-High Risk",
        },
        "Borderline applicant": {
            "p_ensemble": 0.81441063652,
            "p_qp": 0.770993101377,
            "anfis_score": 0.630110730723,
            "decision": "Good",
            "decision_qp": "Good",
            "anfis_decision": "Bad",
            "anfis_band": "Medium-High Risk",
        },
    }

    for pname, exp in expected.items():
        res = pred.predict(PRESETS[pname])
        assert np.isclose(res["p_ensemble"], exp["p_ensemble"], atol=1e-10)
        assert np.isclose(res["p_qp"], exp["p_qp"], atol=1e-10)
        assert np.isclose(res["anfis_score"], exp["anfis_score"], atol=1e-10)
        assert res["decision"] == exp["decision"]
        assert res["decision_qp"] == exp["decision_qp"]
        assert res["anfis_decision"] == exp["anfis_decision"]
        assert res["anfis_band"] == exp["anfis_band"]

    # Opinions table: no None / nan, explicit '—', QP weights shown in QP row
    res_safe = pred.predict(PRESETS["Safe applicant"])
    tbl = build_opinions_table(res_safe)
    assert not tbl.isna().any().any()
    assert "None" not in tbl.to_string()
    qp_row = tbl[tbl["Model"] == "QP-Optimized Ensemble"].iloc[0]
    assert qp_row["ACO weight"] == "—"
    assert "LR 0.00 / SVM 1.00 / MLP 0.00" in qp_row["QP weight"]

    # HTML report includes INR conversion computed dynamically
    html_out = build_html_report(PRESETS["Safe applicant"], res_safe)
    expected_inr = format_inr(dm_to_inr(PRESETS["Safe applicant"]["credit_amount"]))
    assert expected_inr in html_out


# ===========================================================================
# RUNNER
# ===========================================================================

ALL_TESTS = [
    # Preprocessing
    test_savings_ordinal_map,
    test_preprocessor_ml_data,
    test_preprocessor_anfis_data,
    # Ensemble
    test_compute_metrics,
    test_weighted_ensemble_classifier,
    test_base_models_trainer,
    # ACO
    test_evaluate_fitness,
    test_ant_construct_and_evaluate,
    test_aco_optimizer,
    test_grid_search_baseline,
    # QP
    test_evaluate_fitness_qp,
    test_qp_weight_optimizer,
    test_smooth_fitness_optimizer,
    # ANFIS
    test_gaussian_mf,
    test_rule_base,
    test_anfis_forward_pass,
    test_anfis_fit_and_predict,
    test_anfis_mse_decreases,
    test_anfis_save_load,
    # Visualization
    test_visualization_smoke,
    # New rigor tests
    test_no_leakage_target_encoder,
    test_anfis_platt_score_in_unit_interval,
    test_threshold_rule_oof,
    test_anfis_platt_save_load_roundtrip,
    test_predictor_end_to_end,
    test_predictor_batch_consistency,
    # App / Currency / Regression tests
    test_currency_roundtrip_grouping_and_clipping,
    test_presets_regression_and_helpers,
]


if __name__ == "__main__":
    print("\n" + "=" * 60)
    print("  CREDIT RISK PROJECT — FULL TEST SUITE")
    print("=" * 60 + "\n")

    for test_fn in ALL_TESTS:
        section = test_fn.__name__.split("_")[1].upper()
        _run(test_fn)

    print("\n" + "=" * 60)
    print(f"  Results: {len(PASSED)} PASSED | {len(FAILED)} FAILED")
    if FAILED:
        print("  FAILED tests:")
        for t in FAILED:
            print(f"    - {t}")
    else:
        print("  ALL TESTS PASSED - OK")
    print("=" * 60 + "\n")

    sys.exit(1 if FAILED else 0)
