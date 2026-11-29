import sys
import os
import numpy as np

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "../src")))

from anfis_system import (
    GaussianMembershipFunction,
    RuleBase,
    ANFISForwardPass,
    LeastSquaresSolver,
    ANFIS
)


def test_gaussian_membership():
    print("--- 1. Testing GaussianMembershipFunction ---")
    c, s = 2.0, 0.5
    mf = GaussianMembershipFunction(center=c, sigma=s)
    
    # Peak value
    assert np.isclose(mf.compute(c), 1.0), "Peak value test failed"
    # Symmetry
    assert np.isclose(mf.compute(c - 0.3), mf.compute(c + 0.3)), "Symmetry test failed"
    
    # Gradient center
    eps = 1e-6
    x_test = 2.4
    analytical_grad_c = mf.gradient_center(x_test)
    mf_plus = GaussianMembershipFunction(center=c + eps, sigma=s)
    mf_minus = GaussianMembershipFunction(center=c - eps, sigma=s)
    num_grad_c = (mf_plus.compute(x_test) - mf_minus.compute(x_test)) / (2 * eps)
    assert np.isclose(analytical_grad_c, num_grad_c, atol=1e-5), "Center gradient mismatch"

    # Gradient sigma
    analytical_grad_s = mf.gradient_sigma(x_test)
    mf_s_plus = GaussianMembershipFunction(center=c, sigma=s + eps)
    mf_s_minus = GaussianMembershipFunction(center=c, sigma=s - eps)
    num_grad_s = (mf_s_plus.compute(x_test) - mf_s_minus.compute(x_test)) / (2 * eps)
    assert np.isclose(analytical_grad_s, num_grad_s, atol=1e-5), "Sigma gradient mismatch"

    print("[PASS] GaussianMembershipFunction passed all unit tests.")


def test_rule_base_and_forward_pass():
    print("\n--- 2. Testing RuleBase & 5-Layer Forward Pass ---")
    # 2 inputs, 2 MFs each -> 4 rules
    rule_base = RuleBase([2, 2])
    assert rule_base.n_rules == 4
    assert rule_base.rules == [(0, 0), (0, 1), (1, 0), (1, 1)]

    # Mock MFs
    mfs = [
        [GaussianMembershipFunction(1.0, 0.5), GaussianMembershipFunction(2.0, 0.5)],
        [GaussianMembershipFunction(1.0, 0.5), GaussianMembershipFunction(2.0, 0.5)]
    ]

    X = np.array([
        [1.0, 1.0],
        [1.0, 2.0],
        [2.0, 1.0],
        [2.0, 2.0]
    ])

    # Layer 1
    l1 = ANFISForwardPass.layer1_fuzzification(X, mfs)
    assert len(l1) == 2
    assert l1[0].shape == (4, 2)
    assert np.isclose(l1[0][0, 0], 1.0)  # x1=1.0 at center 1.0 -> 1.0

    # Layer 2
    w = ANFISForwardPass.layer2_firing_strength(l1, rule_base)
    assert w.shape == (4, 4)
    # At (1.0, 1.0), rule 0 is (MF 0, MF 0) -> w should be 1.0 * 1.0 = 1.0
    assert np.isclose(w[0, 0], 1.0)

    # Layer 3
    w_bar, sum_w = ANFISForwardPass.layer3_normalization(w)
    assert w_bar.shape == (4, 4)
    row_sums = np.sum(w_bar, axis=1)
    assert np.allclose(row_sums, 1.0), f"Normalized weights do not sum to 1: {row_sums}"

    # Layer 4 & 5 with arbitrary consequent parameters
    consequents = np.zeros((4, 3))
    consequents[:, 2] = [0.2, 0.4, 0.5, 0.8]  # constant consequents matching target
    l4 = ANFISForwardPass.layer4_consequents(X, w_bar, consequents)
    y_hat = ANFISForwardPass.layer5_output(l4)
    assert y_hat.shape == (4,)
    print(f"[PASS] 5-Layer Forward Pass passed. Initial outputs: {y_hat.round(4)}")


def test_toy_hybrid_learning():
    print("\n--- 3. Testing ANFIS Hybrid Learning on Section 15 Toy Dataset ---")
    X_toy = np.array([
        [1.0, 1.0],
        [1.0, 2.0],
        [2.0, 1.0],
        [2.0, 2.0],
    ])
    y_toy = np.array([0.2, 0.4, 0.5, 0.8])

    anfis = ANFIS(
        n_mfs_per_input=2,
        learning_rate=0.05,
        max_epochs=30,
        l2_reg=1e-5,
        random_state=42
    )

    anfis.fit(X_toy, y_toy, verbose=True)

    initial_mse = anfis.training_history[0]
    final_mse = anfis.training_history[-1]
    print(f"Initial MSE: {initial_mse:.6f} -> Final MSE: {final_mse:.6f}")
    assert final_mse <= initial_mse, f"Training MSE did not decrease: {initial_mse} -> {final_mse}"

    preds = anfis.predict_score(X_toy)
    print(f"Targets:     {y_toy}")
    print(f"Predictions: {preds.round(4)}")
    assert np.allclose(preds, y_toy, atol=0.05), f"Predictions not close to targets: {preds} vs {y_toy}"
    print("[PASS] Toy hybrid learning successfully converged with near-zero error!")


def test_model_save_and_load():
    print("\n--- 4. Testing Model Persistence (Save & Load) ---")
    X_toy = np.array([[1.0, 1.0], [2.0, 2.0]])
    y_toy = np.array([0.2, 0.8])

    model = ANFIS(n_mfs_per_input=2, max_epochs=10).fit(X_toy, y_toy)
    preds_before = model.predict_score(X_toy)

    save_path = "tests/toy_anfis_model.json"
    model.save_model(save_path)
    assert os.path.exists(save_path), "Model file was not created"

    loaded_model = ANFIS.load_model(save_path)
    preds_after = loaded_model.predict_score(X_toy)

    assert np.allclose(preds_before, preds_after), "Loaded model predictions differ from original"
    os.remove(save_path)
    print("[PASS] Model persistence test passed successfully!")


if __name__ == "__main__":
    test_gaussian_membership()
    test_rule_base_and_forward_pass()
    test_toy_hybrid_learning()
    test_model_save_and_load()
    print("\n==========================================")
    print("ALL ANFIS SYSTEM UNIT TESTS PASSED (100%)")
    print("==========================================\n")
