"""
Adaptive Neuro-Fuzzy Inference System (ANFIS)
Implementation following:
    Jyh-Shing Roger Jang (1993).
    "ANFIS: Adaptive-Network-Based Fuzzy Inference System."
    IEEE Transactions on Systems, Man, and Cybernetics, 23(3), 665-685.

Architecture:
    Layer 1: Fuzzification using Gaussian Membership Functions (Premise parameters: c, sigma)
    Layer 2: Rule Firing Strengths using Product T-norm (AND operator)
    Layer 3: Firing Strength Normalization
    Layer 4: First-Order Sugeno Consequent Functions (Consequent parameters: p_1..p_D, r)
    Layer 5: Overall Summation Output (optionally Platt-calibrated to probability in [0, 1])

Learning:
    Hybrid Learning Algorithm:
      - Forward Pass: Class-weighted Regularized Least-Squares Estimation (LSE)
      - Backward Pass: Adam optimization of Premise Parameters (c, sigma)
        with optional early stopping on an internal validation split.
"""

from __future__ import annotations

import itertools
import json
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedShuffleSplit


class GaussianMembershipFunction:
    """
    Gaussian Membership Function for ANFIS Layer 1 (Fuzzification).

    Mathematical Formula:
        mu(x) = exp( - (x - c)^2 / (2 * sigma^2) )
    """

    def __init__(self, center: float, sigma: float):
        if sigma <= 0:
            raise ValueError(f"sigma must be positive, got {sigma}")
        self.center = float(center)
        self.sigma = float(sigma)

    def compute(self, x: np.ndarray | float) -> np.ndarray:
        x_arr = np.asarray(x, dtype=float)
        safe_sigma = max(self.sigma, 1e-8)
        exponent = -((x_arr - self.center) ** 2) / (2.0 * (safe_sigma ** 2))
        return np.exp(exponent)

    def gradient_center(self, x: np.ndarray | float) -> np.ndarray:
        x_arr = np.asarray(x, dtype=float)
        mu = self.compute(x_arr)
        safe_sigma = max(self.sigma, 1e-8)
        return mu * (x_arr - self.center) / (safe_sigma ** 2)

    def gradient_sigma(self, x: np.ndarray | float) -> np.ndarray:
        x_arr = np.asarray(x, dtype=float)
        mu = self.compute(x_arr)
        safe_sigma = max(self.sigma, 1e-8)
        return mu * ((x_arr - self.center) ** 2) / (safe_sigma ** 3)

    def update_parameters(self, delta_c: float, delta_sigma: float, min_sigma: float = 1e-4):
        self.center += float(delta_c)
        self.sigma = max(float(self.sigma + delta_sigma), min_sigma)

    def to_dict(self):
        return {"center": self.center, "sigma": self.sigma}

    @classmethod
    def from_dict(cls, data):
        return cls(center=data["center"], sigma=data["sigma"])

    def __repr__(self):
        return f"GaussianMF(c={self.center:.4f}, s={self.sigma:.4f})"


class RuleBase:
    """
    Manages the fuzzy rule combinations for multi-input ANFIS.
    """

    def __init__(self, mfs_per_input: list[int]):
        self.mfs_per_input = list(mfs_per_input)
        self.n_inputs = len(self.mfs_per_input)
        ranges = [range(n) for n in self.mfs_per_input]
        self.rules = list(itertools.product(*ranges))
        self.n_rules = len(self.rules)

    def get_rule_mf_index(self, rule_idx: int, input_idx: int) -> int:
        return self.rules[rule_idx][input_idx]


class ANFISForwardPass:
    """Executes the 5 layers of the ANFIS architecture."""

    @staticmethod
    def layer1_fuzzification(X: np.ndarray, mfs: list[list[GaussianMembershipFunction]]) -> list[np.ndarray]:
        N, D = X.shape
        layer1_outputs = []
        for d in range(D):
            x_d = X[:, d]
            mu_d = np.column_stack([mf.compute(x_d) for mf in mfs[d]])
            layer1_outputs.append(mu_d)
        return layer1_outputs

    @staticmethod
    def layer2_firing_strength(layer1_outputs: list[np.ndarray], rule_base: RuleBase) -> np.ndarray:
        N = layer1_outputs[0].shape[0]
        R = rule_base.n_rules
        w = np.ones((N, R), dtype=float)
        for r in range(R):
            rule_tuple = rule_base.rules[r]
            for d, mf_idx in enumerate(rule_tuple):
                w[:, r] *= layer1_outputs[d][:, mf_idx]
        return w

    @staticmethod
    def layer3_normalization(w: np.ndarray, eps: float = 1e-12) -> tuple[np.ndarray, np.ndarray]:
        sum_w = np.sum(w, axis=1, keepdims=True)
        safe_sum_w = np.where(sum_w > eps, sum_w, eps)
        w_bar = w / safe_sum_w
        return w_bar, safe_sum_w

    @staticmethod
    def layer4_consequents(X: np.ndarray, w_bar: np.ndarray, consequent_params: np.ndarray) -> np.ndarray:
        N, D = X.shape
        X_aug = np.column_stack([X, np.ones(N)])
        f = X_aug @ consequent_params.T
        return w_bar * f

    @staticmethod
    def layer5_output(layer4_output: np.ndarray) -> np.ndarray:
        return np.sum(layer4_output, axis=1)


class LeastSquaresSolver:
    """
    Estimates first-order Sugeno consequent parameters using
    Class-Weighted Regularized Least Squares Estimation (LSE).
    """

    @staticmethod
    def build_design_matrix(X: np.ndarray, w_bar: np.ndarray) -> np.ndarray:
        N, D = X.shape
        R = w_bar.shape[1]
        cols_per_rule = D + 1
        A = np.zeros((N, R * cols_per_rule), dtype=float)
        for r in range(R):
            w_r = w_bar[:, r:r + 1]
            start_col = r * cols_per_rule
            A[:, start_col:start_col + D] = w_r * X
            A[:, start_col + D] = w_r[:, 0]
        return A

    @staticmethod
    def solve(
        X: np.ndarray,
        w_bar: np.ndarray,
        y: np.ndarray,
        l2_reg: float = 1e-5,
        sample_weight: np.ndarray | None = None,
    ) -> np.ndarray:
        N, D = X.shape
        R = w_bar.shape[1]
        cols_per_rule = D + 1
        total_params = R * cols_per_rule

        A = LeastSquaresSolver.build_design_matrix(X, w_bar)
        y_vec = np.asarray(y, dtype=float).flatten()

        if sample_weight is not None:
            sqrt_w = np.sqrt(np.asarray(sample_weight, dtype=float).flatten())
            A = A * sqrt_w[:, np.newaxis]
            y_vec = y_vec * sqrt_w

        AtA = A.T @ A
        if l2_reg > 0:
            AtA += l2_reg * np.eye(total_params)
        Aty = A.T @ y_vec

        try:
            theta = np.linalg.solve(AtA, Aty)
        except np.linalg.LinAlgError:
            theta, _, _, _ = np.linalg.lstsq(A, y_vec, rcond=1e-5)

        return theta.reshape(R, cols_per_rule)


class ANFISBackwardPass:
    """
    Computes analytical gradients of (weighted) Mean Squared Error
    with respect to premise parameters (centers and sigmas).
    """

    @staticmethod
    def compute_premise_gradients(
        X: np.ndarray,
        y: np.ndarray,
        mfs: list[list[GaussianMembershipFunction]],
        rule_base: RuleBase,
        layer1_outputs: list[np.ndarray],
        w: np.ndarray,
        w_bar: np.ndarray,
        safe_sum_w: np.ndarray,
        consequent_params: np.ndarray,
        sample_weight: np.ndarray | None = None,
    ) -> tuple[list[list[float]], list[list[float]]]:
        N, D = X.shape
        R = rule_base.n_rules

        X_aug = np.column_stack([X, np.ones(N)])
        f = X_aug @ consequent_params.T
        y_hat = np.sum(w_bar * f, axis=1)

        if sample_weight is not None:
            sw = np.asarray(sample_weight, dtype=float).flatten()
            error = sw * (y_hat - y) / float(np.sum(sw))
        else:
            error = (y_hat - y) / float(N)

        dE_dw = (error[:, np.newaxis] / safe_sum_w) * (f - y_hat[:, np.newaxis])

        grad_c = [[0.0 for _ in mfs[d]] for d in range(D)]
        grad_sigma = [[0.0 for _ in mfs[d]] for d in range(D)]

        for d in range(D):
            x_d = X[:, d]
            for m_idx, mf in enumerate(mfs[d]):
                matching_rules = [r for r in range(R) if rule_base.rules[r][d] == m_idx]
                if not matching_rules:
                    continue

                mu_dm = layer1_outputs[d][:, m_idx]
                safe_mu = np.where(mu_dm > 1e-12, mu_dm, 1e-12)

                dE_dmu = np.zeros(N)
                for r in matching_rules:
                    dE_dmu += dE_dw[:, r] * (w[:, r] / safe_mu)

                dmu_dc = mf.gradient_center(x_d)
                dmu_dsigma = mf.gradient_sigma(x_d)

                grad_c[d][m_idx] = float(np.sum(dE_dmu * dmu_dc))
                grad_sigma[d][m_idx] = float(np.sum(dE_dmu * dmu_dsigma))

        return grad_c, grad_sigma


class ANFIS:
    """
    Five-Layer First-Order Sugeno Adaptive Neuro-Fuzzy Inference System.

    Features:
        - Scikit-learn style interface: fit(), predict_score(), predict(), predict_proba(), evaluate()
        - Quantile-based MF initialization
        - Class-weighted regularized LSE for consequents
        - Adam optimizer + early stopping for premise parameters
        - Optional Platt scaling calibration so scores are probabilities in [0, 1]
        - Human-readable linguistic rule extraction
        - JSON persistence (save_model, load_model)
    """

    def __init__(
        self,
        n_mfs_per_input: list[int] | int = 2,
        learning_rate: float = 0.02,
        max_epochs: int = 50,
        l2_reg: float = 1e-3,
        threshold: float = 0.5,
        bad_weight: float | str = 1.0,
        early_stopping: bool = True,
        patience: int = 8,
        val_fraction: float = 0.15,
        init_mode: str = "quantile",
        random_state: int | None = 42,
    ):
        self.n_mfs_per_input = n_mfs_per_input
        self.learning_rate = learning_rate
        self.max_epochs = max_epochs
        self.l2_reg = l2_reg
        self.threshold = threshold
        self.bad_weight = bad_weight
        self.early_stopping = early_stopping
        self.patience = patience
        self.val_fraction = val_fraction
        self.init_mode = init_mode
        self.random_state = random_state

        self.mfs: list[list[GaussianMembershipFunction]] = []
        self.rule_base: RuleBase | None = None
        self.consequent_params: np.ndarray | None = None
        self.fitted_: bool = False
        self.training_history: list[float] = []
        self.val_history: list[float] = []

        # Platt calibration parameters: P(y=1 | raw) = sigmoid(coef * raw + intercept)
        self.platt_fitted_: bool = False
        self.platt_coef_: float = 1.0
        self.platt_intercept_: float = 0.0

    def _compute_sample_weights(self, y: np.ndarray) -> np.ndarray | None:
        if self.bad_weight == 1.0 or self.bad_weight is None:
            return None
        y_int = np.asarray(y, dtype=int)
        if self.bad_weight == "balanced":
            n_good = max(int(np.sum(y_int == 1)), 1)
            n_bad = max(int(np.sum(y_int == 0)), 1)
            w_bad = n_good / float(n_bad)
        else:
            w_bad = float(self.bad_weight)
        return np.where(y_int == 0, w_bad, 1.0)

    def _init_membership_functions(self, X: np.ndarray):
        N, D = X.shape
        if isinstance(self.n_mfs_per_input, int):
            mfs_counts = [self.n_mfs_per_input] * D
        else:
            mfs_counts = list(self.n_mfs_per_input)
            if len(mfs_counts) != D:
                raise ValueError(f"mfs_per_input length ({len(mfs_counts)}) != number of features ({D})")

        self.rule_base = RuleBase(mfs_counts)
        self.mfs = []

        for d in range(D):
            col = X[:, d]
            x_min = float(np.min(col))
            x_max = float(np.max(col))
            count = mfs_counts[d]

            if x_min == x_max:
                centers = [x_min for _ in range(count)]
                sigma = 1.0
            elif count == 1:
                centers = [float(np.median(col)) if self.init_mode == "quantile" else (x_min + x_max) / 2.0]
                sigma = max(float(np.std(col)) * 1.5, (x_max - x_min) / 2.0, 0.25)
            else:
                if self.init_mode == "quantile" and N >= 10:
                    if count == 2:
                        qs = [25.0, 75.0]
                    else:
                        qs = np.linspace(15.0, 85.0, count)
                    centers = np.percentile(col, qs).tolist()
                    # Deduplicate identical quantile centers if distribution is discrete
                    if len(set(round(c, 6) for c in centers)) < count:
                        centers = np.linspace(x_min, x_max, count).tolist()
                else:
                    centers = np.linspace(x_min, x_max, count).tolist()

                span = max(centers[-1] - centers[0], x_max - x_min, 1e-4)
                step = span / (count - 1)
                sigma = step / (2.0 * np.sqrt(2.0 * np.log(2.0)))
                sigma = max(sigma, 0.15)

            feature_mfs = [GaussianMembershipFunction(center=c, sigma=sigma) for c in centers]
            self.mfs.append(feature_mfs)

    def _forward(self, X: np.ndarray) -> tuple[list[np.ndarray], np.ndarray, np.ndarray, np.ndarray]:
        layer1_out = ANFISForwardPass.layer1_fuzzification(X, self.mfs)
        w = ANFISForwardPass.layer2_firing_strength(layer1_out, self.rule_base)
        w_bar, safe_sum_w = ANFISForwardPass.layer3_normalization(w)
        return layer1_out, w, w_bar, safe_sum_w

    def _raw_predict(self, X: np.ndarray) -> np.ndarray:
        X_arr = np.asarray(X, dtype=float)
        _, _, w_bar, _ = self._forward(X_arr)
        layer4_out = ANFISForwardPass.layer4_consequents(X_arr, w_bar, self.consequent_params)
        return ANFISForwardPass.layer5_output(layer4_out)

    def _snapshot_state(self):
        return (
            [[(mf.center, mf.sigma) for mf in feat_mfs] for feat_mfs in self.mfs],
            self.consequent_params.copy() if self.consequent_params is not None else None,
        )

    def _restore_state(self, state):
        mf_params, consq = state
        for d, feat_params in enumerate(mf_params):
            for m_idx, (c, s) in enumerate(feat_params):
                self.mfs[d][m_idx].center = float(c)
                self.mfs[d][m_idx].sigma = float(s)
        self.consequent_params = consq.copy() if consq is not None else None

    def fit(self, X: np.ndarray, y: np.ndarray, verbose: bool = False) -> "ANFIS":
        """
        Train ANFIS using hybrid learning (Class-weighted LSE + Adam for premises).
        """
        X_arr = np.asarray(X, dtype=float)
        y_arr = np.asarray(y, dtype=float).flatten()
        N, D = X_arr.shape

        if self.random_state is not None:
            np.random.seed(self.random_state)

        # Reset calibration
        self.platt_fitted_ = False
        self.platt_coef_ = 1.0
        self.platt_intercept_ = 0.0

        # Optional internal train/val split for early stopping
        is_binary = set(np.unique(y_arr)).issubset({0.0, 1.0})
        use_es = self.early_stopping and N >= 30 and is_binary and len(np.unique(y_arr)) == 2
        if use_es:
            sss = StratifiedShuffleSplit(
                n_splits=1, test_size=self.val_fraction, random_state=self.random_state
            )
            tr_idx, val_idx = next(sss.split(X_arr, y_arr.astype(int)))
            X_tr, y_tr = X_arr[tr_idx], y_arr[tr_idx]
            X_val, y_val = X_arr[val_idx], y_arr[val_idx]
        else:
            X_tr, y_tr = X_arr, y_arr
            X_val, y_val = None, None

        sw_tr = self._compute_sample_weights(y_tr) if is_binary else None
        sw_val = self._compute_sample_weights(y_val) if (use_es and is_binary) else None

        self._init_membership_functions(X_tr)
        self.training_history = []
        self.val_history = []

        # Adam state for premise parameters
        m_c = [[0.0 for _ in self.mfs[d]] for d in range(D)]
        v_c = [[0.0 for _ in self.mfs[d]] for d in range(D)]
        m_s = [[0.0 for _ in self.mfs[d]] for d in range(D)]
        v_s = [[0.0 for _ in self.mfs[d]] for d in range(D)]
        beta1, beta2, eps = 0.9, 0.999, 1e-8

        best_val_loss = float("inf")
        best_state = None
        no_improve = 0

        for epoch in range(self.max_epochs):
            # 1. Forward Pass + Class-weighted LSE on X_tr
            layer1_out, w, w_bar, safe_sum_w = self._forward(X_tr)
            self.consequent_params = LeastSquaresSolver.solve(
                X_tr, w_bar, y_tr, l2_reg=self.l2_reg, sample_weight=sw_tr
            )

            # 2. Training MSE (weighted if sw_tr)
            layer4_out = ANFISForwardPass.layer4_consequents(X_tr, w_bar, self.consequent_params)
            y_pred_tr = ANFISForwardPass.layer5_output(layer4_out)
            if sw_tr is not None:
                tr_mse = float(np.sum(sw_tr * ((y_pred_tr - y_tr) ** 2)) / np.sum(sw_tr))
            else:
                tr_mse = float(np.mean((y_pred_tr - y_tr) ** 2))
            self.training_history.append(tr_mse)

            # 3. Validation check for early stopping
            if use_es:
                y_pred_val = self._raw_predict(X_val)
                if sw_val is not None:
                    val_mse = float(np.sum(sw_val * ((y_pred_val - y_val) ** 2)) / np.sum(sw_val))
                else:
                    val_mse = float(np.mean((y_pred_val - y_val) ** 2))
                self.val_history.append(val_mse)

                if val_mse < best_val_loss - 1e-5:
                    best_val_loss = val_mse
                    best_state = self._snapshot_state()
                    no_improve = 0
                else:
                    no_improve += 1
                    if no_improve >= self.patience:
                        break

            if verbose and (epoch % max(1, self.max_epochs // 5) == 0 or epoch == self.max_epochs - 1):
                v_str = f" | Val MSE: {self.val_history[-1]:.6f}" if use_es else ""
                print(f"Epoch {epoch+1:3d}/{self.max_epochs} | Train MSE: {tr_mse:.6f}{v_str}")

            if epoch == self.max_epochs - 1 or tr_mse < 1e-10:
                break

            # 4. Backward Pass with Adam update on premises
            grad_c, grad_sigma = ANFISBackwardPass.compute_premise_gradients(
                X_tr, y_tr, self.mfs, self.rule_base,
                layer1_out, w, w_bar, safe_sum_w, self.consequent_params,
                sample_weight=sw_tr,
            )

            t_step = epoch + 1
            for d in range(D):
                for m_idx, mf in enumerate(self.mfs[d]):
                    gc = float(np.clip(grad_c[d][m_idx], -5.0, 5.0))
                    gs = float(np.clip(grad_sigma[d][m_idx], -5.0, 5.0))

                    m_c[d][m_idx] = beta1 * m_c[d][m_idx] + (1.0 - beta1) * gc
                    v_c[d][m_idx] = beta2 * v_c[d][m_idx] + (1.0 - beta2) * (gc ** 2)
                    m_c_hat = m_c[d][m_idx] / (1.0 - beta1 ** t_step)
                    v_c_hat = v_c[d][m_idx] / (1.0 - beta2 ** t_step)
                    delta_c = -self.learning_rate * m_c_hat / (np.sqrt(v_c_hat) + eps)

                    m_s[d][m_idx] = beta1 * m_s[d][m_idx] + (1.0 - beta1) * gs
                    v_s[d][m_idx] = beta2 * v_s[d][m_idx] + (1.0 - beta2) * (gs ** 2)
                    m_s_hat = m_s[d][m_idx] / (1.0 - beta1 ** t_step)
                    v_s_hat = v_s[d][m_idx] / (1.0 - beta2 ** t_step)
                    delta_s = -self.learning_rate * m_s_hat / (np.sqrt(v_s_hat) + eps)

                    mf.update_parameters(delta_c=delta_c, delta_sigma=delta_s, min_sigma=0.05)

        if use_es and best_state is not None:
            self._restore_state(best_state)

        # Final LSE on full X_arr with learned premises so all training rows inform consequents
        if use_es:
            sw_full = self._compute_sample_weights(y_arr) if is_binary else None
            _, _, w_bar_full, _ = self._forward(X_arr)
            self.consequent_params = LeastSquaresSolver.solve(
                X_arr, w_bar_full, y_arr, l2_reg=self.l2_reg, sample_weight=sw_full
            )

        self.fitted_ = True
        return self

    def fit_platt(self, raw_scores: np.ndarray, y: np.ndarray) -> "ANFIS":
        """
        Fit a 1D logistic regression (Platt scaling) on out-of-fold raw scores
        so predict_score() outputs a calibrated probability in (0, 1).
        """
        s = np.asarray(raw_scores, dtype=float).reshape(-1, 1)
        y_int = np.asarray(y, dtype=int).flatten()
        lr = LogisticRegression(C=1.0, solver="lbfgs")
        lr.fit(s, y_int)
        self.platt_coef_ = float(lr.coef_[0, 0])
        self.platt_intercept_ = float(lr.intercept_[0])
        self.platt_fitted_ = True
        return self

    def predict_raw(self, X: np.ndarray) -> np.ndarray:
        """Return uncalibrated Layer 5 Sugeno output."""
        if not self.fitted_:
            raise ValueError("Model is not fitted yet. Call fit() first.")
        return self._raw_predict(X)

    def predict_score(self, X: np.ndarray) -> np.ndarray:
        """
        Return calibrated Good-class probability in (0, 1) if Platt-calibrated,
        otherwise raw Layer 5 output.
        """
        raw = self.predict_raw(X)
        if not self.platt_fitted_:
            return raw
        z = np.clip(self.platt_coef_ * raw + self.platt_intercept_, -30.0, 30.0)
        return 1.0 / (1.0 + np.exp(-z))

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        scores = self.predict_score(X)
        good_prob = np.clip(scores, 0.0, 1.0)
        bad_prob = 1.0 - good_prob
        return np.column_stack([bad_prob, good_prob])

    def predict(self, X: np.ndarray, threshold: float | None = None) -> np.ndarray:
        thresh = self.threshold if threshold is None else threshold
        scores = self.predict_score(X)
        return (scores >= thresh).astype(int)

    def evaluate(self, X: np.ndarray, y: np.ndarray, threshold: float | None = None) -> dict:
        from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix

        y_true = np.asarray(y, dtype=int).flatten()
        y_pred = self.predict(X, threshold=threshold)

        acc = float(accuracy_score(y_true, y_pred))
        prec = float(precision_score(y_true, y_pred, zero_division=0))
        rec = float(recall_score(y_true, y_pred, zero_division=0))
        f1 = float(f1_score(y_true, y_pred, zero_division=0))
        bad_recall = float(recall_score(y_true, y_pred, pos_label=0, zero_division=0))
        cm = confusion_matrix(y_true, y_pred).tolist()

        return {
            "accuracy": acc,
            "precision": prec,
            "recall": rec,
            "f1": f1,
            "bad_recall": bad_recall,
            "balanced_accuracy": 0.5 * (rec + bad_recall),
            "confusion_matrix": cm,
        }

    def get_mf_labels(self) -> list[dict[int, str]]:
        """Assign linguistic labels (Low / Medium / High / Any) sorted by MF center."""
        labels = []
        for feat_mfs in self.mfs:
            n = len(feat_mfs)
            order = np.argsort([mf.center for mf in feat_mfs])
            if n == 1:
                names = ["Any"]
            elif n == 2:
                names = ["Low", "High"]
            elif n == 3:
                names = ["Low", "Medium", "High"]
            else:
                names = [f"Level_{i+1}" for i in range(n)]
            labels.append({int(idx): names[rank] for rank, idx in enumerate(order)})
        return labels

    def get_top_rules(
        self,
        X: np.ndarray,
        feature_names: list[str] | None = None,
        top_k: int = 5,
    ) -> list[dict]:
        """
        Return the top_k rules with highest average firing strength on X,
        formatted with linguistic labels and consequent bias.
        """
        if not self.fitted_:
            raise ValueError("Model is not fitted yet.")
        X_arr = np.asarray(X, dtype=float)
        if X_arr.ndim == 1:
            X_arr = X_arr.reshape(1, -1)
        D = X_arr.shape[1]
        if feature_names is None:
            feature_names = [f"x{d+1}" for d in range(D)]

        _, _, w_bar, _ = self._forward(X_arr)
        mean_strength = np.mean(w_bar, axis=0)
        labels = self.get_mf_labels()

        top_indices = np.argsort(mean_strength)[::-1][:top_k]
        rules_out = []
        for r in top_indices:
            parts = []
            for d, mf_idx in enumerate(self.rule_base.rules[r]):
                lbl = labels[d][mf_idx]
                if lbl != "Any":
                    parts.append(f"{feature_names[d]} is {lbl}")
            if not parts:
                parts = ["All inputs"]
            rules_out.append({
                "rule_id": int(r + 1),
                "antecedent": " AND ".join(parts),
                "firing_strength": float(mean_strength[r]),
                "consequent_bias": float(self.consequent_params[r, -1]),
            })
        return rules_out

    def format_rules(
        self,
        X: np.ndarray,
        feature_names: list[str] | None = None,
        top_k: int = 5,
    ) -> str:
        """Return a printable string of the top fuzzy rules."""
        rules = self.get_top_rules(X, feature_names=feature_names, top_k=top_k)
        lines = []
        for r in rules:
            lines.append(
                f"Rule {r['rule_id']:2d} (strength={r['firing_strength']:.3f}, "
                f"bias={r['consequent_bias']:+.3f}): IF {r['antecedent']}"
            )
        return "\n".join(lines)

    def save_model(self, file_path: str):
        data = {
            "n_mfs_per_input": self.n_mfs_per_input,
            "learning_rate": self.learning_rate,
            "max_epochs": self.max_epochs,
            "l2_reg": self.l2_reg,
            "threshold": self.threshold,
            "bad_weight": self.bad_weight,
            "early_stopping": self.early_stopping,
            "patience": self.patience,
            "val_fraction": self.val_fraction,
            "init_mode": self.init_mode,
            "mfs": [[mf.to_dict() for mf in feat_mfs] for feat_mfs in self.mfs],
            "consequent_params": self.consequent_params.tolist() if self.consequent_params is not None else None,
            "training_history": self.training_history,
            "val_history": self.val_history,
            "platt_fitted_": self.platt_fitted_,
            "platt_coef_": self.platt_coef_,
            "platt_intercept_": self.platt_intercept_,
            "fitted_": self.fitted_,
        }
        with open(file_path, "w", encoding="utf-8") as f:
            json.dump(data, f, indent=2)

    @classmethod
    def load_model(cls, file_path: str) -> "ANFIS":
        with open(file_path, "r", encoding="utf-8") as f:
            data = json.load(f)

        model = cls(
            n_mfs_per_input=data["n_mfs_per_input"],
            learning_rate=data["learning_rate"],
            max_epochs=data["max_epochs"],
            l2_reg=data["l2_reg"],
            threshold=data["threshold"],
            bad_weight=data.get("bad_weight", 1.0),
            early_stopping=data.get("early_stopping", True),
            patience=data.get("patience", 8),
            val_fraction=data.get("val_fraction", 0.15),
            init_mode=data.get("init_mode", "quantile"),
        )
        model.mfs = [
            [GaussianMembershipFunction.from_dict(d) for d in feat_mfs]
            for feat_mfs in data["mfs"]
        ]
        mfs_counts = [len(feat_mfs) for feat_mfs in model.mfs]
        model.rule_base = RuleBase(mfs_counts)
        model.consequent_params = np.array(data["consequent_params"])
        model.training_history = data.get("training_history", [])
        model.val_history = data.get("val_history", [])
        model.platt_fitted_ = data.get("platt_fitted_", False)
        model.platt_coef_ = float(data.get("platt_coef_", 1.0))
        model.platt_intercept_ = float(data.get("platt_intercept_", 0.0))
        model.fitted_ = data["fitted_"]
        return model
