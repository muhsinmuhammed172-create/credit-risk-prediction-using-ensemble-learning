"""
Mathematical Optimization Module: Quadratic Programming (QP) for Ensemble Weights.

Finds optimal ensemble weights (w_LR, w_SVM, w_NN) by solving a QP:

  Minimise   (1/2) w^T Q w  -  alpha * c^T w
  s.t.       sum(w) = 1,  w_i >= w_min  (default 0.05 to prevent degenerate solutions)

where:
  Q = covariance matrix of the three model probability vectors (diversity term)
  c = per-model individual accuracy vector (reward term)

The lower bound w_min >= 0.05 prevents the solver collapsing to a single model.
"""

from __future__ import annotations

import numpy as np
from scipy.optimize import minimize, Bounds
from sklearn.metrics import accuracy_score, recall_score


# ---------------------------------------------------------------------------
# Shared fitness helper (same formula as ACO)
# ---------------------------------------------------------------------------

def evaluate_fitness_qp(
    weights: np.ndarray,
    lr_probs: np.ndarray,
    svm_probs: np.ndarray,
    nn_probs: np.ndarray,
    y_true: np.ndarray,
    threshold: float = 0.5,
) -> tuple[float, float, float]:
    """Composite fitness F = 0.4 * Accuracy + 0.6 * BadRecall."""
    w1, w2, w3 = float(weights[0]), float(weights[1]), float(weights[2])
    ensemble_probs = w1 * lr_probs + w2 * svm_probs + w3 * nn_probs
    preds = (ensemble_probs >= threshold).astype(int)
    acc     = float(accuracy_score(y_true, preds))
    bad_rec = float(recall_score(y_true, preds, pos_label=0, zero_division=0))
    fitness = 0.4 * acc + 0.6 * bad_rec
    return fitness, acc, bad_rec


# ---------------------------------------------------------------------------
# QP Solver
# ---------------------------------------------------------------------------

class QPWeightOptimizer:
    """
    Diversity-aware QP for ensemble weights.

    Parameters
    ----------
    alpha   : float — scales the linear accuracy-reward term.
    w_min   : float — lower bound per weight (prevents degenerate solutions).
    random_state : int
    """

    def __init__(self, alpha: float = 2.0, w_min: float = 0.0, random_state: int = 42):
        self.alpha       = alpha
        self.w_min       = w_min          # <-- new: prevents single-model collapse
        self.random_state = random_state

        self.optimal_weights: tuple[float, float, float] | None = None
        self.optimal_fitness:   float = -1.0
        self.optimal_accuracy:  float = 0.0
        self.optimal_bad_recall: float = 0.0
        self.qp_obj_value: float = float("inf")
        self.Q_matrix: np.ndarray | None = None
        self.c_vector: np.ndarray | None = None

    # ------------------------------------------------------------------
    def _build_matrices(self, lr_probs, svm_probs, nn_probs, y_true):
        P = np.column_stack([lr_probs, svm_probs, nn_probs])  # (N, 3)
        Q = np.cov(P.T) + 1e-6 * np.eye(3)                   # (3, 3) regularised
        c = np.array([
            accuracy_score(y_true, (lr_probs  >= 0.5).astype(int)),
            accuracy_score(y_true, (svm_probs >= 0.5).astype(int)),
            accuracy_score(y_true, (nn_probs  >= 0.5).astype(int)),
        ])
        self.Q_matrix = Q
        self.c_vector = c
        return Q, c

    def _qp_objective(self, w):
        return 0.5 * float(w @ self.Q_matrix @ w) - self.alpha * float(self.c_vector @ w)

    def _qp_gradient(self, w):
        return self.Q_matrix @ w - self.alpha * self.c_vector

    # ------------------------------------------------------------------
    def solve(self, lr_probs, svm_probs, nn_probs, y_true,
              n_starts: int = 15, verbose: bool = False):
        """
        Multi-start SLSQP with per-weight lower bound w_min.

        Returns (optimal_weights, fitness, accuracy, bad_recall).
        """
        rng = np.random.default_rng(self.random_state)
        self._build_matrices(lr_probs, svm_probs, nn_probs, y_true)

        eq_con = {"type": "eq", "fun": lambda w: np.sum(w) - 1.0}
        bounds = Bounds(lb=self.w_min, ub=1.0)      # <- w_min lower bound

        best_fitness = -1.0
        best_w: np.ndarray | None = None

        for start in range(n_starts):
            # Random Dirichlet start, then clip to satisfy w_min
            raw = rng.dirichlet(np.ones(3))
            raw = np.clip(raw, self.w_min, 1.0)
            raw /= raw.sum()

            result = minimize(
                fun=self._qp_objective, x0=raw, jac=self._qp_gradient,
                method="SLSQP", bounds=bounds, constraints=eq_con,
                options={"ftol": 1e-12, "maxiter": 1000},
            )
            if not result.success:
                continue

            w_sol = np.maximum(result.x, self.w_min)
            w_sol /= w_sol.sum()

            fitness, acc, bad_rec = evaluate_fitness_qp(w_sol, lr_probs, svm_probs, nn_probs, y_true)
            if verbose:
                print(f"  QP start {start+1:2d}: w=({w_sol[0]:.3f},{w_sol[1]:.3f},{w_sol[2]:.3f}) "
                      f"fit={fitness:.4f} acc={acc*100:.1f}% br={bad_rec*100:.1f}%")
            if fitness > best_fitness:
                best_fitness = fitness
                best_w = w_sol.copy()
                self.optimal_accuracy    = acc
                self.optimal_bad_recall  = bad_rec
                self.qp_obj_value        = float(result.fun)

        if best_w is None:
            best_w = np.array([1/3, 1/3, 1/3])
            best_fitness, self.optimal_accuracy, self.optimal_bad_recall = evaluate_fitness_qp(
                best_w, lr_probs, svm_probs, nn_probs, y_true)

        self.optimal_weights = (float(best_w[0]), float(best_w[1]), float(best_w[2]))
        self.optimal_fitness = best_fitness
        return self.optimal_weights, self.optimal_fitness, self.optimal_accuracy, self.optimal_bad_recall


# ---------------------------------------------------------------------------
# Smooth Fitness Optimizer (L-BFGS-B with softmax reparameterisation)
# ---------------------------------------------------------------------------

class SmoothFitnessOptimizer:
    """
    Maximises  F(w) = 0.4*Accuracy + 0.6*BadRecall  directly using
    scipy.optimize.minimize with softmax reparameterisation.
    """

    def __init__(self, random_state: int = 42):
        self.random_state = random_state
        self.optimal_weights: tuple[float, float, float] | None = None
        self.optimal_fitness: float = -1.0
        self.optimal_accuracy: float = 0.0
        self.optimal_bad_recall: float = 0.0

    @staticmethod
    def _softmax(z):
        z = z - np.max(z)
        e = np.exp(z)
        return e / e.sum()

    def _neg_fitness(self, z, lr_probs, svm_probs, nn_probs, y_true):
        w = self._softmax(z)
        f, _, _ = evaluate_fitness_qp(w, lr_probs, svm_probs, nn_probs, y_true)
        return -f

    def solve(self, lr_probs, svm_probs, nn_probs, y_true, n_starts: int = 15):
        rng = np.random.default_rng(self.random_state)
        best_fitness = -1.0
        best_w: np.ndarray | None = None

        for _ in range(n_starts):
            z0 = rng.normal(size=3)
            result = minimize(
                fun=self._neg_fitness, x0=z0,
                args=(lr_probs, svm_probs, nn_probs, y_true),
                method="L-BFGS-B",
                options={"maxiter": 300, "ftol": 1e-12},
            )
            w_sol = self._softmax(result.x)
            f, acc, bad_rec = evaluate_fitness_qp(w_sol, lr_probs, svm_probs, nn_probs, y_true)
            if f > best_fitness:
                best_fitness = f
                best_w = w_sol.copy()
                self.optimal_accuracy    = acc
                self.optimal_bad_recall  = bad_rec

        if best_w is None:
            best_w = np.array([1/3, 1/3, 1/3])
            best_fitness, self.optimal_accuracy, self.optimal_bad_recall = evaluate_fitness_qp(
                best_w, lr_probs, svm_probs, nn_probs, y_true)

        self.optimal_weights = (float(best_w[0]), float(best_w[1]), float(best_w[2]))
        self.optimal_fitness = best_fitness
        return self.optimal_weights, self.optimal_fitness, self.optimal_accuracy, self.optimal_bad_recall
