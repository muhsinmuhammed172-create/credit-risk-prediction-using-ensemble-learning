"""
Swarm Intelligence Module: Ant Colony Optimization (ACO) for Ensemble Weights.

Optimizes weights (w_LR, w_SVM, w_NN) for the soft voting ensemble.
Constraint: w_LR + w_SVM + w_NN = 1.0, w_i >= 0.

Fitness Function:
    Score = 0.4 * Accuracy + 0.6 * Bad Recall
Bad-class recall is weighted higher (60%) to penalize false approvals of risky borrowers.

Contains two implementations for academic transparency:
1. ClassicalACOOptimizer:
   - Full Swarm Intelligence implementation with Ants, Pheromones, Evaporation,
     and Heuristic-guided probabilistic transitions.
2. GridSearchACOBaseline:
   - The historical simplified baseline used in the initial notebook for viva comparison.
"""

import numpy as np
from sklearn.metrics import accuracy_score, recall_score


def evaluate_fitness(
    weights: tuple[float, float, float],
    lr_probs: np.ndarray,
    svm_probs: np.ndarray,
    nn_probs: np.ndarray,
    y_true: np.ndarray,
    threshold: float = 0.5
) -> tuple[float, float, float]:
    """
    Evaluate ensemble fitness score:
        Score = 0.4 * Accuracy + 0.6 * Bad Recall

    Returns:
        (fitness_score, accuracy, bad_recall)
    """
    w1, w2, w3 = weights
    ens_probs = (w1 * lr_probs) + (w2 * svm_probs) + (w3 * nn_probs)
    preds = (ens_probs >= threshold).astype(int)

    acc = float(accuracy_score(y_true, preds))
    bad_rec = float(recall_score(y_true, preds, pos_label=0, zero_division=0))
    score = 0.4 * acc + 0.6 * bad_rec
    return score, acc, bad_rec


class Ant:
    """
    Individual Ant in the colony that constructs and evaluates a candidate weight tuple.
    """

    def __init__(self, n_tokens: int = 20):
        """
        Args:
            n_tokens: Number of discrete discrete steps (e.g. 20 -> resolution of 0.05).
        """
        self.n_tokens = n_tokens
        self.weights: tuple[float, float, float] = (1/3, 1/3, 1/3)
        self.tokens_chosen: list[int] = []
        self.fitness: float = 0.0
        self.accuracy: float = 0.0
        self.bad_recall: float = 0.0

    def construct_solution(self, pheromones: list[np.ndarray], alpha: float = 1.0):
        """
        Probabilistically construct a 3-weight tuple using pheromone trails.
        """
        K = self.n_tokens

        # Choose tokens for Model 1 (LR) from [0, K]
        probs_1 = (pheromones[0][: K + 1]) ** alpha
        probs_1 /= np.sum(probs_1)
        k1 = np.random.choice(K + 1, p=probs_1)

        # Choose tokens for Model 2 (SVM) from [0, K - k1]
        rem = K - k1
        if rem == 0:
            k2 = 0
        else:
            probs_2 = (pheromones[1][: rem + 1]) ** alpha
            probs_2 /= np.sum(probs_2)
            k2 = np.random.choice(rem + 1, p=probs_2)

        # Model 3 gets remaining tokens
        k3 = K - (k1 + k2)

        self.tokens_chosen = [k1, k2, k3]
        self.weights = (k1 / K, k2 / K, k3 / K)

    def evaluate(self, lr_probs: np.ndarray, svm_probs: np.ndarray, nn_probs: np.ndarray, y_true: np.ndarray):
        """Calculate ant's fitness on validation data."""
        self.fitness, self.accuracy, self.bad_recall = evaluate_fitness(
            self.weights, lr_probs, svm_probs, nn_probs, y_true
        )


class Colony:
    """
    Manages the swarm of ants, pheromone trails, and evaporation.
    """

    def __init__(self, n_ants: int = 15, n_tokens: int = 20, rho: float = 0.1, q: float = 1.0):
        """
        Args:
            n_ants: Number of ants in colony per iteration.
            n_tokens: Weight discretization resolution.
            rho: Pheromone evaporation rate (0 < rho < 1).
            q: Pheromone deposit scaling factor.
        """
        self.n_ants = n_ants
        self.n_tokens = n_tokens
        self.rho = rho
        self.q = q
        # Pheromones for Model 1, 2, 3: shape (3, n_tokens + 1)
        self.pheromones = [np.ones(n_tokens + 1, dtype=float) for _ in range(3)]
        self.ants: list[Ant] = []

    def create_and_run_ants(self, lr_probs: np.ndarray, svm_probs: np.ndarray, nn_probs: np.ndarray, y_true: np.ndarray):
        """Generate ants and have each construct and evaluate a solution."""
        self.ants = [Ant(self.n_tokens) for _ in range(self.n_ants)]
        for ant in self.ants:
            ant.construct_solution(self.pheromones)
            ant.evaluate(lr_probs, svm_probs, nn_probs, y_true)

    def update_pheromones(self, best_ant: Ant):
        """
        Evaporate existing pheromones and deposit new pheromone from the best ant.
        """
        # Evaporation
        for i in range(3):
            self.pheromones[i] = (1.0 - self.rho) * self.pheromones[i]
            # Lower bound to maintain exploration
            self.pheromones[i] = np.maximum(self.pheromones[i], 0.05)

        # Deposit from elite best ant
        for model_idx, k in enumerate(best_ant.tokens_chosen):
            self.pheromones[model_idx][k] += self.q * best_ant.fitness

    def select_iteration_best(self) -> Ant:
        """Return the ant with highest fitness in the current colony."""
        return max(self.ants, key=lambda a: a.fitness)


class ACOOptimizer:
    """
    Genuine Ant Colony Optimizer for Ensemble Weights.
    """

    def __init__(
        self,
        n_iterations: int = 25,
        n_ants: int = 15,
        n_tokens: int = 20,
        rho: float = 0.1,
        random_state: int = 42
    ):
        self.n_iterations = n_iterations
        self.colony = Colony(n_ants=n_ants, n_tokens=n_tokens, rho=rho)
        self.random_state = random_state

        self.best_weights: tuple[float, float, float] | None = None
        self.best_score: float = -1.0
        self.best_accuracy: float = 0.0
        self.best_bad_recall: float = 0.0
        self.history: list[float] = []

    def optimize(
        self,
        lr_probs: np.ndarray,
        svm_probs: np.ndarray,
        nn_probs: np.ndarray,
        y_true: np.ndarray,
        verbose: bool = False
    ) -> tuple[tuple[float, float, float], float, float, float]:
        """
        Run the swarm intelligence optimization loop.

        Returns:
            (best_weights, best_score, best_accuracy, best_bad_recall)
        """
        if self.random_state is not None:
            np.random.seed(self.random_state)

        self.history = []

        for it in range(self.n_iterations):
            self.colony.create_and_run_ants(lr_probs, svm_probs, nn_probs, y_true)
            iter_best = self.colony.select_iteration_best()

            if iter_best.fitness > self.best_score:
                self.best_score = iter_best.fitness
                self.best_weights = iter_best.weights
                self.best_accuracy = iter_best.accuracy
                self.best_bad_recall = iter_best.bad_recall

            self.history.append(self.best_score)
            self.colony.update_pheromones(iter_best)

            if verbose and (it % 5 == 0 or it == self.n_iterations - 1):
                print(f"ACO Iteration {it+1:2d}/{self.n_iterations} | Best Score: {self.best_score:.4f} "
                      f"| Weights: {tuple(round(w, 2) for w in self.best_weights)}")

        return self.best_weights, self.best_score, self.best_accuracy, self.best_bad_recall


class GridSearchACOBaseline:
    """
    Simplified discrete grid-search used in the historical notebook.
    Kept for academic comparison with the genuine ACO algorithm.
    """

    @staticmethod
    def run_grid_search(
        lr_probs: np.ndarray,
        svm_probs: np.ndarray,
        nn_probs: np.ndarray,
        y_true: np.ndarray
    ) -> tuple[tuple[float, float, float], float, float, float]:
        """
        Brute force grid-search over weights w1/10, w2/10, w3/10 summing to 1.
        """
        best_score = -1.0
        best_weights = None
        best_acc = 0.0
        best_bad_recall = 0.0

        for w1 in range(1, 10):
            for w2 in range(1, 10):
                w3 = 10 - (w1 + w2)
                if w3 > 0:
                    weights = (w1 / 10.0, w2 / 10.0, w3 / 10.0)
                    score, acc, bad_rec = evaluate_fitness(
                        weights, lr_probs, svm_probs, nn_probs, y_true
                    )
                    if score > best_score:
                        best_score = score
                        best_weights = weights
                        best_acc = acc
                        best_bad_recall = bad_rec

        return best_weights, best_score, best_acc, best_bad_recall
