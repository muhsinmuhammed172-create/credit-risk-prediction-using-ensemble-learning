"""
Ensemble Learning Module for Credit Risk Assessment.

Combines predictions from three base machine learning models:
1. Logistic Regression (Baseline linear model)
2. Support Vector Machine with RBF kernel (Non-linear margin classifier)
3. Multi-Layer Perceptron Neural Network (Non-linear pattern recognition)

Combination Strategy:
- Soft voting using weighted average of predicted Good-class probabilities:
  P_ensemble = w_LR * P_LR + w_SVM * P_SVM + w_NN * P_NN
  where w_LR + w_SVM + w_NN = 1.0
"""

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.neural_network import MLPClassifier
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix


def compute_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict:
    """
    Compute comprehensive classification metrics for credit risk:
    - Overall Accuracy
    - Good-class Precision, Recall, F1 (Class 1)
    - Bad-class Recall (Class 0) - Critical for credit default risk
    - Confusion Matrix (TN, FP, FN, TP)
    """
    y_t = np.asarray(y_true, dtype=int).flatten()
    y_p = np.asarray(y_pred, dtype=int).flatten()

    acc = float(accuracy_score(y_t, y_p))
    prec = float(precision_score(y_t, y_p, pos_label=1, zero_division=0))
    rec = float(recall_score(y_t, y_p, pos_label=1, zero_division=0))
    f1 = float(f1_score(y_t, y_p, pos_label=1, zero_division=0))
    bad_rec = float(recall_score(y_t, y_p, pos_label=0, zero_division=0))

    cm = confusion_matrix(y_t, y_p)
    # cm layout for [0, 1]:
    # [[TN, FP],
    #  [FN, TP]]
    tn, fp, fn, tp = cm.ravel()

    return {
        "accuracy": acc,
        "precision": prec,
        "recall": rec,
        "f1": f1,
        "bad_recall": bad_rec,
        "confusion_matrix": cm.tolist(),
        "tn": int(tn),
        "fp": int(fp),
        "fn": int(fn),
        "tp": int(tp)
    }


class BaseModelsTrainer:
    """
    Trains and manages the 3 baseline machine learning classifiers.
    """

    def __init__(self, random_state: int = 42):
        self.random_state = random_state
        self.lr = LogisticRegression(max_iter=2000, random_state=random_state)
        self.svm = SVC(kernel='rbf', probability=True, random_state=random_state)
        self.nn = MLPClassifier(hidden_layer_sizes=(100,), max_iter=1000, random_state=random_state)
        self.fitted_ = False

    def fit(self, X_train: np.ndarray, y_train: np.ndarray):
        """Fit all 3 models on scaled training data."""
        self.lr.fit(X_train, y_train)
        self.svm.fit(X_train, y_train)
        self.nn.fit(X_train, y_train)
        self.fitted_ = True
        return self

    def predict_probas(self, X: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """
        Return predicted Good-class (class 1) probabilities from LR, SVM, and NN.
        """
        if not self.fitted_:
            raise ValueError("Models are not fitted yet. Call fit() first.")
        lr_probs = self.lr.predict_proba(X)[:, 1]
        svm_probs = self.svm.predict_proba(X)[:, 1]
        nn_probs = self.nn.predict_proba(X)[:, 1]
        return lr_probs, svm_probs, nn_probs

    def evaluate_individual_models(self, X_test: np.ndarray, y_test: np.ndarray) -> dict[str, dict]:
        """Evaluate and return metrics for all 3 models."""
        lr_pred = self.lr.predict(X_test)
        svm_pred = self.svm.predict(X_test)
        nn_pred = self.nn.predict(X_test)

        return {
            "Logistic Regression": compute_metrics(y_test, lr_pred),
            "SVM": compute_metrics(y_test, svm_pred),
            "Neural Network": compute_metrics(y_test, nn_pred)
        }


class WeightedEnsembleClassifier:
    """
    Soft-voting weighted ensemble combining Logistic Regression, SVM, and Neural Network.
    """

    def __init__(self, weights: tuple[float, float, float] = (1/3, 1/3, 1/3), threshold: float = 0.5):
        w_sum = sum(weights)
        if not np.isclose(w_sum, 1.0, atol=1e-4):
            # Normalize weights to sum to 1
            weights = tuple(w / w_sum for w in weights)
        self.weights = weights
        self.threshold = threshold

    def predict_proba(self, lr_probs: np.ndarray, svm_probs: np.ndarray, nn_probs: np.ndarray) -> np.ndarray:
        """Calculate weighted ensemble probabilities for Good class."""
        w1, w2, w3 = self.weights
        return (w1 * lr_probs) + (w2 * svm_probs) + (w3 * nn_probs)

    def predict(self, lr_probs: np.ndarray, svm_probs: np.ndarray, nn_probs: np.ndarray) -> np.ndarray:
        """Predict binary class based on decision threshold."""
        final_probs = self.predict_proba(lr_probs, svm_probs, nn_probs)
        return (final_probs >= self.threshold).astype(int)

    def evaluate(self, lr_probs: np.ndarray, svm_probs: np.ndarray, nn_probs: np.ndarray, y_true: np.ndarray) -> dict:
        """Compute performance metrics for the weighted ensemble."""
        y_pred = self.predict(lr_probs, svm_probs, nn_probs)
        metrics = compute_metrics(y_true, y_pred)
        metrics["weights"] = self.weights
        return metrics
