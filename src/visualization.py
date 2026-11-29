"""
Visualization Module for Credit Risk Assessment Project.

Generates publication-quality plots:
1. Model Comparison Bar Chart (Accuracy, Precision, F1, Bad Recall)
2. Confusion Matrices for each model
3. ACO Convergence Curve
4. ANFIS Training Loss Curve
5. ANFIS Gaussian Membership Functions
6. Ensemble Weight Pie/Bar Comparison (Equal vs ACO vs QP)
7. ROC Curves for all models
"""

from __future__ import annotations

import os
import numpy as np
import matplotlib
matplotlib.use("Agg")  # Non-interactive backend (safe for server / scripts)
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.gridspec import GridSpec
import seaborn as sns


# ---------------------------------------------------------------------------
# Plotting style
# ---------------------------------------------------------------------------
PALETTE = ["#2196F3", "#4CAF50", "#FF5722", "#9C27B0", "#FF9800", "#00BCD4", "#795548"]
sns.set_theme(style="whitegrid", font_scale=1.1)


def _save(fig: plt.Figure, path: str):
    """Save figure to disk and close."""
    os.makedirs(os.path.dirname(path), exist_ok=True)
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"  [Saved] {path}")


# ---------------------------------------------------------------------------
# 1. Model Performance Comparison Bar Chart
# ---------------------------------------------------------------------------

def plot_model_comparison(summary_df, save_path: str = "results/model_comparison.png"):
    """
    Grouped bar chart comparing Accuracy, Precision, F1, and Bad Recall
    across all models.
    """
    metrics = ["Accuracy", "Precision", "F1-Score", "Bad Recall"]
    models = summary_df["Model"].tolist()
    n_models = len(models)
    n_metrics = len(metrics)

    x = np.arange(n_models)
    width = 0.18

    fig, ax = plt.subplots(figsize=(14, 6))

    for i, metric in enumerate(metrics):
        col = metric
        # Map column names
        col_map = {
            "Accuracy": "Accuracy",
            "Precision": "Precision",
            "F1-Score": "F1-Score",
            "Bad Recall": "Bad Recall"
        }
        values = summary_df[col_map[metric]].values * 100
        offset = (i - n_metrics / 2 + 0.5) * width
        bars = ax.bar(x + offset, values, width, label=metric, color=PALETTE[i], alpha=0.88, edgecolor="white")

    ax.set_xlabel("Model", fontsize=12, fontweight="bold")
    ax.set_ylabel("Score (%)", fontsize=12, fontweight="bold")
    ax.set_title("Credit Risk Models — Performance Comparison", fontsize=14, fontweight="bold", pad=15)
    ax.set_xticks(x)
    ax.set_xticklabels(models, rotation=20, ha="right", fontsize=9)
    ax.set_ylim(0, 115)
    ax.legend(loc="upper left", framealpha=0.9)
    ax.yaxis.grid(True, linestyle="--", alpha=0.7)
    ax.set_axisbelow(True)

    # Add value labels on bars
    for rect in ax.patches:
        h = rect.get_height()
        if h > 2:
            ax.annotate(
                f"{h:.1f}",
                xy=(rect.get_x() + rect.get_width() / 2, h),
                xytext=(0, 2),
                textcoords="offset points",
                ha="center", va="bottom",
                fontsize=6.5, color="#333333"
            )

    _save(fig, save_path)


# ---------------------------------------------------------------------------
# 2. Confusion Matrices Grid
# ---------------------------------------------------------------------------

def plot_confusion_matrices(metrics_dict: dict, save_path: str = "results/confusion_matrices.png"):
    """
    Plot confusion matrices for every model in metrics_dict.
    metrics_dict: {model_name: {confusion_matrix: [[TN,FP],[FN,TP]], ...}}
    """
    n = len(metrics_dict)
    ncols = 3
    nrows = (n + ncols - 1) // ncols
    fig, axes = plt.subplots(nrows, ncols, figsize=(5 * ncols, 4.5 * nrows))
    axes = np.array(axes).flatten()

    for idx, (model_name, m) in enumerate(metrics_dict.items()):
        ax = axes[idx]
        cm = np.array(m["confusion_matrix"])
        sns.heatmap(
            cm,
            annot=True,
            fmt="d",
            cmap="Blues",
            ax=ax,
            xticklabels=["Bad (Pred)", "Good (Pred)"],
            yticklabels=["Bad (True)", "Good (True)"],
            linewidths=0.5,
            linecolor="gray",
            cbar=False,
            annot_kws={"size": 14, "weight": "bold"}
        )
        ax.set_title(model_name, fontsize=10, fontweight="bold", pad=8)
        ax.set_xlabel("Predicted", fontsize=9)
        ax.set_ylabel("Actual", fontsize=9)

    # Hide unused axes
    for idx in range(n, len(axes)):
        axes[idx].set_visible(False)

    fig.suptitle("Confusion Matrices — All Models", fontsize=14, fontweight="bold", y=1.01)
    plt.tight_layout()
    _save(fig, save_path)


# ---------------------------------------------------------------------------
# 3. ACO Convergence Curve
# ---------------------------------------------------------------------------

def plot_aco_convergence(history: list[float], save_path: str = "results/aco_convergence.png"):
    """Plot fitness score evolution across ACO iterations."""
    fig, ax = plt.subplots(figsize=(9, 5))
    iters = list(range(1, len(history) + 1))
    ax.plot(iters, history, color="#2196F3", linewidth=2.5, marker="o", markersize=4, label="Best Fitness")
    ax.fill_between(iters, history, alpha=0.15, color="#2196F3")

    ax.set_xlabel("ACO Iteration", fontsize=12, fontweight="bold")
    ax.set_ylabel("Fitness  (0.4·Acc + 0.6·BadRecall)", fontsize=12, fontweight="bold")
    ax.set_title("Ant Colony Optimization — Fitness Convergence", fontsize=14, fontweight="bold")
    ax.set_xlim(1, len(history))
    ax.yaxis.grid(True, linestyle="--", alpha=0.6)
    ax.legend()

    best_iter = int(np.argmax(history)) + 1
    best_val = max(history)
    ax.annotate(
        f"Best: {best_val:.4f}\n@ iter {best_iter}",
        xy=(best_iter, best_val),
        xytext=(best_iter + max(1, len(history) // 10), best_val - 0.015),
        arrowprops=dict(arrowstyle="->", color="red", lw=1.5),
        fontsize=9, color="red"
    )

    _save(fig, save_path)


# ---------------------------------------------------------------------------
# 4. ANFIS Training Loss Curve
# ---------------------------------------------------------------------------

def plot_anfis_training(training_history: list[float], save_path: str = "results/anfis_training_loss.png"):
    """Plot ANFIS epoch-by-epoch MSE training curve."""
    fig, ax = plt.subplots(figsize=(9, 5))
    epochs = list(range(1, len(training_history) + 1))
    ax.plot(epochs, training_history, color="#FF5722", linewidth=2.5, marker=".", markersize=5)
    ax.fill_between(epochs, training_history, alpha=0.15, color="#FF5722")

    ax.set_xlabel("Epoch", fontsize=12, fontweight="bold")
    ax.set_ylabel("Training MSE", fontsize=12, fontweight="bold")
    ax.set_title("ANFIS — Hybrid Learning Training Loss (MSE per Epoch)", fontsize=14, fontweight="bold")
    ax.yaxis.grid(True, linestyle="--", alpha=0.6)

    # Annotate start / end MSE
    ax.annotate(f"Initial: {training_history[0]:.4f}", xy=(1, training_history[0]),
                xytext=(2, training_history[0] * 1.05),
                fontsize=9, color="#333333")
    ax.annotate(f"Final: {training_history[-1]:.4f}", xy=(len(epochs), training_history[-1]),
                xytext=(len(epochs) - max(1, len(epochs) // 5), training_history[-1] * 1.05),
                fontsize=9, color="green")

    _save(fig, save_path)


# ---------------------------------------------------------------------------
# 5. ANFIS Membership Functions
# ---------------------------------------------------------------------------

def plot_anfis_membership_functions(anfis_model, feature_names: list[str],
                                    save_path: str = "results/anfis_mfs.png"):
    """
    Plot Gaussian membership functions learned by ANFIS for each input feature.
    """
    n_features = len(anfis_model.mfs)
    ncols = 2
    nrows = (n_features + 1) // ncols
    fig, axes = plt.subplots(nrows, ncols, figsize=(12, 4 * nrows))
    axes = np.array(axes).flatten()

    colors = ["#2196F3", "#FF5722", "#4CAF50", "#9C27B0", "#FF9800"]

    for d, (feat_mfs, fname) in enumerate(zip(anfis_model.mfs, feature_names)):
        ax = axes[d]
        # Determine x range from MF centers
        centers = [mf.center for mf in feat_mfs]
        sigmas = [mf.sigma for mf in feat_mfs]
        x_min = min(c - 3 * s for c, s in zip(centers, sigmas))
        x_max = max(c + 3 * s for c, s in zip(centers, sigmas))
        x = np.linspace(x_min, x_max, 300)

        for i, mf in enumerate(feat_mfs):
            mu = np.exp(-((x - mf.center) ** 2) / (2 * mf.sigma ** 2))
            label = f"MF{i+1}: c={mf.center:.3f}, σ={mf.sigma:.3f}"
            ax.plot(x, mu, color=colors[i % len(colors)], linewidth=2.2, label=label)
            ax.axvline(mf.center, color=colors[i % len(colors)], linestyle="--", alpha=0.4, linewidth=1)

        ax.set_title(f"Input {d+1}: {fname}", fontsize=11, fontweight="bold")
        ax.set_xlabel("Feature Value (Normalized)", fontsize=9)
        ax.set_ylabel("Membership Degree μ(x)", fontsize=9)
        ax.set_ylim(-0.05, 1.1)
        ax.legend(fontsize=8)
        ax.yaxis.grid(True, linestyle="--", alpha=0.5)

    # Hide unused axes
    for idx in range(n_features, len(axes)):
        axes[idx].set_visible(False)

    fig.suptitle("ANFIS Gaussian Membership Functions (Learned Parameters)", fontsize=13, fontweight="bold")
    plt.tight_layout()
    _save(fig, save_path)


# ---------------------------------------------------------------------------
# 6. Ensemble Weight Comparison
# ---------------------------------------------------------------------------

def plot_weight_comparison(
    weights_equal: tuple,
    weights_aco: tuple,
    weights_qp: tuple,
    save_path: str = "results/ensemble_weights.png"
):
    """Grouped bar chart comparing Equal / ACO / QP ensemble weights."""
    labels = ["Logistic Regression", "SVM (RBF)", "Neural Network"]
    equal = list(weights_equal)
    aco = list(weights_aco)
    qp = list(weights_qp)

    x = np.arange(len(labels))
    width = 0.25

    fig, ax = plt.subplots(figsize=(9, 5))
    b1 = ax.bar(x - width, equal, width, label="Equal (1/3 each)", color="#90CAF9", edgecolor="white")
    b2 = ax.bar(x,          aco,   width, label="ACO-Optimized",    color="#2196F3", edgecolor="white")
    b3 = ax.bar(x + width,  qp,    width, label="QP-Optimized",     color="#0D47A1", edgecolor="white")

    for bars in [b1, b2, b3]:
        for bar in bars:
            h = bar.get_height()
            ax.annotate(f"{h:.3f}", xy=(bar.get_x() + bar.get_width() / 2, h),
                        xytext=(0, 3), textcoords="offset points",
                        ha="center", va="bottom", fontsize=8.5)

    ax.set_xlabel("Base Model", fontsize=12, fontweight="bold")
    ax.set_ylabel("Ensemble Weight", fontsize=12, fontweight="bold")
    ax.set_title("Ensemble Weight Comparison: Equal vs ACO vs QP", fontsize=14, fontweight="bold")
    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.set_ylim(0, 0.85)
    ax.legend()
    ax.yaxis.grid(True, linestyle="--", alpha=0.6)
    ax.set_axisbelow(True)

    _save(fig, save_path)


# ---------------------------------------------------------------------------
# 7. ROC Curves
# ---------------------------------------------------------------------------

def plot_roc_curves(
    roc_data: dict,
    save_path: str = "results/roc_curves.png"
):
    """
    Plot ROC curves for multiple models.

    roc_data: {model_name: {"fpr": [...], "tpr": [...], "auc": float}}
    """
    fig, ax = plt.subplots(figsize=(8, 7))

    for idx, (model_name, data) in enumerate(roc_data.items()):
        ax.plot(
            data["fpr"], data["tpr"],
            label=f"{model_name} (AUC = {data['auc']:.3f})",
            color=PALETTE[idx % len(PALETTE)], linewidth=2.2
        )

    ax.plot([0, 1], [0, 1], "k--", linewidth=1.2, label="Random (AUC = 0.500)")
    ax.set_xlabel("False Positive Rate", fontsize=12, fontweight="bold")
    ax.set_ylabel("True Positive Rate", fontsize=12, fontweight="bold")
    ax.set_title("ROC Curves — All Models", fontsize=14, fontweight="bold")
    ax.legend(loc="lower right", fontsize=9, framealpha=0.9)
    ax.set_xlim([-0.01, 1.01])
    ax.set_ylim([-0.01, 1.05])
    ax.yaxis.grid(True, linestyle="--", alpha=0.6)

    _save(fig, save_path)


# ---------------------------------------------------------------------------
# 8. Summary Dashboard (compact 2x3 grid)
# ---------------------------------------------------------------------------

def plot_dashboard(
    summary_df,
    aco_history: list[float],
    anfis_training: list[float],
    roc_data: dict,
    weights_aco: tuple,
    weights_qp: tuple,
    save_path: str = "results/dashboard.png"
):
    """
    One-page visual summary dashboard combining key plots.
    """
    fig = plt.figure(figsize=(20, 14))
    gs = GridSpec(2, 3, figure=fig, hspace=0.42, wspace=0.38)

    ax_bar    = fig.add_subplot(gs[0, :2])   # top-left wide: bar chart
    ax_roc    = fig.add_subplot(gs[0, 2])    # top-right: ROC
    ax_aco    = fig.add_subplot(gs[1, 0])    # bottom-left: ACO
    ax_anfis  = fig.add_subplot(gs[1, 1])    # bottom-middle: ANFIS
    ax_weight = fig.add_subplot(gs[1, 2])    # bottom-right: weights

    # --- Bar chart ---
    metrics = ["Accuracy", "Precision", "F1-Score", "Bad Recall"]
    models = summary_df["Model"].tolist()
    n_metrics = len(metrics)
    x = np.arange(len(models))
    width = 0.18
    for i, metric in enumerate(metrics):
        vals = summary_df[metric].values * 100
        offset = (i - n_metrics / 2 + 0.5) * width
        ax_bar.bar(x + offset, vals, width, label=metric, color=PALETTE[i], alpha=0.88, edgecolor="white")
    ax_bar.set_title("Model Performance Comparison", fontsize=12, fontweight="bold")
    ax_bar.set_xticks(x)
    ax_bar.set_xticklabels(models, rotation=18, ha="right", fontsize=8)
    ax_bar.set_ylabel("Score (%)")
    ax_bar.set_ylim(0, 115)
    ax_bar.legend(fontsize=8, loc="upper left")
    ax_bar.yaxis.grid(True, linestyle="--", alpha=0.6)
    ax_bar.set_axisbelow(True)

    # --- ROC ---
    for idx, (model_name, data) in enumerate(roc_data.items()):
        ax_roc.plot(data["fpr"], data["tpr"],
                    label=f"{model_name} ({data['auc']:.2f})",
                    color=PALETTE[idx % len(PALETTE)], linewidth=1.8)
    ax_roc.plot([0, 1], [0, 1], "k--", linewidth=1)
    ax_roc.set_title("ROC Curves", fontsize=12, fontweight="bold")
    ax_roc.set_xlabel("FPR"); ax_roc.set_ylabel("TPR")
    ax_roc.legend(fontsize=7, loc="lower right")
    ax_roc.yaxis.grid(True, linestyle="--", alpha=0.5)

    # --- ACO convergence ---
    iters = list(range(1, len(aco_history) + 1))
    ax_aco.plot(iters, aco_history, color="#2196F3", linewidth=2, marker="o", markersize=3)
    ax_aco.fill_between(iters, aco_history, alpha=0.15, color="#2196F3")
    ax_aco.set_title("ACO Convergence", fontsize=12, fontweight="bold")
    ax_aco.set_xlabel("Iteration"); ax_aco.set_ylabel("Best Fitness")
    ax_aco.yaxis.grid(True, linestyle="--", alpha=0.5)

    # --- ANFIS loss ---
    epochs = list(range(1, len(anfis_training) + 1))
    ax_anfis.plot(epochs, anfis_training, color="#FF5722", linewidth=2, marker=".", markersize=4)
    ax_anfis.fill_between(epochs, anfis_training, alpha=0.15, color="#FF5722")
    ax_anfis.set_title("ANFIS Training MSE", fontsize=12, fontweight="bold")
    ax_anfis.set_xlabel("Epoch"); ax_anfis.set_ylabel("MSE")
    ax_anfis.yaxis.grid(True, linestyle="--", alpha=0.5)

    # --- Weight comparison ---
    labels = ["LR", "SVM", "NN"]
    x_w = np.arange(3)
    w_eq = [1/3, 1/3, 1/3]
    ax_weight.bar(x_w - 0.25, w_eq,          0.22, label="Equal",   color="#90CAF9", edgecolor="white")
    ax_weight.bar(x_w,         list(weights_aco), 0.22, label="ACO",     color="#2196F3", edgecolor="white")
    ax_weight.bar(x_w + 0.25, list(weights_qp),  0.22, label="QP",      color="#0D47A1", edgecolor="white")
    ax_weight.set_title("Ensemble Weights", fontsize=12, fontweight="bold")
    ax_weight.set_xticks(x_w); ax_weight.set_xticklabels(labels)
    ax_weight.set_ylabel("Weight")
    ax_weight.set_ylim(0, 0.9)
    ax_weight.legend(fontsize=8)
    ax_weight.yaxis.grid(True, linestyle="--", alpha=0.5)
    ax_weight.set_axisbelow(True)

    fig.suptitle(
        "Credit Risk Assessment — Project Summary Dashboard\n"
        "Ensemble Learning  •  ACO Swarm Intelligence  •  ANFIS Soft Computing  •  QP Optimization",
        fontsize=14, fontweight="bold", y=1.01
    )

    _save(fig, save_path)
    print(f"  Dashboard saved to: {save_path}")
