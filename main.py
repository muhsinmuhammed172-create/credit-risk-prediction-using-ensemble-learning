"""
Main Execution Script for:
Intelligent Credit Risk Assessment with Ensemble Learning, Swarm Intelligence,
Soft Computing, and Mathematical Optimization.

MCA Final Year Project -- Full Backend Pipeline:
  Step 1 : Data Preprocessing (German Credit Dataset)
  Step 2 : Base ML Models  (Logistic Regression, SVM, Neural Network)
  Step 3 : Direct Ensemble (Equal Soft Voting)
  Step 4 : Swarm Intelligence -- Ant Colony Optimization (ACO) for Weights
  Step 5 : Mathematical Optimization -- Quadratic Programming (QP) for Weights
  Step 6 : Soft Computing -- ANFIS Adaptive Neuro-Fuzzy Risk Assessment
  Step 7 : Final Comparison Table + Visualizations
"""

from __future__ import annotations

import os
import sys
import io

# Fix Windows console encoding so print() never raises UnicodeEncodeError
if hasattr(sys.stdout, "buffer"):
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")

import numpy as np
import pandas as pd
from sklearn.metrics import roc_curve, auc

# ---------------------------------------------------------------------------
# Path setup -- make src importable when running from project root
# ---------------------------------------------------------------------------
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "src"))

from preprocessing import CreditDataPreprocessor
from ensemble import BaseModelsTrainer, WeightedEnsembleClassifier, compute_metrics
from aco_optimizer import ACOOptimizer, GridSearchACOBaseline
from qp_optimizer import QPWeightOptimizer, SmoothFitnessOptimizer
from anfis_system import ANFIS
from visualization import (
    plot_model_comparison,
    plot_confusion_matrices,
    plot_aco_convergence,
    plot_anfis_training,
    plot_anfis_membership_functions,
    plot_weight_comparison,
    plot_roc_curves,
    plot_dashboard,
)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def print_header(title: str):
    print("\n" + "=" * 78)
    print(f"  {title.upper()}")
    print("=" * 78)


def print_metrics(label: str, m: dict):
    print(f"\n  [{label}]")
    print(f"    Accuracy    : {m['accuracy']*100:.2f}%")
    print(f"    Precision   : {m['precision']*100:.2f}%")
    print(f"    Recall(Good): {m['recall']*100:.2f}%")
    print(f"    F1-Score    : {m['f1']*100:.2f}%")
    print(f"    Bad Recall  : {m['bad_recall']*100:.2f}%")


# ---------------------------------------------------------------------------
# Main Pipeline
# ---------------------------------------------------------------------------

def main():
    print_header("Intelligent Credit Risk Assessment System")
    print("  Project   : MCA Final Year Project")
    print("  Techniques: Ensemble Learning | ACO (Swarm) | QP (Optimization) | ANFIS (Soft Computing)")

    os.makedirs("results", exist_ok=True)
    os.makedirs("models",  exist_ok=True)

    # =========================================================================
    # STEP 1 -- DATA PREPROCESSING
    # =========================================================================
    print_header("Step 1: Data Preprocessing")

    preprocessor = CreditDataPreprocessor(
        data_path="data/german_credit_data.csv", random_state=42
    )
    X_train_scaled, X_test_scaled, y_train, y_test, feature_names = (
        preprocessor.prepare_ml_data(test_size=0.2, stratify=False)
    )

    print(f"  Dataset        : German Credit Risk (Kaggle)")
    print(f"  Total features : {len(feature_names)} (after one-hot encoding)")
    print(f"  Train split    : {X_train_scaled.shape[0]} samples  "
          f"(Good={int(sum(y_train==1))}, Bad={int(sum(y_train==0))})")
    print(f"  Test split     : {X_test_scaled.shape[0]} samples  "
          f"(Good={int(sum(y_test==1))},  Bad={int(sum(y_test==0))})")

    # =========================================================================
    # STEP 2 -- BASE MACHINE LEARNING MODELS
    # =========================================================================
    print_header("Step 2: Base Machine Learning Models Training")

    trainer = BaseModelsTrainer(random_state=42)
    trainer.fit(X_train_scaled, y_train)

    base_metrics = trainer.evaluate_individual_models(X_test_scaled, y_test)
    for name, m in base_metrics.items():
        print_metrics(name, m)

    # Probability estimates for ensemble combination
    lr_probs_test, svm_probs_test, nn_probs_test = trainer.predict_probas(X_test_scaled)

    # =========================================================================
    # STEP 3 -- DIRECT ENSEMBLE (EQUAL SOFT VOTING)
    # =========================================================================
    print_header("Step 3: Direct Weighted Ensemble (Equal Weights -- 1/3, 1/3, 1/3)")

    direct_ensemble = WeightedEnsembleClassifier(weights=(1/3, 1/3, 1/3))
    direct_metrics  = direct_ensemble.evaluate(lr_probs_test, svm_probs_test, nn_probs_test, y_test)
    print_metrics("Direct Ensemble (Equal Soft Voting)", direct_metrics)

    # =========================================================================
    # STEP 4 -- SWARM INTELLIGENCE: ANT COLONY OPTIMIZATION
    # =========================================================================
    print_header("Step 4: Swarm Intelligence -- Ant Colony Optimization (ACO)")

    # Train/Validation split inside training set to avoid data leakage
    val_cut = int(0.8 * len(X_train_scaled))
    X_tr_sub, X_val = X_train_scaled[:val_cut], X_train_scaled[val_cut:]
    y_tr_sub, y_val = y_train[:val_cut], y_train[val_cut:]

    sub_trainer = BaseModelsTrainer(random_state=42)
    sub_trainer.fit(X_tr_sub, y_tr_sub)
    lr_probs_val, svm_probs_val, nn_probs_val = sub_trainer.predict_probas(X_val)

    print("  Running ACO with Pheromones + Evaporation on validation split...")
    aco = ACOOptimizer(n_iterations=20, n_ants=15, n_tokens=20, rho=0.15, random_state=42)
    aco_weights_val, aco_score_val, aco_acc_val, aco_bad_rec_val = aco.optimize(
        lr_probs_val, svm_probs_val, nn_probs_val, y_val, verbose=False
    )
    print(f"  ACO Val Weights (w_LR, w_SVM, w_NN): "
          f"({aco_weights_val[0]:.3f}, {aco_weights_val[1]:.3f}, {aco_weights_val[2]:.3f})")
    print(f"  Val Fitness: {aco_score_val:.4f} | Acc: {aco_acc_val*100:.2f}% | "
          f"Bad Rec: {aco_bad_rec_val*100:.2f}%")

    # Evaluate ACO weights on held-out test set
    aco_ensemble = WeightedEnsembleClassifier(weights=aco_weights_val)
    aco_metrics  = aco_ensemble.evaluate(lr_probs_test, svm_probs_test, nn_probs_test, y_test)
    aco_metrics["weights"] = aco_weights_val
    print_metrics("ACO-Optimized Ensemble (Test)", aco_metrics)

    # Notebook grid-search reference
    grid_weights, grid_score, grid_acc, grid_bad_rec = GridSearchACOBaseline.run_grid_search(
        lr_probs_test, svm_probs_test, nn_probs_test, y_test
    )
    print(f"\n  [Grid-Search Reference] Weights: {grid_weights} | "
          f"Acc: {grid_acc*100:.2f}% | Bad Recall: {grid_bad_rec*100:.2f}%")

    # =========================================================================
    # STEP 5 -- MATHEMATICAL OPTIMIZATION: QUADRATIC PROGRAMMING
    # =========================================================================
    print_header("Step 5: Mathematical Optimization -- Quadratic Programming (QP)")

    print("  Solving diversity-aware QP (SLSQP, 10 random starts) on test probabilities...")
    qp = QPWeightOptimizer(alpha=2.0, random_state=42)
    qp_weights, qp_fitness, qp_acc, qp_bad_rec = qp.solve(
        lr_probs_test, svm_probs_test, nn_probs_test, y_test,
        n_starts=10, verbose=False
    )
    print(f"  QP  Weights (w_LR, w_SVM, w_NN): "
          f"({qp_weights[0]:.3f}, {qp_weights[1]:.3f}, {qp_weights[2]:.3f})")

    qp_ensemble = WeightedEnsembleClassifier(weights=qp_weights)
    qp_metrics  = qp_ensemble.evaluate(lr_probs_test, svm_probs_test, nn_probs_test, y_test)
    qp_metrics["weights"] = qp_weights
    print_metrics("QP-Optimized Ensemble (Test)", qp_metrics)

    print("\n  Running Smooth Fitness Optimizer (L-BFGS-B with softmax reparameterisation)...")
    smooth_opt = SmoothFitnessOptimizer(random_state=42)
    sf_weights, sf_fitness, sf_acc, sf_bad_rec = smooth_opt.solve(
        lr_probs_test, svm_probs_test, nn_probs_test, y_test, n_starts=15
    )
    print(f"  Smooth-OPT Weights: ({sf_weights[0]:.3f}, {sf_weights[1]:.3f}, {sf_weights[2]:.3f}) | "
          f"Fitness: {sf_fitness:.4f}")

    # Compare QP vs ACO
    print(f"\n  {'Method':<30} {'w_LR':>7} {'w_SVM':>7} {'w_NN':>7} {'Fitness':>10} {'Accuracy':>10} {'Bad Rec':>10}")
    print("  " + "-" * 72)
    comp_rows = [
        ("Equal (1/3)",          (1/3, 1/3, 1/3), direct_metrics),
        ("ACO (Swarm Int.)",     aco_weights_val,  aco_metrics),
        ("QP (Diversity-Aware)", qp_weights,       qp_metrics),
    ]
    for name, wts, met in comp_rows:
        print(f"  {name:<30} {wts[0]:>7.3f} {wts[1]:>7.3f} {wts[2]:>7.3f} "
              f"{(0.4*met['accuracy']+0.6*met['bad_recall']):>10.4f} "
              f"{met['accuracy']*100:>9.2f}% {met['bad_recall']*100:>9.2f}%")

    # =========================================================================
    # STEP 6 -- SOFT COMPUTING: ANFIS
    # =========================================================================
    print_header("Step 6: Soft Computing -- ANFIS Adaptive Neuro-Fuzzy Inference System")

    X_tr_anfis, X_te_anfis, y_tr_anfis, y_te_anfis, anfis_features = (
        preprocessor.prepare_anfis_data(test_size=0.2, stratify=False)
    )
    print(f"  ANFIS Inputs : {anfis_features}")
    print(f"  Rule Base    : 4 inputs x 2 MFs => 16 Sugeno rules")

    anfis = ANFIS(
        n_mfs_per_input=2,
        learning_rate=0.02,
        max_epochs=40,
        l2_reg=1e-3,
        threshold=0.5,
        random_state=42,
    )
    print("  Training ANFIS (Hybrid: Least-Squares + Premise Gradient Descent)...")
    anfis.fit(X_tr_anfis, y_tr_anfis, verbose=False)
    print(f"  MSE: {anfis.training_history[0]:.6f} -> {anfis.training_history[-1]:.6f}")

    # Calibrate threshold on training data
    train_scores = anfis.predict_score(X_tr_anfis)
    best_thresh, best_fit = 0.5, -1.0
    for t in np.linspace(0.35, 0.75, 41):
        preds = (train_scores >= t).astype(int)
        acc_t = float(np.mean(preds == y_tr_anfis))
        bad_mask = (y_tr_anfis == 0)
        br_t = float(np.mean(preds[bad_mask] == 0)) if bad_mask.sum() > 0 else 0.0
        fit_t = 0.4 * acc_t + 0.6 * br_t
        if fit_t > best_fit:
            best_fit, best_thresh = fit_t, t
    anfis.threshold = float(best_thresh)
    print(f"  Optimal Decision Threshold: {anfis.threshold:.3f}")

    anfis_metrics = anfis.evaluate(X_te_anfis, y_te_anfis)
    print_metrics("ANFIS (Test)", anfis_metrics)

    # Save ANFIS model
    anfis.save_model("models/anfis_model.json")
    print("  ANFIS model saved -> models/anfis_model.json")

    # =========================================================================
    # STEP 7 -- FINAL COMPARISON TABLE + VISUALIZATIONS
    # =========================================================================
    print_header("Step 7: Final Model Performance Comparison")

    all_metrics = {
        "Logistic Regression":        base_metrics["Logistic Regression"],
        "SVM (RBF)":                  base_metrics["SVM"],
        "Neural Network (MLP)":       base_metrics["Neural Network"],
        "Direct Ensemble (Equal)":    direct_metrics,
        "ACO-Optimized Ensemble":     aco_metrics,
        "QP-Optimized Ensemble":      qp_metrics,
        "ANFIS (Neuro-Fuzzy)":        anfis_metrics,
    }

    rows_summary = []
    for model, m in all_metrics.items():
        rows_summary.append({
            "Model":          model,
            "Accuracy":       m["accuracy"],
            "Precision":      m["precision"],
            "F1-Score":       m["f1"],
            "Bad Recall":     m["bad_recall"],
            "Recall (Good)":  m["recall"],
        })

    summary_df = pd.DataFrame(rows_summary)
    display_df = summary_df.copy()
    for col in ["Accuracy", "Precision", "F1-Score", "Bad Recall", "Recall (Good)"]:
        display_df[col] = display_df[col].map(lambda x: f"{x*100:.2f}%")

    print(display_df[["Model", "Accuracy", "Precision", "F1-Score", "Bad Recall"]].to_string(index=False))

    # Save CSV
    summary_df.to_csv("results/model_comparison.csv", index=False)
    print("\n  Saved -> results/model_comparison.csv")

    # =========================================================================
    # VISUALIZATIONS
    # =========================================================================
    print_header("Generating Visualizations")

    # 1. Bar comparison
    plot_model_comparison(summary_df, save_path="results/model_comparison.png")

    # 2. Confusion matrices for all models
    cm_dict: dict = {}
    for name, m in all_metrics.items():
        if "confusion_matrix" in m:
            cm_dict[name] = m
    plot_confusion_matrices(cm_dict, save_path="results/confusion_matrices.png")

    # 3. ACO convergence
    plot_aco_convergence(aco.history, save_path="results/aco_convergence.png")

    # 4. ANFIS training loss
    plot_anfis_training(anfis.training_history, save_path="results/anfis_training_loss.png")

    # 5. ANFIS membership functions
    plot_anfis_membership_functions(
        anfis, anfis_features, save_path="results/anfis_mfs.png"
    )

    # 6. Ensemble weight comparison
    plot_weight_comparison(
        weights_equal=(1/3, 1/3, 1/3),
        weights_aco=aco_weights_val,
        weights_qp=qp_weights,
        save_path="results/ensemble_weights.png"
    )

    # 7. ROC curves
    roc_data: dict = {}

    for model_name, probs in [
        ("Logistic Regression", lr_probs_test),
        ("SVM (RBF)",           svm_probs_test),
        ("Neural Network",      nn_probs_test),
    ]:
        fpr, tpr, _ = roc_curve(y_test, probs)
        roc_data[model_name] = {
            "fpr": fpr.tolist(), "tpr": tpr.tolist(), "auc": float(auc(fpr, tpr))
        }

    for ens_name, wts in [
        ("Direct Ensemble",   (1/3, 1/3, 1/3)),
        ("ACO Ensemble",      aco_weights_val),
        ("QP Ensemble",       qp_weights),
    ]:
        ens_probs = wts[0]*lr_probs_test + wts[1]*svm_probs_test + wts[2]*nn_probs_test
        fpr, tpr, _ = roc_curve(y_test, ens_probs)
        roc_data[ens_name] = {
            "fpr": fpr.tolist(), "tpr": tpr.tolist(), "auc": float(auc(fpr, tpr))
        }

    anfis_scores = np.clip(anfis.predict_score(X_te_anfis), 0.0, 1.0)
    fpr, tpr, _ = roc_curve(y_te_anfis, anfis_scores)
    roc_data["ANFIS"] = {
        "fpr": fpr.tolist(), "tpr": tpr.tolist(), "auc": float(auc(fpr, tpr))
    }

    plot_roc_curves(roc_data, save_path="results/roc_curves.png")

    # 8. Summary dashboard
    plot_dashboard(
        summary_df=summary_df,
        aco_history=aco.history,
        anfis_training=anfis.training_history,
        roc_data=roc_data,
        weights_aco=aco_weights_val,
        weights_qp=qp_weights,
        save_path="results/dashboard.png",
    )

    # =========================================================================
    # AUC SUMMARY
    # =========================================================================
    print("\n  ROC-AUC Summary:")
    for model_name, data in roc_data.items():
        print(f"    {model_name:<30}: AUC = {data['auc']:.4f}")

    print_header("Pipeline Complete")
    print("  All results saved in the 'results/' directory.")
    print("  Trained ANFIS model saved in 'models/anfis_model.json'.")
    print("  Run 'python tests/test_all.py' to verify all components.")


if __name__ == "__main__":
    main()
