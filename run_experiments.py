"""
Ablation, Hyperparameter Selection, and Full 5x5 CV Comparison Script.

Outputs:
  - results/cv_comparison.csv
  - results/EXPERIMENTS.md
"""

from __future__ import annotations

import os
import sys
import io

if hasattr(sys.stdout, "buffer"):
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "src"))

import numpy as np
import pandas as pd

from evaluation import evaluate_anfis_cv, run_full_cv_comparison


def fmt(mean: float, std: float, pct: bool = True) -> str:
    if pct:
        return f"{mean*100:.1f}% +/- {std*100:.1f}%"
    return f"{mean:.3f} +/- {std:.3f}"


def main():
    os.makedirs("results", exist_ok=True)
    df = pd.read_csv("data/german_credit_data.csv")
    y = df["target"].map({"good": 1, "bad": 0}).values

    print("=== 1. ABLATION STUDY (5x5 Repeated Stratified CV, OOF Threshold) ===")
    ablation_configs = [
        (
            "1. Legacy 4-feat (ordinal, minmax init, unweighted, l2=1e-3)",
            dict(
                use_target_encoding=False, legacy_n_inputs=4,
                n_mfs_per_input=2, l2_reg=1e-3, bad_weight=1.0,
                early_stopping=False, init_mode="minmax", use_platt=False,
            ),
        ),
        (
            "2. + Target-rate encoding + log1p(amount, duration) [5 feats, 32 rules]",
            dict(
                use_target_encoding=True,
                numeric_cols=["credit_amount", "month_duration"],
                cat_cols=["status_account", "credit_history", "status_savings"],
                log1p_cols=["credit_amount", "month_duration"],
                n_mfs_per_input=2, l2_reg=1e-3, bad_weight=1.0,
                early_stopping=False, init_mode="minmax", use_platt=False,
            ),
        ),
        (
            "3. + Quantile MF init + Adam + Early Stopping",
            dict(
                use_target_encoding=True,
                numeric_cols=["credit_amount", "month_duration"],
                cat_cols=["status_account", "credit_history", "status_savings"],
                log1p_cols=["credit_amount", "month_duration"],
                n_mfs_per_input=2, l2_reg=1e-3, bad_weight=1.0,
                early_stopping=True, init_mode="quantile", use_platt=False,
            ),
        ),
        (
            "4. + Class-weighted LSE (balanced) + Platt calibration",
            dict(
                use_target_encoding=True,
                numeric_cols=["credit_amount", "month_duration"],
                cat_cols=["status_account", "credit_history", "status_savings"],
                log1p_cols=["credit_amount", "month_duration"],
                n_mfs_per_input=2, l2_reg=1e-3, bad_weight="balanced",
                early_stopping=True, init_mode="quantile", use_platt=True,
            ),
        ),
    ]

    ablation_rows = []
    for label, kw in ablation_configs:
        res = evaluate_anfis_cv(df, y, n_splits=5, n_repeats=5, max_epochs=25, **kw)
        print(f"\n[{label}]", flush=True)
        print(f"  Acc={fmt(res['accuracy_mean'], res['accuracy_std'])} | "
              f"BalAcc={fmt(res['balanced_accuracy_mean'], res['balanced_accuracy_std'])} | "
              f"GoodRec={fmt(res['good_recall_mean'], res['good_recall_std'])} | "
              f"BadRec={fmt(res['bad_recall_mean'], res['bad_recall_std'])} | "
              f"AUC={fmt(res['auc_mean'], res['auc_std'], pct=False)}", flush=True)
        ablation_rows.append((label, res))

    print("\n=== 2. ARCHITECTURE & L2_REG GRID SEARCH (<= 32 rules, 5x2 CV) ===", flush=True)
    arch_candidates = [
        (
            "5-in [2,2,2,2,2] (32 rules)",
            ["credit_amount", "month_duration"],
            ["status_account", "credit_history", "status_savings"],
            [2, 2, 2, 2, 2],
        ),
        (
            "6-in [2,2,2,2,1,1] (16 rules, +years_emp)",
            ["credit_amount", "month_duration"],
            ["status_account", "credit_history", "status_savings", "years_employment"],
            [2, 2, 2, 2, 1, 1],
        ),
        (
            "5-in [2,2,2,2,1] (16 rules)",
            ["credit_amount", "month_duration"],
            ["status_account", "credit_history", "status_savings"],
            [2, 2, 2, 2, 1],
        ),
        (
            "4-in [2,2,2,2] (16 rules, no savings)",
            ["credit_amount", "month_duration"],
            ["status_account", "credit_history"],
            [2, 2, 2, 2],
        ),
    ]

    best_cfg = None
    best_bal = -1.0
    grid_rows = []

    for arch_name, num_c, cat_c, mfs in arch_candidates:
        for l2 in [1e-3, 1e-2, 0.1, 1.0, 5.0, 10.0]:
            res = evaluate_anfis_cv(
                df, y, n_splits=5, n_repeats=2,
                use_target_encoding=True,
                numeric_cols=num_c,
                cat_cols=cat_c,
                log1p_cols=["credit_amount", "month_duration"],
                n_mfs_per_input=mfs,
                l2_reg=l2,
                bad_weight="balanced",
                max_epochs=25,
                early_stopping=True,
                init_mode="quantile",
                use_platt=True,
            )
            grid_rows.append((arch_name, l2, res))
            if res["balanced_accuracy_mean"] > best_bal:
                best_bal = res["balanced_accuracy_mean"]
                best_cfg = (arch_name, num_c, cat_c, mfs, l2, res)

    best_arch, best_num, best_cat, best_mfs, best_l2, _ = best_cfg
    # Re-evaluate best config with full 5x5 CV for the ablation table
    best_res = evaluate_anfis_cv(
        df, y, n_splits=5, n_repeats=5,
        use_target_encoding=True,
        numeric_cols=best_num,
        cat_cols=best_cat,
        log1p_cols=["credit_amount", "month_duration"],
        n_mfs_per_input=best_mfs,
        l2_reg=best_l2,
        bad_weight="balanced",
        max_epochs=25,
        early_stopping=True,
        init_mode="quantile",
        use_platt=True,
    )

    print("\nTop 5 ANFIS configurations by Balanced Accuracy:", flush=True)
    for a_name, l2, res in sorted(grid_rows, key=lambda x: x[2]["balanced_accuracy_mean"], reverse=True)[:5]:
        print(f"  {a_name:<42} l2={l2:<5} | "
              f"BalAcc={res['balanced_accuracy_mean']*100:.2f}% | "
              f"Acc={res['accuracy_mean']*100:.2f}% | "
              f"GoodRec={res['good_recall_mean']*100:.2f}% | "
              f"BadRec={res['bad_recall_mean']*100:.2f}% | "
              f"AUC={res['auc_mean']:.3f}", flush=True)

    # (best_res already evaluated on 5x5 CV above)
    ablation_rows.append((f"5. + CV-tuned arch ({best_arch}, l2={best_l2})", best_res))

    print(f"\n=== 3. FULL 5x5 CV COMPARISON (Best ANFIS: {best_arch}, l2={best_l2}) ===", flush=True)
    summary_df, details = run_full_cv_comparison(
        data_path="data/german_credit_data.csv",
        n_splits=5,
        n_repeats=5,
        anfis_numeric_cols=best_num,
        anfis_cat_cols=best_cat,
        anfis_log1p_cols=["credit_amount", "month_duration"],
        anfis_mfs=best_mfs,
        anfis_l2_reg=best_l2,
        anfis_bad_weight="balanced",
    )

    summary_df.to_csv("results/cv_comparison.csv", index=False)
    print("\nSaved -> results/cv_comparison.csv")

    print("\n" + "=" * 95)
    print(f"{'Model':<30} {'Accuracy':>15} {'Bal Acc':>15} {'Good Rec':>15} {'Bad Rec':>15} {'AUC':>13}")
    print("-" * 95)
    for _, r in summary_df.iterrows():
        print(
            f"{r['Model']:<30} "
            f"{fmt(r['accuracy_mean'], r['accuracy_std']):>15} "
            f"{fmt(r['balanced_accuracy_mean'], r['balanced_accuracy_std']):>15} "
            f"{fmt(r['good_recall_mean'], r['good_recall_std']):>15} "
            f"{fmt(r['bad_recall_mean'], r['bad_recall_std']):>15} "
            f"{fmt(r['auc_mean'], r['auc_std'], pct=False):>13}"
        )
    print("=" * 95)
    print(f"Mean ACO weights across 25 folds: {[round(x, 3) for x in details['aco_weights_mean']]}")
    print(f"Mean QP  weights across 25 folds: {[round(x, 3) for x in details['qp_weights_mean']]}")

    # Write results/EXPERIMENTS.md
    md = [
        "# ANFIS & Ensemble Experiments (5x5 Repeated Stratified CV)\n",
        "All numbers below are out-of-sample means +/- std across **25 folds** (5-fold CV x 5 repeats).",
        "Thresholds and Platt calibration are fitted strictly on **inner out-of-fold predictions**",
        "to maximise Balanced Accuracy subject to `Good recall in [0.70, 0.80]`.\n",
        "## 1. ANFIS Ablation Study\n",
        "| Step | Accuracy | Balanced Acc | Good Recall | Bad Recall | AUC |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for label, res in ablation_rows:
        md.append(
            f"| {label} | {fmt(res['accuracy_mean'], res['accuracy_std'])} | "
            f"{fmt(res['balanced_accuracy_mean'], res['balanced_accuracy_std'])} | "
            f"{fmt(res['good_recall_mean'], res['good_recall_std'])} | "
            f"{fmt(res['bad_recall_mean'], res['bad_recall_std'])} | "
            f"{fmt(res['auc_mean'], res['auc_std'], pct=False)} |"
        )

    md.extend([
        "\n## 2. Full Model Comparison (Same Protocol & Threshold Rule)\n",
        "| Model | Accuracy | Balanced Acc | Good Recall | Bad Recall | AUC |",
        "|---|---:|---:|---:|---:|---:|",
    ])
    for _, r in summary_df.iterrows():
        md.append(
            f"| {r['Model']} | {fmt(r['accuracy_mean'], r['accuracy_std'])} | "
            f"{fmt(r['balanced_accuracy_mean'], r['balanced_accuracy_std'])} | "
            f"{fmt(r['good_recall_mean'], r['good_recall_std'])} | "
            f"{fmt(r['bad_recall_mean'], r['bad_recall_std'])} | "
            f"{fmt(r['auc_mean'], r['auc_std'], pct=False)} |"
        )

    md.extend([
        "\n## 3. Selected ANFIS Configuration",
        f"- **Architecture**: `{best_arch}` (<= 32 rules)",
        f"- **Numeric inputs (log1p + MinMax)**: `{best_num}`",
        f"- **Categorical inputs (smoothed target-rate)**: `{best_cat}`",
        f"- **Regularization**: `l2_reg = {best_l2}`",
        f"- **Class weighting**: `bad_weight = 'balanced'` (~2.33x on Bad samples)",
        f"- **Mean ACO weights (LR, SVM, NN)**: `{[round(x, 3) for x in details['aco_weights_mean']]}`",
        f"- **Mean QP weights (LR, SVM, NN)**: `{[round(x, 3) for x in details['qp_weights_mean']]}`",
    ])

    with open("results/EXPERIMENTS.md", "w", encoding="utf-8") as f:
        f.write("\n".join(md) + "\n")
    print("Saved -> results/EXPERIMENTS.md")


if __name__ == "__main__":
    main()
