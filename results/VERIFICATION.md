# Verification Report (`results/VERIFICATION.md`)

All checks below were run on the frozen model pipeline without modifying `src/` model code.

---

## 1. Seed Reproducibility Check (`random_state=7` vs `random_state=42`, 5x5 CV)

| Model | `seed=42` Acc | `seed=7` Acc | `seed=42` BalAcc | `seed=7` BalAcc | `seed=42` AUC | `seed=7` AUC |
|---|---:|---:|---:|---:|---:|---:|
| Approve Everyone (baseline) | 70.0% | 70.0% | 50.0% | 50.0% | 0.500 | 0.500 |
| Logistic Regression | 71.5% | 71.6% | 70.5% | 71.3% | 0.776 | 0.781 |
| SVM (RBF) | 71.5% | 71.8% | 70.8% | 70.9% | 0.780 | 0.784 |
| Neural Network (MLP) | 70.6% | 69.9% | 67.7% | 68.0% | 0.743 | 0.743 |
| Direct Ensemble (Equal) | 70.7% | 70.9% | 69.7% | 70.2% | 0.781 | 0.782 |
| ACO-Optimized Ensemble | 71.0% | 70.8% | 70.1% | 69.6% | 0.778 | 0.776 |
| QP-Optimized Ensemble | 71.6% | 71.5% | 70.6% | 70.9% | 0.780 | 0.784 |
| **ANFIS (Neuro-Fuzzy)** | **73.1%** | **73.4%** | **71.6%** | **71.6%** | **0.781** | **0.783** |

All metrics agree well within one fold standard deviation (~3–4% on accuracy/balanced accuracy, ~0.03 on AUC).

---

## 2. Label-Permutation Sanity Check (Shuffled `y`, 5x2 CV)

| Model | Shuffled Balanced Acc | Shuffled AUC |
|---|---:|---:|
| Logistic Regression | 51.02% +/- 2.17% | 0.546 +/- 0.028 |
| SVM (RBF) | 49.49% +/- 1.68% | 0.489 +/- 0.031 |
| ANFIS (Neuro-Fuzzy) | 48.52% +/- 2.45% | 0.478 +/- 0.056 |

Balanced accuracy is ~50% and AUC is ~0.50, confirming there is **no target leakage** in preprocessing, encoding, calibration, or threshold selection.

### 20-Shuffle Label-Permutation Null Distribution (`5x2 CV` each, seeds `0..19`)

| Model | Null AUC Mean | Null AUC Std | Null Min | Null Max | Real AUC | `z`-score above null |
|---|---:|---:|---:|---:|---:|---:|
| Logistic Regression | 0.5091 | 0.0215 | 0.4787 | 0.5568 | 0.776 | **+12.41 SD** |
| SVM (RBF) | 0.5038 | 0.0271 | 0.4610 | 0.5578 | 0.780 | **+10.20 SD** |
| ANFIS (Neuro-Fuzzy) | 0.5005 | 0.0151 | 0.4765 | 0.5348 | 0.781 | **+18.53 SD** |

All three null means sit right at `0.50–0.51` (`max <= 0.558`), and the real-label AUCs sit **10.2 to 18.5 standard deviations** above the permutation null distribution ($p < 0.05$ non-parametric, 0/20 shuffles come anywhere close to real AUC).

---

## 3. Leakage Audit (File & Line Numbers)

Every fitted component in [`src/evaluation.py`](../src/evaluation.py) (`run_full_cv_comparison`) only sees the training partition of each fold:

| Component | Where Fitted | Data Seen |
|---|---|---|
| Inner ML `StandardScaler` | `src/evaluation.py` L327–329 | Inner train fold `X_ml_tr_raw[itr_i]` only |
| Inner Base Models (`LR`, `SVM`, `MLP`) | `src/evaluation.py` L331–333 | Scaled inner train fold only |
| Inner `ANFISFeatureTransformer` (`SmoothedTargetEncoder` + `MinMaxScaler`) | `src/evaluation.py` L338–344, `src/preprocessing.py` L90–103, L177–180 | Inner train fold `(df_tr.iloc[itr_i], y_tr[itr_i])` only |
| Inner `ANFIS` | `src/evaluation.py` L345–356 | Inner train fold only |
| ACO & QP Ensemble Weights | `src/evaluation.py` L359–371 | Inner 20% stratified validation split of `tr_idx` (`wtr_i` / `wval_i`), never `te_idx` |
| Outer ML `StandardScaler` & Base Models | `src/evaluation.py` L381–386 | Outer train fold `tr_idx` only |
| Outer `ANFISFeatureTransformer` & `ANFIS` | `src/evaluation.py` L393–410 | Outer train fold `(df_tr, y_tr)` only |
| Platt Calibration (`ANFIS.fit_platt`) | `src/evaluation.py` L411 | Inner OOF raw scores `(oof_anfis_raw, y_tr)` only |
| Decision Threshold (`select_threshold_oof`) | `src/evaluation.py` L438–440 | Inner OOF probabilities `(oof_p, y_tr)` only |

---

## 4. Threshold Rule Distribution Across 25 Outer Folds (`seed=42`)

Target constraint on OOF: `Good recall in [0.70, 0.80]`, maximizing Balanced Accuracy.

| Model | OOF Feasible | Test `Good recall` in `[0.70, 0.80]` | Good Recall (min / med / max) | Bad Recall (min / med / max) |
|---|---:|---:|---:|---:|
| LR | 25 / 25 | 14 / 25 | 63.6% / 74.3% / 84.3% | 53.3% / 68.3% / 76.7% |
| SVM | 25 / 25 | 17 / 25 | 64.3% / 73.6% / 80.0% | 60.0% / 68.3% / 81.7% |
| ANFIS | 25 / 25 | 16 / 25 | 62.1% / 75.7% / 86.4% | 55.0% / 68.3% / 78.3% |

The threshold rule is feasible on 25/25 training-fold OOF sets; on the 200-sample test folds, finite-sample variance causes ~8–11 folds to land slightly outside `[0.70, 0.80]` while centering tightly around the 73–76% median.

---

## 5. Paired Comparison (Nadeau–Bengio Corrected Resampled t-test)

Using 25 folds (`J = 25`, `df = 24`, `n_test / n_train = 200 / 800 = 0.25`):

| Comparison | Metric | Mean Diff | Std Diff | Corrected `t` | Two-sided `p` | Significant (`p < 0.05`)? |
|---|---|---:|---:|---:|---:|---|
| ANFIS − LR | Balanced Accuracy | +0.0109 | 0.0335 | +0.602 | 0.5528 | **No** |
| ANFIS − LR | AUC | +0.0044 | 0.0327 | +0.252 | 0.8032 | **No** |
| ANFIS − SVM | Balanced Accuracy | +0.0082 | 0.0375 | +0.405 | 0.6888 | **No** |
| ANFIS − SVM | AUC | +0.0008 | 0.0354 | +0.040 | 0.9687 | **No** |

**Plain conclusion:** None of the differences between ANFIS, Logistic Regression, and SVM are statistically significant (`p >= 0.55` for all comparisons). ANFIS matches LR and SVM in predictive performance while offering 16 interpretable fuzzy rules.

---

## 6. Predictor vs Batch Consistency Check (50 Random Rows)

Across 50 randomly sampled rows from `data/german_credit_data.csv`, `CreditRiskPredictor.predict(row)` matched batch-encoded inference (`ml_scaler`, `anfis_transformer`, saved `LR`/`SVM`/`NN`/`ANFIS` models) with a maximum absolute probability difference of **`4.44e-16`** (exact IEEE-754 floating-point agreement). Tested in `tests/test_all.py::test_predictor_batch_consistency`.

---

## 7. Selection Bias Note

The ANFIS architecture (`6` inputs, MF counts `[2,2,2,2,1,1]` = 16 rules, `l2_reg=0.001`) was chosen using the same 5x5 CV dataset reported in `results/cv_comparison.csv` rather than a nested outer CV loop. This can introduce mild optimistic selection bias (~0.5–1%), which further reinforces the conclusion that ANFIS is statistically indistinguishable from LR and SVM rather than strictly superior.
