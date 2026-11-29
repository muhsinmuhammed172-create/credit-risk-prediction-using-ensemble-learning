# ANFIS & Ensemble Experiments (5x5 Repeated Stratified CV)

All numbers below are out-of-sample means +/- std across **25 folds** (5-fold CV x 5 repeats).
Thresholds and Platt calibration are fitted strictly on **inner out-of-fold predictions**
to maximise Balanced Accuracy subject to `Good recall in [0.70, 0.80]`.

## 1. ANFIS Ablation Study

| Step | Accuracy | Balanced Acc | Good Recall | Bad Recall | AUC |
|---|---:|---:|---:|---:|---:|
| 1. Legacy 4-feat (ordinal, minmax init, unweighted, l2=1e-3) | 66.9% +/- 3.3% | 60.2% +/- 2.9% | 77.1% +/- 5.3% | 43.3% +/- 5.7% | 0.652 +/- 0.035 |
| 2. + Target-rate encoding + log1p(amount, duration) [5 feats, 32 rules] | 70.4% +/- 3.7% | 68.1% +/- 3.1% | 73.9% +/- 5.5% | 62.4% +/- 5.0% | 0.729 +/- 0.038 |
| 3. + Quantile MF init + Adam + Early Stopping | 72.4% +/- 3.7% | 70.6% +/- 3.2% | 75.0% +/- 5.6% | 66.3% +/- 5.9% | 0.758 +/- 0.034 |
| 4. + Class-weighted LSE (balanced) + Platt calibration | 72.2% +/- 3.2% | 70.6% +/- 3.2% | 74.7% +/- 4.4% | 66.6% +/- 5.7% | 0.759 +/- 0.034 |
| 5. + CV-tuned arch (6-in [2,2,2,2,1,1] (16 rules, +years_emp), l2=0.001) | 73.1% +/- 4.0% | 71.6% +/- 3.2% | 75.3% +/- 6.3% | 67.9% +/- 5.8% | 0.781 +/- 0.031 |

## 2. Full Model Comparison (Same Protocol & Threshold Rule)

| Model | Accuracy | Balanced Acc | Good Recall | Bad Recall | AUC |
|---|---:|---:|---:|---:|---:|
| Approve Everyone (baseline) | 70.0% +/- 0.0% | 50.0% +/- 0.0% | 100.0% +/- 0.0% | 0.0% +/- 0.0% | 0.500 +/- 0.000 |
| Logistic Regression | 71.5% +/- 3.4% | 70.5% +/- 2.9% | 72.9% +/- 5.7% | 68.1% +/- 6.2% | 0.776 +/- 0.033 |
| SVM (RBF) | 71.5% +/- 3.6% | 70.8% +/- 3.3% | 72.7% +/- 5.1% | 68.8% +/- 5.6% | 0.780 +/- 0.034 |
| Neural Network (MLP) | 70.6% +/- 3.5% | 67.7% +/- 3.4% | 74.9% +/- 5.5% | 60.4% +/- 7.0% | 0.743 +/- 0.036 |
| Direct Ensemble (Equal) | 70.7% +/- 3.5% | 69.7% +/- 2.6% | 72.3% +/- 6.1% | 67.1% +/- 6.0% | 0.781 +/- 0.033 |
| ACO-Optimized Ensemble | 71.0% +/- 3.2% | 70.1% +/- 3.3% | 72.2% +/- 5.5% | 68.1% +/- 8.1% | 0.778 +/- 0.034 |
| QP-Optimized Ensemble | 71.6% +/- 3.4% | 70.6% +/- 3.3% | 73.2% +/- 5.2% | 68.0% +/- 6.3% | 0.780 +/- 0.033 |
| ANFIS (Neuro-Fuzzy) | 73.1% +/- 4.0% | 71.6% +/- 3.2% | 75.3% +/- 6.3% | 67.9% +/- 5.8% | 0.781 +/- 0.031 |

## 3. Selected ANFIS Configuration
- **Architecture**: `6-in [2,2,2,2,1,1] (16 rules, +years_emp)` (<= 32 rules)
- **Numeric inputs (log1p + MinMax)**: `['credit_amount', 'month_duration']`
- **Categorical inputs (smoothed target-rate)**: `['status_account', 'credit_history', 'status_savings', 'years_employment']`
- **Regularization**: `l2_reg = 0.001`
- **Class weighting**: `bad_weight = 'balanced'` (~2.33x on Bad samples)
- **Mean ACO weights (LR, SVM, NN)**: `[0.662, 0.118, 0.22]`
- **Mean QP weights (LR, SVM, NN)**: `[0.244, 0.756, 0.0]`
