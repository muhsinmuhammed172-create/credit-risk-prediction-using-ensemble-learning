# Intelligent Credit Risk Assessment with Ensemble Learning, Swarm Intelligence, and Soft Computing

Final Year MCA Project — German Credit Dataset (`data/german_credit_data.csv`, 1000 rows, 20 raw features + `good`/`bad` target).

---

## 1. Project Overview

Credit risk assessment requires balancing overall accuracy with **Bad-class Recall** (catching defaulting applicants). This project integrates four complementary approaches:

1. **Machine Learning & Soft-Voting Ensemble:** Logistic Regression, Support Vector Machine (RBF), and Multi-Layer Perceptron Neural Network trained on 48 one-hot encoded & standardized features.
2. **Swarm Intelligence (ACO):** Ant Colony Optimization searches for voting weights optimizing `0.4 * Accuracy + 0.6 * Bad Recall` on a validation split.
3. **Mathematical Optimization (QP):** Quadratic Programming (`min 1/2 w^T Q w - alpha * c^T w` subject to `sum(w)=1, w >= 0`) as a benchmark against ACO. Because QP minimizes probability covariance minus accuracy reward, it does not optimize Bad Recall and can assign all weight to a single high-accuracy model.
4. **Soft Computing (ANFIS):** A 5-Layer first-order Sugeno Adaptive Neuro-Fuzzy Inference System with **16 rules** (`6` inputs with `[2, 2, 2, 2, 1, 1]` Gaussian MFs), trained with class-weighted regularized Least Squares + Adam premise optimization with early stopping, and Platt-calibrated to output a probability in `(0, 1)`.

---

## 2. ANFIS Design & Feature Engineering

- **Inputs (6 features -> 16 rules):**
  1. `log1p(credit_amount)` (2 MFs: Low / High)
  2. `log1p(month_duration)` (2 MFs: Low / High)
  3. `status_account_rate` — smoothed target-rate encoding `P(good | category)` (2 MFs: Low / High)
  4. `credit_history_rate` — smoothed target-rate encoding (2 MFs: Low / High)
  5. `status_savings_rate` — smoothed target-rate encoding (1 MF)
  6. `years_employment_rate` — smoothed target-rate encoding (1 MF)
- **Empirical data notes:**
  - `no checking account` has an **11.7% default rate** in this dataset (394 rows), making it a genuine low-risk pattern in the 1994 German Credit sample rather than an encoding bug.
  - `unknown/ no savings account` has a **17.5% default rate** (similar to `500 to < 1000 DM` at 17.5%), whereas hand-ordered ordinals previously placed it at `0` (worst). Fitting smoothed target-rate encoding inside each training fold fixes this without leakage.
- **Training & Calibration:**
  - MF centers initialized at quantiles (25th/75th percentiles for 2 MFs, median for 1 MF).
  - Class-weighted LSE (`balanced`, ~2.33x weight on Bad samples) + Adam (`lr=0.02`) + early stopping on 15% stratified validation split.
  - Platt scaling (`LogisticRegression`) fitted strictly on inner out-of-fold raw scores so outputs are probabilities in `(0, 1)`.

---

## 3. Fair Evaluation Protocol & 5x5 CV Benchmark

All models are evaluated under **5x5 Repeated Stratified Cross-Validation (25 folds)** in `src/evaluation.py`:
- Scalers, target-rate encoders, ACO/QP weights, and Platt calibration are fitted **strictly inside each training fold**.
- For every model, the decision threshold is chosen on **inner out-of-fold predictions only** by maximising `Balanced Accuracy = (Good Recall + Bad Recall) / 2` subject to `Good Recall in [0.70, 0.80]`.

| Model | Accuracy | Balanced Acc | Good Recall | Bad Recall | AUC |
|---|---:|---:|---:|---:|---:|
| Approve Everyone (baseline) | 70.0% +/- 0.0% | 50.0% +/- 0.0% | 100.0% +/- 0.0% | 0.0% +/- 0.0% | 0.500 +/- 0.000 |
| Logistic Regression | 71.5% +/- 3.4% | 70.5% +/- 2.9% | 72.9% +/- 5.7% | 68.1% +/- 6.2% | 0.776 +/- 0.033 |
| SVM (RBF) | 71.5% +/- 3.6% | 70.8% +/- 3.3% | 72.7% +/- 5.1% | 68.8% +/- 5.6% | 0.780 +/- 0.034 |
| Neural Network (MLP) | 70.6% +/- 3.5% | 67.7% +/- 3.4% | 74.9% +/- 5.5% | 60.4% +/- 7.0% | 0.743 +/- 0.036 |
| Direct Ensemble (Equal) | 70.7% +/- 3.5% | 69.7% +/- 2.6% | 72.3% +/- 6.1% | 67.1% +/- 6.0% | 0.781 +/- 0.033 |
| ACO-Optimized Ensemble | 71.0% +/- 3.2% | 70.1% +/- 3.3% | 72.2% +/- 5.5% | 68.1% +/- 8.1% | 0.778 +/- 0.034 |
| QP-Optimized Ensemble | 71.6% +/- 3.4% | 70.6% +/- 3.3% | 73.2% +/- 5.2% | 68.0% +/- 6.3% | 0.780 +/- 0.033 |
| **ANFIS (16 rules, Neuro-Fuzzy)** | **73.1% +/- 4.0%** | **71.6% +/- 3.2%** | **75.3% +/- 6.3%** | **67.9% +/- 5.8%** | **0.781 +/- 0.031** |

### Key Takeaways & Limitations
- **Statistical noise:** Fold standard deviations are ~3–4% on accuracy and ~0.03 on AUC; differences of 1–2 points between Logistic Regression, SVM, the ensembles, and ANFIS are within one standard deviation. ANFIS matches the top linear/kernel models while providing **16 human-readable fuzzy rules**.
- **Dataset limitations:** 1,000 historical German loans from 1994; not suitable for production lending without recalibration and fairness auditing across age and sex-related attributes.

---

## 4. Web App (`app.py`) & Screenshots

The Streamlit frontend (`streamlit run app.py`) loads pre-trained artifacts from `models/` without retraining and provides five tabs:
1. **Assess an applicant:** Grouped 20-field form with tooltips, Quick-fill presets (`Safe`, `Risky`, `Borderline`), Verdict card & probability gauge, ANFIS risk band, all-model opinions with disagreement/near-threshold warnings, plain-English ANFIS rules + membership chart + Logistic Regression feature contributions, live What-if sensitivity sliders, session history (last 10), and downloadable HTML report.
2. **Batch scoring:** Upload a 20-column CSV, validate schema & categories, score all rows, and download scored CSV.
3. **Model performance:** 5x5 CV table (`results/cv_comparison.csv`), ablation study, Nadeau–Bengio paired-test note, and diagnostic plots.
4. **Fuzzy rules:** Searchable table of all 16 Sugeno rules and learned Gaussian MF plots.
5. **About & privacy:** Methodology, limitations, and zero-persistence privacy note.

*(Add screenshots of the Assess, Results/What-if, and Fuzzy Rules tabs here before final submission.)*

---

## 5. Documentation & Verification

- [`results/VERIFICATION.md`](results/VERIFICATION.md) — `seed=7` vs `seed=42` reproducibility, label-permutation sanity check, line-by-line leakage audit, threshold feasibility across 25 folds, Nadeau–Bengio paired t-tests, and 50-row predictor consistency check.
- [`docs/RULES.md`](docs/RULES.md) — All 16 ANFIS rules, MF centers/sigmas in original units (DM, months, category default rates), direction sanity checks, 3 worked examples, and a one-page viva guide.
- [`results/EXPERIMENTS.md`](results/EXPERIMENTS.md) — 5-step ablation study and architecture/regularization CV results.

---

## 6. How to Run

```bash
# 1. Install dependencies
pip install -r requirements.txt

# 2. Train models and save artifacts for the web app
python train_and_save.py

# 3. Launch the Streamlit web app
streamlit run app.py

# 4. Run all tests (unit, consistency, and Streamlit UI smoke tests)
python tests/test_all.py
python tests/test_anfis.py
python tests/test_app.py

# 5. (Optional) Re-run 5x5 CV ablation & comparison -> results/cv_comparison.csv, results/EXPERIMENTS.md
python run_experiments.py
```
