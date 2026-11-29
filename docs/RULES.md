# ANFIS Fuzzy Rules & Interpretability Guide (`docs/RULES.md`)

Model: 5-Layer First-Order Sugeno ANFIS (`models/anfis_model.json`), **6 inputs**, MF counts **`[2, 2, 2, 2, 1, 1]` = 16 rules**, `l2_reg = 0.001`, class-weighted LSE (`balanced`), Adam premise updates, Platt-calibrated to `P(Good)` in `(0, 1)`.

---

## 1. All 16 Rules (`ANFIS.format_rules` Output)

Sorted by average normalized firing strength ($\bar{w}$) across all 1,000 rows:

```text
Rule 13 (strength=0.075, bias=+6.028): IF log1p_credit_amount is High AND log1p_month_duration is High AND status_account_rate is Low AND credit_history_rate is Low
Rule  5 (strength=0.072, bias=-4.976): IF log1p_credit_amount is Low AND log1p_month_duration is High AND status_account_rate is Low AND credit_history_rate is Low
Rule  1 (strength=0.070, bias=-1.124): IF log1p_credit_amount is Low AND log1p_month_duration is Low AND status_account_rate is Low AND credit_history_rate is Low
Rule  9 (strength=0.069, bias=+1.380): IF log1p_credit_amount is High AND log1p_month_duration is Low AND status_account_rate is Low AND credit_history_rate is Low
Rule 15 (strength=0.068, bias=+3.698): IF log1p_credit_amount is High AND log1p_month_duration is High AND status_account_rate is High AND credit_history_rate is Low
Rule  3 (strength=0.068, bias=+1.777): IF log1p_credit_amount is Low AND log1p_month_duration is Low AND status_account_rate is High AND credit_history_rate is Low
Rule  7 (strength=0.067, bias=+3.309): IF log1p_credit_amount is Low AND log1p_month_duration is High AND status_account_rate is High AND credit_history_rate is Low
Rule 11 (strength=0.066, bias=+0.461): IF log1p_credit_amount is High AND log1p_month_duration is Low AND status_account_rate is High AND credit_history_rate is Low
Rule 16 (strength=0.059, bias=+0.179): IF log1p_credit_amount is High AND log1p_month_duration is High AND status_account_rate is High AND credit_history_rate is High
Rule  4 (strength=0.058, bias=-3.727): IF log1p_credit_amount is Low AND log1p_month_duration is Low AND status_account_rate is High AND credit_history_rate is High
Rule  8 (strength=0.057, bias=-3.875): IF log1p_credit_amount is Low AND log1p_month_duration is High AND status_account_rate is High AND credit_history_rate is High
Rule 12 (strength=0.057, bias=+2.324): IF log1p_credit_amount is High AND log1p_month_duration is Low AND status_account_rate is High AND credit_history_rate is High
Rule 14 (strength=0.055, bias=+2.828): IF log1p_credit_amount is High AND log1p_month_duration is High AND status_account_rate is Low AND credit_history_rate is High
Rule  6 (strength=0.053, bias=-2.078): IF log1p_credit_amount is Low AND log1p_month_duration is High AND status_account_rate is Low AND credit_history_rate is High
Rule  2 (strength=0.053, bias=+2.250): IF log1p_credit_amount is Low AND log1p_month_duration is Low AND status_account_rate is Low AND credit_history_rate is High
Rule 10 (strength=0.052, bias=+3.756): IF log1p_credit_amount is High AND log1p_month_duration is Low AND status_account_rate is Low AND credit_history_rate is High
```

*(Inputs 5 and 6 — `status_savings_rate` and `years_employment_rate` — each have 1 `Any` membership function, so they do not split the rules in the IF part, but they still enter every rule's linear Sugeno consequent $f_r$.)*

---

## 2. Membership Functions in Original Units

### Numeric Inputs (inverted via $\text{expm1}(\text{min} + x_{\text{norm}} \cdot \text{range})$)

| Input | Fuzzy Set | Center (norm) | Sigma (norm) | Center (Original Units) | 1-Sigma Band (Original Units) |
|---|---|---:|---:|---:|---|
| `log1p_credit_amount` | **Low** | 0.3955 | 0.4247 | **1,372 DM** | [221, 8,508] DM |
| `log1p_credit_amount` | **High** | 0.6479 | 0.4247 | **4,059 DM** | [654, 25,165] DM |
| `log1p_month_duration` | **Low** | 0.3820 | 0.4247 | **12.0 months** | [3.5, 36.6] months |
| `log1p_month_duration` | **High** | 0.6434 | 0.4247 | **24.0 months** | [7.6, 71.3] months |

### Target-Encoded Categorical Inputs (higher `rate` = higher `P(good)` = safer)

| Input | Fuzzy Set | Center (norm) | Sigma (norm) | Good-Rate Center (Default Rate) |
|---|---|---:|---:|---:|
| `status_account_rate` | **Low** | 0.0000 | 0.4247 | 0.5178 (48.2% default) |
| `status_account_rate` | **High** | 1.0000 | 0.4247 | 0.8618 (13.8% default) |
| `credit_history_rate` | **Low** | 0.6334 | 0.4247 | 0.6790 (32.1% default) |
| `credit_history_rate` | **High** | 1.0000 | 0.4247 | 0.8278 (17.2% default) |
| `status_savings_rate` | **Any** | 0.0000 | 0.5467 | 0.6508 (34.9% default) |
| `years_employment_rate` | **Any** | 0.4488 | 0.5364 | 0.6857 (31.4% default) |

#### Which Categories Fall in `Low` vs `High`?

- **`status_account_rate`:**
  - **Low:** `< 0 DM` (emp. default 49.3%, smoothed good-rate 0.518, norm 0.000), `0 to < 200 DM` (emp. default 39.0%, smoothed 0.616, norm 0.285)
  - **High:** `>= 200 DM` (emp. default 22.2%, smoothed 0.779, norm 0.761), `no checking account` (emp. default 11.7%, smoothed 0.862, norm 1.000)
- **`credit_history_rate`:**
  - **Low:** `no credits taken/ all credits paid back duly` (emp. default 62.5%, smoothed 0.422, norm 0.000), `all credits at this bank paid back duly` (emp. default 57.1%, smoothed 0.479, norm 0.140), `existing credits paid back duly till now` (emp. default 31.9%, smoothed 0.679, norm 0.633), `delay in paying off in the past` (emp. default 31.8%, smoothed 0.699, norm 0.682)
  - **High:** `critical account/ other credits existing (not at this bank)` (emp. default 17.1%, smoothed 0.828, norm 1.000)
- **`status_savings_rate` (all `Any`):** `< 100 DM` (36.0% bad), `100 to < 500 DM` (33.0% bad), `unknown/ no savings account` (17.5% bad), `500 to < 1000 DM` (17.5% bad), `>= 1000 DM` (12.5% bad).
- **`years_employment_rate` (all `Any`):** `< 1 year` (40.7% bad), `unemployed` (37.1% bad), `1 to < 4 years` (30.7% bad), `4 to < 7 years` (22.4% bad), `>= 7 years` (25.3% bad).

### Early Stopping & Premise Parameters (Before vs After Training)

- **Early-stopping best epoch:** **Epoch 1** (of 9 epochs recorded in `val_history`; `patience = 8`, `val_mse = 0.245677`).
- **Did Adam change the premise parameters?** **No.** Because Epoch 1 (initial quantile MFs + LSE) already achieved the lowest validation MSE, early stopping restored the Epoch-1 snapshot after 8 non-improving epochs. Every MF's final centre and sigma is identical to its initial value (`Diff = 0.000000`).
- **Are MF centres exact data quartiles?** **Yes** — they match the exact 25th/75th percentiles (and median for 1-MF inputs) of the internal early-stopping training split (`ES_Tr`, 85% of the 800-row training set = 680 rows).

| Input | MF | Init `c` | Final `c` | Diff `c` | Init `sigma` | Final `sigma` | Diff `sigma` | `ES_Tr` Q25/Q75 (or Med) |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| `log1p_credit_amount` | Low | 0.395511 | 0.395511 | 0.000000 | 0.424661 | 0.424661 | 0.000000 | 0.395511 |
| `log1p_credit_amount` | High | 0.647917 | 0.647917 | 0.000000 | 0.424661 | 0.424661 | 0.000000 | 0.647917 |
| `log1p_month_duration` | Low | 0.381985 | 0.381985 | 0.000000 | 0.424661 | 0.424661 | 0.000000 | 0.381985 |
| `log1p_month_duration` | High | 0.643406 | 0.643406 | 0.000000 | 0.424661 | 0.424661 | 0.000000 | 0.643406 |
| `status_account_rate` | Low | 0.000000 | 0.000000 | 0.000000 | 0.424661 | 0.424661 | 0.000000 | 0.000000 |
| `status_account_rate` | High | 1.000000 | 1.000000 | 0.000000 | 0.424661 | 0.424661 | 0.000000 | 1.000000 |
| `credit_history_rate` | Low | 0.633440 | 0.633440 | 0.000000 | 0.424661 | 0.424661 | 0.000000 | 0.633440 |
| `credit_history_rate` | High | 1.000000 | 1.000000 | 0.000000 | 0.424661 | 0.424661 | 0.000000 | 1.000000 |
| `status_savings_rate` | Any | 0.000000 | 0.000000 | 0.000000 | 0.546698 | 0.546698 | 0.000000 | 0.000000 |
| `years_employment_rate` | Any | 0.448825 | 0.448825 | 0.000000 | 0.536408 | 0.536408 | 0.000000 | 0.448825 |

---

## 3. All 16 Rules: Plain-English IF, Mean Firing Strength, and Sugeno Consequents ($p_1 \dots p_6, r$)

Consequent equation: $f_r(x) = p_1 x_{\text{amt}} + p_2 x_{\text{dur}} + p_3 x_{\text{acct}} + p_4 x_{\text{hist}} + p_5 x_{\text{sav}} + p_6 x_{\text{emp}} + r$.
The **5 most active rules** (highest mean $\bar{w}$ on full data) are marked with **[TOP 5]**.

> **Note on interpreting consequent coefficients:** Individual Sugeno consequent coefficients ($p_1 \dots p_6, r$) interact non-linearly across overlapping rules via the normalised firing strengths $\bar{w}_r(x)$ and are **not independently interpretable** (for example, a positive slope in one rule can be offset by negative slopes or biases in neighbouring rules). Explain model behaviour through the **one-at-a-time sensitivity curves in Section 4** instead.

| Rule | Mean $\bar{w}$ | Plain-English IF | $p_1$ (Amt) | $p_2$ (Dur) | $p_3$ (Acct) | $p_4$ (Hist) | $p_5$ (Sav) | $p_6$ (Emp) | $r$ (Bias) |
|---:|---:|---|---:|---:|---:|---:|---:|---:|---:|
| **1** **[TOP 5]** | 0.070 | Small loan, short duration, risky checking, non-critical history | -8.225 | -4.022 | +1.820 | +2.783 | +4.126 | +4.761 | -1.124 |
| **2** | 0.053 | Small loan, short duration, risky checking, critical/good history | +2.568 | -6.981 | -3.059 | -0.332 | +0.587 | -4.527 | +2.250 |
| **3** | 0.068 | Small loan, short duration, healthy/no checking, non-critical history | -0.468 | -2.145 | +0.798 | -2.530 | +0.486 | +1.288 | +1.777 |
| **4** | 0.058 | Small loan, short duration, healthy/no checking, critical/good history | +1.617 | -6.581 | +6.626 | -1.499 | -2.279 | -3.447 | -3.727 |
| **5** **[TOP 5]** | 0.072 | Small loan, long duration, risky checking, non-critical history | +9.359 | -4.758 | +5.668 | -4.674 | -4.033 | +0.018 | -4.976 |
| **6** | 0.053 | Small loan, long duration, risky checking, critical/good history | +9.864 | +0.345 | -1.260 | +0.345 | -3.381 | +5.326 | -2.078 |
| **7** | 0.067 | Small loan, long duration, healthy/no checking, non-critical history | +1.396 | +0.846 | +0.820 | -10.752 | -1.129 | -6.084 | +3.309 |
| **8** | 0.057 | Small loan, long duration, healthy/no checking, critical/good history | +5.156 | -2.149 | +10.282 | +3.108 | +4.256 | +2.310 | -3.875 |
| **9** **[TOP 5]** | 0.069 | Large loan, short duration, risky checking, non-critical history | -2.549 | +11.153 | -1.443 | +2.529 | -4.491 | -0.861 | +1.380 |
| **10** | 0.052 | Large loan, short duration, risky checking, critical/good history | -4.893 | +6.001 | +6.846 | -0.289 | +1.610 | -1.046 | +3.756 |
| **11** | 0.066 | Large loan, short duration, healthy/no checking, non-critical history | -4.723 | +1.212 | -6.849 | +11.445 | +0.278 | +4.716 | +0.461 |
| **12** | 0.057 | Large loan, short duration, healthy/no checking, critical/good history | +0.597 | +0.371 | -3.490 | -0.330 | -1.057 | -6.055 | +2.324 |
| **13** **[TOP 5]** | 0.075 | Large loan, long duration, risky checking, non-critical history | -6.209 | +0.441 | -6.590 | +0.145 | +6.157 | -3.436 | +6.028 |
| **14** | 0.055 | Large loan, long duration, risky checking, critical/good history | -8.749 | -2.692 | +0.633 | +0.762 | +0.565 | +0.037 | +2.828 |
| **15** **[TOP 5]** | 0.069 | Large loan, long duration, healthy/no checking, non-critical history | +0.092 | +1.537 | -2.383 | +4.019 | +1.028 | +2.434 | +3.698 |
| **16** | 0.059 | Large loan, long duration, healthy/no checking, critical/good history | -5.923 | -5.276 | -0.456 | +0.445 | -1.437 | +6.742 | +0.179 |

---

## 4. Direction Sanity Check (One-at-a-Time Perturbation on Median Applicant)

Median baseline `P(Good) = 0.7930`:

- **Duration (`month_duration`):** `6m -> 0.8442`, `12m -> 0.8092`, `24m -> 0.7834`, `48m -> 0.7636`, `60m -> 0.7570`.
  - **Check:** Strictly monotone decreasing — longer duration always lowers `P(Good)`.
- **Credit Amount (`credit_amount`):** `500 DM -> 0.7476`, `1500 DM -> 0.8015`, `3000 DM -> 0.7796`, `8000 DM -> 0.6530`, `15000 DM -> 0.4920`.
  - **Flagged anomaly:** Very small loans (`500 DM`, `0.7476`) score slightly *lower* than `1500 DM` (`0.8015`), before dropping sharply for larger amounts (`8000–15000 DM`).
- **Checking Account (`status_account`):** `< 0 DM -> 0.5951`, `0 to < 200 DM -> 0.6561`, `>= 200 DM -> 0.7569`, `no checking account -> 0.7930`.
  - **Check:** Strictly monotone increasing with lower default rate.
- **Credit History (`credit_history`):** `no credits taken -> 0.5967`, `all credits at this bank paid back duly -> 0.6462`, `existing credits paid back duly till now -> 0.7930`, `delay in paying off in the past -> 0.8046`, `critical account -> 0.8688`.
  - **Flagged anomaly:** `delay in paying off in the past` (`0.8046`) scores 0.012 higher than `existing credits paid back duly till now` (`0.7930`), reflecting their nearly identical empirical default rates (`31.82%` vs `31.89%`) plus smoothing.
- **Savings Account (`status_savings`, ordered by empirical default rate):** `< 100 DM -> 0.7930`, `100 to < 500 DM -> 0.7932`, `unknown/ no savings account -> 0.8163`, `500 to < 1000 DM -> 0.8190`, `>= 1000 DM -> 0.8244`.
  - **Check:** Strictly monotone non-decreasing as empirical default rate drops.
- **Years of Employment (`years_employment`, ordered by empirical default rate):** `< 1 year -> 0.7144`, `unemployed -> 0.7231`, `1 to < 4 years -> 0.7930`, `4 to < 7 years -> 0.8379`, `>= 7 years -> 0.8661`.
  - **Check:** Strictly monotone increasing by empirical default rate (`< 1 year` has 40.7% empirical default vs `unemployed` 37.1% in the 1994 dataset, so `< 1 year` scores slightly lower than `unemployed`; not strictly monotone by raw tenure order).
- **Credit Amount 20-Point Sweep (`250 DM` to `18,000 DM`):**
  - `250.00 -> 0.6440`, `1,184.21 -> 0.7993` (peak), `2,118.42 -> 0.7962`, `3,052.63 -> 0.7785`, `3,986.84 -> 0.7565`, `4,921.05 -> 0.7328`, `5,855.26 -> 0.7086`, `6,789.47 -> 0.6842`, `7,723.68 -> 0.6601`, `8,657.89 -> 0.6363`, `9,592.11 -> 0.6131`, `10,526.32 -> 0.5905`, `11,460.53 -> 0.5685`, `12,394.74 -> 0.5473`, `13,328.95 -> 0.5268`, `14,263.16 -> 0.5070`, `15,197.37 -> 0.4880`, `16,131.58 -> 0.4698`, `17,065.79 -> 0.4522`, `18,000.00 -> 0.4354`.
  - **Check:** Rises from `250 DM` (`0.6440`) to a peak at `1,184 DM` (`0.7993`), then **strictly monotone decreasing** all the way to `18,000 DM` (`0.4354`).

> **Important limitation flagged:** Because `l2_reg = 0.001` is small, individual Sugeno consequent slopes $p_{r,j}$ can be large in magnitude (up to $\pm 11$), which can cause local linear extrapolation at extreme feature corners (e.g., all inputs at `0.0` or `1.0`). See the Risky worked example below.

---

## 5. Three Worked Examples

1. **Safe Applicant** (`no checking account`, `9m`, `1,200 DM`, `>= 1000 DM` savings, `>= 7 yrs` employment, `critical account`):
   - `raw_y = +0.7934` -> Platt `P(Good) = 0.8485` (**Low Risk**, **Good**; Ensemble `P(Good) = 0.9539`)
   - Top fired rules:
     - **Rule 4** ($\bar{w} = 0.1807$, $f = -5.5615$, contrib $= -1.0051$): Small loan, short duration, healthy checking, critical history
     - **Rule 12** ($\bar{w} = 0.1450$, $f = -8.2874$, contrib $= -1.2018$): Large loan, short duration, healthy checking, critical history
     - **Rule 8** ($\bar{w} = 0.1284$, $f = +17.3637$, contrib $= +2.2302$): Small loan, long duration, healthy checking, critical history
     - **Rule 3** ($\bar{w} = 0.1245$, $f = +1.0544$, contrib $= +0.1313$): Small loan, short duration, healthy checking, non-critical history
   - All 16 weighted rules sum to `raw_y = 0.7934`, which Platt scaling maps to `84.9%` Good probability.

2. **Risky Applicant** (`< 0 DM` checking, `60m`, `15,000 DM`, `< 100 DM` savings, `unemployed`, `no credits taken`):
   - `raw_y = +0.4672` -> Platt `P(Good) = 0.6573` (**Medium-High Risk**; Ensemble `P(Good) = 0.3622` -> **Bad**)
   - Top fired rules:
     - **Rule 13** ($\bar{w} = 0.3422$, $f = +0.4023$, contrib $= +0.1377$): Large loan, long duration, risky checking, non-critical history
     - **Rule 5** ($\bar{w} = 0.1873$, $f = -0.8222$, contrib $= -0.1540$): Small loan, long duration, risky checking, non-critical history
     - **Rule 9** ($\bar{w} = 0.1688$, $f = +10.0669$, contrib $= +1.6997$): Large loan, short duration, risky checking, non-critical history
     - **Rule 1** ($\bar{w} = 0.0924$, $f = -12.7618$, contrib $= -1.1797$): Small loan, short duration, risky checking, non-critical history
   - **Honest note:** ANFIS puts this extreme corner applicant at `0.6573` (just above the `0.640` threshold, `Medium-High Risk`) whereas the ML ensemble gives `0.3622` (`Bad`). This happens because Rule 9's large positive duration slope (`+11.153`) extrapolates at `x_dur = 1.0`, partially offsetting Rule 1 and Rule 5.

3. **Borderline Applicant** (`0 to < 200 DM` checking, `24m`, `4,000 DM`, `100 to < 500 DM` savings, `1 to < 4 yrs` employment, `existing credits paid back duly`):
   - `raw_y = +0.4311` -> Platt `P(Good) = 0.6301` (**Medium-High Risk**, **Bad** under `0.640` threshold; Ensemble `P(Good) = 0.8144` -> **Good**)
   - Top fired rules:
     - **Rule 13** ($\bar{w} = 0.1348$, $f = -0.9801$, contrib $= -0.1322$)
     - **Rule 5** ($\bar{w} = 0.1136$, $f = -3.3666$, contrib $= -0.3823$)
     - **Rule 9** ($\bar{w} = 0.1116$, $f = +7.6866$, contrib $= +0.8576$)
     - **Rule 1** ($\bar{w} = 0.0940$, $f = -4.5662$, contrib $= -0.4290$)
   - Here the models genuinely disagree: ANFIS flags the combination of moderate checking (`0 to < 200 DM`), 24-month duration, and 4,000 DM as `Medium-High Risk` (`63.0%`), while the 48-feature ML ensemble leans `Good` (`81.4%`).

---

## 6. How to Explain ANFIS in a Viva (One-Page Summary)

- **What is ANFIS?**
  ANFIS (Adaptive Neuro-Fuzzy Inference System, Jang 1993) combines **fuzzy logic** (human-readable IF–THEN rules) with **neural-network learning** (tuning membership curves from data).
- **What are the 5 layers?**
  1. **Layer 1 (Fuzzification):** Converts each numeric input (e.g., loan duration = 24 months) into a membership degree between 0 and 1 for `Low` and `High` using Gaussian bell curves.
  2. **Layer 2 (Rule Firing Strength):** Multiplies the membership degrees of the inputs in each rule (product T-norm for `AND`). With 4 two-set inputs and 2 single-set inputs, there are $2 \times 2 \times 2 \times 2 \times 1 \times 1 = 16$ rules.
  3. **Layer 3 (Normalization):** Divides each rule's firing strength by the sum of all 16 rules ($\bar{w}_r = w_r / \sum_k w_k$) so the weights sum to 1.
  4. **Layer 4 (Sugeno Consequent):** Each rule computes a local linear score $f_r = p_1 x_1 + \dots + p_6 x_6 + r$ and multiplies it by $\bar{w}_r$.
  5. **Layer 5 (Summation + Platt Calibration):** Sums all 16 weighted rule outputs ($\hat{y} = \sum_r \bar{w}_r f_r$) and passes $\hat{y}$ through a 1D logistic curve (Platt scaling) fitted on out-of-fold predictions so the final output is a calibrated probability in $(0, 1)$.
- **Why is learning called "Hybrid"?**
  Each training epoch has two steps:
  1. **Forward pass:** Premise curves $(c, \sigma)$ are fixed, and the linear consequent parameters $(p, r)$ are solved in closed form using **class-weighted regularized Least Squares (LSE)** (Bad loans weighted ~2.33x so defaults are not ignored).
  2. **Backward pass:** Consequent parameters are fixed, and **Adam gradient descent** updates the Gaussian centers $c$ and widths $\sigma$, with early stopping on a 15% validation split.
- **What is the honest takeaway?**
  Under leak-free 5x5 cross-validation, our 16-rule ANFIS achieves **73.1% accuracy**, **71.6% balanced accuracy**, **75.3% Good recall**, **67.9% Bad recall**, and **0.781 AUC**. Statistically (Nadeau–Bengio corrected t-test, $p > 0.55$), it is indistinguishable from Logistic Regression (0.776 AUC) and SVM (0.780 AUC) — its contribution is **matching linear/kernel performance using only 16 interpretable fuzzy rules**.
