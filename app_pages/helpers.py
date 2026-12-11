"""
Helper utilities, presets, plain-English rule descriptions, feature contributions,
HTML report generator, and batch CSV validator for the Streamlit frontend.
"""

from __future__ import annotations

import html
import numpy as np
import pandas as pd

from currency import INR_PER_DM, RATE_DATE, dm_to_inr, format_inr


# ---------------------------------------------------------------------------
# Quick-fill applicant presets (verified against data/german_credit_data.csv)
# ---------------------------------------------------------------------------

PRESETS: dict[str, dict] = {
    "Safe applicant": {
        "status_account": "no checking account",
        "month_duration": 9,
        "credit_history": "critical account/ other credits existing (not at this bank)",
        "purpose": "car (new)",
        "credit_amount": 1200,
        "status_savings": ">= 1000 DM",
        "years_employment": ">= 7 years",
        "payment_to_income_ratio": 2,
        "status_and_sex": "male : single",
        "secondary_obligor": "none",
        "residence_since": 4,
        "collateral": "real estate",
        "age": 40,
        "other_installment_plans": "none",
        "housing": "own",
        "n_credits": 1,
        "job": "skilled employee / official",
        "n_guarantors": 1,
        "telephone": "yes, registered under the customers name",
        "is_foreign_worker": "yes",
    },
    "Risky applicant": {
        "status_account": "< 0 DM",
        "month_duration": 60,
        "credit_history": "no credits taken/ all credits paid back duly",
        "purpose": "car (used)",
        "credit_amount": 15000,
        "status_savings": "< 100 DM",
        "years_employment": "unemployed",
        "payment_to_income_ratio": 4,
        "status_and_sex": "male : single",
        "secondary_obligor": "none",
        "residence_since": 1,
        "collateral": "no known property",
        "age": 25,
        "other_installment_plans": "bank",
        "housing": "free",
        "n_credits": 3,
        "job": "unskilled - non-resident",
        "n_guarantors": 1,
        "telephone": "none",
        "is_foreign_worker": "yes",
    },
    "Borderline applicant": {
        "status_account": "0 to < 200 DM",
        "month_duration": 24,
        "credit_history": "existing credits paid back duly till now",
        "purpose": "furniture/equipment",
        "credit_amount": 4000,
        "status_savings": "100 to < 500 DM",
        "years_employment": "1 to < 4 years",
        "payment_to_income_ratio": 3,
        "status_and_sex": "female : divorced/separated/married",
        "secondary_obligor": "none",
        "residence_since": 2,
        "collateral": "car or other",
        "age": 32,
        "other_installment_plans": "stores",
        "housing": "own",
        "n_credits": 2,
        "job": "skilled employee / official",
        "n_guarantors": 1,
        "telephone": "none",
        "is_foreign_worker": "yes",
    },
}


# ---------------------------------------------------------------------------
# Grouped input metadata with units & tooltips
# ---------------------------------------------------------------------------

INPUT_SECTIONS: list[tuple[str, list[tuple[str, str, str]]]] = [
    ("Loan details", [
        ("purpose", "Purpose of loan", "Primary reason for requesting credit."),
        ("credit_amount", "Credit amount (DM)", "Requested loan principal in Deutsche Marks (DM)."),
        ("month_duration", "Loan duration (months)", "Repayment period in months (4 to 72)."),
        ("payment_to_income_ratio", "Installment rate (% disposable income, 1-4)", "1 = lowest burden, 4 = highest burden."),
    ]),
    ("Financial standing", [
        ("status_account", "Checking account status", "Existing checking account balance; 'no checking account' has 11.7% default rate in this dataset."),
        ("status_savings", "Savings account / bonds", "Liquid savings cushion in DM."),
        ("credit_history", "Credit history", "Past repayment track record."),
        ("n_credits", "Existing credits at this bank", "Number of active loans at this bank (1 to 4)."),
        ("other_installment_plans", "Other installment plans", "Concurrent installment commitments (bank, stores, none)."),
    ]),
    ("Employment & housing", [
        ("years_employment", "Present employment since", "Length of current employment."),
        ("job", "Job category", "Skill and residency level."),
        ("housing", "Housing status", "Own, rent, or free."),
        ("residence_since", "Present residence since (years, 1-4)", "Years at current address (1 to 4)."),
        ("collateral", "Property / collateral", "Most valuable asset owned."),
    ]),
    ("Personal details", [
        ("age", "Age (years)", "Applicant age in years (19 to 75)."),
        ("status_and_sex", "Personal status and sex", "Marital status and sex (present in historical 1994 data)."),
        ("n_guarantors", "Dependents / maintenance", "Number of people liable to provide maintenance for (1 or 2)."),
        ("secondary_obligor", "Other debtors / guarantors", "Co-applicant or guarantor status."),
        ("telephone", "Telephone", "Registered telephone line."),
        ("is_foreign_worker", "Foreign worker", "Whether applicant is a foreign worker."),
    ]),
]

SLIDER_COLS = {"month_duration", "payment_to_income_ratio", "residence_since", "age", "n_credits", "n_guarantors"}


# ---------------------------------------------------------------------------
# Plain-English descriptions for the 16 ANFIS rules (from docs/RULES.md)
# ---------------------------------------------------------------------------

RULE_DESCRIPTIONS: dict[int, dict[str, str]] = {
    1:  {"if": "Small loan, short duration, risky checking, non-critical history",
         "dir": "Larger amount/duration push score down; better account/savings/employment push up."},
    2:  {"if": "Small loan, short duration, risky checking, critical/good history",
         "dir": "Longer duration pulls score down; higher amount/savings push it up."},
    3:  {"if": "Small loan, short duration, healthy/no checking, non-critical history",
         "dir": "Longer duration lowers score; healthy checking/employment/savings raise score."},
    4:  {"if": "Small loan, short duration, healthy/no checking, critical/good history",
         "dir": "Longer duration lowers score; stronger checking account raises score strongly."},
    5:  {"if": "Small loan, long duration, risky checking, non-critical history",
         "dir": "Negative bias (-4.98) and longer duration lower score; better checking raises it."},
    6:  {"if": "Small loan, long duration, risky checking, critical/good history",
         "dir": "Higher amount and employment push score up; negative bias pulls baseline down."},
    7:  {"if": "Small loan, long duration, healthy/no checking, non-critical history",
         "dir": "Positive bias (+3.31) offset by negative weights on history/employment."},
    8:  {"if": "Small loan, long duration, healthy/no checking, critical/good history",
         "dir": "Better checking, savings, history, and employment push score strongly up."},
    9:  {"if": "Large loan, short duration, risky checking, non-critical history",
         "dir": "Larger amount and lower savings push score down; positive bias (+1.38)."},
    10: {"if": "Large loan, short duration, risky checking, critical/good history",
         "dir": "Larger amount pulls score down; better checking and savings push it up."},
    11: {"if": "Large loan, short duration, healthy/no checking, non-critical history",
         "dir": "Larger amount pulls score down; better credit history and employment push up."},
    12: {"if": "Large loan, short duration, healthy/no checking, critical/good history",
         "dir": "Positive bias (+2.32); higher employment/checking coefficients balance other rules."},
    13: {"if": "Large loan, long duration, risky checking, non-critical history",
         "dir": "Large loan amount pulls score strongly down (-6.21); higher savings pushes up (+6.16)."},
    14: {"if": "Large loan, long duration, risky checking, critical/good history",
         "dir": "Both larger amount (-8.75) and longer duration (-2.69) pull score down."},
    15: {"if": "Large loan, long duration, healthy/no checking, non-critical history",
         "dir": "Positive bias (+3.70); better credit history, savings, and employment push up."},
    16: {"if": "Large loan, long duration, healthy/no checking, critical/good history",
         "dir": "Larger amount (-5.92) and longer duration (-5.28) pull score down; employment pushes up."},
}


def rule_num_from_label(rule_label: str) -> int:
    """Extract integer rule number from 'Rule 13' -> 13."""
    try:
        return int(str(rule_label).split()[-1])
    except (ValueError, IndexError):
        return 0


# ---------------------------------------------------------------------------
# Feature contribution helper (Logistic Regression log-odds contributions)
# ---------------------------------------------------------------------------

def compute_lr_contributions(pred, row: dict, top_k: int = 10) -> pd.DataFrame:
    """
    Compute exact per-feature log-odds contributions (coef_i * x_scaled_i)
    for the Logistic Regression base model.
    """
    X_sc = pred._encode_ml(row)[0]
    coefs = pred.art["lr"].coef_[0]
    cols = pred.art["feature_columns"]
    contrib = coefs * X_sc

    df_c = pd.DataFrame({
        "Feature": cols,
        "Contribution": contrib,
        "AbsContribution": np.abs(contrib),
    })
    df_c = df_c.sort_values("AbsContribution", ascending=False).head(top_k)
    return df_c[["Feature", "Contribution"]].sort_values("Contribution")


# ---------------------------------------------------------------------------
# Batch CSV validator
# ---------------------------------------------------------------------------

def validate_batch_df(df: pd.DataFrame, art: dict) -> tuple[list[str], list[str]]:
    """
    Validate an uploaded batch CSV against expected schema.
    Returns (errors, warnings).
    """
    errors: list[str] = []
    warnings: list[str] = []

    expected = set(art["numeric_cols"] + art["cat_cols"])
    missing = sorted(expected - set(df.columns))
    if missing:
        errors.append(f"Missing required columns ({len(missing)}): {', '.join(missing)}")
        return errors, warnings

    if len(df) == 0:
        errors.append("Uploaded CSV has 0 rows.")
        return errors, warnings

    for c in art["numeric_cols"]:
        if not pd.api.types.is_numeric_dtype(df[c]):
            coerced = pd.to_numeric(df[c], errors="coerce")
            if coerced.isna().any():
                errors.append(f"Column '{c}' contains non-numeric values.")

    for c in art["cat_cols"]:
        known = set(art["categories"][c])
        seen = set(df[c].astype(str).unique())
        unknown = sorted(seen - known)
        if unknown:
            warnings.append(
                f"Column '{c}' has unseen categories ({', '.join(unknown[:3])}); "
                "fallback defaults/prior will be used."
            )

    return errors, warnings


# ---------------------------------------------------------------------------
# Model opinions table helper (clean string formatting, no 'None' / NaN)
# ---------------------------------------------------------------------------

def build_opinions_table(res: dict) -> pd.DataFrame:
    """
    Build the All Model Opinions table with '—' instead of None/NaN and
    explicit QP weights (LR/SVM/MLP) in the QP-Optimized Ensemble row.
    """
    w = res["aco_weights"]
    wq = res["qp_weights"]
    qp_str = f"LR {wq[0]:.2f} / SVM {wq[1]:.2f} / MLP {wq[2]:.2f}"
    aco_str = f"LR {w[0]:.2f} / SVM {w[1]:.2f} / MLP {w[2]:.2f}"
    rows = [
        {
            "Model": "Logistic Regression",
            "P(Good)": f"{res['p_models']['Logistic Regression']:.1%}",
            "ACO weight": f"{w[0]:.2f}",
            "QP weight": f"{wq[0]:.2f}",
            "Decision": "Good" if res["p_models"]["Logistic Regression"] >= 0.5 else "Bad",
        },
        {
            "Model": "SVM (RBF)",
            "P(Good)": f"{res['p_models']['SVM (RBF)']:.1%}",
            "ACO weight": f"{w[1]:.2f}",
            "QP weight": f"{wq[1]:.2f}",
            "Decision": "Good" if res["p_models"]["SVM (RBF)"] >= 0.5 else "Bad",
        },
        {
            "Model": "Neural Network (MLP)",
            "P(Good)": f"{res['p_models']['Neural Network']:.1%}",
            "ACO weight": f"{w[2]:.2f}",
            "QP weight": f"{wq[2]:.2f}",
            "Decision": "Good" if res["p_models"]["Neural Network"] >= 0.5 else "Bad",
        },
        {
            "Model": "ACO-Optimized Ensemble",
            "P(Good)": f"{res['p_ensemble']:.1%}",
            "ACO weight": aco_str,
            "QP weight": "—",
            "Decision": res["decision"],
        },
        {
            "Model": "QP-Optimized Ensemble",
            "P(Good)": f"{res['p_qp']:.1%}",
            "ACO weight": "—",
            "QP weight": qp_str,
            "Decision": res["decision_qp"],
        },
        {
            "Model": "ANFIS (16 rules)",
            "P(Good)": f"{res['anfis_score']:.1%}",
            "ACO weight": "—",
            "QP weight": "—",
            "Decision": res["anfis_decision"],
        },
    ]
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# Single-applicant HTML report generator
# ---------------------------------------------------------------------------

def build_html_report(row: dict, res: dict) -> str:
    """Create a self-contained HTML credit assessment report."""
    esc = html.escape
    verdict_color = "#1b5e20" if res["decision"] == "Good" else "#b71c1c"
    rules_rows = ""
    for r in res["rules"]:
        rnum = rule_num_from_label(r["Rule"])
        plain = RULE_DESCRIPTIONS.get(rnum, {}).get("if", r["IF"])
        rules_rows += (
            f"<tr><td>{esc(r['Rule'])}</td>"
            f"<td>{esc(plain)}</td>"
            f"<td>{r['Influence']:.1%}</td></tr>"
        )

    dm_amt = float(row.get("credit_amount", 0.0))
    inr_amt = dm_to_inr(dm_amt)
    inputs_rows_list = []
    for k, v in row.items():
        if k == "credit_amount":
            val_str = f"{dm_amt:,.0f} DM (approx. {format_inr(inr_amt, with_lakh=True)} at 1 DM = Rs {INR_PER_DM:.2f})"
        else:
            val_str = str(v)
        inputs_rows_list.append(
            f"<tr><td><strong>{esc(str(k))}</strong></td><td>{esc(val_str)}</td></tr>"
        )
    inputs_rows = "".join(inputs_rows_list)

    return f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<title>Credit Risk Assessment Report</title>
<style>
  body {{ font-family: Arial, sans-serif; margin: 32px; color: #222; }}
  h1, h2 {{ color: #1a237e; }}
  .card {{ border: 2px solid {verdict_color}; padding: 16px; border-radius: 8px; margin-bottom: 20px; }}
  .verdict {{ font-size: 22px; font-weight: bold; color: {verdict_color}; }}
  table {{ border-collapse: collapse; width: 100%; margin-bottom: 20px; }}
  th, td {{ border: 1px solid #ccc; padding: 8px; text-align: left; font-size: 13px; }}
  th {{ background: #f3f4f6; }}
  .note {{ font-size: 12px; color: #555; }}
</style>
</head>
<body>
  <h1>Intelligent Credit Risk Assessment Report</h1>
  <p class="note">Academic prototype trained on the German Credit Dataset (1,000 historical loans, 1994 Germany). Not for real lending decisions.</p>
  <p class="note">Amounts are German DM (1994 data). Rupee values are approximate exchange-rate conversions for readability only (1 DM = Rs {INR_PER_DM:.2f}, set {esc(RATE_DATE)}); the model is not calibrated for Indian borrowers.</p>

  <div class="card">
    <div class="verdict">Ensemble Verdict: {esc(res['decision'])} (P(Good) = {res['p_ensemble']:.1%}, threshold = {res['aco_threshold']:.2f})</div>
    <p><strong>Loan Principal:</strong> {dm_amt:,.0f} DM (approx. {esc(format_inr(inr_amt, with_lakh=True))})</p>
    <p><strong>ANFIS Risk Band:</strong> {esc(res['anfis_band'])} (Calibrated P(Good) = {res['anfis_score']:.1%}, threshold = {res.get('anfis_threshold', 0.64):.2f})</p>
    <p><strong>QP Benchmark:</strong> {esc(res['decision_qp'])} (P(Good) = {res['p_qp']:.1%})</p>
  </div>

  <h2>Model Opinions</h2>
  <table>
    <tr><th>Model</th><th>P(Good)</th></tr>
    <tr><td>Logistic Regression</td><td>{res['p_models']['Logistic Regression']:.1%}</td></tr>
    <tr><td>SVM (RBF)</td><td>{res['p_models']['SVM (RBF)']:.1%}</td></tr>
    <tr><td>Neural Network (MLP)</td><td>{res['p_models']['Neural Network']:.1%}</td></tr>
    <tr><td>ACO-Optimized Ensemble</td><td>{res['p_ensemble']:.1%}</td></tr>
    <tr><td>QP-Optimized Ensemble</td><td>{res['p_qp']:.1%}</td></tr>
    <tr><td>ANFIS (16 rules)</td><td>{res['anfis_score']:.1%}</td></tr>
  </table>

  <h2>Top Fired ANFIS Rules</h2>
  <table>
    <tr><th>Rule</th><th>Plain-English Condition</th><th>Normalized Influence</th></tr>
    {rules_rows}
  </table>

  <h2>Applicant Inputs</h2>
  <table>
    <tr><th>Field</th><th>Value</th></tr>
    {inputs_rows}
  </table>
</body>
</html>"""
