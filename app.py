"""
Credit Risk Assessment -- Streamlit frontend.

Run from the project root (after `python train_and_save.py`):
    streamlit run app.py

Only loads saved artifacts from models/ and results/; never retrains in the UI.
"""

from __future__ import annotations

import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st

ROOT_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(ROOT_DIR, "src"))
sys.path.insert(0, ROOT_DIR)

from app_pages.helpers import (  # noqa: E402
    INPUT_SECTIONS,
    PRESETS,
    RULE_DESCRIPTIONS,
    SLIDER_COLS,
    build_html_report,
    compute_lr_contributions,
    rule_num_from_label,
    validate_batch_df,
)
from predictor import CreditRiskPredictor  # noqa: E402

st.set_page_config(
    page_title="Credit Risk Assessment",
    page_icon="💳",
    layout="wide",
)

BAND_STYLE = {
    "High Risk": "error",
    "Medium-High Risk": "warning",
    "Medium Risk": "info",
    "Low Risk": "success",
}


@st.cache_resource
def load_predictor():
    return CreditRiskPredictor(os.path.join(ROOT_DIR, "models"))


def _init_session_defaults(art: dict):
    if "form_values" not in st.session_state:
        defaults = {}
        for c in art["numeric_cols"]:
            defaults[c] = int(art["num_info"][c]["median"])
        for c in art["cat_cols"]:
            defaults[c] = art["cat_default"][c]
        st.session_state["form_values"] = defaults
    if "history" not in st.session_state:
        st.session_state["history"] = []


def _apply_preset(preset_name: str):
    st.session_state["form_values"] = dict(PRESETS[preset_name])


def _render_mf_plots(pred: CreditRiskPredictor):
    """Render Gaussian membership curves for each ANFIS input from saved model."""
    anfis = pred.anfis
    feats = pred.art["anfis_features"]
    labels = anfis.get_mf_labels()
    n = len(feats)
    ncols = 3
    nrows = (n + ncols - 1) // ncols
    fig, axes = plt.subplots(nrows, ncols, figsize=(12, 3.4 * nrows))
    axes = np.array(axes).flatten()
    x = np.linspace(0.0, 1.0, 200)
    colors = ["#1f77b4", "#ff7f0e", "#2ca02c"]

    for d, fname in enumerate(feats):
        ax = axes[d]
        for m_idx, mf in enumerate(anfis.mfs[d]):
            mu = mf.compute(x)
            lbl = labels[d][m_idx]
            ax.plot(x, mu, color=colors[m_idx % len(colors)], linewidth=2.0,
                    label=f"{lbl} (c={mf.center:.2f}, s={mf.sigma:.2f})")
        ax.set_title(fname, fontsize=10, fontweight="bold")
        ax.set_xlabel("Scaled value [0, 1]", fontsize=8)
        ax.set_ylabel("Membership", fontsize=8)
        ax.set_ylim(-0.05, 1.08)
        ax.legend(fontsize=7, loc="best")
        ax.grid(True, linestyle="--", alpha=0.4)

    for idx in range(n, len(axes)):
        axes[idx].set_visible(False)
    plt.tight_layout()
    return fig


# ---------------------------------------------------------------------------
# Artifact guard
# ---------------------------------------------------------------------------
art_path = os.path.join(ROOT_DIR, "models", "ensemble_artifacts.joblib")
anfis_path = os.path.join(ROOT_DIR, "models", "anfis_model.json")
if not (os.path.exists(art_path) and os.path.exists(anfis_path)):
    st.error(
        "Saved model artifacts were not found in `models/`. "
        "Please run `python train_and_save.py` from the project root first."
    )
    st.stop()

pred = load_predictor()
art = pred.art
_init_session_defaults(art)

st.title("💳 Intelligent Credit Risk Assessment")
st.caption(
    "Ensemble Learning (LR + SVM + MLP) • ACO-optimised weights • QP benchmark • "
    "16-rule Platt-calibrated ANFIS"
)

tab_assess, tab_batch, tab_perf, tab_rules, tab_about = st.tabs([
    "Assess an applicant",
    "Batch scoring",
    "Model performance",
    "Fuzzy rules",
    "About & limitations",
])

# Global limitations notice — collapsed by default
with st.expander("⚠️ Important Limitations — read before using", expanded=False):
    st.markdown("""
**This is a research prototype trained on 1,000 historical German loans (1994). NOT suitable for real lending decisions.**

1. **ANFIS can approve some extreme applicants** that the ensemble flags Bad (e.g., Risky preset: 60 months / 15,000 DM).
   ANFIS is shown as an *explanation / second opinion*, not the primary classifier.
2. **Model differences are not statistically detectable.** Under 5×5 CV, AUC/BalAcc differences between LR, SVM,
   ensembles and ANFIS are within fold noise (Nadeau–Bengio p > 0.55).
3. **Data is from 1994 Germany.** Associations here are historical patterns; they are **not causal rules** and
   may not generalise to modern lending contexts.
4. **No fairness analysis was performed.** The dataset includes `age` and `status_and_sex` fields;
   protected-attribute bias has not been assessed.
""")


# ===========================================================================
# TAB 1 - ASSESS AN APPLICANT
# ===========================================================================
with tab_assess:
    st.markdown("**Quick-fill example applicants:**")
    q_cols = st.columns([1, 1, 1, 3])
    for idx, pname in enumerate(["Safe applicant", "Risky applicant", "Borderline applicant"]):
        if q_cols[idx].button(pname, use_container_width=True):
            _apply_preset(pname)
            st.rerun()

    fv = st.session_state["form_values"]
    with st.form("applicant_form"):
        row: dict = {}
        for sec_title, fields in INPUT_SECTIONS:
            st.subheader(sec_title)
            cols = st.columns(2)
            for i, (col_name, label, help_text) in enumerate(fields):
                with cols[i % 2]:
                    if col_name in art["numeric_cols"]:
                        info = art["num_info"][col_name]
                        lo, hi = int(info["min"]), int(info["max"])
                        cur = int(fv.get(col_name, info["median"]))
                        if col_name == "credit_amount":
                            cur = max(lo, min(hi * 2, cur))
                            row[col_name] = st.number_input(
                                label, min_value=lo, max_value=hi * 2,
                                value=cur, step=100, help=help_text,
                            )
                        elif col_name in SLIDER_COLS:
                            cur = max(lo, min(hi, cur))
                            row[col_name] = st.slider(
                                label, min_value=lo, max_value=hi,
                                value=cur, step=1, help=help_text,
                            )
                        else:
                            cur = max(lo, min(hi, cur))
                            row[col_name] = st.number_input(
                                label, min_value=lo, max_value=hi,
                                value=cur, step=1, help=help_text,
                            )
                    else:
                        opts = art["categories"][col_name]
                        cur_cat = fv.get(col_name, art["cat_default"][col_name])
                        default_idx = opts.index(cur_cat) if cur_cat in opts else 0
                        row[col_name] = st.selectbox(
                            label, options=opts, index=default_idx, help=help_text,
                        )
        submitted = st.form_submit_button("Assess risk", type="primary")

    if submitted:
        st.session_state["form_values"] = dict(row)
        with st.spinner("Scoring applicant across ensemble & ANFIS..."):
            res = pred.predict(row)
        st.session_state["last_row"] = dict(row)
        st.session_state["last_res"] = res

        # Record session history (last 10)
        hist_entry = {
            "Amount (DM)": row["credit_amount"],
            "Duration (m)": row["month_duration"],
            "Checking": row["status_account"],
            "Ensemble P(Good)": f"{res['p_ensemble']:.1%}",
            "Ensemble": res["decision"],
            "ANFIS P(Good)": f"{res['anfis_score']:.1%}",
            "ANFIS Band": res["anfis_band"],
        }
        st.session_state["history"] = ([hist_entry] + st.session_state["history"])[:10]

    if "last_res" in st.session_state and "last_row" in st.session_state:
        res = st.session_state["last_res"]
        last_row = st.session_state["last_row"]
        st.divider()

        # --- Verdict cards ---
        # PRIMARY verdict comes from the ensemble; ANFIS is a secondary / explanation opinion.
        c1, c2, c3 = st.columns(3)
        with c1:
            st.subheader("🏦 Ensemble Verdict  *(Primary)*")
            if res["decision"] == "Good":
                st.success(f"✅ GOOD credit — P(Good) = {res['p_ensemble']:.1%}")
            else:
                st.error(f"❌ BAD credit risk — P(Good) = {res['p_ensemble']:.1%}")
            st.progress(float(np.clip(res["p_ensemble"], 0.0, 1.0)))
            st.caption(
                f"ACO-weighted soft vote (LR + SVM + MLP) | OOF threshold = {res['aco_threshold']:.2f}. "
                "This is the authoritative decision."
            )

        with c2:
            st.subheader("🧠 ANFIS Second Opinion")
            getattr(st, BAND_STYLE[res["anfis_band"]])(
                f"**{res['anfis_band']}** — P(Good) = {res['anfis_score']:.1%}"
            )
            st.progress(float(np.clip(res["anfis_score"], 0.0, 1.0)))
            st.caption(
                f"16-rule Sugeno ANFIS (Platt-calibrated) classifies as "
                f"**{res['anfis_decision']}** at threshold {art['anfis_threshold']:.2f}. "
                "Used for interpretability, not the primary classifier."
            )

        with c3:
            st.subheader("📊 Model Agreement")
            decisions = {
                "LR": "Good" if res["p_models"]["Logistic Regression"] >= 0.5 else "Bad",
                "SVM": "Good" if res["p_models"]["SVM (RBF)"] >= 0.5 else "Bad",
                "MLP": "Good" if res["p_models"]["Neural Network"] >= 0.5 else "Bad",
                "ACO": res["decision"],
                "QP": res["decision_qp"],
                "ANFIS": res["anfis_decision"],
            }
            n_good = sum(1 for v in decisions.values() if v == "Good")
            agree_label = (
                "Full agreement ✅"
                if n_good in (0, len(decisions))
                else f"Split — {n_good}/{len(decisions)} say Good"
            )
            st.metric("Consensus", agree_label)
            st.caption(f"QP benchmark: **{res['decision_qp']}** (P(Good) = {res['p_qp']:.1%})")

        # --- Phase 3: Prominent disagreement warning (Ensemble vs ANFIS) ---
        ens_says = res["decision"]
        anf_says = res["anfis_decision"]
        if ens_says != anf_says:
            st.warning(
                f"⚠️ **Model disagreement:** The ensemble classifies this applicant as "
                f"**{ens_says}** (P(Good) = {res['p_ensemble']:.1%}), "
                f"while ANFIS (16-rule interpretable model) classifies as "
                f"**{anf_says}** (P(Good) = {res['anfis_score']:.1%}). "
                "This can occur for unusual feature combinations. "
                "**The ensemble decision is the primary verdict.**"
            )

        # --- Phase 3: Extreme-corner extrapolation warning ---
        last_duration = last_row.get("month_duration", 0)
        last_amount = last_row.get("credit_amount", 0)
        if last_duration > 48 and last_amount > 12000:
            st.warning(
                "⚠️ **Extreme applicant profile:** Duration > 48 months AND credit amount > 12,000 DM. "
                "The ANFIS model may extrapolate unreliably in this region due to sparse training data "
                "at extreme values. The ensemble prediction is more reliable here."
            )

        # Near-threshold borderline note (soft; only shown when no disagreement already flagged)
        near_ens = abs(res["p_ensemble"] - res["aco_threshold"]) <= 0.05
        near_anf = abs(res["anfis_score"] - art["anfis_threshold"]) <= 0.05
        if ens_says == anf_says and (near_ens or near_anf):
            reasons = []
            if near_ens:
                reasons.append(f"Ensemble P(Good) ≈ threshold ({res['aco_threshold']:.2f})")
            if near_anf:
                reasons.append(f"ANFIS P(Good) ≈ threshold ({art['anfis_threshold']:.2f})")
            st.info("ℹ️ **Near-threshold:** " + "; ".join(reasons) + ". Manual review recommended.")

        # --- Model comparison table ---
        st.subheader("All Model Opinions")
        w = res["aco_weights"]
        rows_tbl = [
            {"Model": "Logistic Regression", "P(Good)": res["p_models"]["Logistic Regression"],
             "ACO weight": w[0], "Decision": "Good" if res["p_models"]["Logistic Regression"] >= 0.5 else "Bad"},
            {"Model": "SVM (RBF)", "P(Good)": res["p_models"]["SVM (RBF)"],
             "ACO weight": w[1], "Decision": "Good" if res["p_models"]["SVM (RBF)"] >= 0.5 else "Bad"},
            {"Model": "Neural Network (MLP)", "P(Good)": res["p_models"]["Neural Network"],
             "ACO weight": w[2], "Decision": "Good" if res["p_models"]["Neural Network"] >= 0.5 else "Bad"},
            {"Model": "ACO-Optimized Ensemble", "P(Good)": res["p_ensemble"],
             "ACO weight": 1.0, "Decision": res["decision"]},
            {"Model": "QP-Optimized Ensemble", "P(Good)": res["p_qp"],
             "ACO weight": np.nan, "Decision": res["decision_qp"]},
            {"Model": "ANFIS (16 rules)", "P(Good)": res["anfis_score"],
             "ACO weight": np.nan, "Decision": res["anfis_decision"]},
        ]
        st.dataframe(
            pd.DataFrame(rows_tbl).style.format({"P(Good)": "{:.1%}", "ACO weight": "{:.2f}"}, na_rep="—"),
            hide_index=True, use_container_width=True,
        )

        # --- Explanations ---
        st.subheader("Explanations")
        exp_l, exp_r = st.columns(2)
        with exp_l:
            st.markdown("**Top fired ANFIS rules (plain English)**")
            rule_rows = []
            for r in res["rules"]:
                rnum = rule_num_from_label(r["Rule"])
                plain = RULE_DESCRIPTIONS.get(rnum, {}).get("if", r["IF"])
                rule_rows.append({"Rule": r["Rule"], "Condition": plain, "Influence": r["Influence"]})
            st.dataframe(
                pd.DataFrame(rule_rows).style.format({"Influence": "{:.1%}"}),
                hide_index=True, use_container_width=True,
            )

            st.markdown("**ANFIS membership degrees**")
            mem_df = pd.DataFrame(res["memberships"])
            mem_df["Label"] = mem_df["Feature"] + " [" + mem_df["Fuzzy set"] + "]"
            st.bar_chart(mem_df.set_index("Label")["Membership"])

        with exp_r:
            st.markdown("**Top ensemble (Logistic Regression) feature contributions (log-odds)**")
            contrib_df = compute_lr_contributions(pred, last_row, top_k=10)
            st.bar_chart(contrib_df.set_index("Feature")["Contribution"])
            st.caption("Positive values push toward Good credit; negative values push toward Bad risk.")

        # --- What-if panel ---
        st.subheader("What-if sensitivity analysis")
        wi1, wi2, wi3 = st.columns(3)
        wi_dur = wi1.slider(
            "What-if duration (months)", 4, 72, int(last_row["month_duration"]), key="wi_dur"
        )
        wi_amt = wi2.slider(
            "What-if credit amount (DM)", 250, 20000, int(min(20000, last_row["credit_amount"])),
            step=250, key="wi_amt",
        )
        wi_rate = wi3.slider(
            "What-if installment rate (1-4)", 1, 4, int(last_row["payment_to_income_ratio"]), key="wi_rate"
        )
        wi_row = dict(last_row, month_duration=wi_dur, credit_amount=wi_amt, payment_to_income_ratio=wi_rate)
        wi_res = pred.predict(wi_row)
        m1, m2 = st.columns(2)
        m1.metric(
            "What-if Ensemble P(Good)", f"{wi_res['p_ensemble']:.1%}",
            delta=f"{(wi_res['p_ensemble'] - res['p_ensemble'])*100:+.1f} pp",
        )
        m2.metric(
            "What-if ANFIS P(Good)", f"{wi_res['anfis_score']:.1%}",
            delta=f"{(wi_res['anfis_score'] - res['anfis_score'])*100:+.1f} pp",
        )

        # Curve across credit amount
        amt_grid = np.linspace(500, 18000, 15)
        ens_curve, anf_curve = [], []
        for a_val in amt_grid:
            r_tmp = dict(wi_row, credit_amount=float(a_val))
            p_tmp = pred.predict(r_tmp)
            ens_curve.append(p_tmp["p_ensemble"])
            anf_curve.append(p_tmp["anfis_score"])
        curve_df = pd.DataFrame({
            "Credit Amount (DM)": amt_grid,
            "ACO Ensemble P(Good)": ens_curve,
            "ANFIS P(Good)": anf_curve,
        }).set_index("Credit Amount (DM)")
        st.line_chart(curve_df)

        # --- Download HTML report ---
        res_with_thresh = dict(res, anfis_threshold=art["anfis_threshold"])
        report_html = build_html_report(last_row, res_with_thresh)
        st.download_button(
            label="Download applicant report (HTML)",
            data=report_html,
            file_name="credit_risk_report.html",
            mime="text/html",
        )

    if st.session_state["history"]:
        with st.expander("Recent assessments (last 10 in this session)"):
            st.dataframe(pd.DataFrame(st.session_state["history"]), hide_index=True, use_container_width=True)


# ===========================================================================
# TAB 2 - BATCH SCORING
# ===========================================================================
with tab_batch:
    st.subheader("Batch CSV Scoring")
    st.write("Upload a CSV containing the 20 raw German Credit input columns (extra columns like `target` are ignored).")

    uploaded = st.file_uploader("Upload applicant CSV", type=["csv"])
    if uploaded is not None:
        try:
            batch_df = pd.read_csv(uploaded)
        except Exception as exc:
            st.error(f"Could not parse CSV file: {exc}")
            st.stop()

        errors, warnings = validate_batch_df(batch_df, art)
        for w_msg in warnings:
            st.warning(w_msg)
        if errors:
            for e_msg in errors:
                st.error(e_msg)
        else:
            with st.spinner(f"Scoring {len(batch_df)} applicants..."):
                records = []
                for _, b_row in batch_df.iterrows():
                    r_dict = {c: b_row[c] for c in art["numeric_cols"] + art["cat_cols"]}
                    out = pred.predict(r_dict)
                    records.append({
                        "Ensemble P(Good)": round(out["p_ensemble"], 4),
                        "Ensemble Decision": out["decision"],
                        "QP Decision": out["decision_qp"],
                        "ANFIS P(Good)": round(out["anfis_score"], 4),
                        "ANFIS Band": out["anfis_band"],
                        "ANFIS Decision": out["anfis_decision"],
                    })
                scored_df = pd.concat([batch_df.reset_index(drop=True), pd.DataFrame(records)], axis=1)

            b1, b2, b3 = st.columns(3)
            b1.metric("Total applicants", len(scored_df))
            b2.metric("Ensemble Good", int((scored_df["Ensemble Decision"] == "Good").sum()))
            b3.metric("Ensemble Bad", int((scored_df["Ensemble Decision"] == "Bad").sum()))

            st.dataframe(scored_df, use_container_width=True)
            st.download_button(
                "Download scored CSV",
                data=scored_df.to_csv(index=False),
                file_name="credit_risk_batch_scored.csv",
                mime="text/csv",
            )


# ===========================================================================
# TAB 3 - MODEL PERFORMANCE
# ===========================================================================
with tab_perf:
    cv_path = os.path.join(ROOT_DIR, "results", "cv_comparison.csv")
    if os.path.exists(cv_path):
        st.subheader("5x5 Repeated Stratified CV (25 folds, mean ± std)")
        cv_df = pd.read_csv(cv_path)
        cv_disp = pd.DataFrame({
            "Model": cv_df["Model"],
            "Accuracy": [f"{r['accuracy_mean']*100:.1f}% ± {r['accuracy_std']*100:.1f}%" for _, r in cv_df.iterrows()],
            "Balanced Acc": [f"{r['balanced_accuracy_mean']*100:.1f}% ± {r['balanced_accuracy_std']*100:.1f}%" for _, r in cv_df.iterrows()],
            "Good Recall": [f"{r['good_recall_mean']*100:.1f}% ± {r['good_recall_std']*100:.1f}%" for _, r in cv_df.iterrows()],
            "Bad Recall": [f"{r['bad_recall_mean']*100:.1f}% ± {r['bad_recall_std']*100:.1f}%" for _, r in cv_df.iterrows()],
            "AUC": [f"{r['auc_mean']:.3f} ± {r['auc_std']:.3f}" for _, r in cv_df.iterrows()],
        })
        st.dataframe(cv_disp, hide_index=True, use_container_width=True)
        st.info(
            "**Statistical significance (Nadeau–Bengio corrected resampled t-test, 25 folds):** "
            "ANFIS vs Logistic Regression (`BalAcc p=0.553`, `AUC p=0.803`) and ANFIS vs SVM "
            "(`BalAcc p=0.689`, `AUC p=0.969`) are **not statistically significant**. "
            "Differences of 1–2% across LR, SVM, ensembles, and ANFIS are within fold noise."
        )

    st.subheader("ANFIS Ablation Study (5x5 CV)")
    ablation_data = [
        {"Step": "1. Legacy 4-feat (ordinal, minmax init, unweighted, l2=1e-3)",
         "Accuracy": "66.9% ± 3.3%", "Balanced Acc": "60.2% ± 2.9%", "Good Recall": "77.1% ± 5.3%", "Bad Recall": "43.3% ± 5.7%", "AUC": "0.652 ± 0.035"},
        {"Step": "2. + Target-rate encoding + log1p(amount, duration) [5 feats]",
         "Accuracy": "70.4% ± 3.7%", "Balanced Acc": "68.1% ± 3.1%", "Good Recall": "73.9% ± 5.5%", "Bad Recall": "62.4% ± 5.0%", "AUC": "0.729 ± 0.038"},
        {"Step": "3. + Quantile MF init + Adam + Early Stopping",
         "Accuracy": "72.4% ± 3.7%", "Balanced Acc": "70.6% ± 3.2%", "Good Recall": "75.0% ± 5.6%", "Bad Recall": "66.3% ± 5.9%", "AUC": "0.758 ± 0.034"},
        {"Step": "4. + Class-weighted LSE (balanced) + Platt calibration",
         "Accuracy": "72.2% ± 3.2%", "Balanced Acc": "70.6% ± 3.2%", "Good Recall": "74.7% ± 4.4%", "Bad Recall": "66.6% ± 5.7%", "AUC": "0.759 ± 0.034"},
        {"Step": "5. + CV-tuned 16-rule arch ([2,2,2,2,1,1], l2=0.001)",
         "Accuracy": "73.1% ± 4.0%", "Balanced Acc": "71.6% ± 3.2%", "Good Recall": "75.3% ± 6.3%", "Bad Recall": "67.9% ± 5.8%", "AUC": "0.781 ± 0.031"},
    ]
    st.dataframe(pd.DataFrame(ablation_data), hide_index=True, use_container_width=True)

    st.subheader("One-time 80/20 held-out test split (200 applicants)")
    tm = art["test_metrics"]
    table = pd.DataFrame([{
        "Model": k,
        "Accuracy": v["accuracy"],
        "Balanced Acc": v.get("balanced_accuracy", 0.5 * (v.get("recall", 0) + v["bad_recall"])),
        "Good Recall": v.get("good_recall", v.get("recall", 0)),
        "Bad Recall": v["bad_recall"],
        "AUC": v["auc"],
    } for k, v in tm.items()])
    st.dataframe(
        table.style.format({c: "{:.1%}" for c in ["Accuracy", "Balanced Acc", "Good Recall", "Bad Recall"]} | {"AUC": "{:.3f}"}),
        hide_index=True, use_container_width=True,
    )

    plots = ["roc_curves.png", "model_comparison.png", "confusion_matrices.png",
             "aco_convergence.png", "ensemble_weights.png", "dashboard.png"]
    existing = [p for p in plots if os.path.exists(os.path.join(ROOT_DIR, "results", p))]
    if existing:
        st.subheader("Diagnostic plots")
        pick = st.selectbox("Choose a plot", existing)
        st.image(os.path.join(ROOT_DIR, "results", pick))


# ===========================================================================
# TAB 4 - FUZZY RULES
# ===========================================================================
with tab_rules:
    st.subheader("16-Rule Sugeno ANFIS Knowledge Base")
    search_q = st.text_input("Filter rules (keyword, e.g. 'Large loan', 'risky checking', 'Rule 13')", "")

    anfis = pred.anfis
    labels = anfis.get_mf_labels()
    feats = art["anfis_features"]
    rules_table = []
    for r in range(anfis.rule_base.n_rules):
        rnum = r + 1
        desc = RULE_DESCRIPTIONS.get(rnum, {"if": "", "dir": ""})
        tech_parts = [
            f"{feats[d]}={labels[d][mf_idx]}"
            for d, mf_idx in enumerate(anfis.rule_base.rules[r])
            if labels[d][mf_idx] != "Any"
        ]
        rules_table.append({
            "Rule": f"Rule {rnum}",
            "Plain-English Condition": desc["if"],
            "Formal Antecedent": " AND ".join(tech_parts),
            "Consequent Direction": desc["dir"],
            "Bias (r)": round(float(anfis.consequent_params[r, -1]), 3),
        })
    rules_df = pd.DataFrame(rules_table)
    if search_q.strip():
        q = search_q.strip().lower()
        mask = rules_df.apply(lambda row: q in str(row.values).lower(), axis=1)
        rules_df = rules_df[mask]
    st.dataframe(rules_df, hide_index=True, use_container_width=True)

    st.subheader("Learned Gaussian Membership Functions")
    st.pyplot(_render_mf_plots(pred))


# ===========================================================================
# TAB 5 - ABOUT & LIMITATIONS
# ===========================================================================
with tab_about:
    st.markdown("""
### Methodology
1. **Base Machine Learning Models:** Logistic Regression, SVM (RBF), and MLP Neural Network trained on
   48 one-hot encoded & standardized features.
2. **Swarm Intelligence & Mathematical Optimization:** Ant Colony Optimization (ACO) selects voting
   weights optimizing `0.4 × Accuracy + 0.6 × Bad Recall` on a validation split; Quadratic Programming
   (QP) provides a variance-vs-accuracy benchmark.
3. **Soft Computing (ANFIS):** A 5-layer first-order Sugeno neuro-fuzzy system with **16 rules**
   (`[2, 2, 2, 2, 1, 1]` MFs) over `log1p(credit_amount)`, `log1p(month_duration)`, and smoothed
   target-rate encodings of `status_account`, `credit_history`, `status_savings`, `years_employment`.
   Trained with class-weighted LSE + Adam optimiser + early stopping, then Platt-calibrated to `[0, 1]`.
   **ANFIS is used for interpretability (second opinion), not as the primary classifier.**

### Performance (5×5 Repeated Stratified CV, 1,000 samples)
| Model | Accuracy | Balanced Acc | Good Recall | Bad Recall | AUC |
|---|---|---|---|---|---|
| Logistic Regression | 73.0% | 70.6% | 76.3% | 65.0% | 0.776 |
| SVM (RBF) | 73.0% | 70.9% | 75.6% | 66.2% | 0.780 |
| ACO Ensemble | 73.3% | 71.5% | 75.6% | 67.4% | 0.781 |
| ANFIS (16 rules) | **73.1%** | **71.6%** | **75.3%** | **67.9%** | **0.781** |

Nadeau–Bengio corrected p-values between all pairs > 0.55 — differences are **not statistically significant**.

### Limitations
- **ANFIS approves some extreme applicants** that the ensemble flags as Bad (e.g., 60-month / 15,000 DM
  loans). This is by design: ANFIS uses only 6 inputs vs the ensemble's 48 features and may extrapolate
  outside its training distribution at extreme values.
- **Model differences are not statistically detectable** — 1–2% differences in AUC or accuracy across
  all models are within fold noise with 1,000 samples.
- **Data is from 1994 Germany.** Historical associations captured here are **not causal rules** and may
  not generalise to modern lending contexts, different markets, or economic conditions.
- **No fairness analysis was performed.** The dataset contains `age` and `status_and_sex` features;
  protected-attribute bias has not been assessed.
- **Small test set.** The held-out test split is 200 samples (59 Bad) — 1-2 point metric differences
  are within sampling noise.

### How the System Integrates
```
Raw applicant data (20 features)
        │
        ├─→ [One-hot + StandardScaler] ─→ LR + SVM + MLP → ACO/QP weights → Ensemble verdict ✅ (PRIMARY)
        │
        └─→ [log1p + SmoothedTargetEncoder] ─→ 16-rule ANFIS → Platt P(Good) → Risk band 📋 (EXPLANATION)
```

### Data Privacy
- All predictions run locally in memory from pre-trained artifacts in `models/`.
- **Applicant inputs are not logged, saved to disk, or sent to external services.**
  Session history is stored only in temporary browser session state and cleared when the tab closes.
""")
