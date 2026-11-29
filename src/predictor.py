"""
Single-applicant predictor used by the Streamlit app.

Loads the artifacts written by train_and_save.py and turns one applicant
(a dict of the 20 raw input columns) into:
    - ensemble decision (ACO-weighted) + probability
    - each base model's probability
    - QP-weighted ensemble decision (for the ACO vs QP cross-check)
    - ANFIS calibrated probability in [0, 1], risk band, membership degrees and top fired rules

All ANFIS features and encoders are driven from the saved artifacts
(anfis_transformer) with no hard-coded feature count.
"""

from __future__ import annotations

import os

import joblib
import numpy as np
import pandas as pd

from anfis_system import ANFIS

RISK_BANDS = ["High Risk", "Medium-High Risk", "Medium Risk", "Low Risk"]

FRIENDLY = {
    "log1p_credit_amount": "Credit amount (log)",
    "log1p_month_duration": "Duration (log)",
    "credit_amount": "Credit amount",
    "month_duration": "Duration",
    "payment_to_income_ratio": "Payment-to-income ratio",
    "status_savings_rate": "Savings creditworthiness",
    "status_account_rate": "Checking account creditworthiness",
    "credit_history_rate": "Credit history creditworthiness",
    "years_employment_rate": "Employment creditworthiness",
    "status_savings_ord": "Savings level",
    "status_account_ord": "Account balance",
    "credit_history_ord": "Credit history",
}


class CreditRiskPredictor:
    def __init__(self, models_dir: str = "models"):
        self.art = joblib.load(os.path.join(models_dir, "ensemble_artifacts.joblib"))
        self.anfis = ANFIS.load_model(os.path.join(models_dir, "anfis_model.json"))
        self.anfis.threshold = self.art["anfis_threshold"]

    # ---------------------------------------------------------------- encoding
    def _encode_ml(self, row: dict) -> np.ndarray:
        """Same one-hot layout as training (drop_first=True), then StandardScaler."""
        cols = self.art["feature_columns"]
        vec = pd.Series(0.0, index=cols)
        for c in self.art["numeric_cols"]:
            vec[c] = float(row[c])
        for c in self.art["cat_cols"]:
            key = f"{c}_{row[c]}"
            if key in vec.index:
                vec[key] = 1.0
        return self.art["ml_scaler"].transform(vec.values.reshape(1, -1))

    def _encode_anfis(self, row: dict) -> np.ndarray:
        """Encode ANFIS inputs using the saved ANFISFeatureTransformer."""
        tf = self.art.get("anfis_transformer")
        if tf is not None:
            df_row = pd.DataFrame([row])
            return tf.transform(df_row, clip=True)

        # Fallback for legacy artifacts without anfis_transformer
        savings_map = self.art.get("savings_ord_map", {})
        vals = [
            float(row["credit_amount"]),
            float(row["month_duration"]),
            float(row["payment_to_income_ratio"]),
            float(savings_map.get(row.get("status_savings", ""), 0)),
        ]
        raw = np.array([vals])
        return np.clip(self.art["anfis_scaler"].transform(raw), 0.0, 1.0)

    # --------------------------------------------------------------- risk band
    def risk_band(self, score: float) -> str:
        q30, q50, q70 = self.art["anfis_band_cuts"]
        if score < q30:
            return RISK_BANDS[0]
        if score < q50:
            return RISK_BANDS[1]
        if score < q70:
            return RISK_BANDS[2]
        return RISK_BANDS[3]

    # ------------------------------------------------------------ explanation
    def _explain_anfis(self, Xa: np.ndarray, top_k: int = 3):
        layer1, _, w_bar, _ = self.anfis._forward(Xa)
        names = self.art["anfis_features"]
        labels = self.anfis.get_mf_labels()

        memberships = []
        for d, n in enumerate(names):
            for m_idx in range(len(self.anfis.mfs[d])):
                memberships.append({
                    "Feature": FRIENDLY.get(n, n),
                    "Fuzzy set": labels[d][m_idx],
                    "Membership": float(layer1[d][0, m_idx]),
                })

        strengths = w_bar[0]
        rules = []
        for r in np.argsort(strengths)[::-1][:top_k]:
            parts = [
                f"{FRIENDLY.get(names[d], names[d])} is {labels[d][mf_idx]}"
                for d, mf_idx in enumerate(self.anfis.rule_base.rules[r])
                if labels[d][mf_idx] != "Any"
            ]
            if not parts:
                parts = ["All inputs"]
            rules.append({
                "Rule": f"Rule {r + 1}",
                "IF": " AND ".join(parts),
                "Influence": float(strengths[r]),
            })
        return memberships, rules

    # --------------------------------------------------------------- main API
    def predict(self, row: dict) -> dict:
        a = self.art
        X = self._encode_ml(row)
        p_lr = float(a["lr"].predict_proba(X)[0, 1])
        p_svm = float(a["svm"].predict_proba(X)[0, 1])
        p_nn = float(a["nn"].predict_proba(X)[0, 1])

        w = a["aco_weights"]
        p_aco = w[0] * p_lr + w[1] * p_svm + w[2] * p_nn
        wq = a["qp_weights"]
        p_qp = wq[0] * p_lr + wq[1] * p_svm + wq[2] * p_nn

        t_aco = a.get("aco_threshold", 0.5)
        t_qp = a.get("qp_threshold", 0.5)

        Xa = self._encode_anfis(row)
        score = float(self.anfis.predict_score(Xa)[0])
        memberships, rules = self._explain_anfis(Xa)

        return {
            "p_models": {"Logistic Regression": p_lr, "SVM (RBF)": p_svm, "Neural Network": p_nn},
            "aco_weights": w,
            "qp_weights": wq,
            "aco_threshold": t_aco,
            "qp_threshold": t_qp,
            "p_ensemble": p_aco,
            "decision": "Good" if p_aco >= t_aco else "Bad",
            "p_qp": p_qp,
            "decision_qp": "Good" if p_qp >= t_qp else "Bad",
            "anfis_score": score,
            "anfis_band": self.risk_band(score),
            "anfis_decision": "Good" if score >= a["anfis_threshold"] else "Bad",
            "memberships": memberships,
            "rules": rules,
        }
