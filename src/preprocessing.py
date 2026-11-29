"""
Preprocessing Pipeline for German Credit Dataset.

Handles:
1. Loading raw German Credit Data.
2. Binary target mapping: Good -> 1, Bad -> 0.
3. Feature encoding for standard ML models (One-Hot Encoding with drop_first=True).
4. Train/Test splitting (preserving reproducible 80/20 split for final check).
5. Feature scaling using StandardScaler (fitted ONLY on train set).
6. Leak-free ANFIS feature transformation (ANFISFeatureTransformer):
   - Smoothed target-rate encoding (P(good | category)) for categorical features,
     fitted strictly inside each training fold.
   - log1p transformation for right-skewed numeric features (credit_amount, month_duration).
   - MinMaxScaler(0, 1) fitted strictly on training fold.
"""

from __future__ import annotations

import os
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, MinMaxScaler


# ---------------------------------------------------------------------------
# Legacy ordinal maps (kept for backward compatibility / ablation baseline)
# ---------------------------------------------------------------------------

SAVINGS_ORDINAL_MAP = {
    'unknown/ no savings account': 0,
    '< 100 DM': 1,
    '100 to < 500 DM': 2,
    '500 to < 1000 DM': 3,
    '>= 1000 DM': 4,
}

ACCOUNT_ORDINAL_MAP = {
    '< 0 DM': 0,
    '0 to < 200 DM': 1,
    '>= 200 DM': 2,
    'no checking account': 3,
}

CREDIT_HIST_ORDINAL_MAP = {
    'no credits taken/ all credits paid back duly': 0,
    'all credits at this bank paid back duly': 1,
    'existing credits paid back duly till now': 2,
    'delay in paying off in the past': 3,
    'critical account/ other credits existing (not at this bank)': 4,
}

ANFIS_FEATURE_NAMES_4 = [
    'credit_amount',
    'month_duration',
    'payment_to_income_ratio',
    'status_savings_ord',
]

ANFIS_FEATURE_NAMES_6 = [
    'credit_amount',
    'month_duration',
    'payment_to_income_ratio',
    'status_savings_ord',
    'status_account_ord',
    'credit_history_ord',
]

ANFIS_FEATURE_NAMES = ANFIS_FEATURE_NAMES_4

# Default ANFIS feature config (5 inputs -> 2^5 = 32 rules max)
DEFAULT_ANFIS_NUMERIC = ['credit_amount', 'month_duration']
DEFAULT_ANFIS_LOG1P = ['credit_amount', 'month_duration']
DEFAULT_ANFIS_CATEGORICAL = ['status_account', 'credit_history', 'status_savings']


class SmoothedTargetEncoder:
    """
    Smoothed target-rate encoder: maps each category c to
        (count_good(c) + m * prior_good) / (count_total(c) + m)
    Fitted strictly on training data to prevent target leakage.
    """

    def __init__(self, cols: list[str], smoothing: float = 10.0):
        self.cols = list(cols)
        self.smoothing = float(smoothing)
        self.prior_: float = 0.7
        self.mappings_: dict[str, dict[str, float]] = {}

    def fit(self, df: pd.DataFrame, y: np.ndarray) -> "SmoothedTargetEncoder":
        y_arr = np.asarray(y, dtype=float).flatten()
        self.prior_ = float(np.mean(y_arr))
        self.mappings_ = {}

        for col in self.cols:
            s = df[col].astype(str)
            tmp = pd.DataFrame({"cat": s.values, "y": y_arr})
            stats = tmp.groupby("cat")["y"].agg(["sum", "count"])
            smoothed = (stats["sum"] + self.smoothing * self.prior_) / (
                stats["count"] + self.smoothing
            )
            self.mappings_[col] = smoothed.to_dict()
        return self

    def transform(self, df: pd.DataFrame) -> np.ndarray:
        cols_out = []
        for col in self.cols:
            mapping = self.mappings_[col]
            vals = df[col].astype(str).map(mapping).fillna(self.prior_).values.astype(float)
            cols_out.append(vals)
        return np.column_stack(cols_out) if cols_out else np.empty((len(df), 0))

    def to_dict(self) -> dict:
        return {
            "cols": self.cols,
            "smoothing": self.smoothing,
            "prior_": self.prior_,
            "mappings_": self.mappings_,
        }

    @classmethod
    def from_dict(cls, data: dict) -> "SmoothedTargetEncoder":
        enc = cls(cols=data["cols"], smoothing=data["smoothing"])
        enc.prior_ = float(data["prior_"])
        enc.mappings_ = {k: dict(v) for k, v in data["mappings_"].items()}
        return enc


class ANFISFeatureTransformer:
    """
    Leak-free feature transformer for ANFIS:
    - Applies log1p to specified skewed numeric columns.
    - Applies SmoothedTargetEncoder to specified categorical columns.
    - Scales all resulting features to [0, 1] using MinMaxScaler fitted on train fold.
    """

    def __init__(
        self,
        numeric_cols: list[str] | None = None,
        cat_cols: list[str] | None = None,
        log1p_cols: list[str] | None = None,
        smoothing: float = 10.0,
    ):
        self.numeric_cols = list(numeric_cols) if numeric_cols is not None else list(DEFAULT_ANFIS_NUMERIC)
        self.cat_cols = list(cat_cols) if cat_cols is not None else list(DEFAULT_ANFIS_CATEGORICAL)
        self.log1p_cols = list(log1p_cols) if log1p_cols is not None else list(DEFAULT_ANFIS_LOG1P)
        self.smoothing = float(smoothing)

        self.target_encoder = SmoothedTargetEncoder(self.cat_cols, smoothing=self.smoothing)
        self.scaler = MinMaxScaler(feature_range=(0.0, 1.0))
        self.fitted_ = False

    def get_feature_names(self) -> list[str]:
        num_names = [
            f"log1p_{c}" if c in self.log1p_cols else c
            for c in self.numeric_cols
        ]
        cat_names = [f"{c}_rate" for c in self.cat_cols]
        return num_names + cat_names

    def _extract_raw(self, df: pd.DataFrame, fit_encoder: bool, y: np.ndarray | None = None) -> np.ndarray:
        parts = []
        for col in self.numeric_cols:
            vals = df[col].astype(float).values
            if col in self.log1p_cols:
                vals = np.log1p(np.maximum(vals, 0.0))
            parts.append(vals.reshape(-1, 1))

        if self.cat_cols:
            if fit_encoder:
                self.target_encoder.fit(df, y)
            cat_mat = self.target_encoder.transform(df)
            parts.append(cat_mat)

        return np.hstack(parts)

    def fit(self, df: pd.DataFrame, y: np.ndarray) -> "ANFISFeatureTransformer":
        raw = self._extract_raw(df, fit_encoder=True, y=y)
        self.scaler.fit(raw)
        self.fitted_ = True
        return self

    def transform(self, df: pd.DataFrame, clip: bool = True) -> np.ndarray:
        if not self.fitted_:
            raise ValueError("ANFISFeatureTransformer is not fitted yet.")
        raw = self._extract_raw(df, fit_encoder=False)
        scaled = self.scaler.transform(raw)
        if clip:
            scaled = np.clip(scaled, 0.0, 1.0)
        return scaled

    def fit_transform(self, df: pd.DataFrame, y: np.ndarray, clip: bool = True) -> np.ndarray:
        self.fit(df, y)
        return self.transform(df, clip=clip)


class CreditDataPreprocessor:
    """
    Modular preprocessing pipeline for German Credit Risk prediction.
    """

    def __init__(self, data_path: str = "data/german_credit_data.csv", random_state: int = 42):
        self.data_path = data_path
        self.random_state = random_state
        self.ml_scaler = StandardScaler()
        self.anfis_scaler = MinMaxScaler(feature_range=(0.0, 1.0))
        self.anfis_transformer: ANFISFeatureTransformer | None = None
        self.raw_df: pd.DataFrame | None = None
        self.feature_columns_: list[str] = []

    def load_data(self) -> pd.DataFrame:
        """Load dataset from disk."""
        if not os.path.exists(self.data_path):
            raise FileNotFoundError(f"Dataset not found at {self.data_path}")
        self.raw_df = pd.read_csv(self.data_path)
        return self.raw_df

    def prepare_ml_data(self, test_size: float = 0.2, stratify: bool = False):
        """
        One-hot encode + StandardScale for LR / SVM / NN.
        Returns: X_train_scaled, X_test_scaled, y_train, y_test, feature_names
        """
        if self.raw_df is None:
            self.load_data()

        df = self.raw_df.copy()
        X = df.drop(columns=["target"])
        y = df["target"].map({"good": 1, "bad": 0}).values

        X_encoded = pd.get_dummies(X, drop_first=True)
        self.feature_columns_ = X_encoded.columns.tolist()

        strat = y if stratify else None
        X_train, X_test, y_train, y_test = train_test_split(
            X_encoded, y, test_size=test_size,
            random_state=self.random_state, stratify=strat
        )

        X_train_scaled = self.ml_scaler.fit_transform(X_train)
        X_test_scaled = self.ml_scaler.transform(X_test)

        return X_train_scaled, X_test_scaled, y_train, y_test, self.feature_columns_

    def prepare_anfis_data(
        self,
        test_size: float = 0.2,
        stratify: bool = False,
        n_inputs: int = 5,
        use_target_encoding: bool = True,
        numeric_cols: list[str] | None = None,
        cat_cols: list[str] | None = None,
        log1p_cols: list[str] | None = None,
        smoothing: float = 10.0,
    ):
        """
        Prepare features for ANFIS.
        When use_target_encoding=True (default), uses ANFISFeatureTransformer
        with smoothed target-rate encoding + log1p + MinMaxScaler fitted strictly on train.
        When use_target_encoding=False, falls back to legacy 4/6 ordinal mapping.
        """
        if self.raw_df is None:
            self.load_data()

        df = self.raw_df.copy()
        y = df["target"].map({"good": 1, "bad": 0}).values
        strat = y if stratify else None

        if not use_target_encoding:
            df_a = pd.DataFrame()
            df_a["credit_amount"] = df["credit_amount"].astype(float)
            df_a["month_duration"] = df["month_duration"].astype(float)
            df_a["payment_to_income_ratio"] = df["payment_to_income_ratio"].astype(float)
            df_a["status_savings_ord"] = (
                df["status_savings"].map(SAVINGS_ORDINAL_MAP).fillna(0).astype(float)
            )
            if n_inputs == 6:
                df_a["status_account_ord"] = (
                    df["status_account"].map(ACCOUNT_ORDINAL_MAP).fillna(1).astype(float)
                )
                df_a["credit_history_ord"] = (
                    df["credit_history"].map(CREDIT_HIST_ORDINAL_MAP).fillna(2).astype(float)
                )
                feat_names = ANFIS_FEATURE_NAMES_6
            else:
                feat_names = ANFIS_FEATURE_NAMES_4

            X_train_raw, X_test_raw, y_train, y_test = train_test_split(
                df_a.values, y, test_size=test_size,
                random_state=self.random_state, stratify=strat
            )
            X_train_anfis = self.anfis_scaler.fit_transform(X_train_raw)
            X_test_anfis = self.anfis_scaler.transform(X_test_raw)
            return X_train_anfis, X_test_anfis, y_train, y_test, feat_names

        # Target-encoded + log1p pipeline
        idx_train, idx_test = train_test_split(
            np.arange(len(df)), test_size=test_size,
            random_state=self.random_state, stratify=strat
        )
        df_train, df_test = df.iloc[idx_train], df.iloc[idx_test]
        y_train, y_test = y[idx_train], y[idx_test]

        self.anfis_transformer = ANFISFeatureTransformer(
            numeric_cols=numeric_cols,
            cat_cols=cat_cols,
            log1p_cols=log1p_cols,
            smoothing=smoothing,
        )
        X_train_anfis = self.anfis_transformer.fit_transform(df_train, y_train)
        X_test_anfis = self.anfis_transformer.transform(df_test)
        self.anfis_scaler = self.anfis_transformer.scaler
        return X_train_anfis, X_test_anfis, y_train, y_test, self.anfis_transformer.get_feature_names()
