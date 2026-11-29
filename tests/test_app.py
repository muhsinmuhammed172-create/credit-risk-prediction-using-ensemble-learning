"""
Streamlit UI Smoke Tests using streamlit.testing.v1.AppTest.
Verifies:
  1. App loads cleanly with zero exceptions across all 5 tabs.
  2. Quick-fill preset buttons work.
  3. Submitting the assessment form produces Good/Bad verdict, ANFIS band, and history.
  4. Rules tab search input filters rules without error.
  5. Batch CSV validator handles valid, missing-column, and unseen-category inputs.
"""

from __future__ import annotations

import os
import sys

import pandas as pd
from streamlit.testing.v1 import AppTest

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, PROJECT_ROOT)
sys.path.insert(0, os.path.join(PROJECT_ROOT, "src"))


def test_app_loads_and_tabs_render():
    at = AppTest.from_file(os.path.join(PROJECT_ROOT, "app.py"), default_timeout=30)
    at.run()
    assert not at.exception, f"App raised exception on initial load: {at.exception}"
    assert len(at.tabs) == 5


def test_app_preset_and_predict():
    at = AppTest.from_file(os.path.join(PROJECT_ROOT, "app.py"), default_timeout=30)
    at.run()
    assert not at.exception

    # Click "Safe applicant" preset button
    safe_btn = next(b for b in at.button if b.label == "Safe applicant")
    safe_btn.click().run()
    assert not at.exception

    # Submit the form
    submit_btn = next(b for b in at.button if b.label == "Assess risk")
    submit_btn.click().run()
    assert not at.exception, f"Exception after prediction: {at.exception}"

    # Verify verdict and session history populated
    assert "last_res" in at.session_state
    assert at.session_state["last_res"]["decision"] in ("Good", "Bad")
    assert 0.0 <= at.session_state["last_res"]["anfis_score"] <= 1.0
    assert len(at.session_state["history"]) == 1


def test_app_rules_search():
    at = AppTest.from_file(os.path.join(PROJECT_ROOT, "app.py"), default_timeout=30)
    at.run()
    # Filter rules via text_input in Rules tab
    at.text_input[0].set_value("Rule 13").run()
    assert not at.exception


def test_batch_validator_helper():
    from app_pages.helpers import validate_batch_df
    from predictor import CreditRiskPredictor

    pred = CreditRiskPredictor(os.path.join(PROJECT_ROOT, "models"))
    df = pd.read_csv(os.path.join(PROJECT_ROOT, "data", "german_credit_data.csv")).head(5)

    errs, warns = validate_batch_df(df, pred.art)
    assert errs == [] and warns == []

    errs_miss, _ = validate_batch_df(df.drop(columns=["credit_amount"]), pred.art)
    assert len(errs_miss) == 1

    df_unusual = df.copy()
    df_unusual.loc[0, "purpose"] = "spacecraft"
    errs_u, warns_u = validate_batch_df(df_unusual, pred.art)
    assert errs_u == [] and len(warns_u) == 1


if __name__ == "__main__":
    for fn in [
        test_app_loads_and_tabs_render,
        test_app_preset_and_predict,
        test_app_rules_search,
        test_batch_validator_helper,
    ]:
        fn()
        print(f"  [PASS] {fn.__name__}")
    print("\nALL STREAMLIT SMOKE TESTS PASSED - OK")
