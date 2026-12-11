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


def test_app_whatif_resets_between_assessments():
    """Fix 1: assessment A -> move what-if -> assessment B -> sliders start at B with +0.0 pp delta."""
    at = AppTest.from_file(os.path.join(PROJECT_ROOT, "app.py"), default_timeout=30)
    at.run()
    assert not at.exception

    # Assessment A: Safe applicant (dur=9, amt=1200, rate=2)
    next(b for b in at.button if b.label == "Safe applicant").click().run()
    next(b for b in at.button if b.label == "Assess risk").click().run()
    assert not at.exception

    # Tweak what-if sliders away from Safe values
    next(s for s in at.slider if s.label == "What-if duration (months)").set_value(36).run()
    next(s for s in at.slider if s.label == "What-if credit amount (DM)").set_value(8000.0).run()
    next(s for s in at.slider if s.label == "What-if installment rate (1-4)").set_value(4).run()

    # Assessment B: Borderline applicant (dur=24, amt=4000, rate=3)
    next(b for b in at.button if b.label == "Borderline applicant").click().run()
    next(b for b in at.button if b.label == "Assess risk").click().run()
    assert not at.exception

    wi_dur = next(s for s in at.slider if s.label == "What-if duration (months)")
    wi_amt = next(s for s in at.slider if s.label == "What-if credit amount (DM)")
    wi_rate = next(s for s in at.slider if s.label == "What-if installment rate (1-4)")
    assert wi_dur.value == 24
    assert wi_amt.value == 4000.0
    assert wi_rate.value == 3

    m_ens = next(m for m in at.metric if m.label == "What-if Ensemble P(Good)")
    m_anf = next(m for m in at.metric if m.label == "What-if ANFIS P(Good)")
    assert m_ens.delta == "+0.0 pp"
    assert m_anf.delta == "+0.0 pp"


def test_app_inr_mode_and_clipping():
    """Part B: INR sidebar mode converts dynamically from currency constants & clips at 250 / 18424 DM."""
    from currency import DM_MAX, DM_MIN, dm_to_inr

    at = AppTest.from_file(os.path.join(PROJECT_ROOT, "app.py"), default_timeout=30)
    at.run()
    assert not at.exception

    # Check LR explanation caption exists after an assessment
    next(b for b in at.button if b.label == "Safe applicant").click().run()
    next(b for b in at.button if b.label == "Assess risk").click().run()
    caps = [c.value for c in at.caption]
    assert any("LR currently has ACO weight 0.00" in c for c in caps)

    # Switch sidebar to Indian rupees
    at.sidebar.radio[0].set_value("Indian rupees").run()
    assert not at.exception

    # Below 250 DM -> clipped to DM_MIN with visible warning
    inr_input = next(n for n in at.number_input if "Indian Rupees" in n.label)
    inr_low = max(1, int(round(dm_to_inr(DM_MIN - 50.0))))
    inr_input.set_value(inr_low)
    next(b for b in at.button if b.label == "Assess risk").click().run()
    assert not at.exception
    assert at.session_state["last_row"]["credit_amount"] == DM_MIN
    assert any("clipped to" in w.value.lower() for w in at.warning)

    # Above 18,424 DM -> clipped to DM_MAX with visible warning
    inr_input = next(n for n in at.number_input if "Indian Rupees" in n.label)
    inr_high = int(round(dm_to_inr(DM_MAX + 500.0)))
    inr_input.set_value(inr_high)
    next(b for b in at.button if b.label == "Assess risk").click().run()
    assert not at.exception
    assert at.session_state["last_row"]["credit_amount"] == DM_MAX
    assert any("clipped to" in w.value.lower() for w in at.warning)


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
        test_app_whatif_resets_between_assessments,
        test_app_inr_mode_and_clipping,
        test_app_rules_search,
        test_batch_validator_helper,
    ]:
        fn()
        print(f"  [PASS] {fn.__name__}")
    print("\nALL STREAMLIT SMOKE TESTS PASSED - OK")
