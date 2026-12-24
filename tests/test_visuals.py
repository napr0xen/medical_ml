"""Custom visual elements and the AUC playground (synthetic inputs only)."""
import re

import pytest
from streamlit.testing.v1 import AppTest

from app.components import visuals


def test_curve_art_is_deterministic_escaped_and_animated():
    a, b, c = visuals.curve_art("Drug explorer"), visuals.curve_art("Drug explorer"), visuals.curve_art("Model laboratory")
    assert a == b and a != c  # one stable glyph per page, different pages differ
    assert a.count('class="cv"') == 5 and 'aria-label' in a
    assert all(float(n) == float(n) for n in re.findall(r"-?\d+\.\d", a))  # no nan/inf in paths
    assert "nan" not in a.lower()


def test_header_and_kpi_escape_html():
    h = visuals.page_header_html("<script>x</script>", "a & b")
    assert "<script>" not in h and "&lt;script&gt;" in h and "a &amp; b" in h
    k = visuals.kpi_row([("<b>", "1,395", "hint")])
    assert "<b>" not in k and "1,395" in k


def test_sensitivity_scale_marks_predicted_measured_interval_and_clamps():
    ref = {"q5": 0.4, "q25": 0.8, "q50": 0.92, "q75": 1.2, "q95": 1.5}
    s = visuals.sensitivity_scale(1.04, (0.76, 1.32), 0.87, ref)
    assert "Predicted AUC 1.040" in s and "Measured AUC 0.870" in s and "90% prediction interval 0.76 to 1.32" in s
    out = visuals.sensitivity_scale(5.0, None, None, None)  # out-of-range value must not break the geometry
    assert "Measured" not in out and "<svg" in out and "nan" not in out.lower()


def test_auc_playground_responds_to_sliders():
    at = AppTest.from_string("from app.views import methodology\nmethodology.render()", default_timeout=60).run()
    assert not at.exception, [e.value for e in at.exception]
    before = float(next(m for m in at.metric if m.label.startswith("AUC from")).value)
    potent = next(s for s in at.slider if s.label.startswith("Potency"))
    potent.set_value(1.5).run()  # EC50 pushed above the tested range -> weak response -> AUC rises toward 1
    after = float(next(m for m in at.metric if m.label.startswith("AUC from")).value)
    assert after > before and after == pytest.approx(1.0, abs=0.2)
