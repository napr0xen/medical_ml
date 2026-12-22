"""Dashboard tests for predictor / model lab / explainability on SYNTHETIC data + a synthetic registered model."""
import pytest
import streamlit as st
from streamlit.testing.v1 import AppTest

from app.views.registry import IMPLEMENTED, PAGES
from src.models import model_registry, training
from tests.test_ml_pipeline import FAST, ml_processed  # noqa: F401


def run(module: str, timeout: int = 90) -> AppTest:
    return AppTest.from_string(f"from app.views import {module}\n{module}.render()", default_timeout=timeout).run()


@pytest.fixture
def deployed(ml_processed):  # noqa: F811
    st.cache_data.clear()
    st.cache_resource.clear()
    r = training.run_experiment("random", ["compound_mean", "lightgbm"], config=FAST, seed=1, processed=ml_processed, keep_models=True)
    training.deploy(r, training.load_modelling_tables(ml_processed), name="lightgbm", processed=ml_processed)
    return ml_processed


def test_all_eight_pages_are_implemented():
    assert {p[0] for p in PAGES} == set(IMPLEMENTED)


def test_predictor_without_model_shows_guidance(ml_processed):  # noqa: F811
    st.cache_data.clear(); st.cache_resource.clear()
    at = run("predictor")
    assert not at.exception and any("No trained model" in w.value for w in at.warning)


def test_predictor_end_to_end_shows_prediction_measured_and_disclaimer(deployed):
    at = run("predictor")
    assert not at.exception, [e.value for e in at.exception]
    at.button[0].click().run()
    assert not at.exception, [e.value for e in at.exception]
    labels = [m.label for m in at.metric]
    assert any("Predicted AUC" in l for l in labels) and any("Measured AUC" in l for l in labels)
    assert any("Research use only" in m.value for m in at.markdown)  # clinical disclaimer present
    assert any("not biological causation" in c.value for c in at.caption)


def test_predictor_custom_smiles_flags_out_of_domain_and_bad_input(deployed):
    at = run("predictor")
    at.text_input[0].set_value("CCCCCCCCCCCCCCCCCCCCCCCCCCCC(F)(F)F")
    at.button[0].click().run()
    assert not at.exception and any("not in the model's training data" in w.value for w in at.warning)
    at.text_input[0].set_value("definitely not smiles")
    at.button[0].click().run()
    assert not at.exception and any("could not be parsed" in w.value for w in at.warning)


def test_predictor_reports_tampered_model_instead_of_crashing(deployed):
    best = model_registry.read_registry()["best"]
    with open(model_registry.models_dir() / best["name"] / best["version"] / "model.joblib", "ab") as f:
        f.write(b"x")
    st.cache_resource.clear()
    at = run("predictor")
    assert not at.exception and any("could not be loaded safely" in e.value for e in at.error)


def test_model_lab_renders_all_tabs_and_controlled_training(deployed):
    at = run("model_lab", 180)
    assert not at.exception, [e.value for e in at.exception]
    assert len(at.tabs) == 6
    at.button[0].click().run(timeout=180)  # controlled training with default light models on the tiny synthetic data
    assert not at.exception, [e.value for e in at.exception]


def test_explainability_page_renders(deployed):
    at = run("explainability")
    assert not at.exception, [e.value for e in at.exception]
    assert any("do not show that a gene" in w.value for w in at.warning)  # correlation-vs-causation banner
