from pathlib import Path

from streamlit.testing.v1 import AppTest

from app.views.registry import PAGES
from src.config import ROOT, get_settings

MAIN = str(ROOT / "app" / "main.py")


def test_settings_load():
    s = get_settings()
    assert s.seed == 42
    assert s.endpoint in {"auc", "log_ic50"}
    assert "not clinical treatment recommendations" in s.disclaimer
    assert s.paths["data_raw"] == ROOT / "data" / "raw"


def test_eight_pages_registered():
    assert len(PAGES) == 8
    assert len({p[0] for p in PAGES}) == 8


def test_app_starts_without_exception_and_shows_disclaimer():
    at = AppTest.from_file(MAIN, default_timeout=30).run()
    assert not at.exception
    assert any("Research use only" in m.value for m in at.markdown)


def test_gitignore_blocks_raw_data_and_env():
    text = (Path(ROOT) / ".gitignore").read_text()
    for rule in ("data/raw/", ".env", "occ-files/"):
        assert rule in text
