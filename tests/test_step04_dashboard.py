"""Exercise the real Streamlit fallback when optional raw corpora are absent."""

from pathlib import Path

from streamlit.testing.v1 import AppTest


def test_dashboard_renders_optional_data_fallback_without_exception() -> None:
    app_path = Path(__file__).resolve().parents[1] / "app.py"
    app = AppTest.from_file(str(app_path), default_timeout=120).run()
    assert not app.exception
    rendered_text = [element.value for element in app.markdown]
    assert any("Choisir le corpus" in text for text in rendered_text)
    assert any("Studio Vidéo Tactique" in text for text in rendered_text)
