"""Functional Streamlit checks; no browser or external service is needed."""
import faulthandler
import json
import tempfile
from pathlib import Path

from streamlit.testing.v1 import AppTest

ROOT = Path(__file__).resolve().parents[1]


def healthy(app):
    assert not app.exception, [e.message for e in app.exception]
    assert not app.error, [e.value for e in app.error]


def check_dashboard():
    app = AppTest.from_file(str(ROOT / "app.py"), default_timeout=30).run()
    healthy(app)
    assert len(app.tabs) == 7  # five main tabs and two spatial subtabs
    assert any(e.label == "ROC-AUC hors match (CV)" for e in app.metric)
    match_count = len(app.selectbox[0].options)
    for match in app.selectbox[0].options:
        app.selectbox[0].select(match).run()
        healthy(app)
        for team in app.selectbox[1].options:
            app.selectbox[1].select(team).run()
            healthy(app)
    print(f"OK: {match_count} matches and their teams", flush=True)
    for game in app.selectbox[2].options:
        # Widget options are formatted strings; the underlying value is an int.
        app.selectbox[2].select(int(game)).run()
        healthy(app)
    for frame in [1, 300]:
        app.slider[0].set_value(frame).run()
        healthy(app)
    print("OK: both CSV tracking games and frame limits", flush=True)
    app.text_input[0].input("[").run()
    healthy(app)
    app.text_input[0].input("Messi").run()
    healthy(app)
    assert len(app.dataframe[2].value) > 0
    print("OK: literal and named player searches", flush=True)

    source = (ROOT / "app.py").read_text(encoding="utf-8")
    source = source.replace("ROOT = Path(__file__).resolve().parent", f"ROOT = Path({str(ROOT)!r})")
    missing = source.replace('MODEL_PATH = ROOT / "models" / "xg_baseline.joblib"',
                             'MODEL_PATH = ROOT / "models" / "missing_for_test.joblib"')
    fallback = AppTest.from_string(missing, default_timeout=30).run()
    healthy(fallback)
    assert any("StatsBomb" in w.value for w in fallback.warning)
    assert any(e.label == "Validation locale" and e.value == "Non disponible" for e in fallback.metric)
    print("OK: missing model shows the actual fallback source", flush=True)

    with tempfile.TemporaryDirectory(prefix="football-metrics-") as directory:
        stale = json.loads((ROOT / "reports/xg_evaluation.json").read_text(encoding="utf-8"))
        stale["deployment_model"]["sha256"] = "wrong-model-hash"
        stale_path = Path(directory) / "stale.json"
        stale_path.write_text(json.dumps(stale), encoding="utf-8")
        stale_source = source.replace('METRICS_PATH = ROOT / "reports" / "xg_evaluation.json"',
                                      f"METRICS_PATH = Path({str(stale_path)!r})")
        stale_app = AppTest.from_string(stale_source, default_timeout=30).run()
        healthy(stale_app)
        assert any(e.label == "Validation locale" and e.value == "Non disponible" for e in stale_app.metric)
    print("OK: stale metrics are hidden", flush=True)


if __name__ == "__main__":
    faulthandler.dump_traceback_later(120, exit=True)
    try:
        check_dashboard()
    finally:
        faulthandler.cancel_dump_traceback_later()
