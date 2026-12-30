"""Functional checks of the complete-season UI and its isolated fallback."""

import json
from pathlib import Path
import sys
import tempfile
from datetime import datetime, timezone
import matplotlib

matplotlib.use("Agg")

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


def healthy(app):
    assert not app.exception, [item.message for item in app.exception]
    assert not app.error, [item.value for item in app.error]


def widget(app, label):
    return next(item for item in app.selectbox if item.label == label)


def main():
    from streamlit.testing.v1 import AppTest
    from src.data_loader import load_match_catalog
    from src.season_corpus import CORPUS, REPORTS, sha256, write_json

    app_signature = sha256(ROOT / "app.py")
    app = AppTest.from_file(str(ROOT / "app.py"), default_timeout=60).run()
    healthy(app)
    radio = next(item for item in app.radio if item.key == "active_corpus")
    season_option = next(option for option in radio.options if option.startswith("Premier League 2015/16"))
    radio.set_value(season_option).run()
    healthy(app)
    assert len(widget(app, "Sélectionner un match à analyser :").options) == 380
    assert any(item.label == "ROC-AUC test réservé" for item in app.metric)
    assert not any(item.label == "ROC-AUC hors match (CV)" for item in app.metric)
    assert any("ne contiennent pas StatsBomb 360" in item.value for item in app.info)
    assert not any("Inspecteur StatsBomb 360" in item.value for item in app.markdown)
    shap_selector = widget(app, "Choisir le tir à expliquer :")
    assert shap_selector.options
    shap_selector.select(shap_selector.options[0]).run()
    healthy(app)
    assert any(item.label == "xG du tir expliqué" for item in app.metric)
    next(item for item in app.checkbox if item.key.startswith("global_shap_")).check().run()
    healthy(app)
    assert any(table.value.columns.tolist() == ["Variable", "SHAP moyen absolu (log-odds)"] for table in app.dataframe)
    catalog = load_match_catalog(CORPUS)
    split = json.loads((REPORTS / "split.json").read_text(encoding="utf-8"))
    for partition in ["train", "calibration", "test"]:
        mid = split[partition + "_match_ids"][0]
        match = catalog.loc[catalog.match_id.eq(mid)].iloc[0]
        widget(app, "Sélectionner un match à analyser :").select(match.label).run()
        healthy(app)
        metric = next(item for item in app.metric if item.label == "Buts du match")
        assert metric.value == f"{int(match.home_score)+int(match.away_score)} ⚽"
        shot_table = next(table.value for table in app.dataframe if "custom_xg" in table.value.columns)
        assert len(shot_table) > 0 and shot_table.custom_xg.notna().all()
        for team in widget(app, "Choisir une équipe :").options:
            widget(app, "Choisir une équipe :").select(team).run()
            healthy(app)
        print(f"OK: season {partition} fixture, score, shots and both teams", flush=True)
    invalid_match = catalog.loc[catalog.match_id.eq(3754162)].iloc[0]
    widget(app, "Sélectionner un match à analyser :").select(invalid_match.label).run()
    healthy(app)
    shot_table = next(table.value for table in app.dataframe if "custom_xg" in table.value.columns)
    assert shot_table.custom_xg.isna().sum() == 1
    assert any("non évalué" in item.value for item in app.warning)
    print("OK: out-of-bounds shot remains visible with missing xG and explicit warning", flush=True)
    widget(app, "Pondération du réseau :").select("xT positif cumulé").run()
    healthy(app)
    assert any("243 matchs" in item.value for item in app.caption)
    assert any("76 matchs" in item.value for item in app.caption)
    next(item for item in app.radio if item.key == "active_corpus").set_value("Démonstration - Mondial 2022").run()
    healthy(app)
    assert len(widget(app, "Sélectionner un match à analyser :").options) == 10
    assert any(item.label == "ROC-AUC hors match (CV)" for item in app.metric)
    print("OK: switching back preserves the original ten-match demo", flush=True)
    source = (
        (ROOT / "app.py")
        .read_text(encoding="utf-8")
        .replace("ROOT = Path(__file__).resolve().parent", f"ROOT = Path({str(ROOT)!r})")
    )
    with tempfile.TemporaryDirectory(prefix="season-ui-") as directory:
        report = json.loads((REPORTS / "xg_evaluation.json").read_text(encoding="utf-8"))
        report["deployment_model"]["sha256"] = "wrong"
        stale_path = Path(directory) / "stale.json"
        stale_path.write_text(json.dumps(report), encoding="utf-8")
        source = source.replace(
            'METRICS_PATH = SEASON_REPORTS / "xg_evaluation.json"', f"METRICS_PATH = Path({str(stale_path)!r})"
        )
        stale = AppTest.from_string(source, default_timeout=60).run()
        next(item for item in stale.radio if item.key == "active_corpus").set_value(season_option).run()
        healthy(stale)
        assert any(item.label == "Validation locale" and item.value == "Non disponible" for item in stale.metric)
        assert any("StatsBomb" in item.value for item in stale.warning)
    print("OK: stale season model/report triggers explicit provider fallback", flush=True)
    assert sha256(ROOT / "app.py") == app_signature, "Application changed during UI verification."
    write_json(
        REPORTS / "dashboard_verification.json",
        {
            "status": "passed",
            "created_at_utc": datetime.now(timezone.utc).isoformat(),
            "app_sha256": app_signature,
            "evaluation_sha256": sha256(REPORTS / "xg_evaluation.json"),
            "checks": [
                "380 matches visible",
                "train/calibration/test fixtures and both teams",
                "official match goals",
                "readable xG and xT results",
                "out-of-bounds shot explicitly unscored",
                "switch back to original 10-match corpus",
                "stale model triggers provider fallback",
            ],
        },
    )


if __name__ == "__main__":
    main()
