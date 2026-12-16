"""Functional Streamlit checks; no browser or external service is needed."""
import faulthandler
import json
import tempfile
import sys
from pathlib import Path

from streamlit.testing.v1 import AppTest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


def healthy(app):
    assert not app.exception, [e.message for e in app.exception]
    assert not app.error, [e.value for e in app.error]


def widget(app, label):
    return next(item for item in app.selectbox if item.label == label)


def check_dashboard():
    app = AppTest.from_file(str(ROOT / "app.py"), default_timeout=30).run()
    healthy(app)
    assert len(app.tabs) == 7  # five main tabs and two spatial subtabs
    next(r for r in app.radio if r.key == "active_corpus").set_value("Démonstration - Mondial 2022").run()
    healthy(app)
    assert any(e.label == "ROC-AUC hors match (CV)" for e in app.metric)
    demo_shap = widget(app, "Choisir le tir à expliquer :")
    assert demo_shap.options
    demo_shap.select(demo_shap.options[0]).run()
    healthy(app)
    assert any(item.label == "xG du tir expliqué" for item in app.metric)
    match_count = len(app.selectbox[0].options)
    for match in app.selectbox[0].options:
        app.selectbox[0].select(match).run()
        healthy(app)
        for team in widget(app, "Choisir une équipe :").options:
            widget(app, "Choisir une équipe :").select(team).run()
            healthy(app)
    print(f"OK: {match_count} matches and their teams", flush=True)
    next(item for item in app.checkbox if item.key == "global_shap_Démonstration - Mondial 2022").check().run()
    healthy(app)
    assert any(table.value.columns.tolist() == ["Variable", "SHAP moyen absolu (log-odds)"]
               for table in app.dataframe)
    print("OK: local and global SHAP on the ten-match demonstration", flush=True)
    weight = widget(app, "Pondération du réseau :")
    weight.select("xT positif cumulé").run()
    healthy(app)
    assert any("Contribution xT" in item.value for item in app.markdown)
    widget(app, "Pondération du réseau :").select("Volume de passes").run()
    healthy(app)
    print("OK: xT heatmap, player totals and weighted pass network", flush=True)
    for game in widget(app, "Match Metrica (indépendant du match StatsBomb) :").options:
        # Widget options are formatted strings; the underlying value is an int.
        widget(app, "Match Metrica (indépendant du match StatsBomb) :").select(int(game)).run()
        healthy(app)
    for frame in [1, 300]:
        app.slider[0].set_value(frame).run()
        healthy(app)
    area_metrics = [float(metric.value.replace(" %", "")) for metric in app.metric if metric.label.startswith("Espace géométrique")]
    assert len(area_metrics) == 2 and abs(sum(area_metrics) - 100) <= 0.2
    next(item for item in app.checkbox if item.key == "show_voronoi").uncheck().run()
    healthy(app)
    next(item for item in app.checkbox if item.key == "show_voronoi").check().run()
    healthy(app)
    print("OK: both CSV tracking games, frame limits and Voronoi partition", flush=True)
    widget(app, "Championnat du joueur cible :").select("France").run()
    healthy(app)
    target_widget = widget(app, "Joueur de référence :")
    # select uses the underlying profile identifier, not the formatted player label.
    import pandas as pd
    all_profiles = pd.read_csv(ROOT / "reports/scouting_profiles.csv")
    target_id = all_profiles.loc[all_profiles.competition.eq("France"), "profile_id"].iloc[-1]
    target_widget.select(target_id).run()
    healthy(app)
    next(item for item in app.checkbox if item.key == "same_style").check().run()
    healthy(app)
    similarity_table = next(table.value for table in app.dataframe if "cosine_similarity" in table.value.columns)
    target = all_profiles.loc[all_profiles.profile_id.eq(target_id)].iloc[0]
    assert len(similarity_table) > 0 and similarity_table.cluster.eq(target.cluster).all()
    assert not similarity_table.short_name.eq(target.short_name).any()
    assert any(item.label == "Groupe attribué par KMeans" for item in app.metric)
    assert any("Contribution SHAP (affinité cluster)" in table.value.columns for table in app.dataframe)
    assert any("Contribution cosinus" in table.value.columns for table in app.dataframe)
    next(item for item in app.checkbox if item.key == "global_scouting_shap").check().run()
    healthy(app)
    assert any("SHAP moyen absolu (affinité cluster)" in table.value.columns for table in app.dataframe)
    assert not any(
        any(col in ("short_name", "observed_teams") and table.value[col].astype(str).str.contains(r"\\u", regex=True).any()
            for col in table.value.columns)
        for table in app.dataframe
    )
    print("OK: season profiles, style clustering, cosine recommendations and Scouting SHAP", flush=True)
    player_name_input = next(item for item in app.text_input if item.label == "Recherche par nom de joueur :")
    player_name_input.input("[").run()
    healthy(app)
    player_name_input.input("Messi").run()
    healthy(app)
    player_table = next(table.value for table in app.dataframe if "birth_date" in table.value.columns)
    assert len(player_table) > 0
    assert any(
        table.value.columns.tolist() == ["Transfert / test", "Comparaison", "ROC-AUC", "Brier", "Log Loss"]
        and len(table.value) == 6
        for table in app.table
    )
    assert any("référence fournisseur" in info.value for info in app.info)
    print("OK: literal and named player searches plus readable transfer table", flush=True)

    source = (ROOT / "app.py").read_text(encoding="utf-8")
    source = source.replace("ROOT = Path(__file__).resolve().parent", f"ROOT = Path({str(ROOT)!r})")
    missing = source.replace('MODEL_PATH = ROOT / "models" / "xg_baseline.joblib"',
                             'MODEL_PATH = ROOT / "models" / "missing_for_test.joblib"')
    fallback = AppTest.from_string(missing, default_timeout=30).run()
    next(r for r in fallback.radio if r.key == "active_corpus").set_value("Démonstration - Mondial 2022").run()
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
        next(r for r in stale_app.radio if r.key == "active_corpus").set_value("Démonstration - Mondial 2022").run()
        healthy(stale_app)
        assert any(e.label == "Validation locale" and e.value == "Non disponible" for e in stale_app.metric)
    print("OK: stale metrics are hidden", flush=True)

    transfer_report_path = ROOT / "reports/cross_competition/xg_transfer_evaluation.json"
    if transfer_report_path.is_file():
        with tempfile.TemporaryDirectory(prefix="football-transfer-") as directory:
            stale_transfer = json.loads(transfer_report_path.read_text(encoding="utf-8"))
            first_key = next(iter(stale_transfer["input_sha256"]))
            stale_transfer["input_sha256"][first_key] = "wrong-source-hash"
            stale_transfer_path = Path(directory) / "stale_transfer.json"
            stale_transfer_path.write_text(json.dumps(stale_transfer), encoding="utf-8")
            tampered_source = source.replace(
                'CROSS_COMPETITION_REPORT_PATH = ROOT / "reports" / "cross_competition" / "xg_transfer_evaluation.json"',
                f"CROSS_COMPETITION_REPORT_PATH = Path({str(stale_transfer_path)!r})",
            )
            tampered_app = AppTest.from_string(tampered_source, default_timeout=30).run()
            healthy(tampered_app)
            assert not any(
                table.value.columns.tolist() == ["Transfert / test", "Comparaison", "ROC-AUC", "Brier", "Log Loss"]
                for table in tampered_app.table
            )
            assert any("Résultat de transfert masqué" in w.value for w in tampered_app.warning)
        print("OK: tampered transfer report is hidden", flush=True)


if __name__ == "__main__":
    faulthandler.dump_traceback_later(300, exit=True)
    try:
        # Load scientific native extensions on the main thread before Streamlit
        # starts its script thread (avoids Windows import/loader stalls).
        from mplsoccer import Pitch
        from src.models_xg import FEATURE_COLUMNS
        check_dashboard()
    finally:
        faulthandler.cancel_dump_traceback_later()
