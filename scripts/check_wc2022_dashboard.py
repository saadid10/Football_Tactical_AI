"""Functional checks of the World Cup 2022 (+ StatsBomb 360) dashboard integration."""

import json
from pathlib import Path
import sys
import tempfile

import matplotlib

matplotlib.use("Agg")

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

WC_CORPUS = ROOT / "data/corpora/wc_2022"
WC_REPORTS = ROOT / "reports/wc_2022"


def healthy(app):
    assert not app.exception, [item.message for item in app.exception]
    assert not app.error, [item.value for item in app.error]


def widget(app, label):
    return next(item for item in app.selectbox if item.label == label)


def main():
    from streamlit.testing.v1 import AppTest
    from src.data_loader import load_match_catalog
    from src.season_corpus import sha256

    app_sig = sha256(ROOT / "app.py")
    app = AppTest.from_file(str(ROOT / "app.py"), default_timeout=60).run()
    healthy(app)

    radio = next(item for item in app.radio if item.key == "active_corpus")
    wc_opt = next(o for o in radio.options if o.startswith("Mondial 2022 · 64 matchs + 360"))
    radio.set_value(wc_opt).run()
    healthy(app)

    assert len(widget(app, "Sélectionner un match à analyser :").options) == 64
    assert any(item.label == "ROC-AUC test réservé (360)" for item in app.metric)
    shap_selector = widget(app, "Choisir le tir à expliquer :")
    assert shap_selector.options
    shap_selector.select(shap_selector.options[0]).run()
    healthy(app)
    assert any(item.label == "xG du tir expliqué" for item in app.metric)

    catalog = load_match_catalog(WC_CORPUS)
    split = json.loads((WC_REPORTS / "split.json").read_text(encoding="utf-8"))

    # Check train, calibration, test, plus Canada vs Morocco (own goal + missing-360 shot)
    check_mids = [
        split["train_match_ids"][0],
        split["calibration_match_ids"][0],
        split["test_match_ids"][-1],  # Final Argentina vs France
        3857276,  # Canada 1 - 2 Morocco (1 own goal + 1 shot missing 360)
    ]
    for mid in check_mids:
        row = catalog.loc[catalog.match_id.eq(mid)].iloc[0]
        widget(app, "Sélectionner un match à analyser :").select(row.label).run()
        healthy(app)
        buts_metric = next(m for m in app.metric if m.label == "Buts du match")
        assert buts_metric.value == f"{int(row.home_score) + int(row.away_score)} ⚽"
        shot_table = next(t.value for t in app.dataframe if "custom_xg" in t.value.columns)
        assert "xg_sans_360" in shot_table.columns
        assert shot_table["custom_xg"].notna().all()
        # Switch shot in 360 inspector (including last shot if multiple exist)
        shot_sel = widget(app, "Choisir un tir à inspecter en vue 360 :")
        if len(shot_sel.options) > 1:
            shot_sel.select(shot_sel.options[-1]).run()
            healthy(app)
        if mid == 3857276:
            assert (shot_table["has_360"] == 0).sum() == 1
            assert shot_table.loc[shot_table["has_360"] == 0, "custom_xg"].notna().all()
            no_360_opts = [opt for opt in shot_sel.options if "[sans 360]" in opt]
            assert len(no_360_opts) == 1, f"Expected 1 shot without 360, got {no_360_opts}"
            shot_sel = widget(app, "Choisir un tir à inspecter en vue 360 :")
            shot_sel.select(no_360_opts[0]).run()
            healthy(app)
            assert any("Aucune capture StatsBomb 360 disponible" in info.value for info in app.info)
            no_360_shot = next(
                option for option in widget(app, "Choisir le tir à expliquer :").options if "Tajon Buchanan" in option
            )
            widget(app, "Choisir le tir à expliquer :").select(no_360_shot).run()
            healthy(app)
            assert any(item.label == "xG du tir expliqué" for item in app.metric)
        print(f"OK: WC 2022 match {mid} ({row.label})", flush=True)

    global_checkbox = next(item for item in app.checkbox if item.key.startswith("global_shap_"))
    global_checkbox.set_value(True).run()
    healthy(app)
    assert any(table.value.columns.tolist() == ["Variable", "SHAP moyen absolu (log-odds)"] for table in app.dataframe)
    print("OK: local and global SHAP explanations use the WC training partition", flush=True)

    # Switch to all 3 corpora and verify clean isolation
    season_opt = next(o for o in radio.options if o.startswith("Premier League 2015/16"))
    next(r for r in app.radio if r.key == "active_corpus").set_value(season_opt).run()
    healthy(app)
    assert len(widget(app, "Sélectionner un match à analyser :").options) == 380
    next(r for r in app.radio if r.key == "active_corpus").set_value("Démonstration - Mondial 2022").run()
    healthy(app)
    assert len(widget(app, "Sélectionner un match à analyser :").options) == 10
    print("OK: switching cleanly between Demo (10), WC 2022 + 360 (64), and EPL (380)", flush=True)

    # Stale WC 2022 report fallback check
    source = (
        (ROOT / "app.py")
        .read_text(encoding="utf-8")
        .replace("ROOT = Path(__file__).resolve().parent", f"ROOT = Path({str(ROOT)!r})")
    )
    with tempfile.TemporaryDirectory(prefix="wc360-stale-") as tmpdir:
        rep = json.loads((WC_REPORTS / "xg_evaluation.json").read_text(encoding="utf-8"))
        rep["deployment_model"]["sha256"] = "tampered"
        stale_path = Path(tmpdir) / "stale_wc.json"
        stale_path.write_text(json.dumps(rep), encoding="utf-8")
        stale_src = source.replace(
            "METRICS_PATH = WC2022_REPORTS / 'xg_evaluation.json'", f"METRICS_PATH = Path({str(stale_path)!r})"
        )
        stale_app = AppTest.from_string(stale_src, default_timeout=60).run()
        next(r for r in stale_app.radio if r.key == "active_corpus").set_value(wc_opt).run()
        healthy(stale_app)
        assert any(m.label == "Validation locale" and m.value == "Non disponible" for m in stale_app.metric)
        assert any("StatsBomb" in w.value for w in stale_app.warning)
    print("OK: stale WC 2022 360 report triggers explicit fallback", flush=True)
    assert sha256(ROOT / "app.py") == app_sig


if __name__ == "__main__":
    main()
