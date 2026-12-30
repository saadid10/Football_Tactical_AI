"""
Verification complete du projet Football Tactical AI.
Execute depuis la racine du projet : python -m scripts.verify_project
"""

import sys
import json
import hashlib
import traceback
import subprocess
from pathlib import Path

if sys.stdout and hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
PASS = 0
FAIL = 0
WARN = 0


def ok(msg):
    global PASS
    PASS += 1
    print(f"  [PASS] {msg}")


def fail(msg):
    global FAIL
    FAIL += 1
    print(f"  [FAIL] {msg}")


def warn(msg):
    global WARN
    WARN += 1
    print(f"  [WARN] {msg}")


def section(title):
    print(f"\n{'='*60}")
    print(f"  {title}")
    print(f"{'='*60}")


# ===================================================================
# 1. STRUCTURE DU PROJET
# ===================================================================
section("1. STRUCTURE DU PROJET")

required_files = [
    "app.py",
    "README.md",
    "requirements.txt",
    ".gitignore",
    "src/__init__.py",
    "src/data_loader.py",
    "src/features.py",
    "src/models_xg.py",
    "src/wyscout_loader.py",
    "src/tracking_loader.py",
    "models/xg_baseline.joblib",
    "reports/metrics_xg.json",
    "reports/xg_evaluation.json",
    "reports/xg_calibration.png",
    "reports/xg_oof_predictions.csv",
    "scripts/evaluate_xg.py",
    "scripts/download_statsbomb_starter.py",
    "tests/test_validation.py",
]
for f in required_files:
    p = ROOT / f
    if p.is_file() and p.stat().st_size > 0:
        ok(f"{f} ({p.stat().st_size:,} bytes)")
    elif p.is_file():
        fail(f"{f} existe mais est VIDE (0 bytes)")
    else:
        fail(f"{f} INTROUVABLE")

# ===================================================================
# 2. DONNEES STATSBOMB
# ===================================================================
section("2. DONNEES STATSBOMB")

events_dir = ROOT / "open-data" / "data" / "events"
matches_file = ROOT / "open-data" / "data" / "matches" / "43" / "106.json"

if matches_file.is_file():
    ok(f"Fichier matches/43/106.json ({matches_file.stat().st_size:,} bytes)")
else:
    fail("matches/43/106.json introuvable")

expected_match_ids = [3857276, 3869151, 3869152, 3869220, 3869321, 3869354, 3869486, 3869519, 3869552, 3869685]

for mid in expected_match_ids:
    epath = events_dir / f"{mid}.json"
    if epath.is_file() and epath.stat().st_size > 1000:
        ok(f"events/{mid}.json ({epath.stat().st_size:,} bytes)")
    elif epath.is_file():
        fail(f"events/{mid}.json trop petit ({epath.stat().st_size} bytes)")
    else:
        fail(f"events/{mid}.json INTROUVABLE")

# ===================================================================
# 3. CHARGEMENT DES DONNEES STATSBOMB
# ===================================================================
section("3. CHARGEMENT DES DONNEES (data_loader + features)")

try:
    from src.data_loader import load_match_catalog, load_events

    catalog = load_match_catalog()
    ok(f"Catalogue charge : {len(catalog)} matchs")

    if set(catalog["match_id"]) == set(expected_match_ids):
        ok(f"Tous les {len(expected_match_ids)} match_ids attendus sont presents")
    else:
        missing = set(expected_match_ids) - set(catalog["match_id"])
        extra = set(catalog["match_id"]) - set(expected_match_ids)
        if missing:
            fail(f"Match IDs manquants : {missing}")
        if extra:
            warn(f"Match IDs supplementaires : {extra}")

    # Verifier les labels des matchs Morocco
    matches_json = json.loads(matches_file.read_text(encoding="utf-8"))
    match_names = {}
    for m in matches_json:
        mid = m["match_id"]
        match_names[mid] = f"{m['home_team']['home_team_name']} vs {m['away_team']['away_team_name']}"

    expected_labels = {
        3857276: "Canada vs Morocco",
        3869220: "Morocco vs Spain",
        3869486: "Morocco vs Portugal",
        3869552: "France vs Morocco",
        3869685: "Argentina vs France",
    }
    for mid, expected in expected_labels.items():
        actual = match_names.get(mid, "INTROUVABLE")
        if expected == actual:
            ok(f"Match {mid} = {actual}")
        else:
            fail(f"Match {mid} attendu '{expected}' mais obtenu '{actual}'")

except Exception as e:
    fail(f"Erreur chargement catalogue : {e}")
    traceback.print_exc()

# ===================================================================
# 4. EXTRACTION DES TIRS ET FEATURES
# ===================================================================
section("4. EXTRACTION DES TIRS ET FEATURES xG")

try:
    from src.features import extract_shots_features
    import pandas as pd

    all_shots_list = []
    for mid in catalog["match_id"]:
        events = load_events(int(mid))
        shots = extract_shots_features(events)
        all_shots_list.append(shots)

    all_shots = pd.concat(all_shots_list, ignore_index=True)
    n_shots = len(all_shots)
    n_goals = int(all_shots["is_goal"].sum())
    ok(f"Total tirs extraits : {n_shots}")
    ok(f"Total buts : {n_goals}")

    if "match_id" in all_shots.columns and not all_shots["match_id"].isna().any():
        ok("Colonne match_id presente et sans NaN")
    else:
        fail("match_id manquant ou contient des NaN")

    required_features = ["distance_to_goal", "shot_angle_deg", "is_header", "is_penalty"]
    for feat in required_features:
        if feat in all_shots.columns:
            n_na = all_shots[feat].isna().sum()
            if n_na == 0:
                ok(f"Feature '{feat}' : OK (0 NaN)")
            else:
                warn(f"Feature '{feat}' : {n_na} NaN sur {n_shots}")
        else:
            fail(f"Feature '{feat}' MANQUANTE")

    # Verifier les distances (doivent etre entre 0 et ~130)
    d = all_shots["distance_to_goal"]
    if d.min() >= 0 and d.max() <= 130:
        ok(f"distance_to_goal dans [0, 130] : min={d.min():.1f}, max={d.max():.1f}")
    else:
        fail(f"distance_to_goal hors bornes : min={d.min():.1f}, max={d.max():.1f}")

    # Verifier les angles (doivent etre entre 0 et 180)
    a = all_shots["shot_angle_deg"]
    if a.min() >= 0 and a.max() <= 180:
        ok(f"shot_angle_deg dans [0, 180] : min={a.min():.1f}, max={a.max():.1f}")
    else:
        fail(f"shot_angle_deg hors bornes : min={a.min():.1f}, max={a.max():.1f}")

except Exception as e:
    fail(f"Erreur extraction tirs : {e}")
    traceback.print_exc()

# ===================================================================
# 5. MODELE xG ET METRIQUES
# ===================================================================
section("5. MODELE xG ET METRIQUES")

try:
    import joblib
    from sklearn.metrics import roc_auc_score, brier_score_loss

    model = joblib.load(ROOT / "models" / "xg_baseline.joblib")
    ok("Modele xg_baseline.joblib charge avec succes")

    # Predictions in-sample
    X = all_shots[required_features].dropna()
    y = all_shots.loc[X.index, "is_goal"].astype(int)
    probs = model.predict_proba(X)[:, 1]
    auc = roc_auc_score(y, probs)
    brier = brier_score_loss(y, probs)
    ok(f"In-sample AUC = {auc:.4f}")
    ok(f"In-sample Brier = {brier:.4f}")

    # Comparer avec metrics_xg.json
    metrics = json.loads((ROOT / "reports" / "metrics_xg.json").read_text(encoding="utf-8"))
    ok(f"metrics_xg.json : n_samples={metrics['n_samples']}, n_goals={metrics['n_goals']}")

    if metrics["n_samples"] == n_shots:
        ok(f"n_samples ({metrics['n_samples']}) == tirs extraits ({n_shots})")
    else:
        warn(f"n_samples ({metrics['n_samples']}) != tirs extraits ({n_shots}) - possible si filtre different")

    cv_brier = metrics.get("cv_brier_score", metrics.get("cv_brier"))
    baseline_brier = metrics.get("constant_baseline_brier")
    if cv_brier is not None and baseline_brier is not None:
        if cv_brier < baseline_brier:
            ok(f"CV Brier ({cv_brier:.4f}) < Baseline ({baseline_brier:.4f}) => modele meilleur que constante")
        else:
            fail(f"CV Brier ({cv_brier:.4f}) >= Baseline ({baseline_brier:.4f}) => modele pas meilleur que constante")

    # Verifier xg_evaluation.json
    eval_path = ROOT / "reports" / "xg_evaluation.json"
    if eval_path.is_file():
        evaluation = json.loads(eval_path.read_text(encoding="utf-8"))
        ok(
            f"xg_evaluation.json : {evaluation['inventory']['matches']} matchs, "
            f"{evaluation['inventory']['shots_evaluated']} tirs evalues"
        )

        # Verifier que le hash du modele correspond
        model_hash = hashlib.sha256((ROOT / "models" / "xg_baseline.joblib").read_bytes()).hexdigest()
        saved_hash = evaluation.get("deployment_model", {}).get("sha256", "")
        if model_hash == saved_hash:
            ok("SHA256 du modele correspond a xg_evaluation.json")
        else:
            fail(
                f"SHA256 du modele NE CORRESPOND PAS :\n"
                f"  modele actuel : {model_hash[:16]}...\n"
                f"  xg_evaluation : {saved_hash[:16]}..."
            )

        # Verifier OOF predictions
        oof_path = ROOT / "reports" / "xg_oof_predictions.csv"
        if oof_path.is_file():
            oof = pd.read_csv(oof_path)
            ok(f"xg_oof_predictions.csv : {len(oof)} lignes")
            if len(oof) == evaluation["inventory"]["shots_evaluated"]:
                ok("Nombre de lignes OOF == shots_evaluated")
            else:
                fail(f"OOF lignes ({len(oof)}) != shots_evaluated ({evaluation['inventory']['shots_evaluated']})")
    else:
        fail("xg_evaluation.json INTROUVABLE")

except Exception as e:
    fail(f"Erreur modele/metriques : {e}")
    traceback.print_exc()

# ===================================================================
# 6. DONNEES WYSCOUT
# ===================================================================
section("6. DONNEES WYSCOUT")

try:
    from src.wyscout_loader import load_wyscout_players, load_wyscout_teams

    players = load_wyscout_players()
    teams = load_wyscout_teams()
    ok(f"Wyscout joueurs : {len(players)}")
    ok(f"Wyscout equipes : {len(teams)}")

    if len(players) >= 3000:
        ok(f"Plus de 3000 joueurs ({len(players)})")
    else:
        warn(f"Seulement {len(players)} joueurs (attendu ~3603)")

    if len(teams) >= 100:
        ok(f"Plus de 100 equipes ({len(teams)})")
    else:
        warn(f"Seulement {len(teams)} equipes (attendu ~142)")

    # Verifier colonnes
    for col in ["player_id", "short_name", "role", "passport_country"]:
        if col in players.columns:
            ok(f"Colonne joueurs '{col}' presente")
        else:
            fail(f"Colonne joueurs '{col}' MANQUANTE")

except Exception as e:
    fail(f"Erreur Wyscout : {e}")
    traceback.print_exc()

# ===================================================================
# 7. DONNEES METRICA TRACKING
# ===================================================================
section("7. DONNEES METRICA TRACKING")

try:
    from src.tracking_loader import load_metrica_frame, available_metrica_games

    games = available_metrica_games()
    ok(f"Matchs Metrica disponibles : {games}")

    if len(games) >= 1:
        home, away, ball = load_metrica_frame(game_id=games[0], frame_idx=50)
        ok(f"Game {games[0]} frame 50 : {len(home)} home, {len(away)} away")

        if len(home) == 11:
            ok("11 joueurs Home")
        else:
            warn(f"{len(home)} joueurs Home (attendu 11)")
        if len(away) == 11:
            ok("11 joueurs Away")
        else:
            warn(f"{len(away)} joueurs Away (attendu 11)")

        if all(0 <= v <= 130 for v in [ball[0]]) and all(0 <= v <= 90 for v in [ball[1]]):
            ok(f"Position ballon OK : ({ball[0]:.1f}, {ball[1]:.1f})")
        else:
            warn(f"Position ballon inhabituelle : ({ball[0]:.1f}, {ball[1]:.1f})")
    else:
        fail("Aucun match Metrica disponible")

except Exception as e:
    fail(f"Erreur Metrica : {e}")
    traceback.print_exc()

# ===================================================================
# 8. GIT STATUS
# ===================================================================
section("8. GIT STATUS")

try:
    result = subprocess.run(["git", "status", "--porcelain"], capture_output=True, text=True, cwd=str(ROOT))
    lines = [line for line in result.stdout.strip().split("\n") if line.strip()]
    if len(lines) == 0:
        ok("Working directory clean (pas de changements non commites)")
    else:
        warn(f"{len(lines)} fichier(s) modifie(s) ou non suivi(s) :")
        for line in lines[:10]:
            print(f"    {line}")
        if len(lines) > 10:
            print(f"    ... et {len(lines) - 10} de plus")

    result2 = subprocess.run(["git", "log", "--oneline", "-5"], capture_output=True, text=True, cwd=str(ROOT))
    print("\n  Derniers commits :")
    for line in result2.stdout.strip().split("\n"):
        print(f"    {line}")

    result3 = subprocess.run(["git", "remote", "-v"], capture_output=True, text=True, cwd=str(ROOT))
    if result3.stdout.strip():
        ok(f"Remote(s) configure(s) : {result3.stdout.strip()}")
    else:
        warn("Aucun remote Git configure (pas de GitHub remote)")

except Exception as e:
    warn(f"Git non disponible ou erreur : {e}")

# ===================================================================
# 9. IMPORTS DE app.py
# ===================================================================
section("9. VERIFICATION IMPORTS app.py")

try:
    # Verifier que tous les imports fonctionnent
    import importlib

    for mod_name in ["src.data_loader", "src.features", "src.models_xg", "src.wyscout_loader", "src.tracking_loader"]:
        importlib.import_module(mod_name)
        ok(f"Import {mod_name} OK")

    # Tester import de app.py en entier (sans lancer Streamlit)
    import ast

    app_source = (ROOT / "app.py").read_text(encoding="utf-8")
    tree = ast.parse(app_source)
    ok("app.py parse (syntaxe Python valide)")

except Exception as e:
    fail(f"Erreur imports : {e}")
    traceback.print_exc()

# ===================================================================
# 10. ANCIEN RAPPORT (stale check)
# ===================================================================
section("10. CHECK RAPPORTS")

old_report = ROOT / "reports" / "avancement_semaine_1_2.md"
new_report = ROOT / "reports" / "rapport_avancement_capstone_2026_11_11.md"

if old_report.is_file():
    content = old_report.read_text(encoding="utf-8", errors="replace")
    if "0.817" in content or "0.089" in content:
        warn("avancement_semaine_1_2.md contient les ANCIENNES metriques (0.817 / 0.089) - obsolete")
    else:
        ok("avancement_semaine_1_2.md ne contient pas les anciennes metriques incorrectes")
else:
    ok("avancement_semaine_1_2.md n'existe plus (supprime ou renomme)")

if new_report.is_file():
    ok(f"rapport_avancement_capstone_2026_11_11.md present ({new_report.stat().st_size:,} bytes)")
else:
    warn("rapport_avancement_capstone_2026_11_11.md INTROUVABLE")

# ===================================================================
# RESULTAT FINAL
# ===================================================================
section("11. EXPECTED THREAT (prototype descriptif)")
try:
    import numpy as np
    from src.artifacts import load_verified_report

    xt = load_verified_report(ROOT / "reports/xt_model.json", events_dir, catalog.match_id)
    if xt is None:
        fail("Modele xT absent ou different du corpus courant")
    else:
        values = np.asarray(xt["values"], dtype=float)
        if values.shape == (8, 12) and np.isfinite(values).all() and (values >= 0).all() and (values <= 1).all():
            ok("Grille xT 12 x 8, probabilites finies dans [0,1]")
        else:
            fail("Grille xT invalide")
        shot = np.asarray(xt["shot_probability"]).ravel()
        goal = np.asarray(xt["goal_given_shot_probability"]).ravel()
        move = np.asarray(xt["move_probability"]).ravel()
        transition = np.asarray(xt["move_success_transition"])
        residual = np.max(np.abs(values.ravel() - (shot * goal + move * (transition @ values.ravel()))))
        if residual <= xt["tolerance"]:
            ok(f"Equation de Bellman verifiee : residu={residual:.2e}")
        else:
            fail(f"Residu xT trop grand : {residual}")
        scored = pd.read_csv(ROOT / "reports/xt_scored_moves.csv")
        if len(scored) == xt["successful_moves"] and not scored.duplicated(["match_id", "id"]).any():
            ok(f"{len(scored)} deplacements reussis notes une seule fois")
        else:
            fail("Export xT incomplet ou duplique")
        ok("xT descriptif : aucune validation predictive externe revendiquee")
except Exception as e:
    fail(f"Erreur xT : {e}")

section("12. PROFILS SAISONNIERS ET VORONOI")
try:
    from src.scouting import load_scouting_bundle
    from src.spatial import bounded_voronoi

    bundle = load_scouting_bundle(ROOT)
    if bundle is None:
        fail("Profils de scouting absents ou differents des sources actuelles")
    else:
        profiles, metadata = bundle
        ok(f"Profils lies aux sources : {metadata['unique_players']} joueurs, {len(profiles)} profils eligibles")
        raw_profiles = pd.read_csv(ROOT / "reports/player_season_profiles.csv")
        expected_events = sum(item["events_read"] - item["events_ignored"] for item in metadata["competitions"])
        if int(raw_profiles.events.sum()) == expected_events:
            ok(f"Evenements attribues aux profils : {expected_events}")
        else:
            fail("Les comptes de profils ne correspondent pas aux evenements lus")
        if metadata["unique_players"] >= 2500:
            ok("Statistiques observees pour plus de 2500 joueurs")
        else:
            warn("Moins de 2500 joueurs avec statistiques observees")
    home, away, _ = load_metrica_frame(game_id=1, frame_idx=50)
    cells = bounded_voronoi(pd.concat([home, away])[["x", "y"]].to_numpy())
    if np.isclose(sum(cell["area"] for cell in cells), 9600):
        ok("Cellules Voronoi reelles : partition complete du terrain")
    else:
        fail("Partition Voronoi incomplete")
except Exception as e:
    fail(f"Erreur profils/Voronoi : {e}")

print(f"\n{'='*60}")
print("  RESULTAT FINAL")
print(f"{'='*60}")
print(f"  PASS : {PASS}")
print(f"  FAIL : {FAIL}")
print(f"  WARN : {WARN}")
print(f"{'='*60}")

if FAIL == 0:
    print("\n  *** CONTROLES DU SOCLE REUSSIS : modules futurs non couverts ***\n")
else:
    print(f"\n  *** ATTENTION : {FAIL} test(s) en echec ***\n")

sys.exit(FAIL)
