# Avancement — phase initiale (version corrigée)

Cette synthèse remplace les affirmations non vérifiées de la première version.
Le rapport détaillé actualisé est `rapport_avancement_capstone_2026_11_11.tex`
(la version Markdown porte le même nom).

## Réalisations

- Chargement StatsBomb : 5 matchs, 20 459 événements, 103 tirs, 17 buts.
- Chargement de 3 603 joueurs et 142 équipes Wyscout.
- Variables géométriques et conversions vers le référentiel 120 × 80.
- Baseline xG, validation leave-one-match-out et comparaison de trois références.
- Dashboard : tirs, réseau de passes par volume, tracking des deux matchs CSV et filtres joueurs.
- Notebook exécuté, métriques et prédictions hors match exportées.

## Résultats hors match

Logistique sans pondération : AUC 0,7654 ; Brier 0,1175 ; Log-Loss 0,4636.
Constante basée sur l’entraînement : Brier 0,1386 ; Log-Loss 0,4509.
Ces résultats ne constituent pas un test externe final.

## Périmètre restant

360 non disponible dans le dossier local attendu. Le xT, Pitch Control, clustering,
similarité et SHAP restent à développer. Le match Metrica 3 nécessite un adaptateur.
Il n’est pas justifié d’annoncer tous les modules à 100 %.

Source reproductible : `python -m scripts.evaluate_xg` et `reports/xg_evaluation.json`.
