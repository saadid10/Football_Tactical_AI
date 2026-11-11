# Démonstration Capstone — 5 à 7 minutes

## Préparation

Depuis la racine, utiliser le Python de l'environnement existant :

```powershell
.\venv\Scripts\python.exe -m streamlit run app.py
```

Ouvrir l'adresse indiquée par Streamlit et garder le rapport LaTeX/PDF disponible.
Les données et le modèle ont déjà été préparés. Pour les régénérer :

```powershell
.\venv\Scripts\python.exe -m scripts.generate_notebook --execute
.\venv\Scripts\python.exe -m scripts.generate_progress_report
```

Le notebook réexécute le pipeline et sauvegarde le modèle, les prédictions hors match,
les métriques et le graphique. Le rapport est ensuite mis à jour depuis ces résultats.

## Déroulé

1. **Présenter l'objectif.** Transformer les événements de football en indicateurs et visualisations utiles à l'analyse.
2. **Montrer le catalogue.** 10 matchs, 38 998 événements ; référentiel 120 × 80 unités. Les trois fournisseurs ne décrivent pas nécessairement les mêmes matchs.
3. **Choisir Canada–Maroc.** Montrer les tirs, leur angle et leur distance, puis expliquer la taille des marqueurs xG. Préciser que les prédictions affichées viennent du modèle réentraîné sur tout le corpus.
4. **Montrer un réseau de passes.** Les liens représentent le nombre d'échanges ; le xT n'est pas encore développé.
5. **Passer au tracking Metrica.** Choisir un des deux matchs CSV et déplacer le sélecteur de frame. Ces matchs sont indépendants du match StatsBomb sélectionné.
6. **Montrer le scouting.** Filtrer par nom, poste ou pays ; il s'agit de fiches consultables, le clustering reste à développer.
7. **Ouvrir les résultats.** Expliquer les 10 plis leave-one-match-out : chaque match est évalué sans avoir servi à entraîner le modèle qui le prédit. AUC 0,7565 ; Brier 0,0889 contre 0,1081 pour la constante apprise sur les autres matchs.
8. **Présenter la suite.** Élargissement du corpus, test externe, xT puis profils et explicabilité.

## Formulation conseillée

« Nous avons un prototype analytique fonctionnel avec une chaîne de traitement reproductible.
Nous avons aussi fiabilisé la validation : les matchs d'évaluation sont séparés de l'entraînement.
Le modèle améliore les erreurs probabilistes face à une référence constante sur le corpus actuel.
Ces résultats restent préliminaires, car nous travaillons sur dix matchs d'une même compétition. »

## Points à expliquer clairement

- Les anciens scores sur l'entraînement ne sont pas comparables directement aux nouveaux scores hors match.
- Le xT, Pitch Control, clustering et SHAP restent des objectifs futurs.
- Les données 360 ne sont pas disponibles dans le dossier local attendu.
- Les contrôles automatisés de l'interface vérifient les parcours ; une répétition visuelle avant la présentation reste utile.
