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
.\venv\Scripts\python.exe -m scripts.train_xt
.\venv\Scripts\python.exe -m scripts.build_scouting
.\venv\Scripts\python.exe -m scripts.generate_progress_report
```

Le notebook réexécute le pipeline et sauvegarde le modèle, les prédictions hors match,
les métriques et le graphique. Le rapport est ensuite mis à jour depuis ces résultats.

## Déroulé

1. **Présenter l'objectif.** Transformer les événements de football en indicateurs et visualisations utiles à l'analyse.
2. **Montrer le catalogue.** 10 matchs, 38 998 événements ; référentiel 120 × 80 unités. Les trois fournisseurs ne décrivent pas nécessairement les mêmes matchs.
3. **Choisir Canada–Maroc.** Montrer les tirs, leur angle et leur distance, puis expliquer la taille des marqueurs xG. Préciser que les prédictions affichées viennent du modèle réentraîné sur tout le corpus.
4. **Montrer un réseau de passes.** Choisir volume ou xT positif cumulé. La carte xT et les contributions signées par joueur sont dans l'onglet xG/xT.
5. **Passer au tracking Metrica.** Choisir un des deux matchs CSV et déplacer le sélecteur de frame. Ces matchs sont indépendants du match StatsBomb sélectionné. Activer Voronoï et expliquer que chaque zone est attribuée au joueur le plus proche ; les pourcentages représentent la surface, pas une probabilité de récupération.
6. **Montrer le scouting.** Montrer les 2 568 joueurs avec statistiques de saison, les trois groupes de style, puis sélectionner un championnat et un joueur cible pour afficher ses profils similaires. Les fiches par nom/poste/pays restent consultables plus bas.
7. **Ouvrir les résultats.** Expliquer les 10 plis leave-one-match-out : chaque match est évalué sans avoir servi à entraîner le modèle qui le prédit. AUC 0,7565 ; Brier 0,0889 contre 0,1081 pour la constante apprise sur les autres matchs.
8. **Présenter la suite.** Élargissement du corpus, test final, validation des groupes et explicabilité SHAP.

## Formulation conseillée

« Nous avons un prototype analytique fonctionnel avec une chaîne de traitement reproductible.
Nous avons aussi fiabilisé la validation : les matchs d'évaluation sont séparés de l'entraînement.
Le modèle améliore les erreurs probabilistes face à une référence constante sur le corpus actuel.
Ces résultats restent préliminaires, car nous travaillons sur dix matchs d'une même compétition. »

## Points à expliquer clairement

- Les anciens scores sur l'entraînement ne sont pas comparables directement aux nouveaux scores hors match.
- xT, Voronoï, clustering et cosinus sont implémentés comme prototypes ; SHAP et les validations externes restent à compléter.
- Les données 360 ne sont pas disponibles dans le dossier local attendu.
- Les contrôles automatisés de l'interface vérifient les parcours ; une répétition visuelle avant la présentation reste utile.

Le cahier original a été revu le 23 novembre : environ 60–65 % du périmètre global est couvert selon la grille d’audit. Ne pas présenter le dashboard seul comme un projet achevé.

## Comprendre sans jargon

- **xG :** « Quelle est la probabilité que ce tir devienne un but ? »
- **xT :** « Combien cette passe ou conduite améliore-t-elle la position offensive du ballon ? »
- **Voronoï :** « Si on attribue chaque point du terrain au joueur le plus proche, quelle équipe couvre quelle surface ? »
- **Clustering :** « Quels joueurs ont des habitudes statistiques proches ? » Les noms, l'âge et la nationalité ne servent pas au calcul.
- **Similarité :** sélectionner un joueur pour trouver des joueurs dont les fréquences d'actions et les zones de jeu se ressemblent.

Le xG est déjà évalué par matchs retirés de l'entraînement. Le test final indépendant reste une étape
supplémentaire : des matchs réservés qui n'ont servi ni à apprendre ni à choisir les modèles.
Les tests logiciels vérifient les calculs et les parcours ; l'évaluation football juge la qualité des prédictions
et la pertinence tactique. Ces deux vérifications répondent à des questions différentes.

Pour la soutenance : « Nous disposons d'une chaîne fonctionnelle, avec une baseline évaluée et des modules
de style et d'espace testés. Il reste à élargir les données, confirmer la pertinence tactique et compléter SHAP. »
