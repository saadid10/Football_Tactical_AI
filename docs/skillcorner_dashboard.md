# Dashboard SkillCorner isolé

Le fichier **skillcorner_dashboard.py** lance une deuxième application Streamlit séparée. Il ne remplace pas et ne modifie pas **app.py**.

## Lancer la page

Depuis la racine du projet, lancer :

    python -m streamlit run skillcorner_dashboard.py

## Ce qu'on peut faire

- Choisir un match de l'échantillon SkillCorner.
- Afficher les positions des joueurs et du ballon sur le terrain.
- Naviguer par frame ou choisir un événement dynamique pour afficher sa frame.
- Filtrer les événements par équipe et par type.
- Suivre un joueur sur les trois secondes précédant la frame.
- Voir la phase de jeu associée à une frame lorsqu'elle existe.

## Données et limites

- Les 20 fichiers de tracking JSONL sont dans **data/corpora/skillcorner_open_data/data/matches/**.
- Leur taille et leur SHA-256 ont été comparés aux pointeurs Git LFS du dépôt officiel.
- C'est un échantillon historique de l'A-League 2024/25, pas des matchs en direct ou récents.
- Le tracking est fourni à 10 images par seconde, avec des coordonnées en mètres dont l'origine est le centre du terrain.
- Les événements et phases affichés viennent de SkillCorner. Ils ne sont pas mélangés aux événements StatsBomb et cette page ne produit pas un nouveau xG.
- Le dépôt SkillCorner signale que des erreurs de points peuvent exister et recommande de contrôler/lisser les vitesses et accélérations.

Source : SkillCorner Open Data, dépôt public SkillCorner/PySport. Citer SkillCorner lors d'une réutilisation ou d'une présentation de ces données.
