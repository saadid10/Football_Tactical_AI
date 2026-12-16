# Guide de Présentation Technique — Football Tactical AI

Ce document résume le parcours fonctionnel complet de la plateforme **Football Tactical AI** lors d'une revue technique ou académique.

---

## 1. Démarrage des Services
1. **API REST FastAPI (Port `8000`) :** exécuter `Lancer_API_FastAPI.cmd` (`http://127.0.0.1:8000/docs`).
2. **Tactical Hub Streamlit (Port `8501`) :** exécuter `Lancer_Dashboard.cmd` (`http://127.0.0.1:8501`).
3. **Tracking SkillCorner (Port `8502`, optionnel) :** exécuter `Lancer_SkillCorner.cmd` (`http://127.0.0.1:8502`).

---

## 2. Parcours Fonctionnel en 6 Étapes

1. **Module 01 · Données & Standardisation (`120 × 80`)**
   - Corpus actif par défaut : **Mondial 2022 · 64 matchs + 360** (`234 637` événements, `203 882` frames `StatsBomb 360`, partitions `40 / 11 / 13`).
   - Bascule instantanée vers **Premier League 2015/16 · 380 matchs** (`1,31 M` événements, partitions `243 / 61 / 76`).

2. **Module 02 · Modélisation xG, StatsBomb 360, SHAP & Simulateur What-If**
   - Sélectionner par exemple **2022-12-01 | Canada 1 - 2 Morocco** : carte des tirs différenciant les deux équipes, explication additive exacte **SHAP** tir par tir, inspecteur spatial **StatsBomb 360**, grille **Expected Threat (xT 12×8)** et export **PDF vectoriel 1 page**.
   - Ouvrir le **Simulateur Tactique « What-If »** et activer le mode **Client HTTP → API REST FastAPI** pour démontrer l'inférence temps réel `POST /predict/xg` et `POST /predict/xt`.

3. **Module 03 · Réseaux de Passes, Tracking Optique & Autopsie Tactique des Buts**
   - Comparer le réseau de passes pondéré par volume puis par gains `xT` positifs.
   - Inspecter le tracking **Metrica 25 FPS** avec partition géométrique de **Voronoï bornée**.
   - Parcourir la chronologie des systèmes (`Starting XI` & `Tactical Shift`) et l'**Autopsie Tactique des Buts** (fenêtre `-15 s`, erreurs défensives, construction et cône 360).

4. **Module 04 · Scouting Wyscout & Explicabilité XAI**
   - Explorer les **1 867 profils éligibles** des 5 championnats européens (`KMeans k=3`, similarité cosinus hors auto-correspondance, décomposition SHAP de l'affinité au cluster et export PDF Scouting).

5. **Module 05 · Validation Scientifique & Transfert Inter-Compétitions**
   - Présenter le test de transfert sans réentraînement (`EPL 2015/16 ↔ Mondial 2022`), les intervalles bootstrap par match à 95 %, la courbe de fiabilité et l'importance globale SHAP.

6. **Studio Vidéo Broadcast (Computer Vision Local)**
   - Activer **« Ouvrir le Studio Vidéo (Broadcast IA) »** dans la barre latérale : lecture synchronisée vidéo `.mp4` annotée ↔ **Radar 2D HTML5 animé** avec contrôle Voronoï live, homographie 29 points et calcul `xG 360 + SHAP` sur la frame du tir.
