# Football Tactical AI - Extension après le point d'avancement

25 novembre 2026. Le cahier des charges demande 300+ matchs StatsBomb.
Ce lot ajoute une saison complète, un test réservé et des améliorations de lecture
du dashboard. Il ne prétend pas terminer les quatre modules ni fournir un
produit validé commercialement.

## Livrables réalisés

1. **380 matchs officiels de Premier League 2015/16**, importés dans un corpus
   distinct des dix matchs du Mondial : 1 313 773 événements et 9 908 tirs bruts.
   Le dépôt du fournisseur est figé au commit
   `4b73468fc5b0f1950f9f66fada70ad3a4f9327cb`.
2. **Contrôle de qualité documenté** : fichiers JSON, identifiants, équipes,
   périodes et empreintes SHA-256 ; les 380 scores se réconcilient. Un tir Goal
   avec une coordonnée x = 120,2 est exclu du modèle et conservé dans les fichiers
   bruts. Le modèle utilise 9 907 tirs et 987 buts, hors buts contre son camp.
3. **Partition fixée avant l'apprentissage** : 243 matchs pour entraîner,
   61 pour la calibration et les 76 derniers pour le test. Les 5 plis de validation
   croisée utilisent uniquement les 243 matchs d'entraînement.
4. **Modèle principal fixé à l'avance** : régression logistique sans pondération,
   StandardScaler ajusté sur l'entraînement, calibration sigmoid sur les 61 matchs
   distincts. Aucun ajustement du modèle n'utilise les matchs de test.
5. **Grille xT** ajustée sur les 243 matchs d'entraînement seulement, puis utilisable
   dans le dashboard sur toute la saison. Sa portée demeure descriptive.
6. **Interface** : sélecteur de corpus, statut entraînement/calibration/test du match,
   explications des graphes, noms complets accessibles et Mbappé correctement nommé.
   Le score officiel inclut les buts contre son camp ; le xG porte sur les tirs.

## Résultats sur le test réservé

76 matchs, 2 053 tirs et 224 buts. Les variantes sont rapportées ensemble sans
choisir a posteriori la meilleure sur le test.

| Variante | ROC-AUC | Brier | Log-Loss |
|---|---:|---:|---:|
| Logistique brute | 0,76749 | 0,086137 | 0,297876 |
| Modèle prévu : logistique + sigmoid | 0,76749 | 0,085869 | 0,297505 |
| Constante issue de l'entraînement | 0,50000 | 0,097360 | 0,345507 |

La calibration apporte une amélioration faible sur ce test. Le modèle améliore
les erreurs probabilistes par rapport à la constante. Ces chiffres ne sont pas
un pourcentage de prédictions correctes et ne permettent pas de comparer
directement cette expérience à l'ancienne validation sur dix matchs.

Intervalles descriptifs à 95 %, 1 000 rééchantillonnages de matchs entiers :

- ROC-AUC : 0,73454 à 0,79511 ;
- Brier : 0,07677 à 0,09520 ;
- Log-Loss : 0,27309 à 0,32517.

StatsBomb fournit, sur les mêmes 2 053 tirs, un Brier de **0,079304**, meilleur
que notre modèle. Son corpus d'entraînement n'étant pas connu, ce rapprochement
sert de référence de fournisseur et non de comparaison d'apprentissage équivalente.
Le benchmark Understat n'est pas réalisé.

## Vérification et reproduction

`python -m scripts.check_season` reproduit les prédictions finales avec le modèle
sauvegardé, recalcule les trois métriques depuis le CSV et vérifie les partitions,
les empreintes des 380 matchs, les plis de CV, le scaler ajusté sur l'entraînement,
la constante, le xT et le tir exclu. Résultat : **passed**, consigné dans
`reports/epl_2015_16/verification.json`.

Les **25 tests unitaires** et les **85 contrôles du socle** passent sans échec.
Les parcours Streamlit historiques passent également. Les tests de la nouvelle
interface couvrent un match de chaque partition et ses deux équipes, le score,
les tirs, le xT, le tir hors terrain explicitement non évalué, le retour au corpus
du Mondial et le repli fournisseur lorsqu'un rapport ne correspond pas au modèle.
Leur preuve, liée à l'empreinte de `app.py`, est dans
`reports/epl_2015_16/dashboard_verification.json`.

Commandes complètes et description des fichiers :
[`docs/extension_saison.md`](../docs/extension_saison.md).

## Travail restant

Le modèle a passé un test chronologique **interne à une saison historique**.
La validation sur d'autres compétitions, le benchmark externe, l'intégration 360,
la vitesse et la densité adverse, le troisième format Metrica, SHAP et la revue
des recommandations par un analyste restent à réaliser.

Le pourcentage d'avancement précédent n'est pas automatiquement augmenté :
les livrables ci-dessus sont les preuves de ce lot.
