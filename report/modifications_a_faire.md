# Modifications à faire sur le rapport

Fichier de travail. Ne pas coller dans le PDF.

Périmètre déjà relu : Method, Results, figures du rapport, code FreshPRINCE et DrCIF.

Skills utilisés pour la critique : `humanizer-fr`, `ara-rigor-reviewer` (preuves, portée, cohérence, rigueur), `academic-plotting`, `pdf`, `grill-me` (questions tranchées dans le code et les CSV, sans entretien), `doc-coauthoring`.

## Priorité 1. À faire avant le rendu

1. **Retirer les boîtes `consigne` et le canevas anglais.** Le rapport doit tenir en 5 pages hors références. Les quatre boîtes font dépasser cette limite. Les garder seulement tant que le brouillon n’est pas figé.

4. **Aligner l’introduction sur les résultats réellement présents.**
   - L’intro dit que chaque méthode est comparée à l’article par la RMSE moyenne sur 30 partitions. FreshPRINCE a ce tableau. DrCIF n’a qu’un tableau sur la partition officielle. Soit ajouter le tableau DrCIF sur 30 partitions, soit corriger l’intro.
   - L’intro annonce Catch22 contre sept statistiques, l’estimation du nombre d’arbres à partir des 100 premiers, et une comparaison à TS2TabPFN. Aucun de ces trois résultats n’est dans Results.

## Priorité 2. Résultats manquants, déjà promis ou déjà codés

8. **Tableau DrCIF, RMSE moyen sur 30 partitions**, même forme que le tableau FreshPRINCE. La figure `drcif_comparison.png` montre déjà un écart relatif sur 30 partitions, mais le CSV source n’est pas dans le dépôt (`*.csv` est ignoré par git, et `output/drcif/` ne contient que la figure). Relancer `src/tser_project/drcif/benchmark.py` après installation des données et de `external/tsml-eval`, puis sauver le tableau.

9. **Catch22 contre Stats7.** Les modes `Catch22Only` et `Stats7` existent dans `model.py`. Aucun tableau de RMSE n’est sauvé. Sans ce résultat, la phrase d’intro sur l’apport de Catch22 n’est pas étayée.

10. **Budget d’arbres.** Results dit seulement que 100 arbres restent à moins de 1 % de 500. L’intro pose une autre question : peut-on estimer, dès les 100 premiers arbres, combien d’arbres suffisent. Les figures `output/drcif_factors/tree_budget.png` et `output/drcif_scaling/scaling.png` traitent ce point, surtout sur Dhaka et Birmingham. Soit les ramener aux cinq jeux du rapport, soit retirer la question de l’intro.

11. **TS2TabPFN.** Aucun RMSE par jeu n’a été trouvé dans le dépôt. Soit ajouter le tableau, soit retirer la comparaison de l’intro.

12. **Temps DrCIF contre aeon.** Le notebook d’Arthur mesure 6 arbres sur Bitcoin seulement : 1,151 s contre 0,921 s. Ce n’est pas une mesure à 500 arbres, et ce n’est pas dans le rapport. Si le temps est mentionné à l’oral, le dire avec cette limite.

## Priorité 3. Figures

16. **Figures non utilisées.** `output/drcif_factors/relative.png`, `curves.png`, `tree_budget.png` et `output/drcif_scaling/scaling.png` existent. Elles portent sur d’autres jeux ou sur une autre question. Ne les ajouter que si le texte d’intro correspondant est conservé, et seulement en annexe si le corps dépasse 5 pages.

## Priorité 5. Code et reproductibilité

22. **Données absentes en local.** `/data/` est ignoré. `install_datasets.py` télécharge l’archive Zenodo. Le README ne décrit que la comparaison DrCIF, avec `python3` et le sous-module. Ajouter l’installation FreshPRINCE, Windows, et la commande du notebook unique.

25. **Deux implémentations DrCIF.** `Arthur.ipynb` fixe `SEED = 0`. `model.py` prend la graine de la partition. Vérifier que le tableau de la partition officielle vient bien de la même version que la figure à 30 partitions.

32. **Expériences factorielles DrCIF** (`factorial.py`) : nombre de cas, nombre de descripteurs, jeux Dhaka et Birmingham en plus de Bitcoin et DailyOil. Utile pour l’oral, hors des cinq jeux du rapport tant que le texte ne les introduit pas.

## Déjà corrigé dans Method et Results

- Titres courts : Benchmark de FreshPRINCE, Benchmark de DrCIF, Descripteurs, Régresseurs, Hyperparamètres, Arbres.
- Tableau DrCIF limité à la partition officielle, dit explicitement.
- Légende de la figure des régresseurs alignée sur la médiane.
- Affirmation trop large « les descripteurs aident tous les modèles » retirée : sur DailyOil, Fresh-XGBoost est moins bon que XGBoost ; sur NaturalGas, les descripteurs n’améliorent aucun des quatre modèles.
- Wilcoxon FreshPRINCE contre l’article marqué comme non corrigé.
