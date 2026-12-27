# data-science-04

Prérequis : [uv](https://docs.astral.sh/uv/) (`brew install uv`).

```sh
uv sync                                                  # crée .venv et installe les dépendances
uv run ex00/Confusion_Matrix.py predictions.txt truth.txt
```

## Notions

### ex01 : Heatmap de corrélation
- Corrélation calculée sur `Train_knight.csv` (seul fichier avec `knight`), `knight` encodé `Jedi=0`, `Sith=1` via `.map()`.
- **Lecture** : rouge = les deux colonnes montent ensemble, bleu = sens inverse, blanc = pas de lien. La force = l'intensité, pas la couleur. Diagonale = 1, matrice symétrique.
- **Ligne `knight` presque toute bleue** : les Jedi ont des stats plus hautes presque partout (27 corrélations négatives sur 30). Les plus liées : `Empowered`, `Prescience`, `Stims` (-0.79). Quasi nulles : `Midi-chlorien`, `Push`, `Deflection`, `Survival`.
- Inverser l'encodage inverse le signe, l'info reste la même.
- Blocs rouges entre features = redondance → multicolinéarité (ex03, VIF).

### Pearson vs Spearman
- **Pearson** : alignement sur une droite, sur les valeurs brutes (covariance / produit des écarts-types). Sensible aux valeurs extrêmes, rate les relations courbes.
- **Spearman** : Pearson appliqué aux rangs. Détecte toute relation qui monte ou descend toujours, résiste aux valeurs extrêmes. (**Kendall** : autre corrélation de rang, plus robuste sur petit échantillon.)
- **Pourquoi Pearson ici** : features continues, suite du module linéaire (PCA, VIF), avec `knight` binaire c'est la corrélation point-bisériale (écart des moyennes Jedi / Sith), et c'est le défaut de `df.corr()`.
- Vérif : comparer avec `df.corr(method="spearman")`. Si c'est proche, les relations sont surtout linéaires.

## Glossaire

### Base
- **Feature** : colonne d'entrée (`Strength`, `Agility`…).
- **Label / target** : ce qu'on prédit, ici `knight` (Jedi / Sith).
- **Classification** : prédire une catégorie (≠ régression, qui prédit un nombre).
- **Train / Validation / Test** : apprendre / mesurer (réponse connue) / prédire (réponse inconnue).
- **Overfitting** : le modèle apprend le train par cœur, bon score dessus, mauvais sur du neuf.

### ex00 : mesurer
- **Matrice de confusion** : lignes = vraie classe, colonnes = classe prédite. Diagonale = bonnes réponses.
- **TP / FP / FN / TN** : vrais positifs, faux positifs, faux négatifs, vrais négatifs.
- **Precision** : parmi les prédits « Jedi », combien le sont vraiment.
- **Recall** : parmi les vrais Jedi, combien on en a trouvé.
- **F1-score** : moyenne harmonique de la precision et du recall.
- **Accuracy** : part totale de bonnes réponses.

### ex01 : liens entre colonnes
- **Corrélation (Pearson)** : entre -1 et 1. +1 = montent ensemble, -1 = en sens inverse, 0 = pas de lien linéaire.
- **Heatmap** : tableau de valeurs affiché en couleurs.

### ex02 : réduire les dimensions
- **Variance** : à quel point les valeurs s'écartent de la moyenne.
- **Standardisation** : remettre chaque colonne à moyenne 0 et écart-type 1. **Normalisation** : entre 0 et 1.
- **PCA** : crée de nouveaux axes (composantes) qui résument l'info en moins de dimensions.
- **Explained variance ratio** : part de l'info totale portée par chaque composante.
- **Variance cumulée** : somme de ces parts. Combien de composantes pour atteindre 90 % ?

### ex03 : choisir les features
- **Multicolinéarité** : des features qui disent presque la même chose.
- **R²** : part d'une variable expliquée par les autres (0 à 1).
- **VIF** : à quel point une feature est prédictible par les autres. Élevé = redondante.
- **Tolerance** : 1 / VIF.
- **Intercept / constante** : terme fixe d'une régression. Il compte dans le calcul du VIF.

### ex04 à ex06 : modèles
- **Decision Tree** : suite de questions « X ≤ seuil ? » jusqu'à une décision.
- **Gini** : impureté d'un nœud (0 = une seule classe).
- **Random Forest** : beaucoup d'arbres légèrement différents qui votent.
- **Hyperparamètre** : réglage choisi avant l'apprentissage (`max_depth`, `k`…).
- **random_state** : graine du hasard. La fixer = résultats reproductibles.
- **KNN** : un point prend la classe majoritaire de ses k plus proches voisins.
- **Distance euclidienne** : distance « à la règle ». Sensible à l'échelle des colonnes.
- **Logistic Regression** : classification malgré le nom. Donne une probabilité.
- **Voting Classifier** : plusieurs modèles votent. *Hard* = majorité des prédictions, *soft* = moyenne des probabilités.
- **Pipeline** : enchaîne des étapes (mise à l'échelle puis modèle) appliquées pareil en train et en prédiction.
