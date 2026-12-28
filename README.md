# data-science-04

Prérequis : [uv](https://docs.astral.sh/uv/) (`brew install uv`).

```sh
uv sync                                                  # crée .venv et installe les dépendances
uv run ex00/Confusion_Matrix.py predictions.txt truth.txt
```

## Base

- **Feature** : colonne d'entrée (`Strength`, `Agility`…).
- **Label / target** : ce qu'on prédit, ici `knight` (Jedi / Sith).
- **Classification** : prédire une catégorie (≠ régression, qui prédit un nombre).
- **Train / Validation / Test** : apprendre / mesurer (réponse connue) / prédire (réponse inconnue).
- **Overfitting** : le modèle apprend le train par cœur, bon score dessus, mauvais sur du neuf.
- **Hyperparamètre** : réglage choisi avant l'apprentissage (`max_depth`, `k`…).
- **random_state** : graine du hasard. La fixer = résultats reproductibles.

## ex00 : Matrice de confusion

**TLDR** : compare les prédictions à la vérité. La matrice compte chaque cas, puis on en tire 4 scores.

### La matrice

- `matrix[ligne][colonne]` = `matrix[vrai][prédit]`, numéros à partir de 0 (ordre alphabétique : `Jedi=0`, `Sith=1`).
- **Diagonale** = bonnes réponses. Hors diagonale = erreurs.
- Lecture d'une case : "c'est un vrai ___, le modèle a dit ___".

Exemple avec 4 élèves :

| élève | vrai | prédit | case |
|---|---|---|---|
| 1 | Sith | Sith | `[1][1]` |
| 2 | Sith | Sith | `[1][1]` |
| 3 | Jedi | Jedi | `[0][0]` |
| 4 | Sith | Jedi | `[1][0]` |

| | prédit Jedi | prédit Sith |
|---|---|---|
| **vrai Jedi** | 1 | 0 |
| **vrai Sith** | 1 | 2 |

### Les scores

| score | question | calcul |
|---|---|---|
| **Precision** | quand il dit X, a-t-il raison ? | diagonale / somme de la **colonne** |
| **Recall** | les vrais X, les a-t-il trouvés ? | diagonale / somme de la **ligne** |
| **F1-score** | équilibre des deux (moyenne harmonique) | `2pr / (p + r)` |
| **Accuracy** | part totale de bonnes réponses | somme de la diagonale / total |

Si un dénominateur d'un score par classe vaut 0, le score vaut 0.

Sur l'exemple :

| classe | precision | recall | f1 |
|---|---|---|---|
| Jedi | 1/2 = 0.50 | 1/1 = 1.00 | 0.67 |
| Sith | 2/2 = 1.00 | 2/3 = 0.67 | 0.80 |

Accuracy : (1 + 2) / 4 = 0.75.

**TP / FP / FN / TN** : vrais positifs, faux positifs, faux négatifs, vrais négatifs.

## ex01 : Heatmap de corrélation

**TLDR** : une corrélation va de -1 à 1 et dit si deux colonnes évoluent ensemble. La heatmap les affiche toutes d'un coup, pour repérer les features liées à `knight` et les features redondantes entre elles.

- Corrélation calculée sur `Train_knight.csv` (seul fichier avec `knight`), `knight` encodé `Jedi=0`, `Sith=1` via `.map()`.
- **Lecture** : rouge = les deux colonnes montent ensemble, bleu = sens inverse, blanc = pas de lien linéaire. La force = l'intensité, pas la couleur. Diagonale = 1, matrice symétrique.
- **Ligne `knight` presque toute bleue** : les Jedi ont des stats plus hautes presque partout (27 corrélations négatives sur 30). Les plus liées : `Empowered`, `Prescience`, `Stims` (-0.79). Quasi nulles : `Midi-chlorien`, `Push`, `Deflection`, `Survival`.
- Inverser l'encodage inverse le signe, l'info reste la même.
- Blocs rouges entre features = redondance → multicolinéarité (ex03, VIF).

### Pearson vs Spearman

**TLDR** : Pearson mesure l'alignement sur une **droite** (valeurs brutes). Spearman mesure si la relation est **monotone** (rangs).

#### Pearson

$$r = \frac{\sum (x_i - \bar{x})(y_i - \bar{y})}{\sqrt{\sum (x_i - \bar{x})^2} \cdot \sqrt{\sum (y_i - \bar{y})^2}}$$

- Numérateur : positif si x et y s'écartent de leur moyenne dans le même sens, négatif sinon.
- Dénominateur : normalise par la dispersion, pour rester entre -1 et 1.
- Sensible aux valeurs extrêmes, rate les relations courbes.

#### Spearman

Pearson appliqué aux rangs. Sans ex aequo, la formule se simplifie :

$$\rho = 1 - \frac{6 \sum d_i^2}{n(n^2 - 1)}$$

- $d_i$ : rang de $x_i$ moins rang de $y_i$.
- Avec des ex aequo : rang moyen, puis formule de Pearson sur les rangs.
- Résiste aux valeurs extrêmes. (**Kendall** : autre corrélation de rang, plus robuste sur petit échantillon.)

#### Exemple : y = x², x de 1 à 5

- $r = 60 / \sqrt{10 \times 374} \approx 0.981$ : relation parfaite, mais pas une droite.
- $\rho = 1$ : l'ordre est parfaitement conservé.

#### Pourquoi Pearson ici

- Features continues, et suite du module linéaire (PCA, VIF).
- C'est le défaut de `df.corr()`.
- Avec `knight` binaire, Pearson devient la corrélation point-bisériale (écart des moyennes Sith / Jedi) :

$$r_{pb} = \frac{\bar{x}_{Sith} - \bar{x}_{Jedi}}{s_x} \sqrt{p(1 - p)}$$

  avec $s_x$ l'écart-type de la feature (population) et $p$ la proportion de Sith.
- Vérif : comparer avec `df.corr(method="spearman")`. Si c'est proche, les relations sont surtout linéaires.

## ex02 : Variances

- **Variance** : à quel point les valeurs s'écartent de la moyenne.
- **Standardisation** : remettre chaque colonne à moyenne 0 et écart-type 1. **Normalisation** : entre 0 et 1.
- **PCA** : crée de nouveaux axes (composantes) qui résument l'info en moins de dimensions.
- **Explained variance ratio** : part de l'info totale portée par chaque composante.
- **Variance cumulée** : somme de ces parts. Combien de composantes pour atteindre 90 % ?

## ex03 : Sélection de features (VIF)

- **Multicolinéarité** : des features qui disent presque la même chose.
- **R²** : part d'une variable expliquée par les autres (0 à 1).
- **VIF** : à quel point une feature est prédictible par les autres. Élevé = redondante.
- **Tolerance** : 1 / VIF.
- **Intercept / constante** : terme fixe d'une régression. Il compte dans le calcul du VIF.

## ex04 : Arbre / Forêt

- **Decision Tree** : suite de questions « X ≤ seuil ? » jusqu'à une décision.
- **Gini** : impureté d'un nœud (0 = une seule classe).
- **Random Forest** : beaucoup d'arbres légèrement différents qui votent.

## ex05 : KNN

- **KNN** : un point prend la classe majoritaire de ses k plus proches voisins.
- **Distance euclidienne** : distance « à la règle ». Sensible à l'échelle des colonnes.
- **Pipeline** : enchaîne des étapes (mise à l'échelle puis modèle) appliquées pareil en train et en prédiction.

## ex06 : Vote

- **Logistic Regression** : classification malgré le nom. Donne une probabilité.
- **Voting Classifier** : plusieurs modèles votent. *Hard* = majorité des prédictions, *soft* = moyenne des probabilités.
 