# data-science-04 : The futur

Prérequis : [uv](https://docs.astral.sh/uv/) (`curl -LsSf https://astral.sh/uv/install.sh | sh`, sans droits admin).

```sh
uv sync
uv run ex00/Confusion_Matrix.py predictions.txt truth.txt
uv run ex04/Tree.py Train_knight.csv Test_knight.csv
uv run ex05/KNN.py Train_knight.csv Test_knight.csv
uv run ex06/democracy.py Train_knight.csv Test_knight.csv
```

Sans écran (Codespaces, backend `Agg`), les graphes sont sauvés en `.svg` au lieu d'être affichés.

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

**TLDR** : la PCA remplace les colonnes par de nouveaux axes (composantes), classés par variance captée. 7 composantes suffisent pour dépasser 90 %.

### Variance

Dispersion autour de la moyenne. L'écart-type est sa racine carrée (même unité que les données).

$$Var(x) = \frac{1}{n} \sum (x_i - \bar{x})^2$$

Le carré évite que les écarts positifs et négatifs s'annulent.

### Standardisation

$$z = \frac{x - \bar{x}}{\sigma}$$

- Chaque colonne passe à moyenne 0 et variance 1. Sans ça, `Sprint` écraserait `Mass` juste à cause des unités.
- Le **centrage** amène le nuage sur l'origine, la **division** met les colonnes à la même échelle.
- `PCA` de sklearn centre toute seule, mais ne divise pas par l'écart-type.
- (**Normalisation** : ramener entre 0 et 1.)

### PCA

- **PC1** : la droite passant par l'origine qui capte le plus de variance. **PC2** et suivantes : perpendiculaires aux précédentes, sur ce qui reste.
- **Composante** ≠ colonne : c'est un mélange pondéré de **toutes** les colonnes (poids dans `pca.components_`).
- `explained_variance_ratio_` : part de variance portée par chaque composante. Le cumul (`np.cumsum`) donne le nombre à garder.

### `knight` inclus ou pas ?

| | avec `knight` | sans `knight` | sujet |
|---|---|---|---|
| 1re composante | 44.89 % | 44.21 % | 44.90 % |
| cumul à 7 | 90.11 % | 90.59 % | 90.45 % |

`knight` est inclus pour reproduire les 31 valeurs du sujet. La conclusion est la même sans. Pour un modèle prédictif (ex04 à ex06), il ne doit jamais être dans les features.

## ex03 : Sélection de features (VIF)

**TLDR** : le VIF mesure à quel point une colonne est reconstructible à partir des autres (**multicolinéarité**). On retire la pire, on recalcule, jusqu'à avoir tout sous 5.

### VIF et tolérance

Pour chaque feature, une régression linéaire la prédit à partir de toutes les autres, ce qui donne $R_j^2$ (avec intercept).

$$VIF_j = \frac{1}{1 - R_j^2} \qquad Tolerance_j = 1 - R_j^2 = \frac{1}{VIF_j}$$

| R² | VIF | lecture |
|---|---|---|
| 0 | 1 | totalement unique |
| 0.8 | 5 | seuil du sujet |
| 0.9 | 10 | très redondante |
| 0.99 | 100 | quasi un doublon |

### Élimination

- `knight` est exclu : c'est ce qu'on veut prédire.
- On retire **une seule** feature (le VIF max) puis on **recalcule**, car tous les VIF changent. Exemple : `Lightsaber` part de 48 et finit à 2 sans être retiré.
- Une feature retirée n'est pas forcément inutile : son info est en grande partie dans les autres. Le VIF ne mesure pas le pouvoir prédictif.
- La standardisation ne change pas le VIF (R² est insensible à l'échelle).

### Résultat

17 features retirées, 13 gardées, toutes sous 5 (max : `Repulse`, 4.98) :

`Hability`, `Agility`, `Reactivity`, `Midi-chlorien`, `Push`, `Lightsaber`, `Survival`, `Repulse`, `Friendship`, `Blocking`, `Deflection`, `Mass`, `Burst`

## ex04 : Arbre / Forêt

**TLDR** : un arbre pose des questions « X ≤ seuil ? ». Une forêt fait voter 100 arbres différents. La forêt est retenue (f1 0.923 contre 0.874).

### Decision Tree

- À chaque noeud, l'arbre choisit la question dont les deux branches ont le **Gini moyen pondéré** le plus bas. **Gini** = impureté (0 = une seule classe).
- Seul, il découpe jusqu'à des feuilles pures : il apprend le bruit (**overfitting**). Freins possibles : `max_depth`, `min_samples_leaf`.

$$Gini = 1 - \sum_{k} p_k^2$$

$p_k$ : proportion de la classe $k$ dans le noeud. Avec 2 classes : 0 = pur, 0.5 = moitié / moitié.

Score d'une question (le plus bas gagne) :

$$Gini_{split} = \frac{n_g}{n} Gini_g + \frac{n_d}{n} Gini_d$$

$n_g$, $n_d$ : nombre d'élèves à gauche et à droite.

Exemple (racine de l'arbre du sujet, 145 et 236 élèves) : $1 - (145/381)^2 - (236/381)^2 \approx 0.471$.

### Random Forest

Deux hasards rendent les arbres différents :

- **Bagging** : chaque arbre reçoit un tirage des **lignes** avec remise.
- **Sélection de features** : à chaque noeud, seul un sous-ensemble des **colonnes** est proposé.

Le vote réduit la variance, d'autant plus que les arbres sont peu corrélés :

$$Var = \rho \sigma^2 + \frac{1 - \rho}{B} \sigma^2$$

($B$ arbres, $\sigma^2$ variance d'un arbre, $\rho$ corrélation entre arbres.)

### Méthode

1. Train découpé en 80 % / 20 % (`stratify=y`, `random_state=42`).
2. Les deux modèles sont entraînés sur les 80 % et notés (f1 macro) sur les 20 %.
3. Le meilleur est réentraîné sur tout le train, puis prédit le test dans `Tree.txt`.

| modèle | f1 validation |
|---|---|
| Decision Tree | 0.874 |
| Random Forest (100 arbres) | **0.923** |

Le graphe d'une forêt montre **un seul** de ses arbres (`estimators_[0]`), pas le modèle entier. Pas de standardisation : un arbre compare à des seuils.

## ex05 : KNN

**TLDR** : un chevalier prend la classe majoritaire de ses `k` voisins les plus proches. Avec standardisation et `k=11`, 1.000 sur la validation (environ 0.95 en validation croisée).

### Principe

- Pas vraiment d'apprentissage : le modèle garde le train en mémoire et compare à la prédiction.
- **Distance euclidienne** entre deux chevaliers $a$ et $b$ :

$$d(a, b) = \sqrt{\sum_j (a_j - b_j)^2}$$

### Standardisation et pipeline

- La distance additionne les écarts : sans mise à l'échelle, les grandes unités écrasent les autres.
- `make_pipeline(StandardScaler(), KNeighborsClassifier(k))` : moyenne et écart-type appris sur le train seulement, puis réutilisés sur la validation et le test (pas de fuite).

### Choix de k

| k | effet |
|---|---|
| petit | frontière irrégulière, suit le bruit (**overfitting**) |
| grand | frontière lissée, finit par toujours voter la classe majoritaire (**underfitting**) |

- `k` de 1 à 30, noté sur la validation. Le meilleur est gardé (à égalité, le plus petit).
- Courbe en dents de scie au début : avec `k` pair il peut y avoir égalité, tranchée ici pour `Jedi` (première classe).

### Méthode et résultat

1. Train découpé en 80 % / 20 % (`stratify=y`, `random_state=42`).
2. Accuracy et f1 macro pour chaque `k`, graphe de l'accuracy dans `KNN.svg`.
3. Réentraînement sur tout le train avec le meilleur `k`, prédictions du test dans `KNN.txt`.

| k | accuracy validation |
|---|---|
| 1 | 0.925 |
| 2 | 0.875 |
| 11 (retenu) | **1.000** |

1.000 = 80 bonnes réponses sur 80, avec un découpage favorable : sur 50 découpages, `k=11` donne 0.961 en moyenne (de 0.888 à 1.000).

## ex06 : Vote

**TLDR** : trois modèles différents donnent leurs probabilités, on en fait la moyenne. f1 1.000 sur la validation (seuil du sujet : 0.94).

### Voting Classifier

- **Hard** : chaque modèle donne une classe, la majorité gagne.
- **Soft** (retenu) : moyenne des probabilités, la classe la plus haute gagne. Un modèle très sûr pèse plus qu'un modèle hésitant.

$$P(c \mid x) = \frac{1}{3} \sum_{m=1}^{3} P_m(c \mid x)$$

- Le vote aide surtout quand les modèles se trompent **différemment**.

### Les trois votants

| modèle | comment il décide | f1 validation seul |
|---|---|---|
| Random Forest (100 arbres) | seuils sur les features | 0.923 |
| KNN (`k=11`, standardisé) | voisins les plus proches | 1.000 |
| TabPFN v2 | transformer pré-entraîné | 1.000 |
| **Vote** | moyenne des trois | **1.000** |

### TabPFN

- Modèle de fondation pour les tableaux, pré-entraîné sur des données synthétiques.
- `fit` n'ajuste pas ses poids : le train sert de contexte à la prédiction.
- L'attention s'applique entre colonnes et entre lignes (un chevalier de test « regarde » ceux du train).
- Version **v2** : pas de token. Le premier lancement télécharge les poids (environ 29 Mo, internet requis).
- PyTorch est pris sur l'index **CPU** (voir `pyproject.toml`). Environ 1 min sur 2 coeurs.

### Méthode

1. Train découpé en 80 % / 20 % (`stratify=y`, `random_state=42`), f1 macro du vote.
2. Réentraînement sur tout le train, prédictions du test dans `Voting.txt`.

## Questions de soutenance

| question | réponse courte |
|---|---|
| ex00 : pourquoi le F1 et pas la moyenne ? | la moyenne harmonique punit le déséquilibre precision / recall |
| ex01 : et si on encode `Sith=0` ? | seul le signe de la ligne `knight` change |
| ex02 : pourquoi standardiser ? | sinon les grandes unités dominent la variance |
| ex03 : pourquoi retirer une feature à la fois ? | tous les VIF changent après chaque retrait |
| ex04 : pourquoi une validation ? | le test n'a pas les réponses |
| ex04 : pourquoi `random_state` ? | résultats reproductibles |
| ex04 : 0.923 est-il garanti sur le test ? | non, c'est une estimation sur 80 lignes |
| ex05 : pourquoi standardiser ? | la distance serait dominée par les grandes unités |
| ex05 : 1.000, c'est crédible ? | découpage favorable sur 80 lignes, environ 0.95 en validation croisée |
| ex05 : pourquoi ne pas prendre `k=1` ? | il suit le bruit du train |
| ex06 : hard ou soft ? | soft : on garde la confiance de chaque modèle |
| ex06 : TabPFN apprend-il sur ton train ? | non, ses poids ne bougent pas, le train est son contexte |
| ex06 : le vote fait-il mieux que le KNN seul ? | pas sur ce découpage (1.000 des deux côtés) |