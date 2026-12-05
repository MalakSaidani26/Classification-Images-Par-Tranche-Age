# Classification d'images par tranche d'âge : Enfant / Adulte / Âgé

Projet de Data Science réalisé par **Malak Saidani**.

À partir d'une image contenant une personne, ce projet détermine si la personne est un **enfant**, un **adulte** ou une **personne âgée**. Il utilise des méthodes de Machine Learning classiques (sans réseau de neurones) : extraction de caractéristiques **HOG** et **histogrammes de couleurs**, puis comparaison de trois modèles : **KNN**, **Arbre de décision** et **Naive Bayes**.

Dépôt GitHub : <https://github.com/MalakSaidani26/Classification-Images-Par-Tranche-Age.git>

---

## Sommaire

1. [Objectifs](#1-objectifs)
2. [Résultats en bref](#2-résultats-en-bref)
3. [Structure du dépôt](#3-structure-du-dépôt)
4. [Le dataset](#4-le-dataset)
5. [Le pipeline étape par étape](#5-le-pipeline-étape-par-étape)
6. [Les modèles et leurs réglages](#6-les-modèles-et-leurs-réglages)
7. [Résultats détaillés](#7-résultats-détaillés)
8. [Installation](#8-installation)
9. [Utilisation du notebook](#9-utilisation-du-notebook)
10. [Tester une nouvelle photo](#10-tester-une-nouvelle-photo)
11. [Compiler le rapport LaTeX](#11-compiler-le-rapport-latex)
12. [Limites du projet](#12-limites-du-projet)
13. [Perspectives](#13-perspectives)
14. [Auteur et licence des données](#14-auteur-et-licence-des-données)

---

## 1. Objectifs

Ce projet a un but pédagogique. Il met en pratique les étapes d'un projet de data science :

- préparer un jeu de données d'images (découpage, filtrage, redimensionnement, normalisation) ;
- extraire des caractéristiques utiles (HOG et couleurs) ;
- entraîner et régler trois modèles classiques ;
- évaluer les modèles avec des métriques claires (précision, rappel, F1-score, matrice de confusion) ;
- comparer les résultats et les expliquer.

## 2. Résultats en bref

Résultats sur le **jeu de test** (675 images, 225 par classe). Précision, rappel et F1-score sont des moyennes *macro* (moyenne simple des trois classes).

| Modèle | Accuracy | Précision | Rappel | F1-score |
|---|:---:|:---:|:---:|:---:|
| **KNN** (k = 1, distance manhattan) | **0,796** | **0,800** | **0,796** | **0,795** |
| Arbre de décision (profondeur 7, gini) | 0,630 | 0,637 | 0,630 | 0,630 |
| Naive Bayes (GaussianNB) | 0,652 | 0,646 | 0,652 | 0,644 |

Le **KNN** est le meilleur modèle, avec environ **80 %** d'images bien classées. La classe **adulte** est la plus difficile à reconnaître pour les trois modèles.

> Ces scores sont à interpréter avec prudence : voir la section [Limites du projet](#12-limites-du-projet).

## 3. Structure du dépôt

```
Classification-Images-Par-Tranche-Age/
├── README.md                      ← ce fichier
├── classification_images.ipynb    ← notebook principal (tout le pipeline)
├── requirements.txt               ← bibliothèques Python nécessaires
├── .gitignore                     ← fichiers à ne pas publier (dataset, clés, temporaires)
├── figures/                       ← graphiques utilisés dans le rapport
│   ├── architecture_pipeline.png
│   ├── distribution_classes.png
│   ├── exemples.png
│   ├── validation_knn.png
│   ├── validation_arbre.png
│   ├── matrice_KNN.png
│   ├── matrice_Arbre.png
│   ├── matrice_Naive_Bayes.png
│   ├── comparaison_modeles.png
│   ├── test_photo_personnelle.png
│   └── image a tester ML/         ← photos d'exemple pour tester le modèle
└── rapport/
    ├── rapport.tex                ← rapport complet (LaTeX)
    └── rapport.pdf                ← rapport compilé
```

Le dataset n'est **pas** stocké dans le dépôt : il est téléchargé par le notebook (voir section 8).

## 4. Le dataset

- **Nom** : Child / Adult / Elderly Classification Dataset (Roboflow Universe)
- **Lien** : <https://universe.roboflow.com/kpz2/child-adult-elderly>
- **Version utilisée** : version 2, format **YOLOv8**
- **Classes** : `0 = adult` (adulte), `1 = child` (enfant), `2 = elderly` (âgé)
- **Images trouvées** : 3 749

Dans le format YOLO, chaque image a un fichier texte d'annotations. Chaque ligne décrit **une personne** :

```
classe  x_centre  y_centre  largeur  hauteur
```

Les quatre derniers nombres sont entre 0 et 1 (position de la boîte autour de la personne, relative à la taille de l'image).

**Ce qui est gardé** : chaque personne est découpée dans son image (un *crop*). On garde au maximum **1 500 personnes par classe**, soit **4 500 images** au total, parfaitement équilibrées.

> Le plafond de 1 500 par classe est atteint dès la lecture du dossier `train`. Les 4 500 images viennent donc toutes de ce dossier, et la séparation train / validation / test est refaite ensuite par le programme.

## 5. Le pipeline étape par étape

### Architecture d'ensemble

![Architecture du pipeline](figures/architecture_pipeline.png)

```mermaid
flowchart LR
    A[Dataset Roboflow<br/>3 749 images YOLOv8] --> B[Découpage des personnes<br/>boîtes YOLO]
    B --> C[Filtrage ≥ 30 px<br/>Redimensionnement 128×128]
    C --> D[Normalisation<br/>pixels ÷ 255]
    D --> E[Caractéristiques<br/>HOG + couleurs = 1 812]
    E --> F[Séparation 70 / 15 / 15<br/>SEED = 42]
    F --> G[StandardScaler<br/>appris sur le train]
    G --> H1[KNN]
    G --> H2[Arbre de décision]
    G --> H3[Naive Bayes]
    H1 & H2 & H3 --> I[Choix des hyperparamètres<br/>validation]
    I --> J[Évaluation finale<br/>test]
    J --> K[Comparaison<br/>et conclusion]
```

L'ordre est choisi pour éviter la fuite de données : le `StandardScaler` apprend uniquement sur le train, la validation sert à régler les modèles, et le test n'est utilisé qu'une seule fois à la fin.

### Étapes détaillées

1. **Téléchargement** du dataset Roboflow et lecture de `data.yaml` pour obtenir le nom des classes.
2. **Découpage** de chaque personne grâce aux boîtes YOLO (conversion des coordonnées en pixels).
3. **Filtrage** : les découpages de moins de 30 pixels (hauteur ou largeur) sont ignorés.
4. **Redimensionnement** de chaque crop en **128 × 128** pixels.
5. **Équilibrage** : 1 500 personnes maximum par classe.
6. **Extraction des caractéristiques** (voir ci-dessous) : un vecteur de **1 812 valeurs** par image.
7. **Séparation stratifiée** en **70 % apprentissage (3 150) / 15 % validation (675) / 15 % test (675)**.
8. **Normalisation** avec `StandardScaler` : il apprend ses paramètres **uniquement sur le train**, puis s'applique à la validation et au test (pas de fuite de données).
9. **Choix des hyperparamètres** de chaque modèle avec la validation.
10. **Évaluation finale** sur le test (une seule fois) : rapport de classification et matrice de confusion.
11. **Comparaison** des modèles et export des résultats (`resultats.csv` et tables LaTeX).

**Reproductibilité** : la graine aléatoire `SEED = 42` est utilisée partout. En relançant le notebook dans le même environnement, on retrouve les mêmes résultats.

### Les caractéristiques extraites

| Type | Principe | Taille |
|---|---|:---:|
| **HOG** (Histogram of Oriented Gradients) | Image en niveaux de gris, cellules de 16×16 pixels, 9 orientations de contours, blocs de 2×2. Décrit la **forme** et la silhouette. | 1 764 |
| **Histogrammes de couleurs** | 16 plages d'intensité pour chacun des canaux R, V, B, normalisées. Décrit les **couleurs** dominantes. | 48 |
| **Total** | | **1 812** |

Calcul du HOG : une image 128×128 donne 8×8 cellules, donc 7×7 blocs, soit 7 × 7 × 4 × 9 = 1 764 valeurs.

## 6. Les modèles et leurs réglages

Pour chaque modèle, les hyperparamètres sont choisis en comparant l'**accuracy sur la validation**.

| Modèle | Principe simple | Hyperparamètres testés | Choix retenu |
|---|---|---|---|
| **KNN** | Cherche les *k* images les plus proches et prend la classe majoritaire | k ∈ {1, 3, 5, 7, 9, 11, 15} ; distance : euclidean ou manhattan | k = 1, manhattan |
| **Arbre de décision** | Pose une suite de questions simples sur les caractéristiques | profondeur ∈ {3, 5, 7, 10, 15, 20} ; critère : gini ou entropy | profondeur 7, gini |
| **Naive Bayes** (`GaussianNB`) | Calcule la probabilité de chaque classe en supposant les caractéristiques indépendantes | `var_smoothing` ∈ {1e-9, 1e-7, 1e-5, 1e-3, 1e-1} | 1e-9 (aucun effet visible) |

`GaussianNB` est choisi car les caractéristiques sont des nombres réels (et non des comptages entiers, qui conviendraient à `MultinomialNB`).

## 7. Résultats détaillés

### Accuracy sur la validation (choix des modèles)

| Modèle | Accuracy validation |
|---|:---:|
| KNN | 78,96 % |
| Arbre de décision | 65,48 % |
| Naive Bayes | 65,78 % |

### Résultats par classe sur le test

| Modèle | Classe | Précision | Rappel | F1-score |
|---|---|:---:|:---:|:---:|
| KNN | Adulte | 0,75 | 0,74 | 0,74 |
| KNN | Enfant | 0,88 | 0,76 | 0,82 |
| KNN | Âgé | 0,77 | 0,88 | 0,82 |
| Arbre | Adulte | 0,54 | 0,63 | 0,58 |
| Arbre | Enfant | 0,72 | 0,71 | 0,72 |
| Arbre | Âgé | 0,65 | 0,55 | 0,59 |
| Naive Bayes | Adulte | 0,62 | 0,49 | 0,55 |
| Naive Bayes | Enfant | 0,69 | 0,85 | 0,76 |
| Naive Bayes | Âgé | 0,63 | 0,61 | 0,62 |

### Matrices de confusion (test)

Lignes = vraie classe, colonnes = classe prédite (ordre : adulte, enfant, âgé).

| KNN | Arbre de décision | Naive Bayes |
|---|---|---|
| `167  22  36` | `142  38  45` | `111  53  61` |
| `31  172  22` | `44  160  21` | `14  192  19` |
| `26  1  198` | `79  23  123` | `55  33  137` |

Les images correspondantes sont dans `figures/` et dans le rapport.

### Ce qu'on en retient

- Le **KNN** est nettement le meilleur (14 à 17 points d'accuracy de plus que les deux autres modèles).
- Les erreurs se concentrent sur la classe **adulte**, qui ressemble à la fois aux enfants et aux personnes âgées.
- L'**arbre de décision** se trompe surtout en prédisant « adulte » pour des personnes âgées (79 cas).
- **Naive Bayes** reconnaît bien les enfants mais retrouve seulement 111 adultes sur 225.

## 8. Installation

**Prérequis** : Python 3.9 ou plus récent, ou un compte Google (pour Google Colab).

```bash
# 1. Cloner le dépôt
git clone https://github.com/MalakSaidani26/Classification-Images-Par-Tranche-Age.git
cd Classification-Images-Par-Tranche-Age

# 2. (Recommandé) créer un environnement virtuel
python -m venv venv
source venv/bin/activate          # Windows : venv\Scripts\activate

# 3. Installer les bibliothèques
pip install -r requirements.txt
```

Bibliothèques listées dans `requirements.txt` :

| Bibliothèque | Rôle |
|---|---|
| `roboflow` | téléchargement du dataset |
| `numpy`, `pandas` | calculs et tableaux de résultats |
| `opencv-python` | lecture et traitement des images |
| `scikit-image` | descripteur HOG |
| `scikit-learn` | KNN, arbre de décision, Naive Bayes, métriques |
| `matplotlib`, `seaborn` | graphiques et matrices de confusion |
| `pyyaml` | lecture de `data.yaml` |
| `jupyter` | exécution du notebook |

### Clé API Roboflow

Le téléchargement du dataset demande une clé API **personnelle et gratuite** :

1. Créez un compte sur <https://roboflow.com>.
2. Récupérez votre clé dans les paramètres de votre espace de travail (section *API*).
3. Utilisez-la dans le notebook (cellule de téléchargement) :

```python
import os
from getpass import getpass
from roboflow import Roboflow

api_key = os.environ.get("ROBOFLOW_API_KEY") or getpass("Clé API Roboflow : ")
rf = Roboflow(api_key=api_key)
```

> **Sécurité** : ne publiez **jamais** votre clé API sur GitHub. Si une clé a déjà été écrite dans le notebook et publiée, supprimez-la du fichier et **régénérez-la** dans Roboflow, car elle reste visible dans l'historique Git.

Le fichier `.gitignore` du dépôt empêche déjà d'envoyer sur GitHub :

- le **dataset** téléchargé (`dataset/`, `Child/`, `*-yolov8*/`) et les fichiers `*.zip` ;
- les **secrets** (`.env`, `*.key`, `secrets.*`) ;
- les fichiers **Python** temporaires (`__pycache__/`, `.ipynb_checkpoints/`, `venv/`) ;
- les fichiers **temporaires LaTeX** (`*.aux`, `*.log`, `*.toc`…).

Si un fichier a été envoyé avant l'ajout de ces règles, `.gitignore` ne le retire pas : utilisez `git rm -r --cached <dossier>` puis refaites un commit.

### Publier les modifications sur GitHub

```bash
git add .
git commit -m "Mise à jour du projet"
git push origin main
```

Avant le premier `git add .`, vérifiez que votre clé API n'apparaît plus dans le notebook.

## 9. Utilisation du notebook

### Sur Google Colab (le plus simple)

1. Ouvrez <https://colab.research.google.com> puis *Fichier → Importer le notebook* et choisissez `classification_images.ipynb`.
2. Renseignez votre clé API Roboflow dans la cellule de téléchargement.
3. Lancez toutes les cellules dans l'ordre (*Exécution → Tout exécuter*).

### En local

```bash
jupyter notebook classification_images.ipynb
```

Exécutez ensuite les cellules **dans l'ordre, de haut en bas**. La dernière cellule (`google.colab.files`) ne fonctionne que sur Colab ; en local, utilisez plutôt la fonction de la section suivante avec un chemin de fichier.

### Fichiers produits

| Fichier | Contenu |
|---|---|
| `figures/*.png` | graphiques : distribution, exemples, validation, matrices de confusion, comparaison |
| `resultats.csv` | tableau final de comparaison des modèles |
| `table_resultats.tex`, `table_knn.tex`, `table_arbre.tex`, `table_nb.tex` | tableaux prêts à insérer dans LaTeX |

### Organisation du notebook

| Section | Contenu |
|---|---|
| 2 – 3 | Installation et importation des bibliothèques |
| 4 – 5 | Téléchargement du dataset et lecture des classes |
| 6 | Paramètres globaux (`SEED`, `IMG_SIZE`, `MAX_PAR_CLASSE`, `MIN_TAILLE`, HOG, histogrammes) |
| 7 | Prétraitement : découpage, filtrage, redimensionnement |
| 8 | Exploration : distribution des classes et exemples |
| 9 | Extraction des caractéristiques HOG + couleurs |
| 10 | Séparation train / validation / test et normalisation |
| 11 – 13 | KNN, Arbre de décision, Naive Bayes : choix des hyperparamètres |
| 14 – 15 | Évaluation sur le test et comparaison |
| 16 | Export des résultats (CSV et LaTeX) |
| 17 | Sélection du meilleur modèle (sur la validation) |
| 18 | Test sur une nouvelle image |

## 10. Tester une nouvelle photo

Une fois le notebook exécuté jusqu'à la section 17, la fonction `tester_une_image` applique les mêmes étapes qu'à l'entraînement (lecture, RGB, redimensionnement 128×128, caractéristiques, normalisation) et affiche la classe estimée :

```python
tester_une_image("figures/image a tester ML/img3.jpg", meilleur_modele, scaler)
```

Quelques photos d'exemple se trouvent dans `figures/image a tester ML/`.

**Pour de meilleurs résultats**, utilisez une photo où la personne est **bien visible, seule, et occupe une grande partie de l'image**, comme les images d'entraînement.

**À savoir** :
- avec le KNN et `k = 1`, les probabilités affichées sont toujours 0 % ou 100 % : un « 100 % » ne signifie pas que le modèle est sûr de lui ;
- une photo de groupe ou une scène entière peut donner un résultat peu fiable.

## 11. Compiler le rapport LaTeX

Le rapport (`rapport/rapport.tex`) est écrit en français et doit être compilé avec **XeLaTeX** (il utilise `fontspec` et `polyglossia`). Il cherche les images dans `figures/` ou `../figures/`.

### En ligne de commande

```bash
cd rapport
xelatex rapport.tex
xelatex rapport.tex     # deuxième passage pour la table des matières
```

### Sur Overleaf

1. Importez le dossier du projet (`rapport.tex` et le dossier `figures/`).
2. Dans *Menu → Compiler*, choisissez **XeLaTeX**.
3. Cliquez sur *Recompile*.

Le rapport (40 pages) suit le cahier des charges :

| N° | Élément demandé | Où le trouver |
|:---:|---|:---:|
| 1 | Introduction au problème | Chapitre 1 |
| 2 | Description du dataset utilisé | Chapitre 2 |
| 3 | Étapes de prétraitement des images | Chapitre 3 |
| 4 | Méthodes d'extraction de caractéristiques | Chapitre 4 |
| 5 | Code complet et commenté | Chapitre 6 (et annexe A) |
| 6 | Résultats : tables, graphiques, matrices de confusion | Chapitre 7 |
| 7 | Comparaison des modèles | Chapitre 8 |
| 8 | Conclusion avec perspectives | Chapitre 10 |
| 9 | Annexes avec l'intégralité du code | Annexe A |

Le chapitre 5 présente les trois modèles et le chapitre 9 teste une nouvelle image et discute les limites. Dans l'annexe, la clé API est volontairement remplacée par `VOTRE_CLE_API`.

## 12. Limites du projet

- **Qualité des images** : les crops sont petits à l'origine, agrandis à 128×128, et parfois bruités. Cela limite l'efficacité de HOG et des couleurs.
- **Risque de doublons entre les jeux** : tous les crops viennent du dossier `train` de Roboflow, puis la séparation a été faite au hasard. Si ce dossier contient plusieurs versions d'une même photo (des points noirs de bruit sont visibles sur les exemples, ce qui le suggère), des images très proches peuvent se retrouver à la fois en train et en test. Cela avantagerait le KNN avec `k = 1`. C'est une **hypothèse à vérifier**, mais elle invite à la prudence sur le score de 79,6 %.
- **Étiquettes subjectives** : la frontière entre adulte et âgé (ou grand enfant et jeune adulte) n'est pas nette.
- **Caractéristiques simples** : HOG et couleurs ne « comprennent » pas le visage, et les couleurs décrivent aussi les vêtements et le fond.
- **Une seule séparation** des données : une validation croisée donnerait une estimation plus solide.
- **Usage responsable** : estimer l'âge sur des photos de personnes soulève des questions de vie privée et de biais. Ce projet est uniquement éducatif.

## 13. Perspectives

- Regrouper les images dérivées d'une même photo avant la séparation train / validation / test, pour éviter toute fuite.
- Utiliser la **validation croisée**.
- Essayer un **réseau convolutif (CNN)** ou du *transfer learning* (ResNet, MobileNet).
- Tester d'autres caractéristiques (LBP, PCA) et d'autres modèles (SVM, Random Forest, régression logistique).
- Ajouter une **détection de visage** avant la classification.
- Créer une petite **application web** pour déposer une photo et obtenir la prédiction.

## 14. Auteur et licence des données

- **Auteur** : Malak Saidani
- **Données** : *Child / Adult / Elderly Classification Dataset*, Roboflow Universe (auteur : kpz2), licence libre pour un usage éducatif. Consultez la page du dataset pour les conditions exactes d'utilisation.
- **Projet** : réalisé dans un cadre pédagogique.
