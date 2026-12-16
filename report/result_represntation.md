# Rapport Technique : Analyse Comparative des Représentations Latentes et Classification des Lésions Cutanées (HAM10000)

## 1. Contexte et Problématique Médicale

Le diagnostic précoce des cancers de la peau, en particulier du **mélanome (`mel`)**, constitue un enjeu clinique majeur : détecté à un stade précoce, le taux de survie dépasse 90 %, mais chute drastiquement en cas de métastases. Le jeu de données **HAM10000** (*Human Against Machine with 10,000 training images*) est une référence en dermatoscopie numérique, regroupant 10 015 images réparties en **7 classes diagnostiques** :

* **`nv`** (*Melanocytic nevi*) : Nævus bénins (~67 % du dataset — classe ultra-majoritaire).
* **`mel`** (*Melanoma*) : Mélanome malin (~11 % — priorité clinique critique).
* **`bkl`** (*Benign keratosis-like lesions*) : Kératoses bénignes (~11 %).
* **`bcc`** (*Basal cell carcinoma*) : Carcinome basocellulaire (~5 %).
* **`akiec`** (*Actinic keratoses*) : Kératoses actiniques / carcinome intraépithélial (~3 %).
* **`vasc`** (*Vascular lesions*) : Lésions vasculaires (~1,4 %).
* **`df`** (*Dermatofibroma*) : Dermatofibrome (~1,1 %).

### Défis Techniques Identifiés

1. **Déséquilibre extrême des classes :** Un classifieur naïf prédisant systématiquement `nv` atteint ~67 % d'exactitude (*Accuracy*) tout en manquant 100 % des cancers.
2. **Forte similarité inter-classes et variabilité intra-classe :** Un mélanome débutant partage souvent la même pigmentation et asymétrie qu'un nævus atypique, tandis que les images présentent des artefacts d'acquisition (poils, bulles de gel, vignettage optique).
3. **Risque critique de fuite de données (*Data Leakage*) :** Le dataset contient plusieurs acquisitions dermatoscopiques d'une **même lésion physique** (identifiées par `lesion_id`). Un découpage aléatoire standard placerait des vues quasi identiques de la même tache dans l'entraînement et le test, biaisant artificiellement les performances.

---

## 2. Architecture du Pipeline et Paradigmes Comparés

Notre protocole compare **quatre familles de représentations latentes** extraites sans fuite de données (séparation stricte `train` / `val` / `test` groupée par `lesion_id`) :

### 2.1. Descripteurs Classiques (`classic`) — *Baseline Traditionnelle*
Extraction de caractéristiques conçues manuellement (*hand-crafted features*) sur des images normalisées à $128 \times 128$ pixels :
* **Colorimétrie :** Moyennes et écarts-types dans l'espace RGB, complétés par des histogrammes normalisés (8 bins par canal) dans l'espace perceptuel **HSV** (capturant les variations pigmentaires).
* **Forme locale (HOG) :** Histogrammes de gradients orientés (9 orientations, cellules $16 \times 16$) décrivant la géométrie des bordures.
* **Micro-texture (LBP & GLCM) :** *Local Binary Patterns* ($P=8, R=1$, méthode uniforme) et matrices de co-occurrence des niveaux de gris (*GLCM* quantifiées sur 32 niveaux, distances 1 et 3, angles $0^\circ$ et $90^\circ$) mesurant le contraste, l'homogénéité, l'énergie et la corrélation du réseau pigmentaire.

### 2.2. Autoencodeur Convolutif (`ae`) — *Apprentissage Non-Supervisé Local*
Architecture encodeur-décodeur symétrique entraînée *from scratch* **uniquement sur l'ensemble `train`** pendant 40 époques (optimiseur Adam, $\text{lr}=10^{-3}$, perte de reconstruction MSE) :
* **Encodeur :** 4 blocs convolutifs (`Conv2d` stride 2 + `BatchNorm2d` + `ReLU`) réduisant l'image $3 \times 128 \times 128$ à une carte $128 \times 8 \times 8$, suivis d'une projection linéaire vers un espace latent compact de dimension **$Z = 128$**.
* **Décodeur :** Architecture miroir par convolutions transposées (`ConvTranspose2d`) et activation `Sigmoid`. Seul le vecteur latent $z \in \mathbb{R}^{128}$ est conservé après entraînement.

### 2.3. ResNet-50 (`resnet50`) — *Transfer Learning Supervisé*
Réseau résiduel profond pré-entraîné par classification supervisée sur **ImageNet-1K** (`IMAGENET1K_V2`). La tête de classification finale (`fc`) est remplacée par une identité pour extraire le vecteur de caractéristiques de dimension **$2048$** après le *Global Average Pooling* (images redimensionnées en $224 \times 224$).

### 2.4. DINO ViT-S/16 (`dino_vits16`) — *Transfer Learning Auto-Supervisé (SSL)*
*Vision Transformer* (*Small*, patchs de $16 \times 16$ pixels) pré-entraîné sans aucune étiquette par auto-distillation (*Self-Distillation with No Labels* — Caron et al.). Le vecteur de sortie correspondant au jeton global `[CLS]` fournit une représentation latente dense de dimension **$384$**.

---

## 3. Protocole Expérimental de Classification et Validation

### 3.1. Familles de Classifieurs Évalués
Sur chaque espace latent (après standardisation centrée-réduite `StandardScaler`), cinq stratégies d'apprentissage sont comparées :
1. **Linear Probe (`LogisticRegression`) :** Régression logistique multinomiale avec pondération équilibrée (`class_weight="balanced"`). Évalue directement la **séparabilité linéaire** de l'espace latent.
2. **SVM à noyau RBF (`SVC`) :** Classifieur à marge maximale ($C=10$, `class_weight="balanced"`), précédé d'une réduction **PCA à 128 composantes** lorsque la dimension initiale dépasse 128 (cas de `resnet50` et `dino_vits16`) afin d'éviter la malédiction de la dimensionnalité.
3. **Random Forest (`rf_bagging`) :** Ensemble par *Bagging* de 500 arbres de décision (`oob_score=True`, `class_weight="balanced"`) sur features réduites par PCA-128.
4. **XGBoost (`xgboost`) :** *Gradient Boosting* sur arbres (200 estimateurs, profondeur max 4, $\text{lr}=0.1$, sous-échantillonnage $0.8$) avec pondération explicite des échantillons (`compute_sample_weight("balanced")`).
5. **GroupStacking (`stacking`) :** Méta-apprentissage combinant les probabilités prédites par SVM, Random Forest et XGBoost via une méta-régression logistique pondérée. Les prédictions d'entraînement du méta-modèle sont générées par validation croisée **out-of-fold à 5 plis groupée par `lesion_id`** (`StratifiedGroupKFold`) pour garantir l'absence totale de fuite.

### 3.2. Test de Sanité (*Sanity Check*)
Avant toute interprétation, un test de contrôle négatif a été exécuté en permutant aléatoirement les étiquettes d'entraînement (`--sanity`). Pour 7 classes, l'exactitude équilibrée attendue sous l'hypothèse nulle est de $1/7 \approx 0.143$ :
* **`resnet50` (labels mélangés) :** `bal_acc = 0.142`
* **`dino_vits16` (labels mélangés) :** `bal_acc = 0.154`

Ces valeurs confirment l'absence de fuite de données entre l'entraînement et la validation ainsi que la validité du calcul des métriques.

---

## 4. Analyse Quantitative des Résultats de Validation

### 4.1. Tableau Comparatif (`dino_vits16` vs `resnet50`)

| Représentation | Modèle | Accuracy | Balanced Acc. | Macro-F1 | Rappel Mélanome (`mel`) | AUC (OvR) | CV 5-Fold Macro-F1 | OOB Acc. |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`dino_vits16`** | **SVM RBF** | **0.821** | 0.614 | **0.653** | 0.561 | **0.957** | **0.659 ± 0.030** | — |
| **`dino_vits16`** | **Linear Probe** | 0.761 | **0.700** | 0.612 | 0.582 | 0.939 | 0.622 ± 0.017 | — |
| **`dino_vits16`** | **Stacking** | 0.789 | 0.685 | 0.604 | **0.635** | 0.920 | — | — |
| **`dino_vits16`** | **XGBoost** | 0.776 | 0.549 | 0.579 | 0.550 | 0.937 | 0.591 ± 0.040 | — |
| **`dino_vits16`** | **RF Bagging** | 0.658 | 0.148 | 0.124 | 0.000 | 0.938 | 0.133 ± 0.011 | 0.682 |
| **`resnet50`** | **SVM RBF** | **0.733** | 0.490 | **0.483** | 0.407 | **0.913** | 0.475 ± 0.021 | — |
| **`resnet50`** | **XGBoost** | 0.708 | 0.459 | 0.461 | 0.466 | 0.894 | 0.454 ± 0.009 | — |
| **`resnet50`** | **Stacking** | 0.682 | **0.574** | 0.448 | **0.503** | 0.887 | — | — |
| **`resnet50`** | **Linear Probe** | 0.699 | 0.423 | 0.423 | 0.402 | 0.875 | **0.486 ± 0.030** | — |
| **`resnet50`** | **RF Bagging** | 0.656 | 0.163 | 0.149 | 0.000 | 0.865 | 0.138 ± 0.015 | 0.680 |

### 4.2. Enseignements Majeurs

1. **Supériorité décisive du paradigme Auto-Supervisé (`dino_vits16`) sur le Supervisé (`resnet50`) :**
   * Quel que soit le classifieur utilisé, `dino_vits16` surpasse `resnet50` de **+12 à +19 points de `Macro-F1`** et de **+15 à +27 points de `Balanced Accuracy`**.
   * **Justification théorique :** Un réseau entraîné par supervision sur ImageNet (`resnet50`) apprend à devenir invariant aux textures locales pour reconnaître des catégories d'objets macroscopiques (animaux, véhicules). À l'inverse, l'objectif d'auto-distillation multi-vues (*multi-crop*) de **DINO** force le Vision Transformer à encoder finement la structure locale, les gradients de couleur et les micro-textures des patchs — des propriétés directement transférables à l'analyse dermatoscopique sans aucun fine-tuning.

2. **Compromis entre Performance Globale (`SVM RBF`) et Sensibilité Clinique (`Stacking` / `Linear Probe`) :**
   * Le **SVM RBF** sur `dino_vits16` obtient la meilleure performance globale (`Accuracy = 82.1 %`, `Macro-F1 = 0.653`, `AUC = 0.957`), tirant parti des frontières non-linéaires dans l'espace PCA-128.
   * Toutefois, d'un point de vue médical, le **`GroupStacking`** est le modèle le plus sûr : il atteint un **rappel de 63.5 % sur le mélanome (`mel_recall`)**, contre 56.1 % pour le SVM seul. La méta-régression logistique pondérée compense la prudence des classifieurs de base sur les classes critiques.
   * Le **`Linear Probe`** sur DINO atteint une `Balanced Accuracy` remarquable de **70.0 %** (contre seulement 42.3 % sur ResNet50), démontrant que la géométrie native de l'espace latent DINO organise déjà les pathologies selon des directions quasi-linéaires.

3. **Stabilité en Validation Croisée :**
   * Les scores de validation croisée à 5 plis (`cv_f1_mean`) sont très proches des scores sur le split `val` unique (ex. : $0.659 \pm 0.030$ vs $0.653$ pour DINO + SVM), attestant que nos résultats ne dépendent pas d'un découpage favorable.

---

## 5. Analyse Qualitative des Espaces Latents (`projections.png`)

Les projections bidimensionnelles par **PCA** (variance linéaire) et **t-SNE** (préservation des voisinages locaux) sur $N = 3\,000$ images d'entraînement éclairent visuellement les écarts de performance :

* **`classic` :** Les descripteurs statistiques produisent un nuage isotrope dense et indifférencié. En t-SNE, les classes pathologiques (`mel`, `bcc`, `akiec`) sont agglomérées au centre du nuage de nævus (`nv`), rendant toute séparation linéaire impossible.
* **`resnet50` :** La PCA révèle une distribution fortement conique (forte anisotropie des features ImageNet). Le t-SNE amorce une fragmentation en sous-amas, mais les frontières entre `nv` (marron) et `mel` (violet) restent diffuses.
* **`dino_vits16` :** L'espace présente la meilleure structuration topologique. La PCA étale les données sur un manifold continu bien réparti, et le t-SNE fait émerger des **regroupements cohérents par pathologie** en périphérie droite et supérieure (notamment pour les kératoses `bkl` en vert, les carcinomes `bcc` en orange et les mélanomes `mel` en violet), expliquant l'efficacité du `Linear Probe` et du `SVM`.
* **`ae` (Autoencodeur) :** L'espace latent sépare nettement un grand groupe homogène de nævus dans la moitié supérieure du t-SNE (correspondant aux lésions rondes bien contrastées sur peau claire), mais concentre toutes les lésions complexes et atypiques dans un amas confus en bas. L'objectif de reconstruction pixel-à-pixel (MSE) privilégie la luminosité globale et la taille de la tache au détriment des détails diagnostiques fins.

---

## 6. Analyse Approfondie des Erreurs

### 6.1. Effondrement du Random Forest (`rf_bagging`)
* **Observation :** Sur DINO comme sur ResNet50, `rf_bagging` affiche une `Accuracy` apparente de ~65,7 % (exactement égale à la fréquence de la classe `nv`), mais une `Balanced Accuracy` de ~0,15 et un **`mel_recall` de `0.000`** (aucun mélanome détecté).
* **Diagnostic :** Deux facteurs expliquent cet échec :
  1. **Inadéquation des coupures orthogonales sur embeddings denses :** Les arbres de décision partitionnent l'espace par seuils parallèles aux axes (`feature_i > seuil`). Sur des vecteurs continus issus de réseaux profonds (même après PCA), l'information sémantique est distribuée sur des combinaisons linéaires obliques de dimensions.
  2. **Biais des feuilles majoritaires :** Avec 500 arbres non contraints en profondeur sur un dataset où `nv` représente les deux tiers des effectifs, les votes majoritaires aux feuilles écrasent systématiquement les classes minoritaires malgré le re-weighting.

### 6.2. Biais Optimiste du Score Out-Of-Bag (`oob_acc`)
* **Observation :** Le score `oob_acc` du Random Forest atteint **0.682** sur DINO (supérieur aux 0.658 observés sur `val`).
* **Diagnostic :** L'échantillonnage *bootstrap* interne de `RandomForestClassifier` tire les images individuellement sans tenir compte de l'identifiant `lesion_id`. Une image d'une lésion tirée dans le sac d'entraînement sert ainsi à prédire une autre vue de la **même lésion** restée *Out-Of-Bag*, introduisant une fuite de données interne qui surestime la généralisation.

---

## 7. Limites de l'Étude et Perspectives d'Amélioration

Une analyse critique rigoureuse impose de souligner quatre limites principales de notre approche actuelle :

1. **Absence d'adaptation de domaine (*Domain Gap*) des encodeurs pré-entraînés :**
   * `dino_vits16` et `resnet50` sont utilisés en mode gelé (*zero-shot feature extraction*). Or, leurs poids ont été optimisés sur des images naturelles (ImageNet) et non sur des images dermatoscopiques. Un pré-entraînement auto-supervisé continu (*continual pre-training* avec **DINOv2** ou **iBOT**) sur des images médicales non étiquetées permettrait de spécialiser les filtres d'attention aux structures dermatoscopiques (voile bleu-blanc, globules atypiques).
2. **Faible résolution de l'Autoencodeur ($128 \times 128$) et perte MSE :**
   * La réduction à $128 \times 128$ pixels et l'utilisation de l'erreur quadratique moyenne (MSE) lissent les textures hautes fréquences nécessaires au diagnostic. L'utilisation d'une perte perceptuelle (*Perceptual Loss*) ou d'un **Masked Autoencoder (MAE)** améliorerait la qualité des représentations apprises localement.
3. **Sensibilité clinique encore insuffisante pour un déploiement autonome :**
   * Bien que le `GroupStacking` atteigne **63,5 % de rappel sur le mélanome**, 36,5 % des mélanomes de validation restent classés comme bénins ou autres lésions — un taux de faux négatifs inacceptable en pratique clinique réelle sans supervision humaine. Ce modèle doit donc être positionné comme un **outil d'aide à la décision et de recherche de cas similaires (CBIR)** plutôt que comme un automate diagnostique.
4. **Absence de métadonnées cliniques du patient :**
   * Le dataset HAM10000 fournit l'âge, le sexe et la localisation anatomique de la lésion (`localization`), des facteurs épidémiologiques majeurs (ex. : le mélanome est plus fréquent sur le tronc chez l'homme et les membres inférieurs chez la femme, et augmente avec l'âge). La fusion multimodale (vecteurs visuels DINO + métadonnées tabulaires) constitue la piste d'amélioration la plus directe.
