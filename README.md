# Classification de lésions cutanées dermoscopiques (HAM10000)

Projet du module **Reconnaissance de formes** — Master 2 I2A, Département d'Informatique, Faculté des Sciences, UMBB.

Pipeline complet et reproductible, du descripteur à l'évaluation : représentations (descripteurs classiques, ResNet50,
DINO, autoencodeur), méthodes d'ensemble (bagging avec OOB, boosting, stacking), recherche d'images par le contenu (CBIR),
efficacité en nombre d'étiquettes et robustesse aux perturbations.

**Équipe** : A.MOUSSAOUI DOUAA, B. DJATTIT RANIA, C. BELLAMECHE MERIEM, D. BENNOUI YOUSRA 

## 1. Données

HAM10000 : 10 015 images dermoscopiques de lésions cutanées pigmentées, 7 classes fortement déséquilibrées
(nævus ≈ 67 %, mélanome ≈ 11 %, df et vasc ≈ 1 % chacune).

- Source : Tschandl, Rosendahl, Kittler, *The HAM10000 dataset, a large collection of multi-source dermatoscopic images of
  common pigmented skin lesions*, Scientific Data, 2018. Version Kaggle : `kmader/skin-cancer-mnist-ham10000`.
- Licence : CC BY-NC 4.0 (usage académique).
- Les images ne sont **pas** versionnées dans ce dépôt.

**Découpage** (une seule fois, graine 42) : stratifié par classe et **groupé par `lesion_id`**, pour qu'aucune lésion
n'apparaisse dans deux ensembles.

| Ensemble | Images |
|---|---|
| train | 6 984 (69,7 %) |
| val | 1 524 (15,2 %) |
| test | 1 507 (15,0 %) |

Le découpage est enregistré dans `results/splits.csv` : **tous les membres utilisent ce même fichier**.

## 2. Méthodes

| Famille | Contenu |
|---|---|
| Baseline classique | couleur (RGB/HSV), HOG, LBP, GLCM |
| Représentations apprises | ResNet50 pré-entraîné (gelé), DINO ViT-S/16 (gelé), latent d'un autoencodeur convolutif (128 dim.), évalués par *linear probing* |
| Modèles sur les représentations | régression logistique (linear probe), SVM RBF, Random Forest (bagging avec erreur OOB), XGBoost (boosting), stacking avec prédictions out-of-fold groupées par lésion |
| Module spécialisé | CBIR (distance cosinus, Precision@k, mAP) |
| Analyses | label-efficiency, robustesse (bruit, flou, luminosité, contraste, saturation, JPEG), matrices de confusion, PCA / t-SNE, analyse d'erreurs |

**Évaluation** : macro-F1 (métrique principale), balanced accuracy, rappel du mélanome, AUC un-contre-tous, intervalle de confiance
bootstrap du macro-F1 sur le test, validation croisée à 5 plis groupée par lésion, test de sanité avec étiquettes mélangées.
Le test n'est évalué **qu'une seule fois**, une fois tous les choix figés.

## 3. Structure du dépôt

```
.
├── README.md
├── requirements.txt
├── src/                      # code source
│   ├── config.py             # chemins, graine (42), classes
│   ├── data.py               # découpage unique groupé par lésion
│   ├── eda.py                # exploration des données
│   ├── features_classic.py   # descripteurs classiques
│   ├── embeddings.py         # ResNet50 et DINO (GPU)
│   ├── autoencoder.py        # autoencodeur (GPU)
│   ├── classify.py           # modèles, validation, CV, test
│   ├── metrics.py            # métriques et intervalle bootstrap
│   ├── label_efficiency.py   # performance selon le nombre d'étiquettes
│   ├── robustness.py         # perturbations d'images
│   ├── cbir.py               # recherche d'images similaires
│   ├── viz.py                # PCA, t-SNE, matrices de confusion
│   └── finetune.py           #  fine-tuning de ResNet50
├── results/                  # résultats légers versionnés (CSV, figures)
└── report/                   # sections du rapport (Markdown)
```

Les fichiers volumineux (`outputs/`, embeddings `.npy`, modèles) ne sont pas versionnés (voir `.gitignore`).

## 4. Installation

```bash
git clone <URL-DU-DEPOT>
cd ham10000-rf
pip install -r requirements.txt
```

Les étapes de calcul ont été exécutées sur Kaggle (GPU T4 pour les embeddings et l'autoencodeur, CPU pour le reste).
Dans `src/config.py`, adapter `DATA_DIR` au dossier contenant `HAM10000_metadata.csv` et les images.

## 5. Reproduire les résultats

À lancer depuis le dossier `src/` :

```bash
python data.py                                   # 1. découpage unique (déjà fourni : results/splits.csv)
python eda.py                                    # 2. figures d'exploration
python features_classic.py                       # 3. baseline classique
python embeddings.py                             # 4. ResNet50 + DINO ViT-S/16   (GPU)
python autoencoder.py                            # 5. autoencodeur               (GPU)
python classify.py classic resnet50 dino_vits16 ae           # 6. validation + CV 5 plis groupée
python classify.py classic resnet50 dino_vits16 ae --sanity  #    test de sanité (étiquettes mélangées)
python classify.py classic resnet50 dino_vits16 ae --test    # 7. évaluation finale sur le test (une seule fois)
python label_efficiency.py                       # 8. peu d'étiquettes
python robustness.py                             # 9. robustesse aux perturbations
python cbir.py                                   # 10. recherche d'images similaires
python viz.py                                    # 11. PCA, t-SNE, matrices de confusion
```

Pour que tous les résultats restent comparables, **ne pas relancer `data.py`** : copier `results/splits.csv` dans `outputs/`
(les chemins d'images y sont enregistrés ; adapter la colonne `path` si le dataset est à un autre emplacement).

Reproductibilité : graine fixée à 42 partout, résultats enregistrés en CSV dans `results/`.

## 6. Résultats principaux

*(à compléter avec le tableau du test : `results/test_all.csv`)*DEMAIN 

| Représentation | Modèle | macro-F1 [IC 95 %] | Balanced acc. | Rappel mélanome | AUC |
|---|---|---|---|---|---|
| | | | | | |

Résultats détaillés, analyses et limites : voir le rapport (`report/`).

## 7. Limites

Fort déséquilibre des classes et très peu d'images de test pour df et vasc (intervalles de confiance larges) ; données d'une
seule source ; erreur OOB du Random Forest optimiste (le bootstrap ne tient pas compte des lésions) ; projet académique,
**pas d'usage clinique**.

## 8. Références

Voir `report/references.md`.
