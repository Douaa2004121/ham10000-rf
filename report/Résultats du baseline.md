# 01 — Résultats du baseline classique

## 1. Objectif

L'objectif de cette expérience est d'évaluer les performances des méthodes classiques de Machine Learning pour la classification des lésions cutanées du dataset HAM10000.

Les caractéristiques extraites sont :
- Color Histogram (HSV)
- HOG
- LBP
- GLCM
- Statistiques RGB (moyenne et écart-type)

Chaque image est représentée par un vecteur de **1820 caractéristiques**.

## 2. Modèles évalués

Cinq modèles ont été évalués :

1. Linear Probe (Logistic Regression)
2. SVM avec noyau RBF
3. Random Forest
4. XGBoost
5. Stacking

L'évaluation principale est réalisée sur l'ensemble Validation, composé de 1524 images.

## 3. Résultats sur Validation


| N° | Features | Modèle | Accuracy | Balanced Accuracy | Macro-F1 | Mel Recall | AUC-OVR | CV F1 Mean | CV F1 Std | OOB Accuracy |
|---:|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 0 | classic | linear_probe | 0.610236 | 0.369369 | 0.338034 | 0.343915 | 0.796361 | 0.310501 | 0.017622 | NaN |
| 1 | classic | svm_rbf | 0.690945 | 0.301444 | 0.308936 | 0.291005 | 0.848737 | 0.311441 | 0.004161 | NaN |
| 2 | classic | rf_bagging | 0.655512 | 0.142857 | 0.113131 | 0.000000 | 0.777682 | 0.114932 | 0.001876 | 0.676976 |
| 3 | classic | xgboost | 0.647638 | 0.302049 | 0.300242 | 0.365079 | 0.782899 | 0.301745 | 0.013167 | NaN |
| 4 | classic | stacking | 0.496063 | 0.433635 | 0.313768 | 0.439153 | 0.810522 | NaN | NaN | NaN |

## 4. Analyse des résultats

Les résultats montrent des performances différentes selon le modèle et la métrique utilisée.

- **Linear Probe** obtient le meilleur Macro F1 avec une valeur de 0.3380.
- **Stacking** obtient la meilleure Balanced Accuracy (0.4336) ainsi que le meilleur Mel Recall (0.4392).
- **SVM RBF** obtient la meilleure Accuracy (0.6909) et la meilleure AUC-OVR (0.8487).
- **Random Forest** présente les performances les plus faibles, notamment un Mel Recall égal à 0.0000.

Ces résultats montrent que l'Accuracy seule ne suffit pas pour évaluer correctement les modèles, surtout en présence d'un déséquilibre entre les classes.

## 5. Conclusion

Parmi les modèles évalués, Linear Probe offre le meilleur Macro F1, tandis que Stacking présente le meilleur équilibre entre les classes et détecte mieux la classe Mel selon le Recall.

Ces résultats constituent une baseline classique qui servira de référence pour comparer les méthodes basées sur les embeddings et les modèles Deep Learning.



# 02 — Résultats du baseline AE

## 1. Objectif

L'objectif de cette expérience est d'évaluer les performances des méthodes classiques de Machine Learning en utilisant les caractéristiques extraites par un Autoencoder (AE) pour la classification des lésions cutanées du dataset HAM10000.

Contrairement à l'approche classique, qui utilise des caractéristiques conçues manuellement, cette approche exploite des représentations apprises automatiquement par un Autoencoder.

Chaque image est représentée par un vecteur de **128 caractéristiques**.

Les ensembles utilisés sont :
- Train : 6984 images.
- Validation : 1524 images.
- Test : 1507 images.

L'évaluation principale est réalisée sur l'ensemble Validation.

## 2. Modèles évalués

Les cinq mêmes modèles de classification ont été évalués :

1. Linear Probe (Logistic Regression)
2. SVM avec noyau RBF
3. Random Forest / Bagging
4. XGBoost
5. Stacking

## 3. Résultats sur Validation

| N° | Features | Modèle | Accuracy | Balanced Accuracy | Macro-F1 | Mel Recall | AUC-OVR | CV F1 Mean | CV F1 Std | OOB Accuracy |
|---:|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 0 | ae | linear_probe | 0.549869 | 0.489802 | 0.352962 | 0.518519 | 0.832169 | 0.340720 | 0.008200 | NaN |
| 1 | ae | svm_rbf | 0.707349 | 0.440238 | 0.430439 | 0.359788 | 0.905731 | 0.439536 | 0.014432 | NaN |
| 2 | ae | rf_bagging | 0.667323 | 0.166295 | 0.157345 | 0.005291 | 0.888456 | 0.157155 | 0.010890 | 0.686569 |
| 3 | ae | xgboost | 0.679134 | 0.439398 | 0.423580 | 0.507937 | 0.884948 | 0.422075 | 0.021269 | NaN |
| 4 | ae | stacking | 0.643045 | 0.530142 | 0.422329 | 0.661376 | 0.879052 | NaN | NaN | NaN |

## 4. Analyse des résultats

Les résultats montrent des performances différentes selon le modèle et la métrique utilisée.

- **SVM RBF** obtient le meilleur Macro F1 (0.4304), la meilleure AUC-OVR (0.9057) et le meilleur CV F1 Mean (0.4395).
- **Stacking** obtient la meilleure Balanced Accuracy (0.5301) ainsi que le meilleur Mel Recall (0.6614).
- **Linear Probe** obtient un Macro F1 de 0.3530 et une Balanced Accuracy de 0.4898.
- **XGBoost** présente des performances compétitives avec un Macro F1 de 0.4236 et un Mel Recall de 0.5079.
- **Random Forest** présente les performances les plus faibles, notamment un Mel Recall très bas de 0.0053.

Ces résultats montrent que SVM RBF offre le meilleur score global en Macro F1, tandis que Stacking est plus performant pour équilibrer les performances entre les classes et détecter la classe Melanoma.

L'Accuracy seule ne suffit donc pas pour évaluer correctement les modèles, particulièrement en présence d'un déséquilibre entre les classes.

## 5. Conclusion

Parmi les modèles évalués avec les caractéristiques AE, SVM RBF obtient le meilleur Macro F1 (0.4304), ce qui indique une meilleure performance moyenne entre les sept classes selon cette métrique.

Cependant, Stacking présente la meilleure Balanced Accuracy (0.5301) et le meilleur Mel Recall (0.6614), ce qui montre son intérêt pour la reconnaissance des différentes classes et particulièrement de la classe Melanoma.

Les caractéristiques apprises automatiquement par l'Autoencoder permettent d'obtenir de meilleures performances que les caractéristiques classiques pour les cinq modèles en termes de Macro F1 et d'AUC-OVR.

Ces résultats constituent une deuxième baseline qui permettra de comparer les caractéristiques classiques et les représentations apprises automatiquement.



## 6. Comparaison et observation des résultats

En comparant les deux représentations :

- **SVM-RBF avec AE** obtient le meilleur Accuracy (0.707349), le meilleur Macro-F1 parmi les modèles présentés (0.430439) et le meilleur AUC-OVR (0.905731).
- **Stacking avec AE** obtient la meilleure Balanced Accuracy (0.530142) et le meilleur Mel Recall (0.661376).
- Les caractéristiques AE améliorent globalement les résultats de plusieurs modèles par rapport aux caractéristiques classiques.
- Le modèle `rf_bagging` présente des performances faibles en Balanced Accuracy et en Mel Recall dans les deux configurations, ce qui montre qu'il reconnaît difficilement certaines classes, notamment le mélanome.
- Les valeurs `NaN` indiquent qu'une métrique n'est pas disponible ou n'est pas calculée pour le modèle concerné.

Ces résultats correspondent aux valeurs fournies pour les expériences de validation. Ils ne doivent pas être présentés comme des résultats de l'ensemble Test.

Les résultats et les caractéristiques sont enregistrés dans le dossier `outputs/`.