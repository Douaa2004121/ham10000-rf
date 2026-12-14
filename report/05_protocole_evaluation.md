# 4.4 Protocole d'évaluation

## 4.4.1 Principe général

Toutes les expériences utilisent le même découpage (`splits.csv`, graine 42), stratifié par classe et groupé par `lesion_id`
(section 3.3). Le rôle de chaque ensemble est fixé à l'avance :

| Ensemble | Usage |
|---|---|
| train | entraînement des modèles (et de l'autoencodeur) |
| val | comparaison des modèles et des représentations, courbes de label-efficiency |
| train + val | validation croisée à 5 plis groupée par lésion |
| test | évaluation finale, **utilisée une seule fois** après figement de tous les choix |

Pour l'évaluation finale, les modèles sont ré-entraînés sur train + val puis évalués sur le test. Aucun choix (modèle,
hyperparamètre, représentation) n'est fait à partir du test. Toutes les graines sont fixées (42) et les résultats sont
enregistrés dans des fichiers CSV du dépôt.

## 4.4.2 Représentations et modèles comparés

**Représentations** : descripteurs classiques (couleur RGB/HSV, HOG, LBP, GLCM), ResNet50 pré-entraîné (supervisé sur ImageNet),
DINO ViT-S/16 (auto-supervisé) et latent de dimension 128 d'un autoencodeur convolutif entraîné sur le train uniquement.
Les encodeurs pré-entraînés sont gelés : leur qualité est mesurée par *linear probing* (classifieur linéaire sur les embeddings).

**Modèles** appliqués à chaque représentation :

| Modèle | Famille | Remarque |
|---|---|---|
| Régression logistique (linear probe) | référence | poids de classes équilibrés |
| SVM à noyau RBF | référence | poids de classes équilibrés |
| Random Forest (500 arbres) | bagging | erreur OOB, poids de classes équilibrés |
| XGBoost | boosting | poids d'échantillons équilibrés |
| Stacking | stacking | SVM, Random Forest et XGBoost + méta-modèle logistique, prédictions out-of-fold |

Les entrées sont standardisées ; une ACP à 128 composantes précède le SVM, le Random Forest et XGBoost lorsque la dimension
dépasse 128 (pour réduire les temps de calcul). Le déséquilibre est traité par des poids de classes ou d'échantillons.

## 4.4.3 Métriques

L'exactitude (accuracy) seule est trompeuse : un modèle qui prédit toujours « nævus » obtiendrait environ 67 %. Nous reportons :

- **macro-F1** : moyenne des F1 par classe, chaque classe pesant autant (métrique principale) ;
- **balanced accuracy** : moyenne des rappels par classe ;
- **rappel du mélanome** : proportion de mélanomes détectés, classe la plus critique cliniquement ;
- **AUC un-contre-tous macro-moyennée**, à partir des probabilités ;
- **intervalle de confiance à 95 %** du macro-F1 sur le test, par bootstrap (1 000 rééchantillonnages), car les classes rares ne
  comptent que quelques dizaines d'images de test ;
- **matrices de confusion** et rapports par classe.

## 4.4.4 Protocole anti-fuite et contrôles de validité

- **Découpage par lésion** : aucune lésion n'apparaît dans deux ensembles (vérifié par le script).
- **Validation croisée groupée** : `StratifiedGroupKFold` à 5 plis sur train + val, avec `lesion_id` comme groupe.
- **Stacking groupé** : les prédictions out-of-fold qui entraînent le méta-modèle sont aussi produites avec des plis groupés
  par lésion. Le stacking n'est pas évalué en validation croisée (coût de calcul) mais sur la validation et le test.
- **Test de sanité** : on entraîne le modèle avec des étiquettes mélangées ; la balanced accuracy doit tomber vers 1/7 ≈ 0,14.
  Un score élevé révélerait une fuite de données.
- **Limite de l'OOB** : l'erreur out-of-bag du Random Forest est optimiste, car le bootstrap ne tient pas compte des lésions
  (des images d'une même lésion peuvent être dans l'arbre et dans son échantillon OOB). Nous la comparons à la validation.

## 4.4.5 Analyses complémentaires

- **Label-efficiency** : régression logistique entraînée avec 1, 2, 5, 10, 25, 50 et 80 images par classe (plafonné par la classe
  la plus rare), 5 tirages, macro-F1 sur la validation.
- **Robustesse** : le linear probe de chaque représentation est évalué sur le test dégradé (bruit gaussien, flou, luminosité,
  contraste, saturation, compression JPEG) à plusieurs niveaux.
- **CBIR** : requêtes = images de test, galerie = images d'entraînement, distance cosinus sur les représentations
  standardisées ; Precision@1/5/10 et mAP, y compris moyennées par classe pour ne pas être dominées par la classe nv.
- **Analyse d'erreurs** : confusions entre classes, exemples d'images mal classées, comportement sur les classes rares.
