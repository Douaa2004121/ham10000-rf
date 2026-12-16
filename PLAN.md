# Plan du projet HAM10000

## Problématique
Aide au diagnostic des lésions pigmentées : le mélanome est rare (~11 %) mais critique. Comment représenter et classer des images
dermoscopiques fortement déséquilibrées, visuellement proches, sans fuite de données entre images d'une même lésion ?

## Questions étudiées
1. Descripteurs classiques vs ResNet50 supervisé vs DINO auto-supervisé vs autoencodeur (linear probing).
2. Ensembles (bagging/OOB, boosting, stacking OOF) apportent-ils un gain sur les embeddings ?
3. Combien d'images étiquetées faut-il (courbe label-efficiency) ?
4. Robustesse aux perturbations (bruit, flou, JPEG, couleur).
5. CBIR : retrouve-t-on des lésions de la même classe ?
6. (Option) Fine-tuning vs linear probing.

## Planning 
  repo Git ; `data.py`, `eda.py`, `features_classic.py` ; en parallèle `embeddings.py` et `autoencoder.py` sur Kaggle GPU.
`classify.py` (val + CV + sanité), `label_efficiency.py`, `cbir.py`, `viz.py` ; lancer `finetune.py` en tâche de fond ; début du rapport (contexte, données, méthodes).
 `classify.py --test`, `robustness.py`, analyse d'erreurs (preds_*.csv, confusions mel/nv/bkl), résultats, limites, slides, répétition.

## Rôles 
1. Données/Git : split, EDA, README, historique de commits 
2. Baseline classique + SVM/RF  
3. Embeddings (ResNet, DINO) + autoencodeur + linear probing
4. Ensembles : RF/OOB, XGBoost, stacking OOF
5. CBIR + label-efficiency + robustesse (+ finetune)
6. Évaluation, analyse d'erreurs, rapport

## Plan du rapport (15-20 pages)
1. Contexte médical et problème, pourquoi c'est difficile
2. Données (HAM10000), déséquilibre, split groupé par lésion, licence
3. État de l'art bref (descripteurs, CNN/ViT, SSL/DINO, ensembles, CBIR)
4. Méthodologie : baseline, représentations, ensembles, métriques, protocole anti-fuite
5. Résultats : tableaux val/CV/test avec IC, matrices de confusion, PCA/t-SNE, label-efficiency, robustesse, CBIR
6. Analyse d'erreurs : mel confondu avec nv/bkl, exemples, classes rares
7. Limites : biais du dataset (peu de diversité de peau, centres), pas d'usage clinique, petits effectifs de test
8. Conclusion, rôles, bibliographie

## Soutenance (15 min)
Problème et enjeux (2) → données et protocole anti-fuite (2) → représentations (3) → ensembles (2) → label-efficiency/robustesse/CBIR (4) → démo CBIR (1) → limites (1)

