# 3. Données

## 3.1 Description du jeu de données
Nous utilisons HAM10000 (Human Against Machine with 10000 training images), une collection de 10 015 images
dermoscopiques de lésions cutanées pigmentées, répartie en 7 classes (Tschandl, Rosendahl et Kittler, Scientific Data, 2018).
Licence CC BY-NC 4.0 (usage académique autorisé). Les métadonnées indiquent pour chaque image la classe (`dx`), l'identifiant
de la lésion (`lesion_id`), l'âge, le sexe et la localisation.

| Classe | Signification | Images | Part |
|---|---|---|---|
| nv | nævus mélanocytaire | 6 705 | 66,9 % |
| mel | mélanome | 1 113 | 11,1 % |
| bkl | kératose bénigne | 1 099 | 11,0 % |
| bcc | carcinome basocellulaire | 514 | 5,1 % |
| akiec | kératose actinique / maladie de Bowen | 327 | 3,3 % |
| vasc | lésion vasculaire | 142 | 1,4 % |
| df | dermatofibrome | 115 | 1,1 % |

## 3.2 Difficultés
- **Fort déséquilibre** : la classe nv représente environ 67 % des images, alors que df et vasc en représentent environ 1 % chacune.
- **Ressemblance visuelle** entre certaines classes (par exemple mélanome, nævus et kératose bénigne).
- **Plusieurs images par lésion** : les 10 015 images correspondent à 7 470 lésions, dont 1 956 ont plusieurs images.
  Un split au niveau des images ferait donc fuiter des lésions entre train et test.

## 3.3 Protocole de découpage
Le découpage est réalisé une seule fois (script `data.py`, graine 42), de façon **stratifiée par classe et groupée par `lesion_id`**
(`StratifiedGroupKFold`, 20 plis : 14 pour le train, 3 pour la validation, 3 pour le test). Le script vérifie qu'aucune lésion
n'apparaît dans deux ensembles. Le résultat est enregistré dans `splits.csv` et partagé par toutes les expériences.

| Ensemble | akiec | bcc | bkl | df | mel | nv | vasc | Total | Part |
|---|---|---|---|---|---|---|---|---|---|
| train | 223 | 338 | 772 | 80 | 737 | 4 728 | 106 | 6 984 | 69,7 % |
| val | 68 | 105 | 142 | 13 | 189 | 999 | 8 | 1 524 | 15,2 % |
| test | 36 | 71 | 185 | 22 | 187 | 978 | 28 | 1 507 | 15,0 % |

## 3.4 Limites liées aux données
Le découpage par lésion répartit inégalement les classes rares : la validation ne contient que 13 images df et 8 images vasc.
Les scores de ces classes en validation sont donc très bruités ; nous nous appuyons sur la validation croisée groupée par lésion
pour comparer les modèles et nous donnons des intervalles de confiance sur le test.
