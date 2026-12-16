# 5.x Robustesse aux perturbations d'image

## Protocole

Pour chaque représentation (descripteurs classiques, ResNet50, DINO ViT-S/16), nous prenons le *linear probe* (régression logistique)
entraîné sur train + val et nous l'évaluons sur les 1 507 images de test **dégradées**. Les features sont recalculées sur chaque
image dégradée. Six perturbations, à plusieurs niveaux : bruit gaussien (σ = 5, 15, 30), flou gaussien (rayon 1, 2, 4), luminosité
(×0,6 ; 0,8 ; 1,2 ; 1,4), contraste (×0,6 ; 0,8 ; 1,3), saturation (×0,5 ; 1,5) et compression JPEG (qualité 50 et 20).
La métrique est le macro-F1 sur le test. La ligne « aucune » est la référence sans dégradation.

L'autoencodeur n'est pas inclus dans cette analyse (le script n'extrait que les features classiques, ResNet50 et DINO).

## Résultats

Macro-F1 sur le test dégradé (une seule évaluation par cellule) :

| Perturbation | Niveau | Classiques | ResNet50 | DINO ViT-S/16 |
|---|---|---|---|---|
| aucune | — | 0,299 | 0,419 | 0,567 |
| bruit gaussien (σ) | 5 | 0,289 | 0,390 | 0,524 |
| bruit gaussien (σ) | 15 | 0,245 | 0,322 | 0,349 |
| bruit gaussien (σ) | 30 | 0,138 | 0,241 | 0,202 |
| flou gaussien (rayon) | 1 | 0,279 | 0,371 | 0,575 |
| flou gaussien (rayon) | 2 | 0,195 | 0,277 | 0,517 |
| flou gaussien (rayon) | 4 | 0,170 | 0,171 | 0,328 |
| luminosité (facteur) | 0,6 | 0,207 | 0,389 | 0,554 |
| luminosité (facteur) | 0,8 | 0,258 | 0,412 | 0,557 |
| luminosité (facteur) | 1,2 | 0,268 | 0,383 | 0,558 |
| luminosité (facteur) | 1,4 | 0,233 | 0,345 | 0,486 |
| contraste (facteur) | 0,6 | 0,252 | 0,389 | 0,526 |
| contraste (facteur) | 0,8 | 0,296 | 0,415 | 0,554 |
| contraste (facteur) | 1,3 | 0,298 | 0,391 | 0,569 |
| saturation (facteur) | 0,5 | 0,254 | 0,375 | 0,519 |
| saturation (facteur) | 1,5 | 0,285 | 0,394 | 0,528 |
| compression JPEG (qualité) | 20 | 0,256 | 0,153 | 0,280 |
| compression JPEG (qualité) | 50 | 0,280 | 0,194 | 0,378 |

![Robustesse aux perturbations](robustness.png)

*Figure : macro-F1 en fonction du niveau de chaque perturbation ; les pointillés indiquent le score sans dégradation.*

Perte maximale de macro-F1 par rapport à la référence, au niveau le plus défavorable de chaque perturbation :

| Perturbation | Classiques | ResNet50 | DINO ViT-S/16 |
|---|---|---|---|
| bruit gaussien (σ = 30) | −0,161 | −0,178 | −0,364 |
| flou (rayon 4) | −0,130 | −0,248 | −0,239 |
| JPEG (qualité 20) | −0,043 | −0,266 | −0,287 |
| luminosité (pire niveau) | −0,092 | −0,073 | −0,081 |
| contraste (pire niveau) | −0,047 | −0,029 | −0,041 |
| saturation (pire niveau) | −0,046 | −0,044 | −0,047 |

## Analyse

- **Sans dégradation**, DINO obtient le meilleur macro-F1 (0,567), devant ResNet50 (0,419) et les descripteurs classiques (0,299).
- **Luminosité, contraste et saturation** ont un effet limité : au pire niveau, la perte reste inférieure à 0,10 point de macro-F1
  pour les trois représentations.
- **Bruit fort, flou fort et compression JPEG** dégradent beaucoup les représentations apprises. À σ = 30, DINO tombe à 0,202 et
  ResNet50 à 0,241 ; à rayon de flou 4, DINO à 0,328 et ResNet50 à 0,171 ; à qualité JPEG 20, DINO à 0,280 et ResNet50 à 0,153.
- **DINO reste au-dessus des deux autres représentations dans presque toutes les conditions.** L'exception est le bruit
  fort (σ = 30), où ResNet50 (0,241) dépasse DINO (0,202).
- **Sous compression JPEG, ResNet50 passe sous la baseline classique** (0,194 contre 0,280 à qualité 50 ; 0,153 contre 0,256 à
  qualité 20). Les descripteurs classiques, au score de départ le plus faible, sont ceux qui conservent la plus grande part de leur
  performance sous JPEG (environ 85 % à qualité 20, contre environ 49 % pour DINO et 36 % pour ResNet50).
- **Exemples de lecture avec prudence** : certaines variations de quelques centièmes sont du même ordre que le bruit
  d'évaluation (par exemple DINO avec un flou de rayon 1 : 0,575 contre 0,567 sans dégradation). Aucun intervalle de confiance n'est
  calculé ici ; nous ne commentons que les écarts nets.

Hypothèse non testée : la forte sensibilité de ResNet50 à la compression pourrait venir des artefacts de blocs introduits par la
recompression. Nous n'avons pas mené d'expérience pour le vérifier.

## Limites de cette analyse

- Les images de test sont réduites à 300 × 225 pixels avant dégradation pour accélérer le calcul : les niveaux de flou et de
  JPEG s'appliquent à ces images réduites, pas aux images d'origine (600 × 450).
- Pour le bruit gaussien, la même graine est utilisée pour chaque image : le motif de bruit est identique d'une image à l'autre.
- Une seule exécution, sans intervalle de confiance ; seul le linear probe est évalué (pas les ensembles).
- La référence « aucune » est calculée sur les images réduites ; elle peut différer légèrement du macro-F1 du linear probe
  rapporté dans le tableau des résultats finaux.
- Les perturbations sont synthétiques ; elles ne remplacent pas une évaluation sur des images de centres ou d'appareils différents.
