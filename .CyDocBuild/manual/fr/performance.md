---
id: performance
title: Mesurer et exporter des comparatifs
description: Interpréter les temps de matériaux et générer des sphères raster et path tracing.
section: Manuel
parent: overview
order: 10
sourceRevision: 3
---

## Mesurer l’évaluation des matériaux {#timings}

```sh
build/vk-release/cynm-bench --backend gpu --csv gpu.csv
build/cpu-release/cynm-bench --backend cpu --samples 4096 --csv cpu.csv
```

Le GPU utilise par défaut les nombres d’échantillons 1080p et 1440p, les trois profils, les deux modes et les backends détectés. Le transfert des entrées en mémoire vidéo se termine avant la mesure. Les requêtes entourent l’inférence par lots de CyNNL (recordInfer) et la passe de décodage de CyNM, découpage inclus. Création des pipelines, transferts et soumission CPU sont exclus. Les lignes contiennent médiane/min/max de sept mesures après deux passages de chauffe. Ce sont des coûts de matériaux, pas des temps de frame complets.

Les lignes CPU mesurent des lots ; FP16/INT8 y sont émulés. Les lignes neuronales CPU mesurent seulement Encodage+MLP et ne sont donc pas directement comparables aux lignes GPU avec décodage.

## Exemple sur RTX 3090 {#results}

Médianes CoopVec en millisecondes, buffers en mémoire vidéo :

| Mode / profil | 1080p | 1440p |
| --- | ---: | ---: |
| Paramétrique / Tiny | 1.584 | 2.904 |
| Paramétrique / Small | 2.053 | 4.116 |
| Paramétrique / Medium | 4.432 | 8.287 |
| BRDF / Tiny | 0.780 | 1.633 |
| BRDF / Small | 1.385 | 2.189 |
| BRDF / Medium | 3.096 | 5.633 |

Ces lignes ont été mesurées avec CyNNL 0.3 et ne l’ont pas encore été avec CyNNL 0.4. Avec CyNNL 0.3, chaque ligne est plus rapide qu’avec la 0.2 ou dans le bruit de mesure ; FP16 et DP4a gagnent le plus en Medium (2,5× à 3,7×). Un noyau fusionné construit sur les évaluateurs inline par thread de CyNNL s’est révélé 1,1× à 9× plus lent que ce chemin : VkNeuralMaterial n’en utilise donc pas.

Le GGX simple mesure environ 0,146 / 0,256 ms et le graphe procédural compact environ 0,146 / 0,256 ms. Ces références ne démontrent pas de gain de vitesse neuronal. Les débits des profils utilisent des réseaux non entraînés et n’établissent pas un compromis qualité/performance après entraînement. Les autres matériels doivent être mesurés séparément. Le dépôt contient toutes les lignes FP16/DP4a/CoopMat/CoopVec dans benchmarks/rtx3090.csv.

## Exporter des sphères {#render}

```sh
build/vk-release/cynm-bench --backend gpu --render-only --dump-images out/raster --spp 1024
build/vk-release/cynm-bench --backend gpu --render-only --dump-images out/path --renderer path --spp 256
```

Les sorties sont ref_heavy.ppm, cynm_mode1_parametric.ppm, cynm_mode2_brdf.ppm et fallback_ggx.ppm, ainsi que les deux assets distillés. --size, --spp et --steps contrôlent taille d’image, échantillons d’environnement et effort de baking. --render-only saute les mesures. Les images GPU évaluent le réseau actif en Slang inline ; l’export CPU est aussi disponible.

La sphère utilise un ciel HDR procédural et trois lumières directionnelles. Le raster utilise une quadrature cosinus déterministe ; le chemin utilise l’estimateur de guide exact pour une réflexion sphère-environnement. L’affichage applique Reinhard puis une approximation gamma. Comparez le Mode 2 à sa référence BRDF ; les différences entre modes reflètent aussi leurs contrats distincts.
