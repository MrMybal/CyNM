---
id: baking
title: Distiller un matériau de référence
description: Choisir mode, profil, backend et réglages de qualité pour un asset .cynm.
section: Manuel
parent: overview
order: 2
sourceRevision: 3
---

## Choisir une recette {#options}

```sh
build/cpu-release/cynm-bake --backend cpu --all --mode parametric --profile small --qat --steps 500 --batch 128 --output materials
```

--all traite --output comme un dossier et crée quatre assets nommés. Sinon, --reference sélectionne car-paint, velvet, brushed-metal ou woven-cloth. --mode accepte parametric ou brdf. --profile accepte tiny (2×16), small (2×32) ou medium (3×64). CyNNL v0.2 ne prend pas en charge la largeur 48.

--backend cpu utilise toujours le CPU. auto utilise un entraîneur GPU fourni lorsqu’il est disponible et le CPU sinon. Une demande gpu explicite indisponible échoue. L’entraînement GPU utilise CyNNL FP16. --steps, --batch, --seed et --validation-samples règlent l’entraînement et l’échantillonnage indépendant de qualité ; --qat active l’entraînement conscient de la quantification.

## Comprendre le résultat {#quality}

Le Mode 1 entraîne avec L2 sur les paramètres PBR bornés. Le Mode 2 utilise RelativeL2 sur la BRDF divisée par son enveloppe conservatrice connue. Adam met à jour la grille et le réseau ; l’EMA fournit les poids d’inférence. Le baker ajuste séparément une proposition cosinus/GGX pour réduire la variance et calcule une moyenne de repli analytique stable.

Le PSNR du Mode 1 mesure l’erreur de paramètres avec un pic unitaire. Celui du Mode 2 mesure l’erreur de la modulation dans [0,1] (la BRDF divisée par son enveloppe fixe), lui aussi avec un pic unitaire : les valeurs brutes de la BRDF ont des queues spéculaires lourdes, si bien que ni leur erreur quadratique ni leur pic observé ne sont stables selon le nombre d’échantillons de validation. L’erreur quadratique relative reste calculée sur la BRDF. Ne comparez pas les PSNR entre modes, ni avec les rapports de CyNM 0.1.0. L’erreur quadratique relative utilise un epsilon de stabilisation. L’erreur de réciprocité et l’albédo directionnel décrivent des configurations échantillonnées ; la borne énergétique structurelle du Mode 2 provient de la représentation, pas d’un rapport fini.

## Appeler le baker C++ {#api}

```cpp
#include <cynm/bake/bake.hpp>

cynm::BakeOptions options;
options.backend = cynm::BakeBackend::Cpu;
options.mode = cynm::MaterialMode::NeuralBrdf;
options.profile = cynm::Profile::Small;
auto result = cynm::distill(
    cynm::ReferenceMaterial(cynm::ReferenceKind::CarPaint), options);
if (result) {
    auto status = cynm::save(result.value(), "paint.cynm");
    // save écrit paint.cynm.tmp puis le renomme : un échec ne laisse jamais de fichier tronqué.
}
```

Pour entraîner sur GPU, incluez cynm/bake/gpu.hpp, construisez GpuTraining(ctx, queue), choisissez le backend Gpu et passez son adresse comme troisième argument de distill. Le contexte et la file appartiennent à l’application et doivent vivre plus longtemps que l’entraîneur. Le baking est un chemin hors ligne : l’entraîneur soumet lui-même sur cette file et attend son propre travail, et déplace les poids avec les formes record de CyNNL (recordUploadFromCpu, recordDownloadToCpu, recordTrainStateReadback) depuis un buffer de staging qui lui appartient. Les références du CLI sont intégrées ; aucun importeur général de graphes de matériaux externes n’est fourni.
