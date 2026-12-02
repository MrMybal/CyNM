---
id: shaders
title: Modules Slang inline publics
description: Évaluer le réseau actif sans copie des poids ni buffer intermédiaire d’encodage.
section: Manuel
parent: integration
order: 8
sourceRevision: 1
---

## Importer les modules {#imports}

Ajoutez shaders/public de CyNM et shaders/public de CyNNL aux chemins de recherche de slangc. Utilisez import cynm; pour FP16 et les helpers analytiques. L’import optionnel import cynm_coopvec; expose un évaluateur à vecteurs coopératifs. Aucune implémentation CyNNL n’est dupliquée.

```hlsl
import cynm;

float features[CYNNL_MAX_HIDDEN];
cynmFeatures(mode, uv, lod, wiTangent, woTangent, features);
```

## Lier les vues actives {#buffers}

VkNeuralMaterial.inlineBuffers() renvoie les tranches d’encodage, niveaux de grille, valeurs FP16 d’encodage, descripteurs de couches, poids FP16/INT8 et échelles, ainsi que les vues de couches, poids et biais des vecteurs coopératifs. Liez chaque vue avec l’offset et la plage renvoyés. Leur durée de vie suit le matériau/réseau, pas un asset copié indépendant.

cynmInferInlineFp16 reçoit le nombre de tranches, la dimension encodée rembourrée, le nombre de couches, les vues liées, les paramètres d’activation, les caractéristiques et le tableau de sortie. Il combine encodage et MLP dans le shader hôte. Décodez les sorties avec cynmDecodeParameters ou cynmDecodeBrdf ; les sorties brutes du Mode 2 sont des modulations, pas la BRDF finale.

cynmInferInlineCoopVec<16>, <32> ou <64> utilise les buffers actifs des vecteurs coopératifs et le véritable indicateur de disposition optimale du réseau. Activez les fonctionnalités de périphérique et la capacité Slang requises avant de compiler ou d’exécuter ce shader. Ne liez pas ces vues sur du matériel incompatible.

## Helpers analytiques {#helpers}

Le module fournit aussi GGX D/G1, l’évaluation PBR, l’enveloppe énergétique, l’échantillonnage et la PDF exacts du guide, l’heuristique de puissance et les coordonnées de Rusinkiewicz. Passez des valeurs Guide assainies dans l’ordre diffuseWeight, specRoughness, coatWeight, coatRoughness. Pour l’échantillonnage utilisez samplingGuide ajusté ; pour le décodage BRDF utilisez le guide énergétique de l’asset.
