---
id: shaders
title: Modules Slang inline publics
description: Évaluer le réseau actif sans copie des poids ni buffer intermédiaire d’encodage.
section: Manuel
parent: integration
order: 8
sourceRevision: 2
---

## Importer les modules {#imports}

Ajoutez shaders/public de CyNM et shaders/public de CyNNL aux chemins de recherche de slangc. Utilisez import cynm; pour les helpers analytiques et les évaluateurs inline FP16 et DP4a de CyNNL, qu’il réexporte. L’import optionnel import cynm_coopvec; ajoute l’évaluateur à vecteurs coopératifs de CyNNL et cynmEvalInlineCoopVec<HidN>, la même évaluation pour une seule largeur cachée (16 sorties au plus). Préférez-le à cynnlEvalInlineCoopVec, qui instancie toutes les largeurs et formes de sortie et peut faire durer la création du pipeline plusieurs minutes. Avec CMake, cynnl_add_slang_shader ajoute lui-même le répertoire de CyNNL ; passez celui de CyNM avec INCLUDE_DIRS.

```hlsl
import cynm;

float features[CYNNL_MAX_HIDDEN];
cynmFeatures(mode, uv, lod, wiTangent, woTangent, features);
```

## Lier les vues actives {#buffers}

CyNM suit le contrat d’évaluation inline de CyNNL. VkNeuralMaterial.inlineDesc() renvoie un CynnlInlineEvalDesc (dimensions, pas, paramètres d’activation, poids EMA), lié en StructuredBuffer<CynnlInlineEvalDesc>. inlineBindings().forPath(path) renvoie les buffers du réseau dans l’ordre où l’évaluateur les lit : cinq pour InlinePath::Fp16, sept pour Dp4a, six pour CoopVec. Liez chaque vue avec l’offset et la plage renvoyés. Leur durée de vie suit le matériau/réseau, pas un asset copié indépendant.

```hlsl
float raw[CYNNL_MAX_HIDDEN];
cynnlEvalInlineFp16(desc[0], 0, slices, levels, encodingFp16, layers, weightsFp16, features, raw);
CynmPbrParameters p = cynmDecodeParameters(raw);
```

cynnlEvalInlineFp16 combine encodage et MLP dans le shader hôte, avec l’arithmétique des kernels batch de CyNNL. Décodez les sorties avec cynmDecodeParameters ou cynmDecodeBrdf ; les sorties brutes du Mode 2 sont des modulations, pas la BRDF finale.

cynnlEvalInlineDp4a demande la capacité sm_6_4 et un périphérique DP4a ; cynnlEvalInlineCoopVec demande la capacité spvCooperativeVectorNV et VK_NV_cooperative_vector. cynnl::vk::queryInlineCompatibility indique les chemins qu’un réseau peut utiliser sur un périphérique. Ne liez pas les vues des vecteurs coopératifs ou INT8 sur du matériel incompatible.

L’évaluation inline convient au travail qui doit rester dans le shader hôte. Pour de grands lots, les recordEval* de VkNeuralMaterial (kernels par lots de CyNNL) sont plus rapides : voir [Performance](doc:performance).

## Helpers analytiques {#helpers}

Le module fournit aussi GGX D/G1, l’évaluation PBR, l’enveloppe énergétique, l’échantillonnage et la PDF exacts du guide, l’heuristique de puissance et les coordonnées de Rusinkiewicz. Passez des valeurs Guide assainies dans l’ordre diffuseWeight, specRoughness, coatWeight, coatRoughness. Pour l’échantillonnage utilisez samplingGuide ajusté ; pour le décodage BRDF utilisez le guide énergétique de l’asset.
