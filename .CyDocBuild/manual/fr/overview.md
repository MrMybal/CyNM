---
id: overview
title: Présentation de CyNM
description: Choisir une représentation de matériau et commencer une intégration CPU ou Vulkan.
section: Manuel
order: 0
sourceRevision: 3
---

## Choisir un parcours {#getting-started}

CyNM 0.3.0 est une bibliothèque de matériaux C++20 fondée sur CyNNL 0.4 inchangé. Elle fournit l’évaluation de matériaux neuronaux, un baker C++ hors ligne et un runtime Slang/Vulkan 1.3 optionnel. Le moteur hôte possède son périphérique, son VkContext, sa boucle de lumières, sa scène et l’ordonnancement de ses chemins ; CyNM enregistre dans les command buffers de l’hôte et ne soumet jamais rien pendant une image.

- [Compiler et créer un premier matériau](doc:quickstart#first-material) sans SDK GPU.
- [Distiller une référence](doc:baking) et choisir un profil de réseau.
- [Intégrer le raster](doc:raster) lorsque plusieurs lumières réutilisent une prédiction.
- [Intégrer le path tracing](doc:path) avec une BRDF réciproque et une PDF de guide exacte.
- [Enregistrer des lots Vulkan](doc:vulkan) ou [évaluer en Slang inline](doc:shaders).

## Deux représentations {#modes}

| Mode | Entrées | Sorties | Usage visé |
| --- | --- | --- | --- |
| NeuralParametric | UV, direction sortante, LoD | Quatorze valeurs PBR bornées | Raster, visibility buffer, éclairage multiple |
| NeuralBrdf | UV, caractéristiques symétriques des directions, LoD | Modulation positive bornée d’une enveloppe BRDF | Path tracing wavefront |

Les deux contrats de référence procédurale décrivent des apparences apparentées, pas des BRDF identiques. Le Mode 1 ne promet pas la réciprocité. Le Mode 2 est réciproque par construction et conserve l’énergie grâce à son enveloppe analytique fixe ; cette enveloppe limite aussi son expressivité. Un estimateur non biaisé de la BRDF représentée n’élimine pas l’erreur de distillation.

```image
{"id":"comparison","src":"assets/comparison.png","alt":"Comparaison de sphères GPU : référence, Mode 1, Mode 2 et repli GGX ; raster en haut et path tracing en bas","controls":"minimal"}
```

## Lecture et redistribution {#navigation}

Ouvrez Documentation.html en conservant le dossier DocData complet à côté. Le lecteur fonctionne directement depuis les fichiers locaux. Utilisez l’arbre des pages, le sommaire de sections, la recherche Ctrl+K et le sélecteur de langue. L’anglais et le français partagent des identifiants de pages et de sections stables. CyDoc 0.2.0 fournit le lecteur ; sa version est indépendante de CyNM.

Consultez les [licences](doc:licensing), le [contexte des performances](doc:performance) et le [dépannage](doc:troubleshooting).
