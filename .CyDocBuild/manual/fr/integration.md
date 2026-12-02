---
id: integration
title: Intégration et types publics
description: Charger des assets, choisir un mode et respecter possession et concurrence.
section: Manuel
parent: overview
order: 4
sourceRevision: 1
---

## Charger et conserver un asset {#load}

```cpp
#include <cynm/core/container.hpp>
#include <stdexcept>
#include <utility>

auto result = cynm::load("paint.cynm");
if (!result) throw std::runtime_error(result.status().message);
auto asset = std::move(result.value());
cynm::CpuNeuralMaterial material(asset);
```

MaterialAsset possède le réseau CyNNL, le mode, le profil, les valeurs PBR de repli, l’enveloppe énergétique, samplingGuide et le rapport de qualité. CpuNeuralMaterial emprunte cet asset, qui doit vivre plus longtemps que lui. Contrôlez Result et Status avant d’accéder aux valeurs ou de consommer les fichiers produits.

L’inférence CPU utilise la mémoire temporaire mutable de CyNNL, même via les API exposées comme const. Donnez une instance réseau/asset séparée à chaque worker de rendu ou sérialisez l’inférence. Plusieurs wrappers sur un même asset ne créent pas de mémoires temporaires indépendantes.

## Coordonnées et stockage {#coordinates}

SurfaceSample contient UV, LoD, la direction entrante wi et la direction sortante wo. Les directions sont finies, normalisées et en espace tangent, avec z positif au-dessus de la surface. Les UV sont périodiques dans [0,1) ; le LoD est borné à [0,3]. makeFeatures renvoie un tableau pouvant contenir neuf flottants ; utilisez inputDimension(mode) valeurs par échantillon compacté.

PbrParameters stocke l’albédo RGB, la normale tangente XY, la rugosité anisotrope XY, metallic, clearcoat, la rugosité du vernis, le sheen RGB et sa rugosité. packParameters produit quatorze flottants ; la normale XY est remappée dans [0,1]. unpackParameters décode et borne les plages physiques. L’évaluateur intégré utilise la normale macroscopique. Un hôte appliquant les normales de sortie doit gérer lui-même normalisation et correction des normales d’ombrage.

## Choisir l’évaluation {#evaluation}

- [Raster](doc:raster) : prédire les paramètres une fois, puis évaluer le modèle analytique par lumière.
- [Path tracing](doc:path) : évaluer la BRDF réciproque apprise pour une paire de directions échantillonnée.
- [Vulkan](doc:vulkan) : compacter les mêmes caractéristiques et enregistrer des lots de matériaux.
- [Slang inline](doc:shaders) : lier les vues actives du réseau dans un shader hôte.

Construisez CpuNeuralMaterial(asset, true) pour le repli analytique sans inférence neuronale. L’argument de précision optionnel choisit FP32, FP16 émulé ou INT8 émulé sur CPU ; l’émulation n’est pas un backend d’exécution GPU.
