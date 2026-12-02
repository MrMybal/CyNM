---
id: vulkan
title: Évaluation Vulkan par lots
description: Emprunter un contexte, compacter les entrées et enregistrer des lots directs ou indirects.
section: Manuel
parent: integration
order: 7
sourceRevision: 1
---

## Créer avec un contexte emprunté {#create}

```cpp
#include <cynm/vk/material.hpp>
auto result = cynm::VkNeuralMaterial::create(
    ctx, asset, queue, commandPool, capacity,
    cynnl::ExecutionBackend::Auto);
```

ctx est un cynnl::vk::VkContext existant. CyNM ne possède ni ne détruit le VkDevice du moteur. Gardez le contexte vivant jusqu’à la destruction des objets associés et attendez la fin des commandes soumises avant de détruire les ressources du matériau. Les hôtes de CLI et de tests ne possèdent que leur propre périphérique autonome.

Auto suit le choix de backend compatible de CyNNL. Les demandes explicites FP16, DP4a, CoopMat et CoopVec dépendent des fonctionnalités activées et de la forme du réseau. Consultez network().activeInferBackend() et isCoopVecOptimalLayoutActive() au lieu de déduire le chemin choisi à partir de la demande.

## Contrats des buffers {#buffers}

Les entrées sont les flottants compactés de makeFeatures ou cynmFeatures, pas des structures SurfaceSample. Chaque échantillon contient six flottants en Mode 1 ou neuf en Mode 2. Les sorties contiennent quatorze flottants de paramètres compactés ou trois flottants de BRDF décodée. Respectez offsets, plages et alignements de stockage des BufferSlices.

recordEvalParametric et recordEvalBrdf enregistrent l’encodage+MLP fusionné CyNNL, puis le décodage du matériau. Chaque lot évalue un seul matériau ; l’hôte trie sa file de visibilité ou wavefront. La bibliothèque découpe les grandes charges en blocs alignés selon les limites de groupes et de plages de stockage. L’argument de création maxDispatchSamples peut aussi plafonner chaque bloc.

## Compteurs indirects et durée de vie {#indirect}

recordEvalBrdfIndirect reçoit un BufferSlice contenant un compteur uint32 et une capacité maximale. Les compteurs sont bornés à cette capacité ; un compteur nul ne modifie pas la sortie. Les compteurs par bloc sont ajustés sur GPU. Les sorties au-delà du nombre réel restent intactes.

Synchronisez les buffers d’entrées et de compteurs écrits de l’extérieur avant l’évaluation, puis les sorties pour leur consommateur suivant. Recyclez les descripteurs de décodage avec recycleDescriptors uniquement après les fences GPU correspondantes. CyNNL possède un anneau fini : ne dépassez pas 256 blocs d’inférence en vol par réseau. L’usage pris en charge consiste à enregistrer séquentiellement sur une file correctement synchronisée.
