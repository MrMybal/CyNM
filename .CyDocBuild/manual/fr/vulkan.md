---
id: vulkan
title: Évaluation Vulkan par lots
description: Emprunter un contexte, compacter les entrées et enregistrer des lots directs ou indirects.
section: Manuel
parent: integration
order: 7
sourceRevision: 2
---

## Créer avec un contexte emprunté {#create}

```cpp
#include <cynm/vk/material.hpp>
auto result = cynm::VkNeuralMaterial::create(
    ctx, asset, queue, commandPool, capacity,
    cynnl::ExecutionBackend::Auto);
```

ctx est un cynnl::vk::VkContext existant. Depuis CyNNL 0.3, c’est un handle partagé que le matériau copie, mais CyNM ne possède ni ne détruit le VkDevice du moteur : attendez la fin des commandes soumises avant de détruire les ressources du matériau. Créez le périphérique avec les extensions et la chaîne de features renvoyées par cynnl::vk::queryDeviceRequirements, et passez cette chaîne à ExternalVkContext::enabledFeatureChain pour que CyNNL ne retienne que les backends dont les features sont réellement activées. L’hôte de CLI et de tests fait exactement cela pour son propre périphérique autonome.

Auto suit le choix de backend compatible de CyNNL. Les demandes explicites FP16, DP4a, CoopMat et CoopVec dépendent des fonctionnalités activées et de la forme du réseau. Consultez network().activeInferBackend() au lieu de déduire le backend choisi à partir de la demande.

## Contrats des buffers {#buffers}

Les entrées sont les flottants compactés de makeFeatures ou cynmFeatures, pas des structures SurfaceSample. Chaque échantillon contient six flottants en Mode 1 ou neuf en Mode 2. Les sorties contiennent quatorze flottants de paramètres compactés ou trois flottants de BRDF décodée. Respectez offsets, plages et alignements de stockage des BufferSlices.

Sur tous les backends, recordEvalParametric et recordEvalBrdf enregistrent l’inférence par lots de CyNNL (VkNetwork::recordInfer, ou recordInferIndirect) dans un buffer interne d’au plus 2^21 échantillons, puis une passe de décodage CyNM par bloc. Un noyau fusionné unique construit sur les évaluateurs inline par thread de CyNNL s’est révélé 1,1× à 9× plus lent sur RTX 3090 : il n’est donc pas utilisé. L’évaluation inline reste disponible pour les shaders hôtes (voir [Slang inline](doc:shaders)). Chaque lot évalue un seul matériau ; l’hôte trie sa file de visibilité ou wavefront. Les grandes charges sont découpées en blocs alignés selon la limite de plage de stockage, et les grands dispatchs sont repliés selon la limite de groupes. L’argument de création maxDispatchSamples peut aussi plafonner chaque bloc.

Chaque appel commence par une barrière sur les écritures précédentes et se termine par une barrière compute vers compute. Ajoutez votre propre barrière avant un consommateur graphique ou une relecture par l’hôte.

## Compteurs indirects et durée de vie {#indirect}

recordEvalBrdfIndirect reçoit un BufferSlice contenant un compteur uint32, à n’importe quel offset multiple de 4 octets, et une capacité maximale. Les compteurs sont bornés à cette capacité ; un compteur nul ne modifie pas la sortie. Les compteurs par bloc sont calculés sur GPU. Les sorties au-delà du nombre réel restent intactes.

Les descripteurs sont poussés avec VK_KHR_push_descriptor : on peut enregistrer autant d’appels qu’on veut dans un command buffer ou en garder en vol. Sans cette extension, passez maxFramesInFlight à create et appelez beginFrame(slot) une fois par frame, après la fin de la frame qui utilisait ce slot ; avec maxFramesInFlight à 0, les sets sont recyclés implicitement, ce qui borne le travail en vol. L’usage pris en charge consiste à enregistrer séquentiellement sur une file correctement synchronisée.
