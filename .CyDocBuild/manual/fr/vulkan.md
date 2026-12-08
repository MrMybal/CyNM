---
id: vulkan
title: Évaluation Vulkan par lots
description: Emprunter le contexte du moteur, enregistrer l’envoi des poids et des lots directs ou indirects.
section: Manuel
parent: integration
order: 7
sourceRevision: 3
---

## Créer avec le contexte du moteur {#create}

```cpp
#include <cynm/vk/material.hpp>
auto material = cynm::VkNeuralMaterial::create(ctx, asset, {
    .maxSamples = capacity,
    .backend = cynnl::ExecutionBackend::Auto,
    .deviceAddresses = true}); // évaluation inline par adresses
uint64_t bytes = material.value().uploadStagingBytes();
// staging : une plage visible de l’hôte, dans l’anneau d’envoi du moteur, d’au moins `bytes` octets
material.value().recordUpload(cmd, asset, {stagingSlice, stagingMapped});
```

ctx est le cynnl::vk::VkContext du moteur, celui que partagent tous les objets CyNNL et CyNM ; CyNM ne crée jamais de contexte, de périphérique, de file ni de pool de commandes. create construit les buffers et les pipelines et n’enregistre rien. recordUpload copie aussitôt les poids de l’asset dans la plage de staging et enregistre leur envoi dans le command buffer du moteur ; enregistrez-le avant la première évaluation (une évaluation enregistrée avant est refusée) et gardez la plage de staging en vie jusqu’à la fin de la soumission. Rien n’est soumis ni attendu : le matériau tient dans le command buffer d’une image. Les outils et les tests peuvent appeler createAndUpload(ctx, asset, queue, commandPool, desc), qui soumet une fois et attend ; jamais pendant une image.

Le réseau du matériau sert seulement à l’inférence (la forme figée permanente de CyNNL) : ses poids ne changent que par recordUpload, donc l’évaluation donne le même résultat d’une image à l’autre. Un nouveau recordUpload avec un asset de même mode et de même configuration remplace le matériau sur place.

Créez le périphérique avec les extensions et la chaîne de features renvoyées par cynnl::vk::queryDeviceRequirements, et passez cette chaîne à ExternalVkContext::enabledFeatureChain pour que CyNNL ne retienne que les backends dont les features sont réellement activées. Les allocationCallbacks, le pipelineCache et la shaderSource du contexte sont suivis (voir [Programmes de shader](doc:shaders#programs)) ; disableCooperativeVector et disableCooperativeMatrix forcent le chemin commun. Le VkDevice du contexte doit survivre au matériau et à ses commandes soumises.

Auto suit la sélection de backend compatible de CyNNL. Les demandes explicites FP16, DP4a, CoopMat et CoopVec dépendent des features activées et de la forme du réseau. Consultez network().activeInferBackend() (cynnl::executionBackendName en donne le nom pour les journaux) plutôt que de déduire le backend retenu de la demande. allocatedDeviceMemoryBytes() donne la mémoire de périphérique du matériau.

## Contrats des buffers {#buffers}

Les entrées sont des features flottantes compactées par makeFeatures ou cynmFeatures, pas des structures SurfaceSample. Chaque échantillon compte six flottants en Mode 1 ou neuf en Mode 2. Les sorties contiennent quatorze paramètres compactés ou trois flottants de BRDF décodée. Respectez les offsets et les plages des BufferSlice ainsi que l’alignement des storage buffers.

Sur tous les backends, recordEvalParametric et recordEvalBrdf enregistrent l’inférence par lots de CyNNL (VkNetwork::recordInfer, ou recordInferIndirect) dans un buffer interne d’au plus 2^21 échantillons, puis une passe de décodage CyNM par tranche. Un noyau fusionné unique construit sur les évaluateurs inline par thread de CyNNL s’est révélé 1,1× à 9× plus lent sur une RTX 3090 : il n’est donc pas utilisé ; l’évaluation inline reste disponible pour les shaders hôtes (voir [Slang inline](doc:shaders)). Un seul matériau est évalué par lot ; l’hôte trie sa file de visibilité ou de wavefront. Les gros travaux sont découpés en tranches alignées dans la limite de plage des storage buffers, et les gros dispatches sont repliés dans la limite du nombre de groupes. VkNeuralMaterialDesc::maxDispatchSamples peut plafonner la taille des tranches.

Chaque appel commence par une barrière sur les écritures précédentes et se termine par une barrière compute vers compute. Ajoutez votre propre barrière avant un consommateur graphique ou hôte des sorties.

## Comptes indirects et durée de vie {#indirect}

recordEvalBrdfIndirect prend un BufferSlice contenant un compte uint32, à n’importe quel offset multiple de 4, et une capacité maximale d’échantillons. Les comptes sont bornés par la capacité ; un compte nul laisse la sortie intacte. Les comptes par tranche sont calculés sur le GPU. La sortie au-delà du compte réel reste intacte.

Les descripteurs sont poussés avec VK_KHR_push_descriptor : on peut donc enregistrer autant d’appels qu’on veut dans un command buffer ou les garder en vol. Sans cette extension, définissez VkNeuralMaterialDesc::maxFramesInFlight et appelez beginFrame(slot) une fois par image, après la fin de l’image qui a utilisé ce slot en dernier ; avec maxFramesInFlight à 0, les sets sont recyclés implicitement, ce qui borne le travail en vol. Le contrat d’usage pris en charge est un enregistrement en série sur une file correctement synchronisée.
