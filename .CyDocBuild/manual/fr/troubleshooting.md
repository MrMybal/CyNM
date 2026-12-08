---
id: troubleshooting
title: Dépannage
description: Résoudre les dépendances manquantes, assets invalides et ombrages inattendus ou biaisés.
section: Manuel
parent: overview
order: 11
sourceRevision: 3
---

## CMake ne trouve pas CyNNL {#dependency}

Définissez CYNNL_DIR vers un checkout CyNNL 0.4 (il doit contenir include/cynnl/vk/shader_source.hpp), ou configurez avec -DCYNM_FIND_CYNNL=ON et un CMAKE_PREFIX_PATH vers un CyNNL 0.4 installé. La valeur par défaut attend un dossier voisin. Ne copiez pas les sources CyNNL dans CyNM. Pour le CPU seul, définissez explicitement CYNM_ENABLE_VULKAN=OFF.

## Backend GPU indisponible {#gpu}

Contrôlez Vulkan 1.3, les fonctionnalités activées et le backend actif. Une demande de baking gpu explicite échoue dans une compilation CPU seule. Choisissez cpu ou recompilez avec Vulkan. CYNM_VK_DEVICE est sensible à la casse. La recherche de Slang intervient à la compilation ; CYNNL_SLANGC_PATH choisit le compilateur. Une compilation sans SPIR-V intégré échoue à la création du matériau avec un message qui nomme le fichier .spv manquant : fournissez-le par ExternalVkContext::shaderSource. Une évaluation enregistrée avant recordUpload est refusée. inlineAddresses() échoue si le matériau n’a pas été créé avec VkNeuralMaterialDesc::deviceAddresses.

## Matériau invalide ou corrompu {#asset}

Lisez Result.status().message avant d’accéder à une valeur. Vérifiez que le fichier est un .cynm pris en charge et que sa copie est terminée. Régénérez-le depuis sa source de confiance si les contrôles CRC échouent. Un changement d’extension ne convertit pas un asset.

## Luminosité inattendue ou biais {#sampling}

Normalisez les directions tangentes et utilisez le bon hémisphère. Évaluez la BRDF pour la direction échantillonnée, divisez par la PDF complète du mélange et conservez les événements sous la surface à contribution nulle. Ne les rejetez pas pour rééchantillonner. Utilisez samplingGuide pour la proposition et guide pour le décodage BRDF. Le RGB brut du réseau est une modulation, pas la réflectance finale.

## Scintillement, bruit ou couleurs différentes entre modes {#appearance}

Contrôlez UV/LoD, capacité du réseau et qualité sur le jeu indépendant. Augmentez les échantillons du rendu pour réduire les artefacts de quadrature ou le bruit Monte Carlo. Les deux modes de référence ont des contrats distincts ; le Mode 1 n’est pas censé reproduire exactement la référence réciproque du Mode 2. Séparez les assets CPU par worker et attendez les fences GPU avant de recycler les descripteurs ou de détruire les ressources.
