# CyNM 0.2.0

Distribution des sources. Compilez la bibliothèque et les outils en ligne de commande depuis le dépôt. Aucun statut stable/alpha/bêta ni aucune release applicative précompilée n’a été établi.

## Contenu

- Évaluation et distillation CPU ; inférence Vulkan et entraînement FP16 optionnels via CyNNL 0.3.
- Modes NeuralParametric et NeuralBrdf réciproque, trois profils, quatre références procédurales originales et repli analytique GGX.
- Sérialisation `.cynm` v1, échantillonnage cosinus/GGX exact, Slang inline et enregistrement direct/indirect par lots.
- Rendus comparatifs de sphères, benchmarks par timestamps et manuel anglais/français généré avec **CyDoc 0.2.0**.

## Changements depuis la 0.1.0

- CyNNL 0.3 : le périphérique est créé à partir de `queryDeviceRequirements`, les kernels CyNM utilisent `ComputeKernel` et `cynnl_add_slang_shader`, le Slang inline suit `InlineEvalDescBuffer` et `inlineInferBindings`, et les compteurs indirects acceptent tout offset multiple de 4.
- `VkNeuralMaterial` exécute les kernels par lots de CyNNL puis une passe de décodage sur tous les backends (aussi rapide que la 0.1.0 ou plus sur tous les profils, jusqu’à 3,7×) ; `beginFrame` et `maxFramesInFlight` couvrent les hôtes sans push descriptors.
- Le baking GPU enregistre plusieurs pas par soumission et relit les pertes sans bloquer ; `skippedSteps()` indique les pas sautés par l’optimiseur.
- `cynmEvalInlineCoopVec<HidN>` évalue une seule largeur à vecteurs coopératifs dans les shaders hôtes. CMake 3.23 est requis ; `CYNM_FIND_CYNNL` consomme un CyNNL installé, et `CYNM_INSTALL` fournit alors `find_package(CyNM)`.
- Corrections : le poids diffus PBR est borné à zéro (la BRDF pouvait devenir négative avec metallic, clearcoat et sheen à 1) ; le PSNR du Mode 2 mesure la modulation avec un pic unitaire et ne dépend plus du nombre d’échantillons de validation ; `save` écrit un fichier temporaire puis le renomme ; `CpuNeuralMaterial` refuse les assets temporaires ; `--seed` accepte des valeurs 64 bits.
- L’entraînement et la validation retirent les échantillons du guide qui passent sous la surface. Bibliothèques statiques, macros Windows privées, CRC32 par table, tests de parité C++/Slang des helpers analytiques, builds AddressSanitizer/UBSan et libFuzzer, actions de CI épinglées par SHA.

## Limites de représentation et de plateformes

Le Mode 2 module une enveloppe analytique fixe et ne représente pas de BRDF arbitraires hors de cette enveloppe. Son estimateur de chemins est non biaisé pour sa BRDF représentée ; l’erreur d’approximation face à une source demeure. Les paramètres du Mode 1, dépendants de la vue, ne promettent pas la réciprocité. Les normales tangentes sont fournies pour l’intégration hôte ; l’évaluateur PBR intégré utilise la normale macroscopique.

Les références possèdent des contrats paramétriques et de BRDF réciproque distincts. Leurs graphes compacts ne démontrent pas d’avantage de vitesse neuronal. Le renderer d’exemple trace une sphère convexe vers un environnement HDR procédural, et non une scène générale à plusieurs objets. Aucun importeur général de graphes de matériaux ni chargeur de fichier HDR n’est fourni.

Medium garde 3×64 pour que les assets existants restent valides. L’entraînement GPU utilise FP16. L’inférence CPU est réentrante depuis CyNNL 0.3 et alloue sa mémoire temporaire à chaque appel. Les ressources Vulkan et leur contexte doivent vivre jusqu’à la fin des commandes soumises.

Le développement local a couvert Windows x64 et une RTX 3090. Linux, ARM64, AMD et Lavapipe demandent une validation sur cible ; la configuration de CI ne garantit pas la compatibilité. Les fichiers visent des pipelines d’assets de confiance ; CRC32 détecte la corruption, sans authentifier les données.

## Problèmes et dépendances

Signalez les problèmes reproductibles dans le [suivi des problèmes](https://github.com/MrMybal/CyNM/issues). Aucune liste de correctifs par ticket n’est publiée. Consultez le manuel pour le dépannage et le README pour le périmètre des dépendances et licences. La version de CyDoc est indépendante de celle de CyNM.
