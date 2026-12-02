# CyNM 0.1.0

Distribution des sources. Compilez la bibliothèque et les outils en ligne de commande depuis le dépôt. Aucun statut stable/alpha/bêta ni aucune release applicative précompilée n’a été établi.

## Contenu

- Évaluation et distillation CPU ; inférence Vulkan et entraînement FP16 optionnels via CyNNL v0.2.
- Modes NeuralParametric et NeuralBrdf réciproque, trois profils, quatre références procédurales originales et repli analytique GGX.
- Sérialisation `.cynm` v1, échantillonnage cosinus/GGX exact, Slang inline et enregistrement direct/indirect par lots.
- Rendus comparatifs de sphères, benchmarks par timestamps et manuel anglais/français généré avec **CyDoc 0.2.0**.

## Limites de représentation et de plateformes

Le Mode 2 module une enveloppe analytique fixe et ne représente pas de BRDF arbitraires hors de cette enveloppe. Son estimateur de chemins est non biaisé pour sa BRDF représentée ; l’erreur d’approximation face à une source demeure. Les paramètres du Mode 1, dépendants de la vue, ne promettent pas la réciprocité. Les normales tangentes sont fournies pour l’intégration hôte ; l’évaluateur PBR intégré utilise la normale macroscopique.

Les références possèdent des contrats paramétriques et de BRDF réciproque distincts. Leurs graphes compacts ne démontrent pas d’avantage de vitesse neuronal. Le renderer d’exemple trace une sphère convexe vers un environnement HDR procédural, et non une scène générale à plusieurs objets. Aucun importeur général de graphes de matériaux ni chargeur de fichier HDR n’est fourni.

Medium utilise 3×64, car CyNNL v0.2 ne prend pas en charge la largeur 48. L’entraînement GPU utilise FP16. L’inférence CPU partage la mémoire temporaire du réseau : utilisez une instance par worker ou sérialisez les appels. Les ressources Vulkan et leur contexte doivent vivre jusqu’à la fin des commandes soumises.

Le développement local a couvert Windows x64 et une RTX 3090. Linux, ARM64, AMD et Lavapipe demandent une validation sur cible ; la configuration de CI ne garantit pas la compatibilité. Les fichiers visent des pipelines d’assets de confiance ; CRC32 détecte la corruption, sans authentifier les données.

## Problèmes et dépendances

Signalez les problèmes reproductibles dans le [suivi des problèmes](https://github.com/MrMybal/CyNM/issues). Aucune liste de correctifs par ticket n’est publiée. Consultez le manuel pour le dépannage et le README pour le périmètre des dépendances et licences. La version de CyDoc est indépendante de celle de CyNM.
