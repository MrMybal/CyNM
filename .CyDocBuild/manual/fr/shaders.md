---
id: shaders
title: Modules Slang inline publics
description: Une interface inline pour les deux chemins, par buffers liés ou par adresses, et l’origine du SPIR-V.
section: Manuel
parent: integration
order: 8
sourceRevision: 3
---

## Importer les modules {#imports}

Ajoutez shaders/public de CyNM et shaders/public de CyNNL aux chemins d’inclusion de slangc. import cynm; donne les helpers analytiques, les fonctions de features et de décodage et l’interface inline sur le chemin FP16 (tout GPU Vulkan 1.3) ; il réexporte les modules de CyNNL. import cynm_coopvec; (capacité spvCooperativeVectorNV, VK_NV_cooperative_vector) ajoute des surcharges des mêmes fonctions, prioritaires, qui suivent le chemin des vecteurs coopératifs. Un shader hôte se compile donc deux fois sans changer son code, comme Cyveyl compile ses path tracers :

```hlsl
import cynm;
#if defined(CYVEYL_COOPVEC)
import cynm_coopvec;
#endif
```

Les surcharges CoopVec utilisent une seule forme CoopVec par largeur cachée d’un profil CyNM (16, 32 et 64 : trois en tout) au lieu des seize de l’évaluateur générique de CyNNL. La création d’un pipeline CoopVec reste lente avec les pilotes NVIDIA : un hôte dont tous les matériaux ont la même largeur ne compile que celle-ci en ajoutant -DCYNM_COOPVEC_HIDDEN_WIDTH=16, 32 ou 64 à slangc (le SPIR-V se réduit environ au tiers), et ne doit alors évaluer aucun matériau d’une autre largeur avec ce shader. Passez aussi un cache de pipelines (ExternalVkContext::pipelineCache). Avec CMake, cynnl_add_slang_shader ajoute lui-même le dossier de CyNNL ; passez celui de CyNM avec INCLUDE_DIRS.

## Repère et entrées {#frame}

Chaque direction est un vecteur unitaire dans le repère d’ombrage (tangent) : x est la tangente, y la bitangente, z la normale, et wi comme wo s’éloignent de la surface (wo vers l’observateur ou le sommet précédent du chemin). Un hôte dont les directions sont en coordonnées monde, comme les crochets de chemin de Cyveyl, les convertit avec son repère d’ombrage ; il fournit aussi l’uv du matériau (replié par frac) et un lod dans [0, 3] (empreinte du texel, 0 étant la pleine résolution). Le résultat est la valeur de BRDF f(wi, wo), sans le cosinus ; une direction sous la surface donne zéro sans évaluer le réseau.

```hlsl
float3 wiT = cynmToTangent(wiWorld, tangent, bitangent, normal);
float3 woT = cynmToTangent(woWorld, tangent, bitangent, normal);
```

## Évaluer un matériau {#evaluate}

Les mêmes appels compilent avec les deux modules. net est un CynnlInlineAddresses (adresses de périphérique) ou un CynnlInlineBuffers (buffers liés) :

```hlsl
float3 f = cynmEvalMaterialInline(desc, net, guide, mode, uv, lod, wiT, woT);
CynmPbrParameters p = cynmParametersInline(desc, net, uv, lod, woT); // Mode 1 seulement
cynmEvalInline(desc, net, features, raw);                             // le réseau seul
```

L’enregistrement de 256 octets CynmInlineMaterial (en C++ cynm::InlineMaterial, VkNeuralMaterial::inlineMaterial()) contient tout ce qu’il faut à un matériau : descripteur, adresses du réseau, guide de décodage et mode. Sa disposition est la même en bloc scalar et std430 : le moteur en garde une table et un crochet en lit un par adresse de périphérique (Cyveyl : Renderer::setPathHookData, MaterialBuilder::hostMaterial) :

```hlsl
CynmInlineMaterial m = materials[hostMaterialId];
float3 f = cynmEvalMaterialInline(m.desc, m.net, m.guide, m.mode, uv, lod, wiT, woT);
```

Les adresses demandent un matériau créé avec VkNeuralMaterialDesc::deviceAddresses et un périphérique avec bufferDeviceAddress et shaderInt64 (tous deux demandés par cynnl::vk::queryDeviceRequirements). Avec des buffers liés, inlineDesc() est le CynnlInlineEvalDesc et inlineBindings() les buffers du réseau dans l’ordre de InlineBinding ; remplissez un CynnlInlineBuffers avec eux. Le descripteur suit les poids EMA du réseau.

CoopVec s’exécute quand le réseau du matériau l’exécute (cynnl::vk::queryInlineCompatibility indique les chemins possibles pour un réseau) ; sur tout autre réseau, la variante CoopVec évalue le chemin FP16. Les deux lisent les mêmes poids, à la tolérance de parité CoopVec près.

L’évaluation inline convient au travail qui doit rester dans le shader hôte. Pour les gros lots, les recordEval* de VkNeuralMaterial (noyaux par lots de CyNNL) sont plus rapides : voir [Performances](doc:performance).

## Programmes de shader {#programs}

Les programmes compute propres à CyNM (cynm_material_decode et cynm_material_count) sont compilés en SPIR-V à la construction par slangc et listés dans src/vk/programs.inc, cynm::spirvPrograms() et docs/BuildManifest.md. Ils sont intégrés par défaut. Compilé avec CYNM_EMBED_SPIRV=OFF, cynm_vk n’en contient aucun et les lit dans ExternalVkContext::shaderSource, la même source que les programmes de CyNNL. cynm::SpirvLibrary garde les programmes de CyNM et passe tout autre nom à la source suivante :

```cpp
cynnl::vk::SpirvLibrary cynnlSpirv;
cynnlSpirv.loadDirectory("Shaders/CyNNL", true);
cynm::SpirvLibrary spirv(&cynnlSpirv);
spirv.loadDirectory("Shaders/CyNM", true);
ext.shaderSource = &spirv; // survit à tous les objets du contexte
```

Rien n’est compilé à l’exécution. Un programme manquant fait échouer VkNeuralMaterial::create avec Unsupported, en nommant le fichier.

## Helpers analytiques {#helpers}

Le module fournit aussi GGX D/G1, l’évaluation PBR, l’enveloppe d’énergie, l’échantillonnage et la PDF exacts du guide, l’heuristique de puissance et les coordonnées de Rusinkiewicz. Passez des valeurs de Guide assainies dans l’ordre diffuseWeight, specRoughness, coatWeight, coatRoughness. Pour l’échantillonnage de chemins, utilisez le samplingGuide ajusté ; pour décoder la BRDF, utilisez le guide d’énergie de l’asset (VkNeuralMaterial::inlineGuide()).
