---
id: quickstart
title: Compiler et créer un premier matériau
description: Compiler les outils CPU et produire un premier asset de peinture automobile.
section: Manuel
parent: overview
order: 1
sourceRevision: 4
---

## Compiler les outils CPU {#build}

Prévoyez C++20, CMake 3.23+ et Ninja. Clonez CyNNL 0.4 à côté de CyNM ; CYNNL_DIR vaut par défaut ../CyNNL. Pour utiliser un CyNNL installé, configurez avec -DCYNM_FIND_CYNNL=ON et ajoutez son préfixe à CMAKE_PREFIX_PATH. Un terminal développeur Visual Studio x64 fournit le compilateur sous Windows. La configuration CPU ne demande ni Vulkan, ni Slang, ni Python, ni CUDA, ni PyTorch.

```sh
cmake --preset cpu-release
cmake --build --preset cpu-release --parallel
ctest --preset cpu-release
```

La compilation produit cynm_core, cynm_bake, cynm-bake, cynm-bench et cynm-tests-cpu. Les exécutables Windows portent le suffixe .exe. Pour un autre générateur ou emplacement de dépendance :

```sh
cmake -S . -B build-cpu -DCYNM_ENABLE_VULKAN=OFF -DCYNNL_DIR=../CyNNL
cmake --build build-cpu --config Release
```

## Créer un asset {#first-material}

```sh
build/cpu-release/cynm-bake --backend cpu --reference car-paint --mode brdf --profile tiny --steps 500 --output paint.cynm
```

Le CLI entraîne un réseau, affiche les valeurs de qualité et enregistre paint.cynm. Vérifiez la réussite de la commande avant de charger l’asset. Si le dossier parent de sortie manque, créez-le d’abord. Le [guide de distillation](doc:baking) explique les métriques et les variantes.

## Compiler Vulkan {#vulkan-build}

```sh
cmake --preset vk-release -DCYNNL_DIR=../CyNNL
cmake --build --preset vk-release --parallel
ctest --preset vk-release
```

CyNNL contient Vulkan-Headers et volk dans son dossier third_party, et recherche ou télécharge la version fixée de Slang. Passez CYNNL_SLANGC_PATH pour choisir un slangc installé (Cyngine utilise slangc 2026.23.1). CYNM_EMBED_SPIRV=OFF construit cynm_vk sans SPIR-V intégré : l’hôte fournit alors les programmes à l’exécution (voir [Programmes de shader](doc:shaders#programs)) ; docs/BuildManifest.md les liste. L’exécution demande un périphérique Vulkan 1.3 et les fonctionnalités compatibles activées. CYNM_VK_DEVICE filtre les périphériques des CLI et tests par sous-chaîne sensible à la casse.

## Intégration CMake {#cmake}

```cmake
set(CYNM_ENABLE_VULKAN OFF CACHE BOOL "")
add_subdirectory(path/to/CyNM)
target_link_libraries(my_renderer PRIVATE cynm::core)
```

Utilisez cynm::bake pour la distillation et cynm::vk pour l’évaluation Vulkan. Les bibliothèques sont statiques. CYNM_BUILD_TESTS et CYNM_BUILD_TOOLS contrôlent les cibles supplémentaires.

Avec un CyNNL installé (-DCYNM_FIND_CYNNL=ON), CYNM_INSTALL est activé par défaut : cmake --install fournit un paquet CyNM pour find_package(CyNM 0.3 CONFIG COMPONENTS vk), avec les cibles cynm::core, cynm::bake et cynm::vk et la variable CYNM_PUBLIC_SLANG_DIR pour slangc. Un CyNNL consommé par add_subdirectory n’est pas exporté : CyNM n’est alors pas installable.

CYNM_SANITIZE=ON compile tout, CyNNL compris, avec AddressSanitizer (et UndefinedBehaviorSanitizer hors MSVC). CYNM_BUILD_FUZZERS=ON est une build dédiée Clang ou MSVC, outils et tests désactivés, qui produit cynm-fuzz-deserialize, une cible libFuzzer pour cynm::deserialize ; donnez-lui quelques fichiers .cynm comme corpus initial. CYNM_CYNGINE_STRICT=ON (Clang seulement) ajoute les options de compilation de Cyngine (avertissements en erreurs, pas de contraction flottante, /MD) ; CYNM_CYNGINE_TIER=Debug|Development|Test|Shipping reproduit en plus un palier du moteur, et scripts/validate_cyngine.py construit et teste les quatre paliers avec la chaîne d’outils du moteur. Le code CyNNL n’est ni dupliqué ni modifié. Windows x64 et RTX 3090 sont les cibles de développement local ; les autres plateformes demandent une validation sur le matériel prévu.
