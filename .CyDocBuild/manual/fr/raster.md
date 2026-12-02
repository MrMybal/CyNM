---
id: raster
title: Raster et éclairage multiple
description: Réutiliser une prédiction neuronale pour toutes les lumières d’un pixel.
section: Manuel
parent: integration
order: 5
sourceRevision: 1
---

## Évaluer une fois par pixel {#evaluate}

Chargez un asset NeuralParametric. Ses entrées sont [u,v,wo.x,wo.y,wo.z,lod/3], encodées avec MultiResGrid2D, SH2 et OneBlob. Le réseau prédit quatorze valeurs PBR compactées.

```cpp
auto parameters = material.evalParametric(uv, lod, woTangent);
for (const auto& light : lights) {
    auto f = cynm::evalPbr(parameters, light.wiTangent, woTangent);
    radiance = radiance + f * light.radiance * std::max(0.f, light.wiTangent.z);
}
```

Gardez l’appel neuronal hors de la boucle de lumières. Dans un renderer à visibility buffer, regroupez les échantillons par matériau et mettez en cache les paramètres décodés avant l’éclairage. L’hôte fournit visibilité des lumières, ombres et intégration IBL.

## Interpréter les lobes {#lobes}

Le modèle analytique combine diffus, GGX anisotrope, vernis et sheen rasant borné. La rugosité est bornée à 0,08..1. Les normales tangentes de sortie sont disponibles pour l’hôte, mais evalPbr ne les applique pas. Les paramètres dépendants de la vue visent l’apparence raster ; ils ne garantissent pas la réciprocité de Helmholtz.

Le renderer autonome de sphères évalue le Mode 1 une fois par pixel visible. Son environnement raster utilise une quadrature cosinus déterministe ; une faible valeur --spp peut produire des points lumineux de quadrature visibles. Augmentez --spp pour les exports comparatifs.
