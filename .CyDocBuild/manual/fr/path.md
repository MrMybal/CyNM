---
id: path
title: BRDF réciproque et échantillonnage
description: Utiliser la PDF complète du mélange et conserver les événements à contribution nulle.
section: Manuel
parent: integration
order: 6
sourceRevision: 1
---

## Évaluer une paire de directions {#brdf}

Les caractéristiques du Mode 2 sont [u,v,(wi+wo)/2,abs(wi-wo)/2,lod/3]. Échanger wi et wo produit les mêmes entrées réseau. Les sorties RGB Softplus bornées à un modulent une enveloppe diffus/GGX/vernis fixe avec Fresnel unitaire. Ses poids non négatifs ont une somme égale à un ; la BRDF représentée conserve donc sa borne énergétique quels que soient les poids du réseau.

samplingGuide, ajusté par le baker, est séparé de l’enveloppe énergétique. Changer la proposition affecte la variance plutôt que la BRDF représentée. Les guides sont stockés par matériau et ne dépendent pas de la direction incidente échantillonnée.

## Échantillonner le mélange exact {#sampling}

```cpp
auto sampled = material.sample(woTangent, choose, random2);
if (sampled.aboveSurface && sampled.pdf > 0) {
    cynm::SurfaceSample s{uv, lod, sampled.wi, woTangent};
    auto f = material.evalBrdf(s);
    throughput = throughput * f * (sampled.wi.z / sampled.pdf);
}
// Sinon la contribution est nulle. Ne pas rééchantillonner.
```

La proposition mélange cosinus et réflexion GGX. L’échantillonnage de la NDF GGX peut produire des directions sous la surface macroscopique. Conservez ces événements avec une contribution nulle : la PDF est normalisée sur la sphère complète, pas seulement sur l’hémisphère visible. Les rejeter puis rééchantillonner sans changer la PDF biaise l’estimateur. Utilisez la densité complète du mélange, pas seulement la densité conditionnelle du lobe choisi.

## MIS et ordonnancement {#mis}

material.pdf(wi, wo) évalue la densité de proposition. powerHeuristic(a,b) fournit l’heuristique de puissance pour le MIS hôte. Incluez les probabilités de choix des lumières et la mesure directionnelle adaptée dans les PDF concurrentes de l’hôte. CyNM ne fournit ni réservoirs ReSTIR ni path tracer de scène complet.

Triez les échantillons wavefront par matériau avant les dispatchs. Le renderer de démonstration effectue une réflexion d’une sphère convexe isolée vers son environnement. Son estimateur est non biaisé pour la BRDF représentée ; cela n’affirme pas l’égalité avec la référence procédurale.
