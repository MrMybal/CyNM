---
id: materials
title: Matériaux de référence intégrés
description: Explorer les quatre familles procédurales sans assets et leur comportement au LoD.
section: Manuel
parent: baking
order: 3
sourceRevision: 1
---

## Familles de références {#families}

| Nom CLI | Apparence |
| --- | --- |
| car-paint | Base métallique, bandes périodiques directionnelles de paillettes et vernis |
| velvet | Sheen rasant et bandes spectrales déphasées |
| brushed-metal | Quatre fréquences de rayures directionnelles et rugosité anisotrope |
| woven-cloth | Couverture trame/chaîne, normales tangentes en sortie et fils colorés |

ReferenceMaterial expose parameters(uv, lod, wo) pour l’apparence paramétrique et brdf(surface) pour une apparence réciproque bornée. Les deux contrats sont volontairement distincts. Ces références analytiques originales sont des matériaux de test compacts, pas des empilements optiques mesurés ni des reproductions des articles de recherche.

## Filtrage d’échelle {#lod}

Le LoD est borné entre 0 et 3, niveaux fractionnaires inclus. Les bandes sinusoïdales périodiques sont atténuées par une réponse analytique d’empreinte gaussienne. Les entrées neuronales comprennent le LoD encodé avec OneBlob pour que l’apparence apprise puisse varier avec la distance. La qualité dépend de la capacité, de l’échantillonnage et de l’entraînement ; un petit réseau peut aussi lisser les détails par sous-apprentissage.

```gallery
{"id":"examples","controls":"minimal","items":[{"type":"image","src":"assets/reference-raster.png","alt":"Référence réciproque de peinture automobile sur une sphère raster","title":"Référence"},{"type":"image","src":"assets/neural-raster.png","alt":"BRDF apprise de peinture automobile sur une sphère raster","title":"BRDF neuronale"},{"type":"image","src":"assets/neural-path.png","alt":"BRDF apprise de peinture automobile avec échantillonnage stochastique de l’environnement","title":"Path tracing"}]}
```

Chaque image est un vrai rendu de sphère avec trois lumières directionnelles et un environnement HDR procédural. L’image de path tracing conserve du bruit Monte Carlo. Ces rendus illustrent le parcours ; ils n’établissent pas la qualité dans une scène générale.
