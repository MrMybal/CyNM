---
id: format
title: Le conteneur .cynm
description: Lire le format binaire versionné et distinguer détection de corruption et confiance.
section: Manuel
parent: integration
order: 9
sourceRevision: 1
---

## Enregistrer et charger {#api}

L’en-tête cynm/core/container.hpp expose serialize, deserialize, save, load et crc32. Le core ne contient aucun type Vulkan. .cynm embarque le flux sérialisé CyNNL original : configuration, grille latente, poids maîtres FP32 et données FP16/INT8/EMA.

Les entiers et flottants IEEE754 binary32 sont en petit-boutiste. Aucune structure C++ native n’est écrite. La taille acceptée est limitée à 256 Mio. CRC32 utilise le polynôme IEEE réfléchi 0xedb88320 avec XOR initial/final 0xffffffff.

## Format version 1 {#layout}

| Offset | Type | Champ |
| --- | --- | --- |
| 0 | u8[8] | Octets magiques 43 59 4e 4d 00 0d 0a 00 |
| 8 | u32 | Version du format = 1 |
| 12 | u32 | Taille d’en-tête = 64 |
| 16 | u64 | Taille totale exacte |
| 24 | u32 | Mode : 1 paramétrique, 2 BRDF |
| 28 | u32 | Profil : 0 Tiny, 1 Small, 2 Medium |
| 32 | u64 | Offset du réseau embarqué = 192 |
| 40 | u64 | Taille en octets du réseau |
| 48 | u32 | CRC32 de [64,fin) |
| 52 | u32 | CRC32 de [0,52) |
| 56 | u8[8] | Réservé à zéro |
| 64 | f32[14] | Repli dans l’ordre packParameters |
| 120 | f32[4] | Guide de l’enveloppe énergétique |
| 136 | f32[4] | Guide d’échantillonnage ajusté |
| 152 | f32[6] | PSNR, erreur quadratique relative, réciprocité max, albédo directionnel max, PSNR initial, dernière perte |
| 176 | u32 | Nombre d’échantillons de validation |
| 180 | u8[12] | Remplissage |
| 192 | octets | Réseau .cynnl sérialisé original |

En-têtes, étendues, sommes de contrôle, métadonnées finies et forme/profil du réseau sont validés. Les CRC détectent la corruption sans authentifier les modèles. Utilisez un pipeline d’assets de confiance ; ces contrôles ne constituent pas un parseur durci contre des flux CyNNL embarqués hostiles.
