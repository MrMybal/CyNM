---
id: licensing
title: Licences et redistribution
description: Conserver les notices de la bibliothèque et des dépendances documentaires.
section: Manuel
parent: overview
order: 12
sourceRevision: 1
---

## CyNM et ses dépendances {#licenses}

CyNM est sous licence MIT. CyNNL v0.2 est une dépendance MIT requise. La compilation Vulkan optionnelle utilise Vulkan-Headers avec ses notices MIT/Apache-2.0, le chargeur MIT volk et Slang avec ses notices MIT et de composants. Aucun SDK propriétaire de matériaux neuronaux n’est inclus.

CyDoc 0.2.0 fournit le lecteur généré sous MIT. Les notices de marked, Prism et esbuild accompagnent la documentation exportée. Ces outils sont distincts du runtime d’inférence C++. Conservez les textes complets des licences et les notices de composants applicables ; un tableau récapitulatif ne les remplace pas.

## Distribuer un manuel utile {#distribution}

Distribuez Documentation.html, DocAI.md et le dossier DocData complet ensemble. Le lecteur et ses images fonctionnent localement, sans serveur ni Node.js. Ne livrez pas node_modules, les caches ou les notes de travail privées du workspace documentaire avec le manuel.

Le README des sources fournit les liens vers le dépôt, le suivi des problèmes et les licences des composants. Les références de recherche expliquent des approches apparentées ; CyNM n’embarque ni leur code ni leurs poids préentraînés.
