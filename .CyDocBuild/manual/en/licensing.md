---
id: licensing
title: Licensing and redistribution
description: Keep the library and documentation dependency notices with your distribution.
section: Manual
parent: overview
order: 12
revision: 1
---

## CyNM and dependencies {#licenses}

CyNM is MIT licensed. CyNNL v0.2 is a required MIT dependency. The optional Vulkan build uses Vulkan-Headers with its MIT/Apache-2.0 notices, the MIT volk loader and Slang with its MIT/component notices. No proprietary neural-material SDK is included.

CyDoc 0.2.0 supplies the generated reader under MIT. Its marked, Prism and esbuild notices accompany the exported documentation. These tools are separate from the C++ inference runtime. Preserve the full license texts and applicable component notices; a summary table is not a replacement for them.

## Ship a useful manual {#distribution}

Distribute Documentation.html, DocAI.md and the complete DocData directory together. The reader and its images work locally without a server or Node.js. Do not ship the documentation workspace's node_modules, caches or private working notes as part of the manual.

The source README contains links to the repository, issue tracker and component license texts. Conceptual research references explain related approaches; CyNM does not bundle their code or pretrained weights.
