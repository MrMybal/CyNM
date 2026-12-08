---
id: shaders
title: Public inline Slang modules
description: One inline interface for both paths, through bound buffers or device addresses, and where the SPIR-V comes from.
section: Manual
parent: integration
order: 8
revision: 3
---

## Import modules {#imports}

Add CyNM shaders/public and CyNNL shaders/public to slangc's include search paths. import cynm; gives the analytic helpers, the feature and decode functions and the inline interface on the FP16 path (any Vulkan 1.3 GPU); it re-exports CyNNL's modules. import cynm_coopvec; (capability spvCooperativeVectorNV, VK_NV_cooperative_vector) adds overloads of the same functions that take precedence and run the cooperative-vector path. A host shader is therefore built twice without changing its code, as Cyveyl builds its path tracers:

```hlsl
import cynm;
#if defined(CYVEYL_COOPVEC)
import cynm_coopvec;
#endif
```

The CoopVec overloads use one CoopVec shape per hidden width of a CyNM profile (16, 32 and 64: three in all) instead of the sixteen of CyNNL's generic evaluator. Creating a CoopVec pipeline is still slow on NVIDIA drivers: a host whose materials all share one width compiles only that one by adding -DCYNM_COOPVEC_HIDDEN_WIDTH=16, 32 or 64 to slangc (the SPIR-V shrinks to about a third), and must then evaluate no material of another width with that shader. Pass a pipeline cache as well (ExternalVkContext::pipelineCache). With CMake, cynnl_add_slang_shader adds CyNNL's directory itself; pass CyNM's with INCLUDE_DIRS.

## Frame and inputs {#frame}

Every direction is a unit vector in the shading (tangent) frame: x is the tangent, y the bitangent, z the normal, and wi and wo both point away from the surface (wo towards the viewer or the previous path vertex). A host whose directions are in world space, like Cyveyl's path hooks, converts them with its shading frame; it also provides the material's uv (wrapped with frac) and a lod in [0, 3] (texel footprint, 0 is full resolution). The result is the BRDF value f(wi, wo), without the cosine; directions below the surface give zero without evaluating the network.

```hlsl
float3 wiT = cynmToTangent(wiWorld, tangent, bitangent, normal);
float3 woT = cynmToTangent(woWorld, tangent, bitangent, normal);
```

## Evaluate a material {#evaluate}

The same calls compile against both modules. net is a CynnlInlineAddresses (device addresses) or a CynnlInlineBuffers (bound buffers):

```hlsl
float3 f = cynmEvalMaterialInline(desc, net, guide, mode, uv, lod, wiT, woT);
CynmPbrParameters p = cynmParametersInline(desc, net, uv, lod, woT); // Mode 1 only
cynmEvalInline(desc, net, features, raw);                             // the network alone
```

The 256-byte record CynmInlineMaterial (C++ cynm::InlineMaterial, VkNeuralMaterial::inlineMaterial()) holds everything one material needs: descriptor, network addresses, decode guide and mode. It has the same layout in scalar and std430 blocks, so the engine keeps a table of them and a hook reads one through a device address (Cyveyl: Renderer::setPathHookData, MaterialBuilder::hostMaterial):

```hlsl
CynmInlineMaterial m = materials[hostMaterialId];
float3 f = cynmEvalMaterialInline(m.desc, m.net, m.guide, m.mode, uv, lod, wiT, woT);
```

Addresses need a material created with VkNeuralMaterialDesc::deviceAddresses and a device with bufferDeviceAddress and shaderInt64 (both requested by cynnl::vk::queryDeviceRequirements). With bound buffers, inlineDesc() is the CynnlInlineEvalDesc and inlineBindings() the network buffers in InlineBinding order; fill a CynnlInlineBuffers from them. The descriptor follows the network's EMA weights.

CoopVec runs when the material's network runs it (cynnl::vk::queryInlineCompatibility tells which paths a network can use); on any other network the CoopVec variant evaluates the FP16 path. Both read the same weights, within the CoopVec parity tolerance.

Inline evaluation suits work that must stay inside the host shader. For large batches, VkNeuralMaterial's recordEval* (CyNNL batch kernels) is faster: see [Performance](doc:performance).

## Shader programs {#programs}

CyNM's own compute programs (cynm_material_decode and cynm_material_count) are compiled to SPIR-V at build time by slangc and listed in src/vk/programs.inc, cynm::spirvPrograms() and docs/BuildManifest.md. They are embedded by default. Built with CYNM_EMBED_SPIRV=OFF, cynm_vk carries none and reads them from ExternalVkContext::shaderSource, the same source as CyNNL's programs. cynm::SpirvLibrary holds CyNM's programs and passes every other name to the next source:

```cpp
cynnl::vk::SpirvLibrary cynnlSpirv;
cynnlSpirv.loadDirectory("Shaders/CyNNL", true);
cynm::SpirvLibrary spirv(&cynnlSpirv);
spirv.loadDirectory("Shaders/CyNM", true);
ext.shaderSource = &spirv; // outlives every object of the context
```

Nothing is compiled at run time. A missing program makes VkNeuralMaterial::create fail with Unsupported, naming the file.

## Analytic helpers {#helpers}

The module also provides GGX D/G1, PBR evaluation, the energy envelope, exact guide sampling/PDF, the power heuristic and Rusinkiewicz coordinates. Pass sanitized Guide values in the order diffuseWeight, specRoughness, coatWeight, coatRoughness. For path sampling use the fitted samplingGuide; for BRDF decoding use the asset's energy guide (VkNeuralMaterial::inlineGuide()).
