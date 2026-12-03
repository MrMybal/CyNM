---
id: shaders
title: Public inline Slang modules
description: Evaluate the live network without copied weights or intermediate encoding buffers.
section: Manual
parent: integration
order: 8
revision: 2
---

## Import modules {#imports}

Add CyNM shaders/public and CyNNL shaders/public to slangc's include search paths. Use import cynm; for the analytic helpers and CyNNL's FP16 and DP4a inline evaluators, which it re-exports. The optional import cynm_coopvec; adds CyNNL's cooperative-vector evaluator and cynmEvalInlineCoopVec<HidN>, the same evaluation for one hidden width (16 outputs at most). Prefer it to cynnlEvalInlineCoopVec, which instantiates every width and output shape and can make pipeline creation take minutes. With CMake, cynnl_add_slang_shader adds CyNNL's directory itself; pass CyNM's with INCLUDE_DIRS.

```hlsl
import cynm;

float features[CYNNL_MAX_HIDDEN];
cynmFeatures(mode, uv, lod, wiTangent, woTangent, features);
```

## Bind live views {#buffers}

CyNM follows CyNNL's inline evaluation contract. VkNeuralMaterial.inlineDesc() returns a CynnlInlineEvalDesc (dimensions, strides, activation parameters, EMA weights), bound as StructuredBuffer<CynnlInlineEvalDesc>. inlineBindings().forPath(path) returns the network buffers in the order the evaluator reads them: five for InlinePath::Fp16, seven for Dp4a, six for CoopVec. Bind every view using its returned offset and range. Their lifetime follows the material/network, not an independent copied asset.

```hlsl
float raw[CYNNL_MAX_HIDDEN];
cynnlEvalInlineFp16(desc[0], 0, slices, levels, encodingFp16, layers, weightsFp16, features, raw);
CynmPbrParameters p = cynmDecodeParameters(raw);
```

cynnlEvalInlineFp16 combines encoding and MLP evaluation in the host shader with the arithmetic of CyNNL's batch kernels. Decode the outputs with cynmDecodeParameters or cynmDecodeBrdf; raw Mode 2 outputs are modulation values, not the final BRDF.

cynnlEvalInlineDp4a needs the sm_6_4 capability and a DP4a device; cynnlEvalInlineCoopVec needs the spvCooperativeVectorNV capability and VK_NV_cooperative_vector. cynnl::vk::queryInlineCompatibility tells which paths a network can use on a device. Do not bind cooperative-vector or INT8 views on unsupported hardware.

Inline evaluation suits work that must stay inside the host shader. For large batches, VkNeuralMaterial's recordEval* (CyNNL batch kernels) is faster: see [Performance](doc:performance).

## Analytic helpers {#helpers}

The module also provides GGX D/G1, PBR evaluation, the energy envelope, exact guide sampling/PDF, the power heuristic and Rusinkiewicz coordinates. Pass sanitized Guide values in the order diffuseWeight, specRoughness, coatWeight, coatRoughness. For path sampling use the fitted samplingGuide; for BRDF decoding use the asset's energy guide.
