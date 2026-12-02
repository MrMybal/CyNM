---
id: shaders
title: Public inline Slang modules
description: Evaluate the live network without copied weights or intermediate encoding buffers.
section: Manual
parent: integration
order: 8
revision: 1
---

## Import modules {#imports}

Add CyNM shaders/public and CyNNL shaders/public to slangc's include search paths. Use import cynm; for FP16 and analytic helpers. The optional import cynm_coopvec; exposes a cooperative-vector evaluator. No CyNNL implementation is duplicated.

```hlsl
import cynm;

float features[CYNNL_MAX_HIDDEN];
cynmFeatures(mode, uv, lod, wiTangent, woTangent, features);
```

## Bind live views {#buffers}

VkNeuralMaterial.inlineBuffers() returns encoding slices, grid levels, FP16 encoding values, layer descriptors, FP16/INT8 weights and scales, and cooperative-vector layer/weight/bias views. Bind every view using its returned offset and range. Their lifetime follows the material/network, not an independent copied asset.

cynmInferInlineFp16 takes the slice count, padded encoded dimension, layer count, bound views, activation parameters, features and output array. It combines encoding and MLP evaluation in the host shader. Decode the outputs with cynmDecodeParameters or cynmDecodeBrdf; raw Mode 2 outputs are modulation values, not the final BRDF.

cynmInferInlineCoopVec<16>, <32> or <64> uses live cooperative-vector buffers and the network's actual optimal-layout flag. Enable the required device features and Slang capability before compiling or running that shader. Do not bind cooperative-vector views on unsupported hardware.

## Analytic helpers {#helpers}

The module also provides GGX D/G1, PBR evaluation, the energy envelope, exact guide sampling/PDF, the power heuristic and Rusinkiewicz coordinates. Pass sanitized Guide values in the order diffuseWeight, specRoughness, coatWeight, coatRoughness. For path sampling use the fitted samplingGuide; for BRDF decoding use the asset's energy guide.
