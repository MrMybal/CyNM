// SPDX-License-Identifier: MIT
// Host-shader evaluation through CyNNL's inline contract: binding 0 is VkNeuralMaterial::inlineDesc(),
// then inlineBindings().forPath(...), then raw inputs and outputs.
#ifdef CYNM_COOPVEC
import cynm_coopvec;
#else
import cynm;
#endif
struct Push {uint count;uint pad0;uint pad1;uint pad2;};
[[vk::push_constant]] ConstantBuffer<Push> pc;
[[vk::binding(0,0)]] StructuredBuffer<CynnlInlineEvalDesc> gDesc;
[[vk::binding(1,0)]] StructuredBuffer<CynnlEncodingSliceDesc> gSlices;
[[vk::binding(2,0)]] StructuredBuffer<CynnlGridLevelDesc> gGrids;
[[vk::binding(3,0)]] ByteAddressBuffer gEncFp16;
#ifdef CYNM_COOPVEC
[[vk::binding(4,0)]] StructuredBuffer<CynnlCoopLayerMeta> gLayers;
[[vk::binding(5,0)]] ByteAddressBuffer gWeights;
[[vk::binding(6,0)]] ByteAddressBuffer gBiases;
[[vk::binding(7,0)]] StructuredBuffer<float> inputs;
[[vk::binding(8,0)]] RWStructuredBuffer<float> outputs;
#else
[[vk::binding(4,0)]] StructuredBuffer<CynnlLayerDesc> gLayers;
[[vk::binding(5,0)]] ByteAddressBuffer gWeights;
[[vk::binding(6,0)]] StructuredBuffer<float> inputs;
[[vk::binding(7,0)]] RWStructuredBuffer<float> outputs;
#endif
[shader("compute")][numthreads(64,1,1)]
void mainInline(uint3 tid:SV_DispatchThreadID){
  uint i=tid.x;if(i>=pc.count)return;
  CynnlInlineEvalDesc desc=gDesc[0];
  float f[CYNNL_MAX_HIDDEN],o[CYNNL_MAX_HIDDEN];
  for(uint j=0;j<desc.inputDim;j++)f[j]=inputs[i*desc.inputDim+j];
#ifdef CYNM_COOPVEC
  cynmEvalInlineCoopVec<32>(desc,0,gSlices,gGrids,gEncFp16,gLayers,gWeights,gBiases,f,o); // Small profile
#else
  cynnlEvalInlineFp16(desc,0,gSlices,gGrids,gEncFp16,gLayers,gWeights,f,o);
#endif
  for(uint j=0;j<desc.outputDim;j++)outputs[i*desc.outputDim+j]=o[j];
}
