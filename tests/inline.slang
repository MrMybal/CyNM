// SPDX-License-Identifier: MIT
// One host shader built like Cyveyl's path tracers, in four variants that never change its code:
// CYNM_COOPVEC (spvCooperativeVectorNV) picks the CoopVec overloads of cynm_coopvec, and
// CYNM_TEST_ADDRESSES reads the material the way pathHookResolveMaterial would: a CynmInlineMaterial
// record at a device address (Renderer::setPathHookData). Otherwise the network is bound
// (CynnlInlineBuffers). Bindings: 0 = descriptor, 1..8 = CynnlInlineBuffers fields, 9 = samples
// (uv.xy, lod, wi.xyz, wo.xyz in the tangent frame), 10 = outputs (raw network outputs, then the
// BRDF value: outputDim + 3 floats per sample).
import cynm;
#if defined(CYNM_COOPVEC)
import cynm_coopvec;
#endif
struct Push {uint count;uint mode;uint64_t material;};
[[vk::push_constant]] ConstantBuffer<Push> pc;
[[vk::binding(0,0)]] StructuredBuffer<CynnlInlineEvalDesc> gDesc;
[[vk::binding(1,0)]] StructuredBuffer<CynnlEncodingSliceDesc> gSlices;
[[vk::binding(2,0)]] StructuredBuffer<CynnlGridLevelDesc> gGrids;
[[vk::binding(3,0)]] ByteAddressBuffer gEncFp16;
[[vk::binding(4,0)]] StructuredBuffer<CynnlLayerDesc> gLayers;
[[vk::binding(5,0)]] ByteAddressBuffer gMlpFp16;
[[vk::binding(6,0)]] StructuredBuffer<CynnlCoopLayerMeta> gCoopLayers;
[[vk::binding(7,0)]] ByteAddressBuffer gCoopWeights;
[[vk::binding(8,0)]] ByteAddressBuffer gCoopBiases;
[[vk::binding(9,0)]] StructuredBuffer<float> samples;
[[vk::binding(10,0)]] RWStructuredBuffer<float> outputs;
[shader("compute")][numthreads(64,1,1)]
void mainInline(uint3 tid:SV_DispatchThreadID){
  uint i=tid.x;if(i>=pc.count)return;
  uint b=i*9;float2 uv=float2(samples[b],samples[b+1]);float lod=samples[b+2];
  float3 wi=float3(samples[b+3],samples[b+4],samples[b+5]),wo=float3(samples[b+6],samples[b+7],samples[b+8]);
#if defined(CYNM_TEST_ADDRESSES)
  CynmInlineMaterial m=*(CynmInlineMaterial*)pc.material;
  CynnlInlineEvalDesc desc=m.desc;float4 guide=m.guide;uint mode=m.mode;
  CynnlInlineAddresses net=m.net;
#else
  CynnlInlineEvalDesc desc=gDesc[0];uint mode=pc.mode;
  float4 guide=float4(samples[pc.count*9],samples[pc.count*9+1],samples[pc.count*9+2],samples[pc.count*9+3]);
  CynnlInlineBuffers net;
  net.encodingSlices=gSlices;net.gridLevels=gGrids;net.encodingParamsFp16=gEncFp16;net.mlpLayers=gLayers;
  net.mlpFp16=gMlpFp16;net.coopLayers=gCoopLayers;net.coopWeights=gCoopWeights;net.coopBiases=gCoopBiases;
#endif
  float f[CYNNL_MAX_HIDDEN],raw[CYNNL_MAX_HIDDEN];
  cynmFeatures(mode,uv,lod,wi,wo,f);
  cynmEvalInline(desc,net,f,raw);
  uint od=desc.outputDim,o=i*(od+3);
  for(uint j=0;j<od;j++)outputs[o+j]=raw[j];
  float3 brdf=cynmEvalMaterialInline(desc,net,guide,mode,uv,lod,wi,wo);
  outputs[o+od]=brdf.x;outputs[o+od+1]=brdf.y;outputs[o+od+2]=brdf.z;
}
