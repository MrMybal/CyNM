// SPDX-License-Identifier: MIT
#ifdef CYNM_COOPVEC
import cynm_coopvec;
#else
import cynm;
#endif
struct Push {uint count;uint inputDim;uint outputDim;uint sliceCount;uint encodedDim;uint layers;uint width;uint optimal;};
[[vk::push_constant]] ConstantBuffer<Push> pc;
[[vk::binding(0,0)]] StructuredBuffer<CynnlEncodingSliceDesc> slices;
[[vk::binding(1,0)]] StructuredBuffer<CynnlGridLevelDesc> grids;
[[vk::binding(2,0)]] ByteAddressBuffer encodingHalf;
#ifdef CYNM_COOPVEC
[[vk::binding(3,0)]] StructuredBuffer<CynnlCoopLayerMeta> layers;
#else
[[vk::binding(3,0)]] StructuredBuffer<CynnlLayerDesc> layers;
#endif
[[vk::binding(4,0)]] ByteAddressBuffer weights;
[[vk::binding(5,0)]] StructuredBuffer<float> inputs;
[[vk::binding(6,0)]] RWStructuredBuffer<float> outputs;
[[vk::binding(7,0)]] ByteAddressBuffer biases;
[shader("compute")][numthreads(64,1,1)]
void mainInline(uint3 tid:SV_DispatchThreadID){uint i=tid.x;if(i>=pc.count)return;float f[CYNNL_MAX_HIDDEN],o[CYNNL_MAX_HIDDEN];for(uint j=0;j<pc.inputDim;j++)f[j]=inputs[i*pc.inputDim+j];CynnlActivationParams a;a.leakyAlpha=.01;a.softplusBeta=1;a.safeExpMaxLog=10;
#ifdef CYNM_COOPVEC
  if(pc.width==16)cynmInferInlineCoopVec<16>(pc.sliceCount,pc.encodedDim,pc.layers,pc.optimal!=0,slices,grids,encodingHalf,layers,weights,biases,a,f,o);
  else if(pc.width==32)cynmInferInlineCoopVec<32>(pc.sliceCount,pc.encodedDim,pc.layers,pc.optimal!=0,slices,grids,encodingHalf,layers,weights,biases,a,f,o);
  else cynmInferInlineCoopVec<64>(pc.sliceCount,pc.encodedDim,pc.layers,pc.optimal!=0,slices,grids,encodingHalf,layers,weights,biases,a,f,o);
#else
  cynmInferInlineFp16(pc.sliceCount,pc.encodedDim,pc.layers,slices,grids,encodingHalf,layers,weights,a,f,o);
#endif
  for(uint j=0;j<pc.outputDim;j++)outputs[i*pc.outputDim+j]=o[j];
}
