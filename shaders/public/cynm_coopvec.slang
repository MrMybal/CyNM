// SPDX-License-Identifier: MIT
module cynm_coopvec;
__exported import cynm;
__exported import cynnl_coopvec;
public void cynmInferInlineCoopVec<int Width>(uint slices,uint encodedDim,uint layers,bool optimal,StructuredBuffer<CynnlEncodingSliceDesc> sliceDescs,StructuredBuffer<CynnlGridLevelDesc> gridLevels,ByteAddressBuffer encodingHalf,StructuredBuffer<CynnlCoopLayerMeta> layerDescs,ByteAddressBuffer weights,ByteAddressBuffer biases,CynnlActivationParams activation,float features[CYNNL_MAX_HIDDEN],out float outputs[CYNNL_MAX_HIDDEN]){
  float encoded[CYNNL_MAX_HIDDEN];cynnlEncodeCompositeFp16(slices,encodedDim,sliceDescs,gridLevels,encodingHalf,0,features,encoded);
  CoopVec<half,16> value=cynnlMlpEvalCoopVec<Width>(encoded,encodedDim,layers,0,0,0,optimal,layerDescs,weights,biases,activation);
  for(uint i=0;i<16;i++)outputs[i]=float(value[i]);
}
