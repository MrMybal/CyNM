// SPDX-License-Identifier: MIT
// CyNM helpers plus CyNNL's cooperative-vector inline evaluation.
// Requires the spvCooperativeVectorNV capability and VK_NV_cooperative_vector.
module cynm_coopvec;
__exported import cynm;
// cynnl_inline_eval_coopvec does not re-export CynnlCoopLayerMeta (cynnl_coopvec).
__exported import cynnl_coopvec;
__exported import cynnl_inline_eval_coopvec;

// cynnlEvalInlineCoopVec for one hidden width HidN in {16, 32, 64, 128} and at most 16 outputs
// (both CyNM modes): the same encoding, offsets and MLP calls, but a single CoopVec shape. The
// generic evaluator instantiates 16 shapes; its pipeline took minutes to compile on an RTX 3090.
public void cynmEvalInlineCoopVec<int HidN>(CynnlInlineEvalDesc desc,uint networkId,StructuredBuffer<CynnlEncodingSliceDesc> gSlices,StructuredBuffer<CynnlGridLevelDesc> gGridLevels,ByteAddressBuffer gEncParamsFp16,StructuredBuffer<CynnlCoopLayerMeta> gCoopLayers,ByteAddressBuffer gCoopWeights,ByteAddressBuffer gCoopBiases,float inVec[CYNNL_MAX_HIDDEN],out float outVec[CYNNL_MAX_HIDDEN]){
  float enc[CYNNL_MAX_HIDDEN];
  cynnlInlineEncodeFp16(desc,networkId,gSlices,gGridLevels,gEncParamsFp16,inVec,enc);
  bool opt=desc.coopVecOptimalLayout!=0u;
  uint wStride=networkId*desc.coopVecWeightByteStride;
  CoopVec<half,16> y=cynnlMlpEvalCoopVecOut<HidN,16>(enc,desc.paddedEncodedDim,desc.numLayers,opt?0u:wStride/2u,opt?wStride:0u,networkId*desc.coopVecBiasHalfStride,opt,gCoopLayers,gCoopWeights,gCoopBiases,cynnlInlineActivationParams(desc));
  for(uint i=0u;i<CYNNL_MAX_HIDDEN;++i)outVec[i]=0.0;
  for(uint i=0u;i<desc.outputDim&&i<16u;++i)outVec[i]=float(y[int(i)]);
}
