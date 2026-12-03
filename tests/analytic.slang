// SPDX-License-Identifier: MIT
// C++/Slang parity of the analytic helpers (cynm, cynm_reference). One thread per sample.
// Input (32 floats): kind, uv, lod, wi, wo, choose, u, 14 raw parameters, sanitized guide (4).
// Output (32 floats): evalPbr(3), envelope, guidePdf, sampled wi(3) and pdf, reference parameters
// in packParameters order (14), referenceBrdf(3), referenceGuide(4), powerHeuristic.
import cynm;
import cynm_reference;
struct Push {uint count;uint pad0;uint pad1;uint pad2;};
[[vk::push_constant]] ConstantBuffer<Push> pc;
[[vk::binding(0,0)]] StructuredBuffer<float> inputs;
[[vk::binding(1,0)]] RWStructuredBuffer<float> outputs;
[shader("compute")][numthreads(64,1,1)]
void mainAnalytic(uint3 tid:SV_DispatchThreadID){
  uint i=tid.x;if(i>=pc.count)return;
  uint b=i*32,o=i*32;
  uint kind=uint(inputs[b]);float2 uv=float2(inputs[b+1],inputs[b+2]);float lod=inputs[b+3];
  float3 wi=float3(inputs[b+4],inputs[b+5],inputs[b+6]),wo=float3(inputs[b+7],inputs[b+8],inputs[b+9]);
  float choose=inputs[b+10];float2 u=float2(inputs[b+11],inputs[b+12]);
  float raw[CYNNL_MAX_HIDDEN];for(uint j=0;j<14;j++)raw[j]=inputs[b+13+j];
  float4 g=float4(inputs[b+27],inputs[b+28],inputs[b+29],inputs[b+30]);
  float3 pbr=cynmEvalPbr(cynmDecodeParameters(raw),wi,wo);
  outputs[o]=pbr.x;outputs[o+1]=pbr.y;outputs[o+2]=pbr.z;
  outputs[o+3]=cynmEnvelope(g,wi,wo);
  outputs[o+4]=cynmGuidePdf(g,wi,wo);
  float pdf;float3 s=cynmSampleGuide(g,wo,choose,u,pdf);
  outputs[o+5]=s.x;outputs[o+6]=s.y;outputs[o+7]=s.z;outputs[o+8]=pdf;
  CynmPbrParameters p=cynmReferenceParameters(kind,uv,lod,wo);
  float packed[14]={p.albedo.x,p.albedo.y,p.albedo.z,.5+.5*p.normalTangent.x,.5+.5*p.normalTangent.y,p.roughness.x,p.roughness.y,
                    p.metallic,p.clearcoat,p.coatRoughness,p.sheenTint.x,p.sheenTint.y,p.sheenTint.z,p.sheenRoughness};
  for(uint j=0;j<14;j++)outputs[o+9+j]=packed[j];
  float3 r=cynmReferenceBrdf(kind,uv,lod,wi,wo);
  outputs[o+23]=r.x;outputs[o+24]=r.y;outputs[o+25]=r.z;
  float4 rg=cynmReferenceGuide(kind);
  outputs[o+26]=rg.x;outputs[o+27]=rg.y;outputs[o+28]=rg.z;outputs[o+29]=rg.w;
  outputs[o+30]=cynmPowerHeuristic(lod,choose);outputs[o+31]=0;
}
