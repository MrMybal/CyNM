// SPDX-License-Identifier: MIT
module cynm;
__exported import cynnl;
public static const float CYNM_PI=3.14159265358979323846;
public float cynmGgxD(float3 h,float2 alpha){float3 v=float3(h.xy/alpha,h.z);float q=dot(v,v);return h.z>0?1/(CYNM_PI*alpha.x*alpha.y*q*q):0;}
public float cynmGgxG1(float3 w,float2 alpha){if(w.z<=0)return 0;float2 v=w.xy*alpha;return 2*w.z/(w.z+sqrt(w.z*w.z+dot(v,v)));}
public float cynmMicrofacet(float3 wi,float3 wo,float2 alpha){if(wi.z<=0||wo.z<=0)return 0;float3 h=normalize(wi+wo);return cynmGgxD(h,alpha)*(cynmGgxG1(wi,alpha)*cynmGgxG1(wo,alpha))/(4*(wi.z*wo.z));}
// guide = diffuseWeight, specRoughness, coatWeight, coatRoughness (sanitized on CPU).
public float cynmEnvelope(float4 guide,float3 wi,float3 wo){if(wi.z<=0||wo.z<=0)return 0;return guide.x/CYNM_PI+(1-guide.x-guide.z)*cynmMicrofacet(wi,wo,float2(guide.y*guide.y)) + guide.z*cynmMicrofacet(wi,wo,float2(guide.w*guide.w));}
public float cynmReflectionPdf(float3 wi,float3 wo,float rough){float3 sum=wi+wo;if(dot(sum,sum)<1e-20)return 0;float3 h=normalize(sum);if(h.z<0)h=-h;float wh=abs(dot(wo,h));return wh>1e-12?cynmGgxD(h,float2(rough*rough))*h.z/(4*wh):0;}
public float cynmGuidePdf(float4 g,float3 wi,float3 wo){if(wo.z<=0)return 0;return g.x*max(0.f,wi.z)/CYNM_PI+(1-g.x-g.z)*cynmReflectionPdf(wi,wo,g.y)+g.z*cynmReflectionPdf(wi,wo,g.w);}
public float3 cynmSampleGuide(float4 g,float3 wo,float choose,float2 u,out float pdf){float3 wi;if(choose<g.x){float r=sqrt(u.x),p=2*CYNM_PI*u.y;wi=float3(r*cos(p),r*sin(p),sqrt(max(0.f,1-u.x)));}else{float rough=choose<1-g.z?g.y:g.w,a=rough*rough,z=sqrt((1-u.x)/(1+(a*a-1)*u.x)),r=sqrt(max(0.f,1-z*z)),p=2*CYNM_PI*u.y;float3 h=float3(r*cos(p),r*sin(p),z);wi=2*dot(wo,h)*h-wo;}pdf=cynmGuidePdf(g,wi,wo);return wi;}
public float cynmPowerHeuristic(float a,float b){float m=max(a,b);if(m<=0)return 0;a/=m;b/=m;return a*a/(a*a+b*b);}
public void cynmRusinkiewicz(float3 wi,float3 wo,out float3 h,out float3 d){h=normalize(wi+wo);float p=atan2(h.y,h.x),ct=h.z,st=sqrt(max(0.f,1-ct*ct));float3 a=float3(cos(p)*wi.x+sin(p)*wi.y,-sin(p)*wi.x+cos(p)*wi.y,wi.z);d=float3(ct*a.x-st*a.z,a.y,st*a.x+ct*a.z);}
public void cynmFeatures(uint mode,float2 uv,float lod,float3 wi,float3 wo,out float features[CYNNL_MAX_HIDDEN]){
  features[0]=frac(uv.x);features[1]=frac(uv.y);
  if(mode==1){features[2]=wo.x;features[3]=wo.y;features[4]=wo.z;features[5]=clamp(lod/3,0.f,1.f);}
  else{float3 a=(wi+wo)*.5,b=abs(wi-wo)*.5;features[2]=a.x;features[3]=a.y;features[4]=a.z;features[5]=b.x;features[6]=b.y;features[7]=b.z;features[8]=clamp(lod/3,0.f,1.f);}
}
public struct CynmPbrParameters {public float3 albedo;public float2 normalTangent;public float2 roughness;public float metallic;public float clearcoat;public float coatRoughness;public float3 sheenTint;public float sheenRoughness;};
public CynmPbrParameters cynmDecodeParameters(float raw[CYNNL_MAX_HIDDEN]){CynmPbrParameters p;p.albedo=saturate(float3(raw[0],raw[1],raw[2]));p.normalTangent=clamp(2*float2(raw[3],raw[4])-1,-.8,.8);p.roughness=clamp(float2(raw[5],raw[6]),.08,1.);p.metallic=saturate(raw[7]);p.clearcoat=saturate(raw[8]);p.coatRoughness=clamp(raw[9],.08,1.);p.sheenTint=saturate(float3(raw[10],raw[11],raw[12]));p.sheenRoughness=clamp(raw[13],.08,1.);return p;}
public float3 cynmEvalPbr(CynmPbrParameters p,float3 wi,float3 wo){if(wi.z<=0||wo.z<=0)return float3(0);float3 h=normalize(wi+wo);float s=.25+.45*p.metallic,c=.2*p.clearcoat,t=.15*max(p.sheenTint.x,max(p.sheenTint.y,p.sheenTint.z)),d=1-s-c-t,f=pow(1-saturate(dot(wi,h)),5);float3 f0=lerp(float3(.04),p.albedo,p.metallic),fr=f0+(1-f0)*f;return p.albedo*(d/CYNM_PI)+fr*(s*cynmMicrofacet(wi,wo,p.roughness*p.roughness))+float3(c*(.04+.96*f)*cynmMicrofacet(wi,wo,float2(p.coatRoughness*p.coatRoughness)))+p.sheenTint*(.15*pow((1-wi.z)*(1-wo.z),p.sheenRoughness)/CYNM_PI);}
public float3 cynmDecodeBrdf(float3 positiveOutput,float4 guide,float3 wi,float3 wo){return saturate(positiveOutput)*cynmEnvelope(guide,wi,wo);}
// Bind live VkNeuralMaterial::inlineBuffers(), honoring BufferSlice offsets/ranges.
public void cynmInferInlineFp16(uint slices,uint encodedDim,uint layers,StructuredBuffer<CynnlEncodingSliceDesc> sliceDescs,StructuredBuffer<CynnlGridLevelDesc> gridLevels,ByteAddressBuffer encodingHalf,StructuredBuffer<CynnlLayerDesc> layerDescs,ByteAddressBuffer weightsHalf,CynnlActivationParams activation,float features[CYNNL_MAX_HIDDEN],out float outputs[CYNNL_MAX_HIDDEN]){
  cynnlEncodeCompositeFp16(slices,encodedDim,sliceDescs,gridLevels,encodingHalf,0,features,outputs);
  cynnlMlpEvalFp16(layers,0,layerDescs,weightsHalf,activation,outputs);
}
