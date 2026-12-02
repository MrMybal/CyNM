// SPDX-License-Identifier: MIT
import cynm;
struct Push {uint count;uint mode;uint indirect;uint reserved;float4 guide;};
[[vk::push_constant]] ConstantBuffer<Push> pc;
[[vk::binding(0,0)]] StructuredBuffer<float> inputs;
[[vk::binding(1,0)]] StructuredBuffer<float> raw;
[[vk::binding(2,0)]] RWStructuredBuffer<float> outputs;
[[vk::binding(3,0)]] StructuredBuffer<uint> counts;
[shader("compute")][numthreads(1,1,1)]
void mainChunkCount(uint3 tid:SV_DispatchThreadID){outputs[0]=asfloat(counts[0]>pc.reserved?min(pc.count,counts[0]-pc.reserved):0u);}
[shader("compute")][numthreads(64,1,1)]
void mainDecode(uint3 tid:SV_DispatchThreadID){uint i=tid.x,n=pc.indirect!=0?min(pc.count,counts[0]):pc.count;if(i>=n)return;
  if(pc.mode==1){for(uint j=0;j<14;j++){float v=raw[i*14+j];outputs[i*14+j]=(j==5||j==6||j==9||j==13)?clamp(v,.08,1.):saturate(v);}outputs[i*14+3]=clamp(raw[i*14+3],.1,.9);outputs[i*14+4]=clamp(raw[i*14+4],.1,.9);}
  else {uint b=i*9;float3 a=float3(inputs[b+2],inputs[b+3],inputs[b+4]);float dz=inputs[b+7],zi=a.z+dz,zo=a.z-dz;float3 h=normalize(a);float envelope=0;
    if(zo>0&&zi>0){float gs=0,gc=0;float2 rough=float2(pc.guide.y,pc.guide.w);for(uint j=0;j<2;j++){float alpha=rough[j]*rough[j],aa=alpha*alpha;float gi=2*zi/(zi+sqrt(zi*zi+aa*max(0.f,1-zi*zi))),go=2*zo/(zo+sqrt(zo*zo+aa*max(0.f,1-zo*zo)));float mf=cynmGgxD(h,float2(alpha))*gi*go/(4*zi*zo);if(j==0)gs=mf;else gc=mf;}envelope=pc.guide.x/CYNM_PI+(1-pc.guide.x-pc.guide.z)*gs+pc.guide.z*gc;}
    for(uint j=0;j<3;j++)outputs[i*3+j]=saturate(raw[i*3+j])*envelope;
  }
}
