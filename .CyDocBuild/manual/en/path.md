---
id: path
title: Reciprocal BRDF and path sampling
description: Use the complete mixture PDF and retain zero-contribution events.
section: Manual
parent: integration
order: 6
revision: 1
---

## Evaluate a direction pair {#brdf}

Mode 2 features are [u,v,(wi+wo)/2,abs(wi-wo)/2,lod/3]. Exchanging wi and wo gives identical network inputs. Softplus RGB outputs capped at one modulate a fixed diffuse/GGX/coat envelope with unit Fresnel. The nonnegative envelope weights sum to one, so the represented BRDF remains energy bounded for every network weight set.

The fitted samplingGuide is separate from the energy envelope. Changing the proposal affects variance rather than the represented BRDF. Guides are stored per material and do not depend on the sampled incident direction.

## Sample the exact mixture {#sampling}

```cpp
auto sampled = material.sample(woTangent, choose, random2);
if (sampled.aboveSurface && sampled.pdf > 0) {
    cynm::SurfaceSample s{uv, lod, sampled.wi, woTangent};
    auto f = material.evalBrdf(s);
    throughput = throughput * f * (sampled.wi.z / sampled.pdf);
}
// Otherwise the event contributes zero. Do not resample it.
```

The proposal combines cosine and GGX reflection. GGX NDF sampling can produce directions below the macro surface. Keep these events with zero contribution: the PDF is normalized over the full sphere, not only the visible hemisphere. Rejection-resampling them without changing the PDF biases the estimator. Use the complete mixture density, not only the selected lobe's conditional density.

## MIS and scheduling {#mis}

material.pdf(wi, wo) evaluates the proposal density. powerHeuristic(a,b) provides the power heuristic for host MIS. Include light-selection probabilities and the appropriate directional measure in the host's competing PDFs. CyNM does not provide ReSTIR reservoirs or a complete scene path tracer.

Sort wavefront samples by material before dispatch. The demo path renderer is one reflection from an isolated convex sphere to its environment. Its estimator is unbiased for its represented BRDF; that statement does not assert equality with the procedural reference.
