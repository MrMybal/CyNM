---
id: format
title: The .cynm container
description: Read the versioned binary layout and distinguish corruption detection from trust.
section: Manual
parent: integration
order: 9
revision: 1
---

## Save and load {#api}

include cynm/core/container.hpp exposes serialize, deserialize, save, load and crc32. The core contains no Vulkan types. .cynm embeds the original CyNNL serialized stream, including its configuration, latent grid, FP32 masters and FP16/INT8/EMA data.

All integers and IEEE754 binary32 floats use little endian. No native C++ struct is written. Accepted files are at most 256 MiB. CRC32 uses reflected IEEE polynomial 0xedb88320 with initial/final XOR 0xffffffff.

## Version 1 layout {#layout}

| Offset | Type | Field |
| --- | --- | --- |
| 0 | u8[8] | Magic bytes 43 59 4e 4d 00 0d 0a 00 |
| 8 | u32 | Format version = 1 |
| 12 | u32 | Header size = 64 |
| 16 | u64 | Exact total size |
| 24 | u32 | Mode: 1 parametric, 2 BRDF |
| 28 | u32 | Profile: 0 Tiny, 1 Small, 2 Medium |
| 32 | u64 | Embedded network offset = 192 |
| 40 | u64 | Embedded network byte size |
| 48 | u32 | CRC32 of [64,end) |
| 52 | u32 | CRC32 of [0,52) |
| 56 | u8[8] | Reserved zero |
| 64 | f32[14] | Fallback in packParameters order |
| 120 | f32[4] | Energy envelope guide |
| 136 | f32[4] | Fitted sampling guide |
| 152 | f32[6] | PSNR, relative MSE, reciprocity max, directional albedo max, initial PSNR, final loss |
| 176 | u32 | Validation sample count |
| 180 | u8[12] | Padding |
| 192 | bytes | Original serialized .cynnl network |

Headers, extents, checksums, finite metadata and network shape/profile are validated. CRCs detect corruption but do not authenticate model files. Use a trusted asset pipeline; these checks do not constitute a hardened parser for hostile embedded CyNNL streams.
