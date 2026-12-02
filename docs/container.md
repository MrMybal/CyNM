# .cynm v1 binary specification

All integers and IEEE754 binary32 floats use little endian. No native C++
struct is written. Maximum accepted file size is 256 MiB. CRC32 is the IEEE
reflected polynomial 0xedb88320, initial/final XOR 0xffffffff.

| Offset | Type | Field |
|---|---|---|
| 0 | u8[8] | `CY N M` without spaces: bytes 43 59 4e 4d 00 0d 0a 00 |
| 8 | u32 | version = 1 |
| 12 | u32 | header size = 64 |
| 16 | u64 | exact file byte size |
| 24 | u32 | mode: 1 parametric, 2 BRDF |
| 28 | u32 | profile: 0 tiny, 1 small, 2 medium (3×64) |
| 32 | u64 | network offset = 192 |
| 40 | u64 | exact network byte size |
| 48 | u32 | CRC32 of [64,end) |
| 52 | u32 | CRC32 of [0,52) |
| 56 | u8[8] | reserved zero |
| 64 | f32[14] | fallback, in packParameters order (normal XY mapped to [0,1]) |
| 120 | f32[4] | diffuse weight, spec roughness, coat weight, coat roughness |
| 136 | f32[4] | fitted sampling guide, same field order; independent of the envelope |
| 152 | f32[6] | PSNR, relative MSE, reciprocity max, directional albedo max, initial PSNR, final loss |
| 176 | u32 | held-out validation sample count |
| 180 | u8[12] | zero padding |
| 192 | bytes | unmodified serialized `.cynnl`, including its own CRCs |

CyNNL supplies FP32 masters, FP16/INT8 inference weights, EMA and latent
MultiResGrid2D tables. Headers, extents, checksums, finite metadata and network
shape/profile are validated. CRCs detect corruption; they do not authenticate
untrusted model files. Files are intended for trusted asset pipelines.
