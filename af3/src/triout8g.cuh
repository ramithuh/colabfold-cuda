// triout8g.cuh - the triangle multiplication's output kernel making its own gate (sm_120 under 114 SMs; included by fp8pair.cu)
//
// triIn8K wrote the output gate's logits (128 bytes a pair) and triangleOutK, held up by memory, read them back. triOutG8K makes them
// from the pair rows it reads for the residual: triIn8K's LayerNorm, e4m3 products and roundings, then triangleOutK's centre norm,
// product and epilogue in their order: the same bytes. A block an SM stays: every weight resident, each warp walks tiles of 16
// positions of one row, four warps in step, no block barrier after the weights. -DLF_TRIOUT_G8=0: the two kernels as before
#pragma once
#include "sm121_0ulp.h"
namespace f8k {
constexpr int TOG_WARPS = 8;
constexpr size_t TOG_WG = 32768, TOG_CN = TOG_WG + 16384, TOG_ROWS = TOG_CN + 1024, TOG_ROW = 4096 + 2048;    // Wout, the gate's weight, the centre norm, a warp's rows
static_assert(TOG_ROWS + TOG_WARPS * TOG_ROW == f8a::triOutG8Smem(), "fp8pair.h's size");
// prod [C][np][np]; Wo: Wout's 32-column tiles; Wg8: triIn8K's tiles from the gating linear on. direct: the logits go to e4m3 straight
// from f32 (triIn8K on the transposed pair), else by way of f16
__global__ void __launch_bounds__(TOG_WARPS * 32, 1) triOutG8K(const __nv_bfloat16* __restrict__ prod, const float* __restrict__ cnScale,
    const float* __restrict__ cnOffset, const half* __restrict__ Wo, const float* __restrict__ lnScale, const float* __restrict__ lnOffset,
    const F8* __restrict__ Wg8, float alpha, __nv_bfloat16* __restrict__ pair, int n, int np, bool direct) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ == 1200 || (LF_SM121_0ULP_UNLOCK && __CUDA_ARCH__ == 1210) || (LF_TRIOUT_G8_SM89 && __CUDA_ARCH__ == 890)) && LF_P8_DEVICE      // (not LF_LN8's switch: this kernel has no other form)
  constexpr int C = 128, NTH = TOG_WARPS * 32, KS = C / 16, KG = C / 32;
  extern __shared__ __align__(16) unsigned char smem[];
  half* Ws = reinterpret_cast<half*>(smem);                    // [4 tiles][C k][32 n], a row's 16-byte chunks ^ ((k >> 1) & 3)
  unsigned char* Wg = smem + TOG_WG;                           // [C n][C k], swx8
  float* cn = reinterpret_cast<float*>(smem + TOG_CN);         // scale, offset
  const int tid = (int)threadIdx.x, warp = tid >> 5, lane = tid & 31, g = lane >> 2, tig = lane & 3;
  unsigned char* Ps = smem + TOG_ROWS + warp * TOG_ROW;        // the product's tile [row / 8][C][8 rows]
  unsigned char* Xs = Ps + 4096;                               // the pair's rows, normed: [16][C] e4m3, swx8
  auto wo = [](int k, int c) { return k * 32 + (c ^ (((k >> 1) & 3) << 3)); };
  for (int t = tid; t < 4 * C * 4; t += NTH) {
    const int k = t >> 2, c = (t & 3) * 8;                     // (k runs over the four tiles, whole rows of 32)
    cpAsync16(Ws + wo(k, c), Wo + (size_t)k * 32 + c, true);
  }
  for (int t = tid; t < C * (C / 16); t += NTH) {
    const int r = t >> 3, c = (t & 7) * 16;
    cpAsync16(Wg + swx8(r, c), Wg8 + (size_t)r * C + c, true);
  }
  if (tid < C) { cn[tid] = cnScale[tid]; cn[C + tid] = cnOffset[tid]; }
  cpCommit(); cpWait<0>();
  __syncthreads();
  float4 sc[8], of[8];
  ln8Weights(lnScale, lnOffset, lane, sc, of);
#pragma unroll
  for (int i = 0; i < 8; ++i) { sc[i].x *= XN_SCALE; sc[i].y *= XN_SCALE; sc[i].z *= XN_SCALE; sc[i].w *= XN_SCALE; of[i].x *= XN_SCALE; of[i].y *= XN_SCALE; of[i].z *= XN_SCALE; of[i].w *= XN_SCALE; }
  const int kl = ((lane >> 3) & 1) * 8 + (lane & 7), cl = (lane >> 4) * 8;
  auto turn = [&](uint32_t (&w)[4]) {                          // four lanes' column pairs to a lane's eight columns (fused256.cuh's triangleOutTranspose)
    const bool o1 = lane & 1, o2 = lane & 2;
    const uint32_t r0 = __shfl_xor_sync(~0u, o1 ? w[0] : w[1], 1), r1 = __shfl_xor_sync(~0u, o1 ? w[2] : w[3], 1);
    if (o1) { w[0] = r0; w[2] = r1; } else { w[1] = r0; w[3] = r1; }
    const uint32_t s0 = __shfl_xor_sync(~0u, o2 ? w[0] : w[2], 2), s1 = __shfl_xor_sync(~0u, o2 ? w[1] : w[3], 2);
    if (o2) { w[0] = s0; w[1] = s1; } else { w[2] = s0; w[3] = s1; }
  };
  auto bf2 = [](uint32_t w) { return __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&w)); };
  const unsigned per = ((unsigned)n + 15) / 16, tiles = per * (unsigned)n;
  const size_t plane = (size_t)np * np;
  // four warps copy their four tiles' product together, whole 128-byte lines of a plane an instruction; the next four tiles' as soon as
  // these are in registers
  const int grp = warp >> 2, w4 = warp & 3, t4 = tid & 127, cw = (t4 & 7) >> 1, ch = t4 & 1;
  auto meet = [&] { asm volatile("barrier.cta.sync %0, 128;" :: "r"(1 + grp) : "memory"); };
  auto copy = [&](unsigned t0) {                               // t0: the first of the four
    const unsigned u = t0 + cw, ui = u / per;
    const bool ok = u < tiles;
    const __nv_bfloat16* src = prod + (ok ? (size_t)ui * np + (u - ui * per) * 16 + ch * 8 : 0) + (size_t)(t4 >> 3) * plane;
    unsigned char* dst = smem + TOG_ROWS + (grp * 4 + cw) * TOG_ROW + ch * 2048 + (t4 >> 3) * 16;
#pragma unroll
    for (int it = 0; it < C / 16; ++it) cpAsync16(dst + it * 256, src + (size_t)(it * 16) * plane, ok);
    cpCommit();
  };
  const unsigned step = gridDim.x * TOG_WARPS;
  unsigned t0 = blockIdx.x * TOG_WARPS + grp * 4;
  if (t0 < tiles) copy(t0);
  for (; t0 < tiles; t0 += step) {
    const unsigned t = t0 + w4, i = t / per, j0 = (t - i * per) * 16;       // positions (i, j0 ..)
    const int len = t >= tiles ? 0 : j0 + 16 > (unsigned)n ? n - (int)j0 : 16;
    __nv_bfloat16* pr = pair + (len ? ((size_t)i * n + j0) * C : 0);
    uint4 res[2][4] = {};                                      // rows g and g + 8, columns 32 q + 8 tig ..
#pragma unroll
    for (int h = 0; h < 2; ++h)
      if (g + 8 * h < len)
#pragma unroll
        for (int q = 0; q < 4; ++q) res[h][q] = *reinterpret_cast<const uint4*>(pr + (g + 8 * h) * C + q * 32 + tig * 8);
    ln8Rows8<16, 1>([&](int r) {
        const bool ok = r < len;
        const __nv_bfloat16* x = pr + (ok ? r * C : 0);
        return [=](int c) { return ok ? *reinterpret_cast<const uint2*>(x + c) : make_uint2(0u, 0u); };
      }, sc, of, 0, lane, [&](int r, int c, float4 y) {
        const uint32_t lo = __nv_cvt_float2_to_fp8x2(make_float2(y.x, y.y), __NV_SATFINITE, __NV_E4M3);
        const uint32_t hi = __nv_cvt_float2_to_fp8x2(make_float2(y.z, y.w), __NV_SATFINITE, __NV_E4M3);
        *reinterpret_cast<uint32_t*>(Xs + swx8(r, c)) = (lo & 0xFFFFu) | hi << 16;
      });
    cpWait<0>();
    meet();
    uint32_t la[KG][4], xa[KS][4];
#pragma unroll
    for (int ks = 0; ks < KG; ++ks) ldA8(la[ks], Xs, 0, ks, lane);
#pragma unroll
    for (int ks = 0; ks < KS; ++ks) ldsm4t(xa[ks], Ps + ((lane >> 3) & 1) * 2048 + (ks * 16 + (lane & 7) + cl) * 16);
    meet();
    if (t0 + step < tiles) copy(t0 + step);
    if (!len) continue;
    // the centre norm, triangleOutK's 32-lane tree over the fragments: a lane has 32 of the 128 channels of rows g and g + 8
    float m[2], inv[2];
#pragma unroll
    for (int h = 0; h < 2; ++h) {
      auto sum = [&](auto f) {
        float s[2][2][2] = {};
#pragma unroll
        for (int ks = 0; ks < KS; ++ks)
#pragma unroll
          for (int e = 0; e < 2; ++e) { const float2 v = bf2(xa[ks][h + 2 * e]); s[ks & 1][e][0] = f(s[ks & 1][e][0], v.x); s[ks & 1][e][1] = f(s[ks & 1][e][1], v.y); }
        float a = (s[0][0][0] + s[1][0][0]) + (s[0][1][0] + s[1][1][0]), b = (s[0][0][1] + s[1][0][1]) + (s[0][1][1] + s[1][1][1]);
        a += __shfl_xor_sync(~0u, a, 2); b += __shfl_xor_sync(~0u, b, 2);
        a += __shfl_xor_sync(~0u, a, 1); b += __shfl_xor_sync(~0u, b, 1);
        return a + b;
      };
      const float mean = sum([](float s, float v) { return s + v; }) / C;
      m[h] = mean;
      inv[h] = rsqrtf(sum([=](float s, float v) { const float d = v - mean; return fmaf(d, d, s); }) / C + 1e-5f);
    }
#pragma unroll
    for (int ks = 0; ks < KS; ++ks)
#pragma unroll
      for (int e = 0; e < 2; ++e) {
        const int k = ks * 16 + e * 8 + tig * 2;
        const float2 s = *reinterpret_cast<const float2*>(cn + k), o = *reinterpret_cast<const float2*>(cn + C + k);
#pragma unroll
        for (int h = 0; h < 2; ++h) {
          const float2 v = bf2(xa[ks][h + 2 * e]);
          const half2 y = __floats2half2_rn((v.x - m[h]) * inv[h] * s.x + o.x, (v.y - m[h]) * inv[h] * s.y + o.y);
          xa[ks][h + 2 * e] = *reinterpret_cast<const uint32_t*>(&y);
        }
      }
#pragma unroll
    for (int q = 0; q < 4; ++q) {                              // 32 output columns
      float gl[4][4] = {}, acc[4][4] = {};
#pragma unroll
      for (int ks = 0; ks < KG; ++ks)
#pragma unroll
        for (int e = 0; e < 2; ++e) {
          uint32_t f[4];
          ldB8(f, Wg, q * 32 + e * 16, ks, lane);
          mma8fLegacy(gl[2 * e], la[ks], f[0], f[1]); mma8fLegacy(gl[2 * e + 1], la[ks], f[2], f[3]);
        }
      uint32_t gw[4];                                          // column pair: row g low, row g + 8 high
#pragma unroll
      for (int s = 0; s < 4; ++s) {
        float v[4];
#pragma unroll
        for (int e = 0; e < 4; ++e) v[e] = gl[s][e] * alpha;
        uint32_t lo, hi;
        if (direct) {
          lo = __nv_cvt_float2_to_fp8x2(make_float2(v[0], v[1]), __NV_SATFINITE, __NV_E4M3);
          hi = __nv_cvt_float2_to_fp8x2(make_float2(v[2], v[3]), __NV_SATFINITE, __NV_E4M3);
        } else {
          const half2 a = __floats2half2_rn(v[0], v[1]), b = __floats2half2_rn(v[2], v[3]);
          lo = h2e4(*reinterpret_cast<const uint32_t*>(&a)); hi = h2e4(*reinterpret_cast<const uint32_t*>(&b));
        }
        gw[s] = (lo & 0xFFFFu) | hi << 16;
      }
      turn(gw);
#pragma unroll
      for (int ks = 0; ks < KS; ++ks)
#pragma unroll
        for (int e = 0; e < 2; ++e) {
          uint32_t f[4];
          ldsm4t(f, Ws + q * C * 32 + wo(ks * 16 + kl, e * 16 + cl));
          mma16816(acc[2 * e], xa[ks], f[0], f[1]); mma16816(acc[2 * e + 1], xa[ks], f[2], f[3]);
        }
#pragma unroll
      for (int h = 0; h < 2; ++h) {
        uint32_t ov[2][4];                                     // [e][s]: column 2 s + e of the lane's eight
#pragma unroll
        for (int e = 0; e < 2; ++e) {
#pragma unroll
          for (int s = 0; s < 4; ++s) ov[e][s] = __float_as_uint(acc[s][2 * h + e]);
          turn(ov[e]);
        }
        if (g + 8 * h >= len) continue;
        const uint32_t ps[4] = {res[h][q].x, res[h][q].y, res[h][q].z, res[h][q].w};
        uint32_t o[4];
#pragma unroll
        for (int s = 0; s < 4; ++s) {
          const __half2_raw r = __nv_cvt_fp8x2_to_halfraw2((__nv_fp8x2_storage_t)(h ? gw[s] >> 16 : gw[s] & 0xFFFFu), __NV_E4M3);
          const float2 l = __half22float2(*reinterpret_cast<const half2*>(&r));
          float2 v = bf2(ps[s]);
          v.x += __uint_as_float(ov[0][s]) * sigmH(l.x); v.y += __uint_as_float(ov[1][s]) * sigmH(l.y);
          const __nv_bfloat162 b = __floats2bfloat162_rn(v.x, v.y);
          o[s] = *reinterpret_cast<const uint32_t*>(&b);
        }
        *reinterpret_cast<uint4*>(pr + (g + 8 * h) * C + q * 32 + tig * 8) = make_uint4(o[0], o[1], o[2], o[3]);
      }
    }
    __syncwarp();                                              // (every lane's fragments read before the next tile's rows)
  }
#endif
}

#if LF_TOUT_TIN_G8 || LF_TOUT_GIN_P16
constexpr size_t TTG_WG = 32768, TTG_CN = TTG_WG + 16384, TTG_PS = TTG_CN + 1024, TTG_XS = TTG_PS + TOG_WARPS * 4096;
static_assert(TTG_XS + TOG_WARPS * 2048 == f8a::toutTinG8Smem(), "fp8pair.h's size");
#endif

#if LF_TOUT_TIN_G8
// Fused outgoing triOutG8K + incoming triIn8K (transposed contraction prodT[c][j][i] = pb[c][i][j]).
// Non-persistent 8-warp (128 rows/CTA) GigaThread wavefront schedule preserves DRAM-row coalescing across
// 128 output planes of aIn/bIn while eliminating the 502 MB pair GDDR6 reload between outgoing and incoming
// triangles (0 extra VRAM, 0 B stack / 0 B spills on sm_89 & sm_120, 100% bit-exact).
__global__ void __launch_bounds__(TOG_WARPS * 32, 1) toutTinG8K(
    const __nv_bfloat16* __restrict__ prodT,
    const float* __restrict__ cnScale, const float* __restrict__ cnOffset,
    const half* __restrict__ Wo,
    const float* __restrict__ lnScale, const float* __restrict__ lnOffset,
    const F8* __restrict__ Wg8, float alphaOut,
    __nv_bfloat16* __restrict__ pair,
    const float* __restrict__ mask,
    const float* __restrict__ inLnScale, const float* __restrict__ inLnOffset,
    const F8* __restrict__ WtIn8, float alphaIn,
    F8* __restrict__ aIn, F8* __restrict__ bIn,
    int n, int np) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ == 1200 || (LF_TRIOUT_G8_SM89 && __CUDA_ARCH__ == 890)) && LF_P8_DEVICE
  constexpr int C = 128, NTH = TOG_WARPS * 32, KS = C / 16, KG = C / 32;
  constexpr int NC = 16, CH = 8, LDT = 128 + 8;
  constexpr size_t WST = (size_t)2 * NC * C;
  extern __shared__ __align__(16) unsigned char smem[];
  half* Ws = reinterpret_cast<half*>(smem);
  unsigned char* Wg = smem + TTG_WG;
  float* cn = reinterpret_cast<float*>(smem + TTG_CN);
  const int tid = (int)threadIdx.x, warp = tid >> 5, lane = tid & 31, g = lane >> 2, tig = lane & 3;
  unsigned char* Ps = smem + TTG_PS + warp * 4096;
  unsigned char* Xs = smem + TTG_XS + warp * 2048;
  auto wo = [](int k, int c) { return k * 32 + (c ^ (((k >> 1) & 3) << 3)); };

  const unsigned per = ((unsigned)n + 15) / 16, tiles = per * (unsigned)n;
  const size_t plane = (size_t)np * np, rowStride = (size_t)n * C;
  const int grp = warp >> 2, t4 = tid & 127, cw = (t4 & 7) >> 1, ch = t4 & 1;

  for (int t = tid; t < 4 * C * 4; t += NTH) {
    const int k = t >> 2, c = (t & 3) * 8;
    cpAsync16(Ws + wo(k, c), Wo + (size_t)k * 32 + c, true);
  }
  for (int t = tid; t < C * (C / 16); t += NTH) {
    const int r = t >> 3, c = (t & 7) * 16;
    cpAsync16(Wg + swx8(r, c), Wg8 + (size_t)r * C + c, true);
  }
  {
    const unsigned u = blockIdx.x * TOG_WARPS + grp * 4 + cw, uj = u / per;
    const bool ok = u < tiles;
    const __nv_bfloat16* src = prodT + (ok ? (size_t)uj * np + (u - uj * per) * 16 + ch * 8 : 0) + (size_t)(t4 >> 3) * plane;
    unsigned char* dst = smem + TTG_PS + (grp * 4 + cw) * 4096 + ch * 2048 + (t4 >> 3) * 16;
#pragma unroll
    for (int it = 0; it < C / 16; ++it) cpAsync16(dst + it * 256, src + (size_t)(it * 16) * plane, ok);
  }
  cpCommit();
  if (tid < C) { cn[tid] = cnScale[tid]; cn[C + tid] = cnOffset[tid]; }

  const unsigned t = blockIdx.x * TOG_WARPS + warp, jCoord = t / per, i0 = (t - jCoord * per) * 16;
  const int len = t >= tiles ? 0 : (i0 + 16 > (unsigned)n ? n - (int)i0 : 16);
  __nv_bfloat16* pr = pair + (len ? ((size_t)i0 * n + jCoord) * C : 0);
  uint4 res[2][4] = {};
#pragma unroll
  for (int h = 0; h < 2; ++h) {
    if (g + 8 * h < len) {
#pragma unroll
      for (int q = 0; q < 4; ++q)
        res[h][q] = *reinterpret_cast<const uint4*>(pr + (size_t)(g + 8 * h) * rowStride + q * 32 + tig * 8);
    }
  }
  if (len) {
    float4 sc[8], of[8];
    ln8Weights(lnScale, lnOffset, lane, sc, of);
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      sc[i].x *= XN_SCALE; sc[i].y *= XN_SCALE; sc[i].z *= XN_SCALE; sc[i].w *= XN_SCALE;
      of[i].x *= XN_SCALE; of[i].y *= XN_SCALE; of[i].z *= XN_SCALE; of[i].w *= XN_SCALE;
    }
    ln8Rows8<16, 1>([&](int r) {
      const bool ok = r < len;
      const __nv_bfloat16* x = pr + (ok ? (size_t)r * rowStride : 0);
      return [=](int c) { return ok ? *reinterpret_cast<const uint2*>(x + c) : make_uint2(0u, 0u); };
    }, sc, of, 0, lane, [&](int r, int c, float4 y) {
      const uint32_t lo = __nv_cvt_float2_to_fp8x2(make_float2(y.x, y.y), __NV_SATFINITE, __NV_E4M3);
      const uint32_t hi = __nv_cvt_float2_to_fp8x2(make_float2(y.z, y.w), __NV_SATFINITE, __NV_E4M3);
      *reinterpret_cast<uint32_t*>(Xs + swx8(r, c)) = (lo & 0xFFFFu) | (hi << 16);
    });
  }
  cpWait<0>();
  __syncthreads();

  const int kl = ((lane >> 3) & 1) * 8 + (lane & 7), cl = (lane >> 4) * 8;
  auto turn = [&](uint32_t (&w)[4]) {
    const bool o1 = lane & 1, o2 = lane & 2;
    const uint32_t r0 = __shfl_xor_sync(~0u, o1 ? w[0] : w[1], 1), r1 = __shfl_xor_sync(~0u, o1 ? w[2] : w[3], 1);
    if (o1) { w[0] = r0; w[2] = r1; } else { w[1] = r0; w[3] = r1; }
    const uint32_t s0 = __shfl_xor_sync(~0u, o2 ? w[0] : w[2], 2), s1 = __shfl_xor_sync(~0u, o2 ? w[1] : w[3], 2);
    if (o2) { w[0] = s0; w[1] = s1; } else { w[2] = s0; w[3] = s1; }
  };
  auto bf2 = [](uint32_t w) { return __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&w)); };

  uint32_t la[KG][4], xa[KS][4];
  if (len) {
#pragma unroll
    for (int ks = 0; ks < KG; ++ks) ldA8(la[ks], Xs, 0, ks, lane);
#pragma unroll
    for (int ks = 0; ks < KS; ++ks) ldsm4t(xa[ks], Ps + ((lane >> 3) & 1) * 2048 + (ks * 16 + (lane & 7) + cl) * 16);
    float m[2], inv[2];
#pragma unroll
    for (int h = 0; h < 2; ++h) {
      auto sum = [&](auto f) {
        float s[2][2][2] = {};
#pragma unroll
        for (int ks = 0; ks < KS; ++ks)
#pragma unroll
          for (int e = 0; e < 2; ++e) { const float2 v = bf2(xa[ks][h + 2 * e]); s[ks & 1][e][0] = f(s[ks & 1][e][0], v.x); s[ks & 1][e][1] = f(s[ks & 1][e][1], v.y); }
        float a = (s[0][0][0] + s[1][0][0]) + (s[0][1][0] + s[1][1][0]), b = (s[0][0][1] + s[1][0][1]) + (s[0][1][1] + s[1][1][1]);
        a += __shfl_xor_sync(~0u, a, 2); b += __shfl_xor_sync(~0u, b, 2);
        a += __shfl_xor_sync(~0u, a, 1); b += __shfl_xor_sync(~0u, b, 1);
        return a + b;
      };
      const float mean = sum([](float s, float v) { return s + v; }) / C;
      m[h] = mean;
      inv[h] = rsqrtf(sum([=](float s, float v) { const float d = v - mean; return fmaf(d, d, s); }) / C + 1e-5f);
    }
#pragma unroll
    for (int ks = 0; ks < KS; ++ks)
#pragma unroll
      for (int e = 0; e < 2; ++e) {
        const int k = ks * 16 + e * 8 + tig * 2;
        const float2 s = *reinterpret_cast<const float2*>(cn + k), o = *reinterpret_cast<const float2*>(cn + C + k);
#pragma unroll
        for (int h = 0; h < 2; ++h) {
          const float2 v = bf2(xa[ks][h + 2 * e]);
          const half2 y = __floats2half2_rn((v.x - m[h]) * inv[h] * s.x + o.x, (v.y - m[h]) * inv[h] * s.y + o.y);
          xa[ks][h + 2 * e] = *reinterpret_cast<const uint32_t*>(&y);
        }
      }
#pragma unroll
    for (int q = 0; q < 4; ++q) {
      float gl[4][4] = {}, acc[4][4] = {};
#pragma unroll
      for (int ks = 0; ks < KG; ++ks)
#pragma unroll
        for (int e = 0; e < 2; ++e) {
          uint32_t f[4]; ldB8(f, Wg, q * 32 + e * 16, ks, lane);
          mma8f(gl[2 * e], la[ks], f[0], f[1]); mma8f(gl[2 * e + 1], la[ks], f[2], f[3]);
        }
      uint32_t gw[4];
#pragma unroll
      for (int s = 0; s < 4; ++s) {
        const half2 a = __floats2half2_rn(gl[s][0] * alphaOut, gl[s][1] * alphaOut);
        const half2 b = __floats2half2_rn(gl[s][2] * alphaOut, gl[s][3] * alphaOut);
        gw[s] = (h2e4(*reinterpret_cast<const uint32_t*>(&a)) & 0xFFFFu) | (h2e4(*reinterpret_cast<const uint32_t*>(&b)) << 16);
      }
      turn(gw);
#pragma unroll
      for (int ks = 0; ks < KS; ++ks)
#pragma unroll
        for (int e = 0; e < 2; ++e) {
          uint32_t f[4]; ldsm4t(f, Ws + q * C * 32 + wo(ks * 16 + kl, e * 16 + cl));
          mma16816(acc[2 * e], xa[ks], f[0], f[1]); mma16816(acc[2 * e + 1], xa[ks], f[2], f[3]);
        }
#pragma unroll
      for (int h = 0; h < 2; ++h) {
        uint32_t ov[2][4];
#pragma unroll
        for (int e = 0; e < 2; ++e) {
#pragma unroll
          for (int s = 0; s < 4; ++s) ov[e][s] = __float_as_uint(acc[s][2 * h + e]);
          turn(ov[e]);
        }
        if (g + 8 * h >= len) continue;
        const uint32_t ps[4] = {res[h][q].x, res[h][q].y, res[h][q].z, res[h][q].w};
        uint32_t o[4];
#pragma unroll
        for (int s = 0; s < 4; ++s) {
          const __half2_raw r = __nv_cvt_fp8x2_to_halfraw2((__nv_fp8x2_storage_t)(h ? gw[s] >> 16 : gw[s] & 0xFFFFu), __NV_E4M3);
          const float2 l = __half22float2(*reinterpret_cast<const half2*>(&r));
          float2 v = bf2(ps[s]);
          v.x += __uint_as_float(ov[0][s]) * sigmH(l.x); v.y += __uint_as_float(ov[1][s]) * sigmH(l.y);
          const __nv_bfloat162 b = __floats2bfloat162_rn(v.x, v.y);
          o[s] = *reinterpret_cast<const uint32_t*>(&b);
        }
        *reinterpret_cast<uint4*>(pr + (size_t)(g + 8 * h) * rowStride + q * 32 + tig * 8) = make_uint4(o[0], o[1], o[2], o[3]);
      }
    }
    __syncwarp();
    float4 sc[8], of[8];
    ln8Weights(inLnScale, inLnOffset, lane, sc, of);
    ln8Rows8<16, 1>([&](int r) {
      const bool ok = r < len;
      const __nv_bfloat16* x = pr + (ok ? (size_t)r * rowStride : 0);
      return [=](int c) { return ok ? *reinterpret_cast<const uint2*>(x + c) : make_uint2(0u, 0u); };
    }, sc, of, 0, lane, [&](int r, int c, float4 y) {
      const uint32_t lo = __nv_cvt_float2_to_fp8x2(make_float2(y.x * XN_SCALE, y.y * XN_SCALE), __NV_SATFINITE, __NV_E4M3);
      const uint32_t hi = __nv_cvt_float2_to_fp8x2(make_float2(y.z * XN_SCALE, y.w * XN_SCALE), __NV_SATFINITE, __NV_E4M3);
      *reinterpret_cast<uint32_t*>(Xs + swx8(r, c)) = (lo & 0xFFFFu) | (hi << 16);
    });
    __syncwarp();
#pragma unroll
    for (int ks = 0; ks < KG; ++ks) ldA8(la[ks], Xs, 0, ks, lane);
  }
  __syncthreads();

  auto W0 = [&](int s) { return smem + s * WST; };
  auto W1 = [&](int s) { return smem + s * WST + NC * C; };
  F8* Ta = reinterpret_cast<F8*>(smem + 2 * WST);
  F8* Tb = Ta + CH * LDT;
  const int wIsG = tid >> 7, wIdx = tid & 127, wNn = wIdx >> 3, wCc = (wIdx & 7) * 16, wSw = swx8(wNn, wCc);
  auto issueW = [&](int jStep, int st) {
    cpAsync16((wIsG ? W1(st) : W0(st)) + wSw, WtIn8 + ((size_t)(wIsG ? 16 + jStep : jStep) * NC + wNn) * C + wCc, true);
    cpCommit();
  };
  const float m0 = (g < len) ? (mask ? __ldg(mask + (size_t)(i0 + g) * n + jCoord) : 1.f) : 0.f;
  const float m1 = (g + 8 < len) ? (mask ? __ldg(mask + (size_t)(i0 + g + 8) * n + jCoord) : 1.f) : 0.f;
  const int stIsB = tid >> 7, stCh = (tid >> 4) & 7, stR8 = (tid & 15) * 8;
  const unsigned stTw = blockIdx.x * TOG_WARPS + (stR8 >> 4);
  const bool stOk = stTw < tiles;
  const unsigned stJ = stOk ? stTw / per : 0u;
  const unsigned stI = stOk ? (stTw - stJ * per) * 16u + (unsigned)(stR8 & 8) : 0u;
  const size_t stOff = (size_t)stJ * np + stI;
  const int lr0 = warp * 16 + g, lr1 = lr0 + 8;
  issueW(0, 0);
  int st = 0;
#pragma unroll 1
  for (int jStep = 0; jStep < 16; ++jStep) {
    cpWait<0>();
    __syncthreads();
    if (jStep + 1 < 16) issueW(jStep + 1, st ^ 1);
    if (len) {
      const unsigned char *w0 = W0(st), *w1 = W1(st);
      float p[2][4] = {}, q[2][4] = {};
#pragma unroll
      for (int ks = 0; ks < KG; ++ks) {
        uint32_t f0[4], f1[4];
        ldB8(f0, w0, 0, ks, lane); ldB8(f1, w1, 0, ks, lane);
        mma8f(p[0], la[ks], f0[0], f0[1]); mma8f(p[1], la[ks], f0[2], f0[3]);
        mma8f(q[0], la[ks], f1[0], f1[1]); mma8f(q[1], la[ks], f1[2], f1[3]);
      }
#pragma unroll
      for (int nt = 0; nt < 2; ++nt) {
        const int ch = nt * 4 + tig;
        Ta[ch * LDT + lr0] = F8((p[nt][0] * alphaIn) * sigmH(q[nt][0] * alphaIn) * m0);
        Tb[ch * LDT + lr0] = F8((p[nt][1] * alphaIn) * sigmH(q[nt][1] * alphaIn) * m0);
        Ta[ch * LDT + lr1] = F8((p[nt][2] * alphaIn) * sigmH(q[nt][2] * alphaIn) * m1);
        Tb[ch * LDT + lr1] = F8((p[nt][3] * alphaIn) * sigmH(q[nt][3] * alphaIn) * m1);
      }
    }
    __syncthreads();
    if (stOk) {
      const size_t at = (size_t)(jStep * CH + stCh) * plane + stOff;
      *reinterpret_cast<uint2*>((stIsB ? bIn : aIn) + at) = *reinterpret_cast<const uint2*>((stIsB ? Tb : Ta) + stCh * LDT + stR8);
    }
    st ^= 1;
  }
#endif
}
#endif

#if LF_TOUT_GIN_P16
// Fused incoming triOutG8K (direct=true, row-major pair) + row gp12::gridInP16K<true, true, H> (tr=false, swap=false).
// Eliminates the 502 MB pair GDDR6 reload and bias memset between incoming triangle and row grid attention.
// Bit-exact (0 ULP) on pair, out (q8 + g16), k8, vt8, bias; 0 B stack / 0 B spills on sm_89 & sm_120.
template <bool H>
__global__ void __launch_bounds__(TOG_WARPS * 32, 1) toutGinP16K(
    const __nv_bfloat16* __restrict__ prod,
    const float* __restrict__ cnScale, const float* __restrict__ cnOffset,
    const half* __restrict__ Wo,
    const float* __restrict__ lnScale, const float* __restrict__ lnOffset,
    const F8* __restrict__ Wg8, float alphaOut,
    __nv_bfloat16* __restrict__ pair,
    const float* __restrict__ gLnScale, const float* __restrict__ gLnOffset,
    const half* __restrict__ Wq, const half* __restrict__ Wb,
    const float* __restrict__ qb,
    half* __restrict__ out, uint8_t* __restrict__ k8, uint8_t* __restrict__ vt8,
    half* __restrict__ bias, int heads, int stride, float q8s,
    int n, int np, unsigned* __restrict__ pvOvf
#if LF_VSMOOTH_SM89
    , const float* __restrict__ vCorr = nullptr
#endif
    ) {
#if defined(__CUDA_ARCH__) && LF_TRIOUT_G8_SM89 && __CUDA_ARCH__ == 890 && LF_P8_DEVICE
  if constexpr (H && !LF_P8H_DEVICE) return;
  constexpr int C = 128, NTH = TOG_WARPS * 32, KS = C / 16, KG = C / 32, NQ = 512, WQ = 128, NC = 64, CHUNKS = 8;
  constexpr int QSTRIDE = f8a::TOUT_GIN_QSTRIDE, GOFF = f8a::TOUT_GIN_GOFF;
  constexpr size_t GSTAGE = (size_t)C * NC * 2;
  extern __shared__ __align__(16) unsigned char smem[];
  half* Ws = reinterpret_cast<half*>(smem);
  unsigned char* Wg = smem + TTG_WG;
  float* cn = reinterpret_cast<float*>(smem + TTG_CN);
  const int tid = (int)threadIdx.x, warp = tid >> 5, lane = tid & 31, g = lane >> 2, tig = lane & 3;
  unsigned char* Ps = smem + TTG_PS + warp * 4096;
  unsigned char* Xs = smem + TTG_XS + warp * 2048;
  auto wo = [](int k, int c) { return k * 32 + (c ^ (((k >> 1) & 3) << 3)); };

  const unsigned per = ((unsigned)n + 15) / 16, tiles = per * (unsigned)n, nk = ((unsigned)n + 63u) & ~63u;
  const size_t plane = (size_t)np * np;
  const int grp = warp >> 2, t4 = tid & 127, cw = (t4 & 7) >> 1, ch = t4 & 1;

  for (int t = tid; t < 4 * C * 4; t += NTH) {
    const int k = t >> 2, c = (t & 3) * 8;
    cpAsync16(Ws + wo(k, c), Wo + (size_t)k * 32 + c, true);
  }
  for (int t = tid; t < C * (C / 16); t += NTH) {
    const int r = t >> 3, c = (t & 7) * 16;
    cpAsync16(Wg + swx8(r, c), Wg8 + (size_t)r * C + c, true);
  }
  {
    const unsigned u = blockIdx.x * TOG_WARPS + grp * 4 + cw, ui = u / per;
    const bool ok = u < tiles;
    const __nv_bfloat16* src = prod + (ok ? (size_t)ui * np + (u - ui * per) * 16 + ch * 8 : 0) + (size_t)(t4 >> 3) * plane;
    unsigned char* dst = smem + TTG_PS + (grp * 4 + cw) * 4096 + ch * 2048 + (t4 >> 3) * 16;
#pragma unroll
    for (int it = 0; it < C / 16; ++it) cpAsync16(dst + it * 256, src + (size_t)(it * 16) * plane, ok);
  }
  cpCommit();
  if (tid < C) { cn[tid] = cnScale[tid]; cn[C + tid] = cnOffset[tid]; }

  const unsigned t = blockIdx.x * TOG_WARPS + warp;
  const bool live = t < tiles;
  const unsigned gr = live ? t / per : 0u, p0 = live ? (t - gr * per) * 16u : 0u;
  const int len = !live ? 0 : (p0 + 16u > (unsigned)n ? n - (int)p0 : 16);
  __nv_bfloat16* pr = pair + (len ? ((size_t)gr * n + p0) * C : 0);
  uint4 res[2][4] = {};
#pragma unroll
  for (int h = 0; h < 2; ++h) {
    if (g + 8 * h < len) {
#pragma unroll
      for (int q = 0; q < 4; ++q)
        res[h][q] = *reinterpret_cast<const uint4*>(pr + (g + 8 * h) * C + q * 32 + tig * 8);
    }
  }
  if (len) {
    float4 sc[8], of[8];
    ln8Weights(lnScale, lnOffset, lane, sc, of);
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      sc[i].x *= XN_SCALE; sc[i].y *= XN_SCALE; sc[i].z *= XN_SCALE; sc[i].w *= XN_SCALE;
      of[i].x *= XN_SCALE; of[i].y *= XN_SCALE; of[i].z *= XN_SCALE; of[i].w *= XN_SCALE;
    }
    ln8Rows8<16, 1>([&](int r) {
      const bool ok = r < len;
      const __nv_bfloat16* x = pr + (ok ? r * C : 0);
      return [=](int c) { return ok ? *reinterpret_cast<const uint2*>(x + c) : make_uint2(0u, 0u); };
    }, sc, of, 0, lane, [&](int r, int c, float4 y) {
      const uint32_t lo = __nv_cvt_float2_to_fp8x2(make_float2(y.x, y.y), __NV_SATFINITE, __NV_E4M3);
      const uint32_t hi = __nv_cvt_float2_to_fp8x2(make_float2(y.z, y.w), __NV_SATFINITE, __NV_E4M3);
      *reinterpret_cast<uint32_t*>(Xs + swx8(r, c)) = (lo & 0xFFFFu) | (hi << 16);
    });
  }
  cpWait<0>();
  __syncthreads();

  const int kl = ((lane >> 3) & 1) * 8 + (lane & 7), cl = (lane >> 4) * 8;
  auto turn = [&](uint32_t (&w)[4]) {
    const bool o1 = lane & 1, o2 = lane & 2;
    const uint32_t r0 = __shfl_xor_sync(~0u, o1 ? w[0] : w[1], 1), r1 = __shfl_xor_sync(~0u, o1 ? w[2] : w[3], 1);
    if (o1) { w[0] = r0; w[2] = r1; } else { w[1] = r0; w[3] = r1; }
    const uint32_t s0 = __shfl_xor_sync(~0u, o2 ? w[0] : w[2], 2), s1 = __shfl_xor_sync(~0u, o2 ? w[1] : w[3], 2);
    if (o2) { w[0] = s0; w[1] = s1; } else { w[2] = s0; w[3] = s1; }
  };
  auto bf2 = [](uint32_t w) { return __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&w)); };

  uint32_t xa[KS][4];
  if (len) {
    uint32_t la[KG][4];
#pragma unroll
    for (int ks = 0; ks < KG; ++ks) ldA8(la[ks], Xs, 0, ks, lane);
#pragma unroll
    for (int ks = 0; ks < KS; ++ks) ldsm4t(xa[ks], Ps + ((lane >> 3) & 1) * 2048 + (ks * 16 + (lane & 7) + cl) * 16);
    float m[2], inv[2];
#pragma unroll
    for (int h = 0; h < 2; ++h) {
      auto sum = [&](auto f) {
        float s[2][2][2] = {};
#pragma unroll
        for (int ks = 0; ks < KS; ++ks)
#pragma unroll
          for (int e = 0; e < 2; ++e) { const float2 v = bf2(xa[ks][h + 2 * e]); s[ks & 1][e][0] = f(s[ks & 1][e][0], v.x); s[ks & 1][e][1] = f(s[ks & 1][e][1], v.y); }
        float a = (s[0][0][0] + s[1][0][0]) + (s[0][1][0] + s[1][1][0]), b = (s[0][0][1] + s[1][0][1]) + (s[0][1][1] + s[1][1][1]);
        a += __shfl_xor_sync(~0u, a, 2); b += __shfl_xor_sync(~0u, b, 2);
        a += __shfl_xor_sync(~0u, a, 1); b += __shfl_xor_sync(~0u, b, 1);
        return a + b;
      };
      const float mean = sum([](float s, float v) { return s + v; }) / C;
      m[h] = mean;
      inv[h] = rsqrtf(sum([=](float s, float v) { const float d = v - mean; return fmaf(d, d, s); }) / C + 1e-5f);
    }
#pragma unroll
    for (int ks = 0; ks < KS; ++ks)
#pragma unroll
      for (int e = 0; e < 2; ++e) {
        const int k = ks * 16 + e * 8 + tig * 2;
        const float2 s = *reinterpret_cast<const float2*>(cn + k), o = *reinterpret_cast<const float2*>(cn + C + k);
#pragma unroll
        for (int h = 0; h < 2; ++h) {
          const float2 v = bf2(xa[ks][h + 2 * e]);
          const half2 y = __floats2half2_rn((v.x - m[h]) * inv[h] * s.x + o.x, (v.y - m[h]) * inv[h] * s.y + o.y);
          xa[ks][h + 2 * e] = *reinterpret_cast<const uint32_t*>(&y);
        }
      }
#pragma unroll
    for (int q = 0; q < 4; ++q) {
      float gl[4][4] = {}, acc[4][4] = {};
#pragma unroll
      for (int ks = 0; ks < KG; ++ks)
#pragma unroll
        for (int e = 0; e < 2; ++e) {
          uint32_t f[4]; ldB8(f, Wg, q * 32 + e * 16, ks, lane);
          mma8f(gl[2 * e], la[ks], f[0], f[1]); mma8f(gl[2 * e + 1], la[ks], f[2], f[3]);
        }
      uint32_t gw[4];
#pragma unroll
      for (int s = 0; s < 4; ++s) {
        const uint32_t lo = __nv_cvt_float2_to_fp8x2(make_float2(gl[s][0] * alphaOut, gl[s][1] * alphaOut), __NV_SATFINITE, __NV_E4M3);
        const uint32_t hi = __nv_cvt_float2_to_fp8x2(make_float2(gl[s][2] * alphaOut, gl[s][3] * alphaOut), __NV_SATFINITE, __NV_E4M3);
        gw[s] = (lo & 0xFFFFu) | (hi << 16);
      }
      turn(gw);
#pragma unroll
      for (int ks = 0; ks < KS; ++ks)
#pragma unroll
        for (int e = 0; e < 2; ++e) {
          uint32_t f[4]; ldsm4t(f, Ws + q * C * 32 + wo(ks * 16 + kl, e * 16 + cl));
          mma16816(acc[2 * e], xa[ks], f[0], f[1]); mma16816(acc[2 * e + 1], xa[ks], f[2], f[3]);
        }
#pragma unroll
      for (int h = 0; h < 2; ++h) {
        uint32_t ov[2][4];
#pragma unroll
        for (int e = 0; e < 2; ++e) {
#pragma unroll
          for (int s = 0; s < 4; ++s) ov[e][s] = __float_as_uint(acc[s][2 * h + e]);
          turn(ov[e]);
        }
        if (g + 8 * h >= len) continue;
        const uint32_t ps[4] = {res[h][q].x, res[h][q].y, res[h][q].z, res[h][q].w};
        uint32_t o[4];
#pragma unroll
        for (int s = 0; s < 4; ++s) {
          const __half2_raw r = __nv_cvt_fp8x2_to_halfraw2((__nv_fp8x2_storage_t)(h ? gw[s] >> 16 : gw[s] & 0xFFFFu), __NV_E4M3);
          const float2 l = __half22float2(*reinterpret_cast<const half2*>(&r));
          float2 v = bf2(ps[s]);
          v.x += __uint_as_float(ov[0][s]) * sigmH(l.x); v.y += __uint_as_float(ov[1][s]) * sigmH(l.y);
          const __nv_bfloat162 b = __floats2bfloat162_rn(v.x, v.y);
          o[s] = *reinterpret_cast<const uint32_t*>(&b);
        }
        *reinterpret_cast<uint4*>(pr + (g + 8 * h) * C + q * 32 + tig * 8) = make_uint4(o[0], o[1], o[2], o[3]);
      }
    }
  }
  __syncthreads();

  unsigned char* Xs16 = smem + 2 * GSTAGE + warp * 16 * C * 2;
  unsigned char* Ys   = smem + 2 * GSTAGE + warp * 16 * NC * 2;
  auto xAt = [](int r, int c) { return r * C * 2 + (((c >> 3) ^ (r & 7)) << 4) + (c & 7) * 2; };
  auto wAt = [](int k, int c) { return k * NC * 2 + (((c >> 3) ^ (k & 7)) << 4); };
  auto yAt16 = [](int r, int c) { return r * NC * 2 + (((c >> 3) ^ (r & 7)) << 4) + (c & 7) * 2; };
  auto yAt8 = [](int r, int c) { return r * NC + (((c >> 4) ^ ((r >> 1) & 3)) << 4) + (c & 15); };
  const int k0 = tid / (NC / 8), c0 = (tid % (NC / 8)) * 8;
  const bool hasBias = bias != nullptr;
  const int items = CHUNKS + (hasBias ? 1 : 0);
  auto issueW = [&](int j, int st) {
    unsigned char* d = smem + st * GSTAGE;
    if (hasBias && j == CHUNKS) {
      const int k = tid >> 1, c = (tid & 1) * 8;
      cpAsync16(d + k * 48 + c * 2, Wb + k * 16 + c, true);
    } else {
#pragma unroll
      for (int it = 0; it < C * (NC / 8) / NTH; ++it) {
        const int k = k0 + it * (NTH / (NC / 8));
        cpAsync16(d + wAt(k, c0), Wq + k * NQ + j * NC + c0, true);
      }
    }
    cpCommit();
  };
  issueW(0, 0);
  {
    float4 sc[8], of[8];
    ln8Weights(gLnScale, gLnOffset, lane, sc, of);
    ln8Rows8<16, 1>([&](int r) {
      const bool ok = r < len;
      const __nv_bfloat16* x = pr + (ok ? r * C : 0);
      return [=](int c) { return ok ? *reinterpret_cast<const uint2*>(x + c) : make_uint2(0u, 0u); };
    }, sc, of, 0, lane, [&](int r, int c, float4 y) {
      const half2 lo = __floats2half2_rn(y.x, y.y), hi = __floats2half2_rn(y.z, y.w);
      *reinterpret_cast<uint2*>(Xs16 + xAt(r, c)) = make_uint2(*reinterpret_cast<const uint32_t*>(&lo), *reinterpret_cast<const uint32_t*>(&hi));
    });
  }
  __syncwarp();
#pragma unroll
  for (int ks = 0; ks < KS; ++ks) ldsm4(xa[ks], Xs16 + xAt(lane & 15, ks * 16 + (lane >> 4) * 8));
  const size_t pos = (size_t)gr * n + p0;
  int st = 0;
#pragma unroll 1
  for (int j = 0; j < CHUNKS; ++j, st ^= 1) {
    cpWait<0>();
    __syncthreads();
    if (j + 1 < items) issueW(j + 1, st ^ 1);
    const unsigned char* w = smem + st * GSTAGE;
    using AT = std::conditional_t<H, uint32_t, float>;
    AT acc[NC / 8][H ? 2 : 4] = {};
    uint32_t f[2][4];
    ldsm4t(f[0], w + wAt(kl, cl));
#pragma unroll
    for (int ks = 0; ks < KS; ++ks) {
#pragma unroll
      for (int n2 = 0; n2 < NC / 16; ++n2) {
        const int cur = (ks * (NC / 16) + n2) & 1;
        if (n2 + 1 < NC / 16) ldsm4t(f[cur ^ 1], w + wAt(ks * 16 + kl, (n2 + 1) * 16 + cl));
        else if (ks + 1 < KS) ldsm4t(f[cur ^ 1], w + wAt((ks + 1) * 16 + kl, cl));
        if constexpr (H) {
#if LF_P8H_DEVICE
          mma16816h(acc[2 * n2], xa[ks], f[cur][0], f[cur][1]);
          mma16816h(acc[2 * n2 + 1], xa[ks], f[cur][2], f[cur][3]);
#endif
        } else {
          mma16816(acc[2 * n2], xa[ks], f[cur][0], f[cur][1]);
          mma16816(acc[2 * n2 + 1], xa[ks], f[cur][2], f[cur][3]);
        }
      }
    }
    if (qb && j * NC >= 3 * WQ) {
#pragma unroll
      for (int nt = 0; nt < NC / 8; ++nt) {
        const float2 qbv = __ldg(reinterpret_cast<const float2*>(qb + j * NC + nt * 8 + tig * 2));
        if constexpr (H) {
          const half2 bh = __floats2half2_rn(qbv.x, qbv.y);
          const half2 h0 = __hadd2(*reinterpret_cast<const half2*>(&acc[nt][0]), bh);
          const half2 h1 = __hadd2(*reinterpret_cast<const half2*>(&acc[nt][1]), bh);
          acc[nt][0] = *reinterpret_cast<const uint32_t*>(&h0);
          acc[nt][1] = *reinterpret_cast<const uint32_t*>(&h1);
        } else {
          acc[nt][0] += qbv.x; acc[nt][1] += qbv.y; acc[nt][2] += qbv.x; acc[nt][3] += qbv.y;
        }
      }
    }
    if constexpr (H) {
      if (pvOvf) {
        uint32_t ca = 0u, cb = 0u, zero = 0u;
        asm volatile("" : "+r"(zero));
#pragma unroll
        for (int nt = 0; nt < NC / 8; ++nt) {
          asm("fma.rn.f16x2 %0, %1, %2, %0;" : "+r"(ca) : "r"(acc[nt][0]), "r"(zero));
          asm("fma.rn.f16x2 %0, %1, %2, %0;" : "+r"(cb) : "r"(acc[nt][1]), "r"(zero));
        }
        if ((g < len && (ca & 0x7FFF7FFFu)) || (g + 8 < len && (cb & 0x7FFF7FFFu))) atomicExch(pvOvf, 1u);
      }
    }
    auto e2 = [](float a, float b) -> uint32_t {
      half2 h = __floats2half2_rn(a, b);
      return __nv_cvt_halfraw2_to_fp8x2(*reinterpret_cast<const __half2_raw*>(&h), __NV_SATFINITE, __NV_E4M3) & 0xFFFFu;
    };
    auto e2h = [](uint32_t h) -> uint32_t {
      __half2_raw r; r.x = (unsigned short)(h & 0xFFFFu); r.y = (unsigned short)(h >> 16);
      return __nv_cvt_halfraw2_to_fp8x2(r, __NV_SATFINITE, __NV_E4M3) & 0xFFFFu;
    };
    const int cc = (j * NC) % WQ;
    if (j * NC < WQ) {
      auto e2q = [q8s](float a, float b) -> uint32_t {
        half2 h = __floats2half2_rn(a, b);
        const float2 x = __half22float2(h);
        h = __floats2half2_rn(x.x * q8s, x.y * q8s);
        return __nv_cvt_halfraw2_to_fp8x2(*reinterpret_cast<const __half2_raw*>(&h), __NV_SATFINITE, __NV_E4M3) & 0xFFFFu;
      };
      auto e2qh = [q8s](uint32_t h) -> uint32_t {
        const float2 x = __half22float2(*reinterpret_cast<const half2*>(&h));
        const half2 b = __floats2half2_rn(x.x * q8s, x.y * q8s);
        return __nv_cvt_halfraw2_to_fp8x2(*reinterpret_cast<const __half2_raw*>(&b), __NV_SATFINITE, __NV_E4M3) & 0xFFFFu;
      };
#pragma unroll
      for (int nt = 0; nt < NC / 8; ++nt) {
        const int c = nt * 8 + tig * 2;
        if constexpr (H) {
          *reinterpret_cast<uint16_t*>(Ys + yAt8(g, c)) = (uint16_t)e2qh(acc[nt][0]);
          *reinterpret_cast<uint16_t*>(Ys + yAt8(g + 8, c)) = (uint16_t)e2qh(acc[nt][1]);
        } else {
          *reinterpret_cast<uint16_t*>(Ys + yAt8(g, c)) = (uint16_t)e2q(acc[nt][0], acc[nt][1]);
          *reinterpret_cast<uint16_t*>(Ys + yAt8(g + 8, c)) = (uint16_t)e2q(acc[nt][2], acc[nt][3]);
        }
      }
      __syncwarp();
#pragma unroll
      for (int i = 0; i < 2; ++i) {
        const int r = i * 8 + g;
        if (r < len) *reinterpret_cast<uint4*>(reinterpret_cast<uint8_t*>(out + (pos + r) * QSTRIDE) + cc + tig * 16) = *reinterpret_cast<const uint4*>(Ys + yAt8(r, tig * 16));
      }
    } else if (j * NC >= 3 * WQ) {
      const int r_base = lane >> 3, c_out = (lane & 7) * 8;
#pragma unroll
      for (int nt = 0; nt < NC / 8; ++nt) {
        const int c = nt * 8 + tig * 2;
        if constexpr (H) {
          *reinterpret_cast<uint32_t*>(Ys + yAt16(g, c)) = acc[nt][0];
          *reinterpret_cast<uint32_t*>(Ys + yAt16(g + 8, c)) = acc[nt][1];
        } else {
          *reinterpret_cast<half2*>(Ys + yAt16(g, c)) = __floats2half2_rn(acc[nt][0], acc[nt][1]);
          *reinterpret_cast<half2*>(Ys + yAt16(g + 8, c)) = __floats2half2_rn(acc[nt][2], acc[nt][3]);
        }
      }
      __syncwarp();
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        const int r = i * 4 + r_base;
        if (r < len) *reinterpret_cast<uint4*>(out + (pos + r) * QSTRIDE + GOFF + cc + c_out) = *reinterpret_cast<const uint4*>(Ys + yAt16(r, c_out));
      }
    } else if (j * NC < 2 * WQ) {
#pragma unroll
      for (int nt = 0; nt < NC / 8; ++nt) {
        const int c = nt * 8 + tig * 2;
        if constexpr (H) {
          *reinterpret_cast<uint16_t*>(Ys + yAt8(g, c)) = (uint16_t)e2h(acc[nt][0]);
          *reinterpret_cast<uint16_t*>(Ys + yAt8(g + 8, c)) = (uint16_t)e2h(acc[nt][1]);
        } else {
          *reinterpret_cast<uint16_t*>(Ys + yAt8(g, c)) = (uint16_t)e2(acc[nt][0], acc[nt][1]);
          *reinterpret_cast<uint16_t*>(Ys + yAt8(g + 8, c)) = (uint16_t)e2(acc[nt][2], acc[nt][3]);
        }
      }
      __syncwarp();
#pragma unroll
      for (int i = 0; i < 2; ++i) {
        const int r = i * 8 + g;
        if (r < len) *reinterpret_cast<uint4*>(k8 + (pos + r) * WQ + cc + tig * 16) = *reinterpret_cast<const uint4*>(Ys + yAt8(r, tig * 16));
      }
    } else {
      const bool odd = g & 1, a = g < len, b = g + 8 < len;
      uint32_t m[NC / 8];
#pragma unroll
      for (int nt = 0; nt < NC / 8; ++nt) {
        uint32_t x, y;
#if LF_VSMOOTH_SM89
        if (vCorr) {
          const float2 vc = __ldg(reinterpret_cast<const float2*>(vCorr + cc + nt * 8 + tig * 2));
          if constexpr (H) {
            const float2 f0 = __half22float2(*reinterpret_cast<const half2*>(&acc[nt][0]));
            const float2 f1 = __half22float2(*reinterpret_cast<const half2*>(&acc[nt][1]));
            x = a ? e2(f0.x - vc.x, f0.y - vc.y) : 0u;
            y = b ? e2(f1.x - vc.x, f1.y - vc.y) : 0u;
          } else {
            x = a ? e2(acc[nt][0] - vc.x, acc[nt][1] - vc.y) : 0u;
            y = b ? e2(acc[nt][2] - vc.x, acc[nt][3] - vc.y) : 0u;
          }
        } else
#endif
        {
          if constexpr (H) { x = a ? e2h(acc[nt][0]) : 0u; y = b ? e2h(acc[nt][1]) : 0u; }
          else { x = a ? e2(acc[nt][0], acc[nt][1]) : 0u; y = b ? e2(acc[nt][2], acc[nt][3]) : 0u; }
        }
        m[nt] = (x & 0xFFu) | (y & 0xFFu) << 8 | (x & 0xFF00u) << 8 | (y & 0xFF00u) << 16;
      }
#pragma unroll
      for (int nt = 0; nt < NC / 8; nt += 2) {
        const uint32_t give = odd ? (m[nt] & 0xFFFFu) | m[nt + 1] << 16 : m[nt] >> 16 | (m[nt + 1] & 0xFFFF0000u);
        const uint32_t got = __shfl_xor_sync(~0u, give, 4);
#pragma unroll
        for (int e = 0; e < 2; ++e) {
          const uint32_t mine = odd ? m[nt + e] >> 16 : m[nt + e] & 0xFFFFu, his = e ? got >> 16 : got & 0xFFFFu;
          const uint32_t lo = odd ? his : mine, hi = odd ? mine : his;
          const uint32_t wd = (lo & 0xFFu) | (hi & 0xFFu) << 8 | (lo & 0xFF00u) << 8 | (hi & 0xFF00u) << 16;
          *reinterpret_cast<uint32_t*>(Ys + ((nt + e) * 8 + tig * 2 + odd) * 16 + (g >> 1) * 4) = wd;
        }
      }
      __syncwarp();
      if (live) {
#pragma unroll
        for (int i = 0; i < 2; ++i) {
          uint8_t* col = vt8 + ((size_t)gr * WQ + cc + i * 32 + lane) * nk;
          *reinterpret_cast<uint4*>(col + p0) = *reinterpret_cast<const uint4*>(Ys + (i * 32 + lane) * 16);
          if (p0 + 16u >= (unsigned)n)
            for (unsigned q = p0 + 16u; q < nk; q += 16u) *reinterpret_cast<uint4*>(col + q) = make_uint4(0, 0, 0, 0);
        }
      }
    }
    __syncwarp();
  }
  if (hasBias) {
    cpWait<0>();
    __syncthreads();
    const half* w = reinterpret_cast<const half*>(smem + st * GSTAGE);
    float acc[2][4] = {};
    uint32_t f[2][4];
    ldsm4t(f[0], w + kl * 24 + cl);
#pragma unroll
    for (int ks = 0; ks < KS; ++ks) {
      const int cur = ks & 1;
      if (ks + 1 < KS) ldsm4t(f[cur ^ 1], w + ((ks + 1) * 16 + kl) * 24 + cl);
      mma16816(acc[0], xa[ks], f[cur][0], f[cur][1]);
    }
    half* Bs = reinterpret_cast<half*>(Ys);
    const half z0 = __float2half(0.f);
    Bs[tig * 40 + g] = g < len ? __float2half(LOG2E * acc[0][0]) : z0;
    Bs[tig * 40 + 20 + g] = g < len ? __float2half(LOG2E * acc[0][1]) : z0;
    Bs[tig * 40 + g + 8] = g + 8 < len ? __float2half(LOG2E * acc[0][2]) : z0;
    Bs[tig * 40 + 20 + g + 8] = g + 8 < len ? __float2half(LOG2E * acc[0][3]) : z0;
    __syncwarp();
    const int h = lane & 7, e = (lane >> 3) * 4;
    if (live && h < heads) {
      half* dst = bias + ((size_t)h * n + gr) * stride;
      if (p0 + (unsigned)e < (unsigned)stride)
        *reinterpret_cast<uint2*>(dst + p0 + e) = *reinterpret_cast<const uint2*>(Bs + h * 20 + e);
      if (p0 + 16u >= (unsigned)n) {
        for (unsigned c = p0 + 16u + (unsigned)e; c < (unsigned)stride; c += 16u)
          *reinterpret_cast<uint2*>(dst + c) = make_uint2(0u, 0u);
      }
    }
  }
#endif
}
#endif
}  // namespace f8k
