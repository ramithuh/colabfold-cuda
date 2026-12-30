// ln8.cuh - the trunk pair's LayerNorm, eight rows a warp at a time (sm_120)
#pragma once
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cstddef>
#include <cstdint>
#include "sm121_0ulp.h"
#if defined(LF_TRIM16_SM89) && LF_TRIM16_SM89
#include <cstring>
#include "trim16.h"
#endif
// LF_LN8 (sm_120, a bf16 pair of 128 channels): the LayerNorm of eight rows a warp at once, a row on four lanes instead of 32. A lane
// takes channels {0..3, 16..19} + 4 t of every 32, so the first and the last two levels of the statistics' add tree are in the
// lane and the two between take 8 shuffles for eight rows: the same tree, the same bytes, as 40 shuffles, 32 two-byte loads and
// stores did, now 8 of eight bytes. emit(r, c, y): the row's channels c .. c + 3. -DLF_LN8=0: a warp a row, as before
#ifndef LF_LN8
#define LF_LN8 1
#endif
#ifndef LF_LN8_SM89
#define LF_LN8_SM89 1
#endif
#ifndef LF_LN8_SM86
#define LF_LN8_SM86 1
#endif
#ifndef LF_LN8_SM80
#define LF_LN8_SM80 1
#endif
#if LF_LN8 && defined(__CUDA_ARCH__) && (__CUDA_ARCH__ == 1200 || (LF_SM121_0ULP_UNLOCK && __CUDA_ARCH__ == 1210) || (LF_LN8_SM89 && __CUDA_ARCH__ == 890) || (LF_LN8_SM86 && __CUDA_ARCH__ == 860) || (LF_LN8_SM80 && __CUDA_ARCH__ == 800))
#define LN8_DEVICE 1
#else
#define LN8_DEVICE 0
#endif
// rowAt(r): row r as a function of a channel (a multiple of four), the uint2 of its four values
#if defined(LF_TRIM16_SM89) && LF_TRIM16_SM89
template <int RPW, int WARPS, bool PRE_TRIM16 = false, class RowAt, class Emit>
#else
template <int RPW, int WARPS, class RowAt, class Emit>
#endif
__device__ __forceinline__ void ln8Rows8(RowAt rowAt, const float4* sc, const float4* of, int warp, int lane, Emit emit) {
  static_assert(RPW % 8 == 0, "eight rows a warp at a time");
  const int b = lane >> 2, t = (lane & 3) * 4;
  for (int base = 0; base < RPW; base += 8) {
    const int r = warp + (base + b) * WARPS;
    auto at = rowAt(r);
    float4 v[8];
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      const uint2 w = at(t + (i & 1) * 16 + (i >> 1) * 32);
      const float2 lo = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&w.x)), hi = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&w.y));
      v[i] = make_float4(lo.x, lo.y, hi.x, hi.y);
    }
    auto tree = [&](float4* s) {                         // s[0], s[1]: the sums over k of channels t .. and t + 16 ..
      float u[4] = { s[0].x + s[1].x, s[0].y + s[1].y, s[0].z + s[1].z, s[0].w + s[1].w };
#pragma unroll
      for (int o = 2; o; o >>= 1)
#pragma unroll
        for (int j = 0; j < 4; ++j) u[j] += __shfl_xor_sync(~0u, u[j], o);
      return (u[0] + u[2]) + (u[1] + u[3]);
    };
    float4 s[2] = { v[0], v[1] };
#pragma unroll
    for (int i = 2; i < 8; ++i) { float4& a = s[i & 1]; a.x += v[i].x; a.y += v[i].y; a.z += v[i].z; a.w += v[i].w; }
    const float mean = tree(s) / 128;
    float4 q[2] = {};
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      float4& a = q[i & 1]; const float d0 = v[i].x - mean, d1 = v[i].y - mean, d2 = v[i].z - mean, d3 = v[i].w - mean;
      a.x += d0 * d0; a.y += d1 * d1; a.z += d2 * d2; a.w += d3 * d3;
    }
    const float inv = rsqrtf(tree(q) / 128 + 1e-5f);
#pragma unroll
#if defined(LF_TRIM16_SM89) && LF_TRIM16_SM89
    for (int i = 0; i < 8; ++i) {
      float z0 = (v[i].x - mean) * inv, z1 = (v[i].y - mean) * inv,
            z2 = (v[i].z - mean) * inv, z3 = (v[i].w - mean) * inv;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ == 890
      if constexpr (PRE_TRIM16) {
        const half2 lo = __floats2half2_rn(trim16::off<true, true>(z0), trim16::off<true, true>(z1));
        const half2 hi = __floats2half2_rn(trim16::off<true, true>(z2), trim16::off<true, true>(z3));
        uint32_t u0, u1;
        memcpy(&u0, &lo, 4); memcpy(&u1, &hi, 4);
        u0 = trim16::row<true, true>(u0); u1 = trim16::row<true, true>(u1);
        half2 q0, q1;
        memcpy(&q0, &u0, 4); memcpy(&q1, &u1, 4);
        const float2 f0 = __half22float2(q0), f1 = __half22float2(q1);
        z0 = f0.x; z1 = f0.y; z2 = f1.x; z3 = f1.y;
      }
#endif
      emit(r, t + (i & 1) * 16 + (i >> 1) * 32,
           make_float4(z0 * sc[i].x + of[i].x, z1 * sc[i].y + of[i].y,
                       z2 * sc[i].z + of[i].z, z3 * sc[i].w + of[i].w));
    }
#else
    for (int i = 0; i < 8; ++i)
      emit(r, t + (i & 1) * 16 + (i >> 1) * 32,
           make_float4((v[i].x - mean) * inv * sc[i].x + of[i].x, (v[i].y - mean) * inv * sc[i].y + of[i].y,
                       (v[i].z - mean) * inv * sc[i].z + of[i].z, (v[i].w - mean) * inv * sc[i].w + of[i].w));
#endif
  }
}
// a lane's scale and offset, word i: channels t + 16 (i & 1) + 32 (i >> 1)
__device__ __forceinline__ void ln8Weights(const float* __restrict__ scale, const float* __restrict__ offset, int lane, float4* sc, float4* of) {
#pragma unroll
  for (int i = 0; i < 8; ++i) {
    const int c = (lane & 3) * 4 + (i & 1) * 16 + (i >> 1) * 32;
    sc[i] = *reinterpret_cast<const float4*>(scale + c); of[i] = *reinterpret_cast<const float4*>(offset + c);
  }
}
// rows rowOf(r) of x, SIZE_MAX a row of zeros
#if defined(LF_TRIM16_SM89) && LF_TRIM16_SM89
template <int RPW, int WARPS, bool PRE_TRIM16 = false, class RowOf, class Emit>
#else
template <int RPW, int WARPS, class RowOf, class Emit>
#endif
__device__ __forceinline__ void ln8Group(const __nv_bfloat16* __restrict__ x, RowOf rowOf, const float* __restrict__ scale,
                                         const float* __restrict__ offset, int warp, int lane, Emit emit) {
  float4 sc[8], of[8];
  ln8Weights(scale, offset, lane, sc, of);
#if defined(LF_TRIM16_SM89) && LF_TRIM16_SM89
  ln8Rows8<RPW, WARPS, PRE_TRIM16>([&](int r) {
#else
  ln8Rows8<RPW, WARPS>([&](int r) {
#endif
    const size_t row = rowOf(r); const bool ok = row != SIZE_MAX;
    const __nv_bfloat16* xr = x + (ok ? row * 128 : 0);
    return [=](int c) { return ok ? *reinterpret_cast<const uint2*>(xr + c) : make_uint2(0u, 0u); };
  }, sc, of, warp, lane, emit);
}
