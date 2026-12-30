// gridinp12.cuh - the triangle attention's q, k, v and pair bias on sm_120, two blocks an SM (included by fusedtriangle.cuh)
//
// gridInK<128, 512, 8, bf16, ..., VT16, NOGATE> with 8-bit queries: the same products in the same order, the same bytes. That kernel
// seats one block of eight warps an SM, and a barrier a weight stage keeps the eight in step: while they normalise, load or
// store, the tensor cores stand still. This one takes 48 KB - the stages and rows unpadded and swizzled, the results narrowed to
// e4m3 before the shared memory and v transposed on the way - so two blocks, out of step, share an SM.
// -DLF_GRID_IN_P12=0: gridInK
// -DLF_GRID_IN_P12_Q16=0: disable the 16-bit-query (Q16) & sm_121a 2-CTA/SM extension (pure-SASS identical to pre-Q16)
#pragma once
#include "vsmooth_sm89.h"
#ifndef LF_GRID_IN_P12
#define LF_GRID_IN_P12 1
#endif
#ifndef LF_GRID_IN_P12_Q16
#define LF_GRID_IN_P12_Q16 1
#endif
#ifndef LF_GRID_IN_P12_GATED_SM89
#define LF_GRID_IN_P12_GATED_SM89 1
#endif
#ifndef LF_GRID_IN_P12_GATED_H16_SM89
#define LF_GRID_IN_P12_GATED_H16_SM89 1
#endif
#ifndef LF_GRID_IN_WAVES
#define LF_GRID_IN_WAVES 1      // a launch of over one block an SM and under a wave goes as one block an SM (waveWarps); 0: always 2 x 8 warps an SM
#endif
#ifndef LF_GRID_IN_P12_ADA_EXT
#define LF_GRID_IN_P12_ADA_EXT 1
#endif
#ifndef LF_GRID_IN_P12_ADA_EXT_SMS
#define LF_GRID_IN_P12_ADA_EXT_SMS 128   // gate bias in either form, and H16 above 448 (140 restores prior gate)
#endif
#ifndef LF_GRID_IN_P12_ADA_QB_SMS
#define LF_GRID_IN_P12_ADA_QB_SMS 128    // gate bias in runGatedQ8 (all n) and runGatedQ8H (n <= 448)
#endif
#ifndef LF_GRID_LINES_HI_SM12
#define LF_GRID_LINES_HI_SM12 1          // 1: enable LF_GRID_LINES (gridInPK + flash8LinesRun) on high-SM sm_120 (sms >= 170) plain --fp8
#endif
namespace gp12 {
constexpr int WARPS = 8, NC = 64, C = 128, NQ = 512, WQ = 128;
constexpr size_t STAGE = (size_t)C * NC * 2, SMEM = 3 * STAGE;     // stage 0; stage 1; the bytes to store (1 KB/warp q8, 2 KB/warp q16) - or, first, the rows over the last two
static_assert(STAGE + (size_t)WARPS * 16 * C * 2 <= SMEM && 2 * STAGE + (size_t)WARPS * 16 * NC * 2 <= SMEM, "gridInPK: 48 KB");
// out: the queries, k8, vt8: in LF_GRID_LINES's order (flash.cuh). Without it: q WQ bytes at the head of each position's NQ halves, k8
// [position][WQ], vt8 [grid row][WQ][NK]. q0, rows: whole grid rows
// FAT: one block an SM of blockDim.x / 32 warps, 16 at most. The first eight warps' threads load the stages, and the rows of the warps past
// eight lie behind the third stage: STAGE + 4 KB a warp
template <bool BIAS, bool FAT = false>
__global__ void __launch_bounds__(FAT ? 512 : WARPS * 32, FAT ? 1 : 2) gridInPK(const __nv_bfloat16* __restrict__ pair, const float* __restrict__ lnScale,
    const float* __restrict__ lnOffset, const half* __restrict__ Wq, uint8_t* __restrict__ out, uint8_t* __restrict__ k8, uint8_t* __restrict__ vt8,
    int n, int row0, int rows, bool tr, const half* __restrict__ Wb, half* __restrict__ bias, int heads, int stride, bool swap, float q8s) {
#if LF_GRID_IN_P12 && defined(__CUDA_ARCH__) && (__CUDA_ARCH__ == 1200 || (LF_SM121_0ULP_UNLOCK && __CUDA_ARCH__ == 1210))      // (not LF_LN8's switch: this kernel has no other form)
  constexpr int NTH = WARPS * 32, KS = C / 16, CHUNKS = 3 * WQ / NC, ITEMS = CHUNKS + (BIAS ? 1 : 0);
  extern __shared__ __align__(16) unsigned char smem[];
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, g = lane >> 2, tig = lane & 3;
  unsigned char* Xs = smem + STAGE + warp * 16 * C * 2;
  uint8_t* Ys = smem + 2 * STAGE + warp * 16 * NC;
  auto xAt = [](int r, int c) { return r * C * 2 + (((c >> 3) ^ (r & 7)) << 4) + (c & 7) * 2; };           // row r, channel c
  auto wAt = [](int k, int c) { return k * NC * 2 + (((c >> 3) ^ (k & 7)) << 4); };                          // k, column c (whole eights)
  auto yAt = [](int r, int c) { return r * NC + (((c >> 4) ^ ((r >> 1) & 3)) << 4) + (c & 15); };
  const unsigned per = ((unsigned)n + 15) / 16, tiles = per * (unsigned)rows, nk = ((unsigned)n + 63u) & ~63u;
  // weight item j: columns 64 j .. of Wq's q, k and v, then the bias projection
  const int k0 = (int)threadIdx.x / (NC / 8), c0 = ((int)threadIdx.x % (NC / 8)) * 8;
  static_assert(C * (NC / 8) % NTH == 0 && C * 2 == NTH, "whole stages");
  auto issueW = [&](int j, int st) {
    unsigned char* d = smem + st * STAGE;
    if (FAT && (int)threadIdx.x >= NTH) { cpCommit(); return; }
    if (BIAS && j == CHUNKS) {
      const int k = (int)threadIdx.x >> 1, c = ((int)threadIdx.x & 1) * 8;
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
  float4 sc[8], of[8];
  ln8Weights(lnScale, lnOffset, lane, sc, of);
  const unsigned t = blockIdx.x * (FAT ? blockDim.x >> 5 : (unsigned)WARPS) + warp;          // the warp's tile: 16 positions of one grid row, p0 .. p0 + len
  const bool live = t < tiles;
  const unsigned gr = live ? t / per : 0, p0 = live ? (t - gr * per) * 16 : 0, G = (unsigned)row0 + gr;
  const int len = !live ? 0 : p0 + 16 > (unsigned)n ? n - (int)p0 : 16;
  int st = 0;
  issueW(0, 0);
  {
    ln8Rows8<16, 1>([&](int r) {
        const bool ok = r < len;
        const __nv_bfloat16* x = pair + (!ok ? 0 : tr ? (size_t)(p0 + r) * n + G : (size_t)G * n + p0 + r) * C;
        return [=](int c) { return ok ? *reinterpret_cast<const uint2*>(x + c) : make_uint2(0u, 0u); };
      }, sc, of, 0, lane,
      [&](int r, int c, float4 y) {
        const half2 lo = __floats2half2_rn(y.x, y.y), hi = __floats2half2_rn(y.z, y.w);
        *reinterpret_cast<uint2*>(Xs + xAt(r, c)) = make_uint2(*reinterpret_cast<const uint32_t*>(&lo), *reinterpret_cast<const uint32_t*>(&hi));
      });
    __syncwarp();
    uint32_t xa[KS][4];
#pragma unroll
    for (int ks = 0; ks < KS; ++ks) ldsm4(xa[ks], Xs + xAt(lane & 15, ks * 16 + (lane >> 4) * 8));
    const int kl = ((lane >> 3) & 1) * 8 + (lane & 7), cl = (lane >> 4) * 8;
    const size_t pos = (size_t)gr * n + p0;
    for (int j = 0; j < CHUNKS; ++j, st ^= 1) {
      cpWait<0>();
      __syncthreads();                                   // (the first: every warp's fragments are read, stage 1 is free)
      if (j + 1 < ITEMS) issueW(j + 1, st ^ 1);
      const unsigned char* w = smem + st * STAGE;
      float acc[NC / 8][4] = {};
      uint32_t f[2][4];
      ldsm4t(f[0], w + wAt(kl, cl));
#pragma unroll
      for (int ks = 0; ks < KS; ++ks) {
#pragma unroll
        for (int n2 = 0; n2 < NC / 16; ++n2) {
          const int cur = (ks * (NC / 16) + n2) & 1;
          if (n2 + 1 < NC / 16) ldsm4t(f[cur ^ 1], w + wAt(ks * 16 + kl, (n2 + 1) * 16 + cl));
          else if (ks + 1 < KS) ldsm4t(f[cur ^ 1], w + wAt((ks + 1) * 16 + kl, cl));
          mma16816(acc[2 * n2], xa[ks], f[cur][0], f[cur][1]);
          mma16816(acc[2 * n2 + 1], xa[ks], f[cur][2], f[cur][3]);
        }
      }
      const float qs = j * NC < WQ ? q8s : 0.f;
      auto e2 = [&](float a, float b) -> uint32_t {      // gridInK's f16, for a query times the attention's scale in f16 again, then e4m3
        half2 h = __floats2half2_rn(a, b);
        if (qs != 0.f) { const float2 x = __half22float2(h); h = __floats2half2_rn(x.x * qs, x.y * qs); }
        return __nv_cvt_halfraw2_to_fp8x2(*reinterpret_cast<const __half2_raw*>(&h), __NV_SATFINITE, __NV_E4M3) & 0xFFFFu;
      };
      const int cc = (j * NC) % WQ;
      if (j * NC < 2 * WQ) {                             // q, k: 16 bytes a store
#pragma unroll
        for (int nt = 0; nt < NC / 8; ++nt) {
          const int c = nt * 8 + tig * 2;
          *reinterpret_cast<uint16_t*>(Ys + yAt(g, c)) = (uint16_t)e2(acc[nt][0], acc[nt][1]);
          *reinterpret_cast<uint16_t*>(Ys + yAt(g + 8, c)) = (uint16_t)e2(acc[nt][2], acc[nt][3]);
        }
        __syncwarp();
        const int c16 = cc + tig * 16; const bool isQ = j * NC < WQ;
#if LF_GRID_LINES
        const size_t ld = isQ ? WQ : 32;
        uint8_t* dst = isQ ? out + pos * WQ + c16 : k8 + ((size_t)gr * WQ + (c16 & ~31)) * nk + p0 * 32 + (c16 & 31);
#else
        const size_t ld = isQ ? NQ * 2 : WQ;
        uint8_t* dst = (isQ ? out : k8) + pos * ld + c16;
#endif
#pragma unroll
        for (int i = 0; i < 2; ++i) {
          const int r = i * 8 + g;
          if (r < len) *reinterpret_cast<uint4*>(dst + r * ld) = *reinterpret_cast<const uint4*>(Ys + yAt(r, tig * 16));
        }
      } else {                                           // v: [column][16 keys], word i of a column its keys 2i, 2i + 1, 2i + 8, 2i + 9
        const bool odd = g & 1, a = g < len, b = g + 8 < len;
        uint32_t m[NC / 8];                              // the lane's (row g, row g + 8) of column c and, high, of column c + 1
#pragma unroll
        for (int nt = 0; nt < NC / 8; ++nt) {
          const uint32_t x = a ? e2(acc[nt][0], acc[nt][1]) : 0u, y = b ? e2(acc[nt][2], acc[nt][3]) : 0u;
          m[nt] = (x & 0xFFu) | (y & 0xFFu) << 8 | (x & 0xFF00u) << 8 | (y & 0xFF00u) << 16;
        }
#pragma unroll
        for (int nt = 0; nt < NC / 8; nt += 2) {         // rows g and g ^ 1 meet: the even row's lane takes column c, the odd row's c + 1
          const uint32_t give = odd ? (m[nt] & 0xFFFFu) | m[nt + 1] << 16 : m[nt] >> 16 | (m[nt + 1] & 0xFFFF0000u);
          const uint32_t got = __shfl_xor_sync(~0u, give, 4);
#pragma unroll
          for (int e = 0; e < 2; ++e) {
            const uint32_t mine = odd ? m[nt + e] >> 16 : m[nt + e] & 0xFFFFu, his = e ? got >> 16 : got & 0xFFFFu;
            const uint32_t lo = odd ? his : mine, hi = odd ? mine : his;       // (even row's two keys, odd row's)
            const uint32_t wd = (lo & 0xFFu) | (hi & 0xFFu) << 8 | (lo & 0xFF00u) << 8 | (hi & 0xFF00u) << 16;
            *reinterpret_cast<uint32_t*>(Ys + ((nt + e) * 8 + tig * 2 + odd) * 16 + (g >> 1) * 4) = wd;
          }
        }
        __syncwarp();
        if (live) {
#pragma unroll
          for (int i = 0; i < 2; ++i) {
#if LF_GRID_LINES
            uint8_t* col = vt8 + ((size_t)gr * WQ + cc + i * 32) * nk + (p0 & ~63u) * 32 + lane * 64 + (p0 & 63) - p0;
#else
            uint8_t* col = vt8 + ((size_t)gr * WQ + cc + i * 32 + lane) * nk;
#endif
            *reinterpret_cast<uint4*>(col + p0) = *reinterpret_cast<const uint4*>(Ys + (i * 32 + lane) * 16);
            if (p0 + 16 >= (unsigned)n)                  // (a grid row's last tile zeroes the padding)
              for (unsigned q = p0 + 16; q < nk; q += 16) *reinterpret_cast<uint4*>(col + q) = make_uint4(0, 0, 0, 0);
          }
        }
      }
      __syncwarp();
    }
    if constexpr (BIAS) {
      cpWait<0>();
      __syncthreads();
      const half* w = reinterpret_cast<const half*>(smem + st * STAGE);
      float acc[2][4] = {};
      uint32_t f[2][4];
      ldsm4t(f[0], w + kl * 24 + cl);
#pragma unroll
      for (int ks = 0; ks < KS; ++ks) {
        const int cur = ks & 1;
        if (ks + 1 < KS) ldsm4t(f[cur ^ 1], w + ((ks + 1) * 16 + kl) * 24 + cl);
        mma16816(acc[0], xa[ks], f[cur][0], f[cur][1]);
      }
      if (swap == tr) {                                  // the attention's own order: four halves a lane (the row's stride is whole eights)
        half* Bs = reinterpret_cast<half*>(Ys);          // [8 heads][20]
        Bs[tig * 40 + g] = __float2half(LOG2E * acc[0][0]); Bs[tig * 40 + 20 + g] = __float2half(LOG2E * acc[0][1]);
        Bs[tig * 40 + g + 8] = __float2half(LOG2E * acc[0][2]); Bs[tig * 40 + 20 + g + 8] = __float2half(LOG2E * acc[0][3]);
        __syncwarp();
        const int h = lane & 7, e = (lane >> 3) * 4;
        if (h < heads && e < len)
          *reinterpret_cast<uint2*>(bias + ((size_t)h * n + G) * stride + p0 + e) = *reinterpret_cast<const uint2*>(Bs + h * 20 + e);
      } else {
#pragma unroll
        for (int e = 0; e < 4; ++e) {
          const int h = tig * 2 + (e & 1), r = g + (e >> 1) * 8;
          if (h < heads && r < len) bias[((size_t)h * n + p0 + r) * stride + G] = __float2half(LOG2E * acc[0][e]);
        }
      }
    }
  }
#endif
}
#if LF_GRID_IN_P12 && LF_GRID_IN_P12_Q16
// 16-bit-query (Q16) 2-CTA/SM (48 KB) form for sm_120a / sm_121a: bit-exact to gridInK<128, 512, 8, bf16, 64, 1, 2, false, true, true>
// (q16 uses 2 KB/warp = 16 KB swizzled Ys inside the same 48 KB = 3 * STAGE budget; supports chunked wlo == 0 && whi <= rows)
template <bool WITH_GATE = false, bool Q8 = false, bool H = false>
__global__ void __launch_bounds__(WARPS * 32, 2) gridInP16K(const __nv_bfloat16* __restrict__ pair, const float* __restrict__ lnScale,
    const float* __restrict__ lnOffset, const half* __restrict__ Wq, half* __restrict__ out, uint8_t* __restrict__ k8, uint8_t* __restrict__ vt8,
    int n, int row0, int rows, int wRows, bool tr, const half* __restrict__ Wb, half* __restrict__ bias, int heads, int stride, bool swap, float q8s = 0.f,
    unsigned* __restrict__ pvOvf = nullptr
#if LF_GRID_IN_P12_ADA_EXT
    , const float* __restrict__ qb = nullptr
#endif
#if LF_GRID_QG_PACK
    , bool qgPack = false
#endif
#if LF_VSMOOTH_SM89
    , const float* __restrict__ vCorr = nullptr
#endif
    ) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ == 1200 || __CUDA_ARCH__ == 1210 || (LF_GRID_IN_P12_GATED_SM89 && __CUDA_ARCH__ == 890))
  if constexpr ((WITH_GATE || H) && __CUDA_ARCH__ != 890) return;
  if constexpr ((!WITH_GATE || !Q8) && __CUDA_ARCH__ == 890) return;
  if constexpr (H && !LF_GRID_IN_P12_GATED_H16_SM89) return;
  constexpr int NTH = WARPS * 32, KS = C / 16, CHUNKS = (WITH_GATE ? 4 : 3) * WQ / NC;
#if LF_GRID_QG_PACK
  const int qStride = (WITH_GATE && Q8 && qgPack) ? (3 * WQ / 2) : NQ;
  const int gBase = (WITH_GATE && Q8 && qgPack) ? (WQ / 2 - 3 * WQ) : 0;
#else
  constexpr int qStride = NQ, gBase = 0;
#endif
  const bool hasBias = bias != nullptr;
  const int items = CHUNKS + (hasBias ? 1 : 0);
  extern __shared__ __align__(16) unsigned char smem[];
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, g = lane >> 2, tig = lane & 3;
  unsigned char* Xs = smem + STAGE + warp * 16 * C * 2;
  unsigned char* Ys = smem + 2 * STAGE + warp * 16 * NC * 2;
  auto xAt = [](int r, int c) { return r * C * 2 + (((c >> 3) ^ (r & 7)) << 4) + (c & 7) * 2; };
  auto wAt = [](int k, int c) { return k * NC * 2 + (((c >> 3) ^ (k & 7)) << 4); };
  auto yAt16 = [](int r, int c) { return r * NC * 2 + (((c >> 3) ^ (r & 7)) << 4) + (c & 7) * 2; };
  auto yAt8 = [](int r, int c) { return r * NC + (((c >> 4) ^ ((r >> 1) & 3)) << 4) + (c & 15); };
  const unsigned per = ((unsigned)n + 15u) / 16u, tiles = per * (unsigned)rows, nk = ((unsigned)n + 63u) & ~63u;
  const bool biasOnlyBlk = ((blockIdx.x * (unsigned)WARPS) / per) >= (unsigned)wRows;
  if (!hasBias && biasOnlyBlk) return;
  const int k0 = (int)threadIdx.x / (NC / 8), c0 = ((int)threadIdx.x % (NC / 8)) * 8;
  static_assert(C * (NC / 8) % NTH == 0 && C * 2 == NTH, "whole stages");
  auto issueW = [&](int j, int st) {
    unsigned char* d = smem + st * STAGE;
    if (hasBias && j == CHUNKS) {
      const int k = (int)threadIdx.x >> 1, c = ((int)threadIdx.x & 1) * 8;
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
  const unsigned t = blockIdx.x * WARPS + warp;
  const bool live = t < tiles;
  const unsigned gr = live ? t / per : 0u, p0 = live ? (t - gr * per) * 16u : 0u, G = (unsigned)row0 + gr;
  const int len = !live ? 0 : p0 + 16u > (unsigned)n ? n - (int)p0 : 16;
  const bool inW = live && gr < (unsigned)wRows;
  const int wlen = inW ? len : 0;
  int st = 0;
  issueW(biasOnlyBlk ? CHUNKS : 0, 0);
  {
    {
      float4 sc[8], of[8];
      ln8Weights(lnScale, lnOffset, lane, sc, of);
      ln8Rows8<16, 1>([&](int r) {
          const bool ok = r < len;
          const __nv_bfloat16* x = pair + (!ok ? 0 : tr ? (size_t)(p0 + r) * n + G : (size_t)G * n + p0 + r) * C;
          return [=](int c) { return ok ? *reinterpret_cast<const uint2*>(x + c) : make_uint2(0u, 0u); };
        }, sc, of, 0, lane,
        [&](int r, int c, float4 y) {
          const half2 lo = __floats2half2_rn(y.x, y.y), hi = __floats2half2_rn(y.z, y.w);
          *reinterpret_cast<uint2*>(Xs + xAt(r, c)) = make_uint2(*reinterpret_cast<const uint32_t*>(&lo), *reinterpret_cast<const uint32_t*>(&hi));
        });
    }
    __syncwarp();
    uint32_t xa[KS][4];
#pragma unroll
    for (int ks = 0; ks < KS; ++ks) ldsm4(xa[ks], Xs + xAt(lane & 15, ks * 16 + (lane >> 4) * 8));
    const int kl = ((lane >> 3) & 1) * 8 + (lane & 7), cl = (lane >> 4) * 8;
    const size_t pos = (size_t)gr * n + p0;
    if (!biasOnlyBlk) {
#pragma unroll 1
      for (int j = 0; j < CHUNKS; ++j, st ^= 1) {
        cpWait<0>();
        __syncthreads();
        if (j + 1 < items) issueW(j + 1, st ^ 1);
        const unsigned char* w = smem + st * STAGE;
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
              mma16816h(acc[2 * n2], xa[ks], f[cur][0], f[cur][1]);
              mma16816h(acc[2 * n2 + 1], xa[ks], f[cur][2], f[cur][3]);
            } else {
              mma16816(acc[2 * n2], xa[ks], f[cur][0], f[cur][1]);
              mma16816(acc[2 * n2 + 1], xa[ks], f[cur][2], f[cur][3]);
            }
          }
        }
#if LF_GRID_IN_P12_ADA_EXT
        if constexpr (WITH_GATE) {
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
        }
#endif
        if constexpr (H) {
          if (pvOvf) {
            uint32_t ca = 0u, cb = 0u, zero = 0u;
            asm volatile("" : "+r"(zero));
#pragma unroll
            for (int nt = 0; nt < NC / 8; ++nt) {
              asm("fma.rn.f16x2 %0, %1, %2, %0;" : "+r"(ca) : "r"(acc[nt][0]), "r"(zero));
              asm("fma.rn.f16x2 %0, %1, %2, %0;" : "+r"(cb) : "r"(acc[nt][1]), "r"(zero));
            }
            if ((g < wlen && (ca & 0x7FFF7FFFu)) || (g + 8 < wlen && (cb & 0x7FFF7FFFu))) atomicExch(pvOvf, 1u);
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
        if (Q8 && j * NC < WQ) {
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
            if (r < wlen) *reinterpret_cast<uint4*>(reinterpret_cast<uint8_t*>(out + (pos + r) * qStride) + cc + tig * 16) = *reinterpret_cast<const uint4*>(Ys + yAt8(r, tig * 16));
          }
        } else if ((!Q8 && j * NC < WQ) || (WITH_GATE && j * NC >= 3 * WQ)) {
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
            if (r < wlen) *reinterpret_cast<uint4*>(out + (pos + r) * qStride + j * NC + gBase + c_out) = *reinterpret_cast<const uint4*>(Ys + yAt16(r, c_out));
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
            if (r < wlen) *reinterpret_cast<uint4*>(k8 + (pos + r) * WQ + cc + tig * 16) = *reinterpret_cast<const uint4*>(Ys + yAt8(r, tig * 16));
          }
        } else {
          const bool odd = g & 1, a = g < wlen, b = g + 8 < wlen;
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
          if (inW) {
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
    }
    if (hasBias) {
      cpWait<0>();
      __syncthreads();
      const half* w = reinterpret_cast<const half*>(smem + st * STAGE);
      float acc[2][4] = {};
      uint32_t f[2][4];
      ldsm4t(f[0], w + kl * 24 + cl);
#pragma unroll
      for (int ks = 0; ks < KS; ++ks) {
        const int cur = ks & 1;
        if (ks + 1 < KS) ldsm4t(f[cur ^ 1], w + ((ks + 1) * 16 + kl) * 24 + cl);
        mma16816(acc[0], xa[ks], f[cur][0], f[cur][1]);
      }
      if (swap == tr) {
        half* Bs = reinterpret_cast<half*>(Ys);
        Bs[tig * 40 + g] = __float2half(LOG2E * acc[0][0]); Bs[tig * 40 + 20 + g] = __float2half(LOG2E * acc[0][1]);
        Bs[tig * 40 + g + 8] = __float2half(LOG2E * acc[0][2]); Bs[tig * 40 + 20 + g + 8] = __float2half(LOG2E * acc[0][3]);
        __syncwarp();
        const int h = lane & 7, e = (lane >> 3) * 4;
        if (h < heads && e < len)
          *reinterpret_cast<uint2*>(bias + ((size_t)h * n + G) * stride + p0 + e) = *reinterpret_cast<const uint2*>(Bs + h * 20 + e);
      } else {
#pragma unroll
        for (int e = 0; e < 4; ++e) {
          const int h = tig * 2 + (e & 1), r = g + (e >> 1) * 8;
          if (h < heads && r < len) bias[((size_t)h * n + p0 + r) * stride + G] = __float2half(LOG2E * acc[0][e]);
        }
      }
    }
  }
#endif
}
#endif
// tokens from which v is written transposed (vt8): gridInK's 240, where a grid row's last tile of 16 costs it less than the pass it saves. gridInPK pads
// nothing and transposes on the way: from 96 (2-5% of a pair block at 100 to 239 tokens; 64 loses 3%)
#if LF_GRID_IN_P12 && LF_GRID_IN_P12_Q16
inline int minTokens(int n) {
  if (ccMajor() == 12 && !gridFp8Approx(128, n) && (gemm16Sms() >= 150 || (gridQ8Built() && (ccOf() == 121 || gemm16Sms() < 114)))) return 96;
  if (LF_GRID_IN_P12_GATED_SM89 && ccOf() == 89 && gridQ8Built() &&
      (!gridFp8Approx(128, n) || (LF_GRID_IN_P12_GATED_H16_SM89 && LF_GRID_IN_H16_SM89 && haccAllowed() && !fl90::PV_HACC_OFF && !fl90::PV_HACC_HOLD))) return 96;
  return 240;
}
#elif LF_GRID_IN_P12
inline int minTokens(int n) { return ccOf() == 120 && gemm16Sms() < 114 && !gridFp8Approx(128, n) && gridQ8Built() ? 96 : 240; }
#else
inline int minTokens(int) { return 240; }
#endif
#if LF_GRID_IN_P12
// A lone block's time is its weight stages arriving in turn, whatever its warps, and two blocks on an SM slow each other. Between one block an
// SM and a full wave the 2 x 8 form doubles up some SMs and the launch waits on those, so there the tiles go as one block an SM of this many
// warps; 0: the 2 x 8 form. Timed on 70 SMs only
inline int waveWarps(unsigned tiles, int sms) {
  return !LF_GRID_IN_WAVES || sms >= 114 || tiles <= (unsigned)sms * WARPS || tiles > (unsigned)sms * 16 ? 0 : (int)((tiles + sms - 1) / sms);
}
constexpr size_t fatSmem(int warps) { return STAGE + (size_t)warps * 16 * C * 2; }
// the whole call or nothing (false: gridInK). want: what gridInAt has settled - VT16, NOGATE, a bf16 pair, e4m3 or f16 queries, f32 sums
inline bool run(const float* pair, const float* lnScale, const float* lnOffset, const half* Wq, half* out, int n, size_t q0, size_t rows, bool tr,
                const half* Wb, half* bias, int heads, int stride, bool swap, uint8_t* kv8, uint8_t* vt8, size_t wlo, size_t whi, float qs) {
#if LF_GRID_QG_PACK
  if (GRID_Q8.qgPack) return false;
#endif
#if LF_GRID_IN_P12_Q16
  if (qs == 0.f) {
    if (ccMajor() != 12 || wlo != 0 || (whi < rows && (!bias || whi % n != 0)) || !kv8 || !vt8 || !fitsSmem(SMEM)) return false;
    if (bias && (heads > 8 || stride % 8 || !Wb)) return false;
    if (((uintptr_t)pair | (uintptr_t)lnScale | (uintptr_t)lnOffset | (uintptr_t)Wq | (uintptr_t)Wb | (uintptr_t)out | (uintptr_t)kv8 | (uintptr_t)vt8 | (uintptr_t)bias) & 15) return false;
    static LF_TLS int ptx16 = -1;
    if (ptx16 < 0) {
      if (capturingNow()) return false;
      cudaFuncAttributes a; CK(cudaFuncGetAttributes(&a, gridInP16K<false, false>)); ptx16 = a.ptxVersion;
      if (ptx16 == 120 || ptx16 == 121) smemAttr((gridInP16K<false, false>), SMEM);
    }
    if (ptx16 != 120 && ptx16 != 121) return false;
    const unsigned g = (unsigned)(rows / n), wg = (unsigned)((whi < rows ? whi : rows) / n);
    const unsigned grid = (g * (((unsigned)n + 15u) / 16u) + WARPS - 1) / WARPS;
    gridInP16K<false, false><<<grid, 32 * WARPS, SMEM, STREAM>>>(reinterpret_cast<const __nv_bfloat16*>(pair), lnScale, lnOffset, Wq,
      out, kv8, vt8, n, (int)(q0 / n), (int)g, (int)wg, tr, Wb, bias, heads, stride, swap);
    return true;
  }
#endif
  const int sms = gemm16Sms();
  const bool hiLines = LF_GRID_LINES && LF_GRID_LINES_HI_SM12 && !LF_PAIR_FP16 && sms >= 170;
#if LF_SM121_0ULP_UNLOCK
  if ((ccOf() != 120 && ccOf() != 121) || !(sms < 114 || hiLines) || qs == 0.f || wlo != 0 || whi < rows || !kv8 || !vt8 || !fitsSmem(SMEM)) return false;
#else
  if (ccOf() != 120 || !(sms < 114 || hiLines) || qs == 0.f || wlo != 0 || whi < rows || !kv8 || !vt8 || !fitsSmem(SMEM)) return false;
#endif
  if (bias && (heads > 8 || stride % 8 || !Wb)) return false;
#if LF_GRID_LINES
  if (!GRID_Q8.takesLines || !flash8LinesReady(n, 4)) return false;
#endif
  if (((uintptr_t)pair | (uintptr_t)lnScale | (uintptr_t)lnOffset | (uintptr_t)Wq | (uintptr_t)Wb | (uintptr_t)out | (uintptr_t)kv8 | (uintptr_t)vt8 | (uintptr_t)bias) & 15) return false;
  static LF_TLS int ptx = -1;
  if (ptx < 0) {
    if (capturingNow()) return false;                    // (a kernel first met inside a capture is refused in the graph; pass 0 is eager)
    cudaFuncAttributes a; CK(cudaFuncGetAttributes(&a, gridInPK<true>)); ptx = a.ptxVersion;
#if LF_SM121_0ULP_UNLOCK
    if (ptx == 120 || ptx == 121) { smemAttr(gridInPK<true>, SMEM); smemAttr(gridInPK<false>, SMEM); }
    if (LF_GRID_IN_WAVES && (ptx == 120 || ptx == 121) && fitsSmem(fatSmem(16))) { smemAttr((gridInPK<true, true>), fatSmem(16)); smemAttr((gridInPK<false, true>), fatSmem(16)); }
#else
    if (ptx == 120) { smemAttr(gridInPK<true>, SMEM); smemAttr(gridInPK<false>, SMEM); }
    if (LF_GRID_IN_WAVES && ptx == 120 && fitsSmem(fatSmem(16))) { smemAttr((gridInPK<true, true>), fatSmem(16)); smemAttr((gridInPK<false, true>), fatSmem(16)); }
#endif
  }
#if LF_SM121_0ULP_UNLOCK
  if (ptx != 120 && ptx != 121) return false;
#else
  if (ptx != 120) return false;
#endif
  const unsigned g = (unsigned)(rows / n), tiles = g * (((unsigned)n + 15) / 16), grid = (tiles + WARPS - 1) / WARPS;
  const int fat = fitsSmem(fatSmem(16)) ? waveWarps(tiles, gemm16Sms()) : 0;
  auto go = [&](auto B) {
    if (fat)
      gridInPK<decltype(B)::value, true><<<(tiles + fat - 1) / fat, 32 * fat, fatSmem(fat), STREAM>>>(reinterpret_cast<const __nv_bfloat16*>(pair), lnScale,
        lnOffset, Wq, reinterpret_cast<uint8_t*>(out), kv8, vt8, n, (int)(q0 / n), (int)g, tr, Wb, bias, heads, stride, swap, qs);
    else
      gridInPK<decltype(B)::value><<<grid, 32 * WARPS, SMEM, STREAM>>>(reinterpret_cast<const __nv_bfloat16*>(pair), lnScale, lnOffset, Wq,
        reinterpret_cast<uint8_t*>(out), kv8, vt8, n, (int)(q0 / n), (int)g, tr, Wb, bias, heads, stride, swap, qs); };
  if (bias) go(std::true_type{}); else go(std::false_type{});
  GRID_Q8.lines = LF_GRID_LINES;
  return true;
}
#if LF_GRID_IN_P12_Q16 && LF_GRID_IN_P12_GATED_SM89
// Gated Q8+K8+VT8+G16 2-CTA/SM form for Ada (sm_89): bit-exact to gridInK<..., false, true, false> with q8s != 0
inline bool runGatedQ8(const float* pair, const float* lnScale, const float* lnOffset, const half* Wq, half* out, int n, size_t q0, size_t rows, bool tr,
                       const half* Wb, half* bias, int heads, int stride, bool swap, uint8_t* kv8, uint8_t* vt8, size_t wlo, size_t whi, float qs,
                       const float* qb = nullptr
#if LF_GRID_QG_PACK
                       , bool qgPack = false
#endif
#if LF_VSMOOTH_SM89
                       , const float* vCorr = nullptr
#endif
                       ) {
  if (ccOf() != 89 || qs == 0.f || wlo != 0 || (whi < rows && (!bias || whi % n != 0)) || !kv8 || !vt8 || !fitsSmem(SMEM)) return false;
  if (qb && (!LF_GRID_IN_P12_ADA_EXT || gemm16Sms() < LF_GRID_IN_P12_ADA_QB_SMS || ((uintptr_t)qb & 7))) return false;
  if (bias && (heads > 8 || stride % 8 || !Wb)) return false;
  if (((uintptr_t)pair | (uintptr_t)lnScale | (uintptr_t)lnOffset | (uintptr_t)Wq | (uintptr_t)Wb | (uintptr_t)out | (uintptr_t)kv8 | (uintptr_t)vt8 | (uintptr_t)bias) & 15) return false;
  static LF_TLS int ptxG = -1;
  if (ptxG < 0) {
    if (capturingNow()) return false;
    cudaFuncAttributes a; CK(cudaFuncGetAttributes(&a, gridInP16K<true, true>)); ptxG = a.ptxVersion;
    if (ptxG >= 89) smemAttr((gridInP16K<true, true>), SMEM);
  }
  if (ptxG < 89) return false;
  const unsigned g = (unsigned)(rows / n), wg = (unsigned)((whi < rows ? whi : rows) / n);
  const unsigned grid = (g * (((unsigned)n + 15u) / 16u) + WARPS - 1) / WARPS;
  gridInP16K<true, true><<<grid, 32 * WARPS, SMEM, STREAM>>>(reinterpret_cast<const __nv_bfloat16*>(pair), lnScale, lnOffset, Wq,
    out, kv8, vt8, n, (int)(q0 / n), (int)g, (int)wg, tr, Wb, bias, heads, stride, swap, qs
#if LF_GRID_IN_P12_ADA_EXT
    , nullptr, qb
#elif LF_GRID_QG_PACK || LF_VSMOOTH_SM89
    , nullptr
#endif
#if LF_GRID_QG_PACK
    , qgPack
#endif
#if LF_VSMOOTH_SM89
    , vCorr
#endif
    );
  return true;
}
#endif
#if LF_GRID_IN_P12_Q16 && LF_GRID_IN_P12_GATED_SM89 && LF_GRID_IN_P12_GATED_H16_SM89
// Gated Q8+K8+VT8+G16 2-CTA/SM FP16-accum form for Ada (sm_89): bit-exact to gridInK<..., true, true, false> with q8s != 0.
// Capped at n <= 448 below 128 SMs; on >= 128-SM Ada (RTX 4090 / L40 / L40S), 2-CTA/SM and fused toutGinP16K<true> beat
// 1-CTA/SM gridInK at all lengths (post-#985 LF_GRID_QG_PACK=1).
inline bool runGatedQ8H(const float* pair, const float* lnScale, const float* lnOffset, const half* Wq, half* out, int n, size_t q0, size_t rows, bool tr,
                        const half* Wb, half* bias, int heads, int stride, bool swap, uint8_t* kv8, uint8_t* vt8, size_t wlo, size_t whi, float qs, unsigned* pvOvf,
                        const float* qb = nullptr
#if LF_GRID_QG_PACK
                        , bool qgPack = false
#endif
#if LF_VSMOOTH_SM89
                        , const float* vCorr = nullptr
#endif
                        ) {
  const bool extended = LF_GRID_IN_P12_ADA_EXT && gemm16Sms() >= LF_GRID_IN_P12_ADA_EXT_SMS;
  const bool qbOk = LF_GRID_IN_P12_ADA_EXT && gemm16Sms() >= LF_GRID_IN_P12_ADA_QB_SMS;
  if (ccOf() != 89 || (!extended && n > 448) || qs == 0.f || !pvOvf || wlo != 0 || (whi < rows && (!bias || whi % n != 0)) || !kv8 || !vt8 || !fitsSmem(SMEM)) return false;
  if (qb && (!qbOk || ((uintptr_t)qb & 7))) return false;
  if (bias && (heads > 8 || stride % 8 || !Wb)) return false;
  if (((uintptr_t)pair | (uintptr_t)lnScale | (uintptr_t)lnOffset | (uintptr_t)Wq | (uintptr_t)Wb | (uintptr_t)out | (uintptr_t)kv8 | (uintptr_t)vt8 | (uintptr_t)bias) & 15) return false;
  static LF_TLS int ptxGH = -1;
  if (ptxGH < 0) {
    if (capturingNow()) return false;
    cudaFuncAttributes a; CK(cudaFuncGetAttributes(&a, gridInP16K<true, true, true>)); ptxGH = a.ptxVersion;
    if (ptxGH >= 89) smemAttr((gridInP16K<true, true, true>), SMEM);
  }
  if (ptxGH < 89) return false;
  const unsigned g = (unsigned)(rows / n), wg = (unsigned)((whi < rows ? whi : rows) / n);
  const unsigned grid = (g * (((unsigned)n + 15u) / 16u) + WARPS - 1) / WARPS;
  gridInP16K<true, true, true><<<grid, 32 * WARPS, SMEM, STREAM>>>(reinterpret_cast<const __nv_bfloat16*>(pair), lnScale, lnOffset, Wq,
    out, kv8, vt8, n, (int)(q0 / n), (int)g, (int)wg, tr, Wb, bias, heads, stride, swap, qs, pvOvf
#if LF_GRID_IN_P12_ADA_EXT
    , qb
#endif
#if LF_GRID_QG_PACK
    , qgPack
#endif
#if LF_VSMOOTH_SM89
    , vCorr
#endif
    );
  return true;
}
#endif
#endif
}  // namespace gp12
