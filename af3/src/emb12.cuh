// emb12.cuh - a recycle pass's way into and out of the template stack, a kernel a step where each wrote planes the next one read
// back (sm_80+, a bf16 pair of 128 channels, a 64-channel template activation; @Poko18 #549), to the byte:
//   recycleK: the last pass's pair normed and projected, onto left + right, and the relative encoding (layerNormK, outerSumK, the
//             cuBLAS product, pairAddK, relativeEncodingK), in place. The two 16-bit roundings between them are made in registers;
//   queryK:   the template's query (layerNormK, the 128 x 64 product) with its aatype row and column (addRowColumnK);
//   exitK:    the one counted pass's activation out (templateExit64K, the TF32 product, pairAddK).
// A block an SM holds the weight; every warp takes 16 pairs at a time through its own 16-row tile and meets no other warp after
// that. The LayerNorms walk the add tree of a warp a row as ln8.cuh does; the products accumulate 16 k (TF32: 8) at a time in f32,
// as cuBLAS's do. No state is kept from pass to pass.
#pragma once
#include "cyclic_policy.h"
#ifndef LF_EMB12
#define LF_EMB12 1      // 0: the separate kernels
#endif
#ifndef LF_EMB12_SM80
#define LF_EMB12_SM80 1 // 0: off on Ampere (sm_80..sm_87)
#endif
#ifndef LF_EMB12_MODERN
#define LF_EMB12_MODERN 1 // 0: off on Ada, Hopper and the B200 (sm_89, sm_90, sm_100)
#endif
#ifndef LF_EMB12_EXIT
#define LF_EMB12_EXIT LF_EMB12      // 0: exitK alone off
#endif
namespace emb12 {
constexpr int LDX = 272;                                 // a warp's tile: 16 rows of 256 B, padded
constexpr size_t smem(int k, int ldw, int warps) { return (size_t)k * ldw + (size_t)warps * 16 * LDX; }

// the sum of a row's channels from a lane's partial sums at offsets 0 and 16 (ln8.cuh's tree)
__device__ __forceinline__ float tree(const float4& a, const float4& b) {
  float u[4] = { a.x + b.x, a.y + b.y, a.z + b.z, a.w + b.w };
#pragma unroll
  for (int o = 2; o; o >>= 1)
#pragma unroll
    for (int j = 0; j < 4; ++j) u[j] += __shfl_xor_sync(~0u, u[j], o);
  return (u[0] + u[2]) + (u[1] + u[3]);
}
__device__ __forceinline__ void acc4(float4& s, float4& q, const float4& v) {
  s.x += v.x; s.y += v.y; s.z += v.z; s.w += v.w;
  q.x = fmaf(v.x, v.x, q.x); q.y = fmaf(v.y, v.y, q.y); q.z = fmaf(v.z, v.z, q.z); q.w = fmaf(v.w, v.w, q.w);
}
// 16 rows of the pair from pair row r0, normed (layerNormK<bf16, half, 128>) into the warp's tile; rows past the end are zeros
__device__ __forceinline__ void norm128(const P16* __restrict__ pair, size_t r0, size_t rows,
                                        const float* __restrict__ lnS, const float* __restrict__ lnO,
                                        unsigned char* X, int lane) {
  const int g = lane >> 2, t = (lane & 3) * 4;
  float4 v[2][8];
#pragma unroll
  for (int b = 0; b < 2; ++b) {
    const size_t r = r0 + b * 8 + g; const bool ok = r < rows;
    const P16* x = pair + (ok ? r : 0) * 128;      // (not read past the end: another block may be writing row 0)
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      const uint2 w = ok ? *reinterpret_cast<const uint2*>(x + t + (i & 1) * 16 + (i >> 1) * 32) : make_uint2(0u, 0u);
      const float2 lo = p2f(*reinterpret_cast<const P162*>(&w.x)), hi = p2f(*reinterpret_cast<const P162*>(&w.y));
      v[b][i] = make_float4(lo.x, lo.y, hi.x, hi.y);
    }
  }
#pragma unroll
  for (int b = 0; b < 2; ++b) {
    const bool ok = r0 + b * 8 + g < rows;
    float4 s[2] = {}, q[2] = {};
#pragma unroll
    for (int i = 0; i < 8; ++i) acc4(s[i & 1], q[i & 1], v[b][i]);
    const float mean = tree(s[0], s[1]) / 128, ss = tree(q[0], q[1]);
    const float inv = rsqrtf(fmaxf(ss / 128 - mean * mean, 0.f) + 1e-5f);
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      const int c = t + (i & 1) * 16 + (i >> 1) * 32;
      const float4 sci = __ldg(reinterpret_cast<const float4*>(lnS + c));
      const float4 ofi = __ldg(reinterpret_cast<const float4*>(lnO + c));
      half2 h[2] = { __floats2half2_rn((v[b][i].x - mean) * inv * sci.x + ofi.x, (v[b][i].y - mean) * inv * sci.y + ofi.y),
                     __floats2half2_rn((v[b][i].z - mean) * inv * sci.z + ofi.z, (v[b][i].w - mean) * inv * sci.w + ofi.w) };
      if (!ok) h[0] = h[1] = __floats2half2_rn(0.f, 0.f);
      *reinterpret_cast<uint2*>(X + (b * 8 + g) * LDX + c * 2) = *reinterpret_cast<const uint2*>(h);
    }
  }
}
// the warp's 16 normed rows by a [128][NT * 8] f16 weight
template <int NT>
__device__ __forceinline__ void product(float (&acc)[NT][4], const unsigned char* X, const unsigned char* Ws, int ldw, int lane) {
  const int kl = ((lane >> 3) & 1) * 8 + (lane & 7), cl = (lane >> 4) * 8;
#pragma unroll
  for (int nt = 0; nt < NT; ++nt) { acc[nt][0] = 0.f; acc[nt][1] = 0.f; acc[nt][2] = 0.f; acc[nt][3] = 0.f; }
#pragma unroll
  for (int ks = 0; ks < 8; ++ks) {
    uint32_t a[4];
    ldsm4(a, X + (lane & 15) * LDX + ks * 32 + (lane >> 4) * 16);
#pragma unroll
    for (int nt = 0; nt < NT; nt += 2) {
      uint32_t vb[4];
      ldsm4t(vb, Ws + (ks * 16 + kl) * ldw + (nt * 8 + cl) * 2);
      mma16816(acc[nt], a, vb[0], vb[1]); mma16816(acc[nt + 1], a, vb[2], vb[3]);
    }
  }
}
template <int COLS>
__device__ __forceinline__ void loadWeight(const half* __restrict__ W, unsigned char* Ws, int ldw) {
  for (int p = threadIdx.x; p < 128 * COLS / 8; p += blockDim.x) {
    const int k = p / (COLS / 8), q = p % (COLS / 8);
    cpAsync16(Ws + k * ldw + q * 16, W + (size_t)k * COLS + q * 8, true);
  }
  cpCommit();
}
__device__ __forceinline__ float rt(float x) { return toF(fromF<P16>(x)); }

constexpr int LDW1 = 272;
template <int WARPS>
__global__ void __launch_bounds__(WARPS * 32, 1)
recycleK(P16* __restrict__ pair, const float* __restrict__ lnS, const float* __restrict__ lnO, const half* __restrict__ W,
         const float* __restrict__ left, const float* __restrict__ right, const int* __restrict__ residueIndex,
         const int* __restrict__ tokenIndex, const int* __restrict__ asymId, const int* __restrict__ entityId,
         const int* __restrict__ symId, const float* __restrict__ Wpos, int n, bool residueGate,
         const float* __restrict__ cyclicPeriod = nullptr) {
  extern __shared__ __align__(16) unsigned char sm[];
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, g = lane >> 2, tig = lane & 3;
  unsigned char* X = sm + 128 * LDW1 + warp * 16 * LDX;
  loadWeight<128>(W, sm, LDW1);
  const size_t rows = (size_t)n * n;
  cpWait<0>();
  __syncthreads();
  constexpr int maxIdx = 32, maxChain = 2, positionBins = 2 * maxIdx + 2;      // (relativeEncodingK's)
  auto clamp = [](int v, int hi) { return v < 0 ? 0 : (v > hi ? hi : v); };
  for (size_t r0 = ((size_t)blockIdx.x * WARPS + warp) * 16; r0 < rows; r0 += (size_t)gridDim.x * WARPS * 16) {
    norm128(pair, r0, rows, lnS, lnO, X, lane);
    __syncwarp();
    float acc[16][4];
    product<16>(acc, X, sm, LDW1, lane);
    __syncwarp();
#pragma unroll
    for (int b = 0; b < 2; ++b) {
      const size_t r = r0 + b * 8 + g;
      if (r >= rows) continue;
      const int i = (int)(r / n), j = (int)(r - (size_t)i * n);
      const bool sameChain = asymId[i] == asymId[j], sameEntity = entityId[i] == entityId[j];
      const int ri = residueIndex[i], rj = residueIndex[j];
      int dRes = ri - rj;
      if (sameChain && cyclicPeriod) dRes = wrapBoltz2Cyclic(dRes, cyclicPeriod[j]);
      const int offset = clamp(dRes + maxIdx, 2 * maxIdx);
      const int c0 = (residueGate ? ri == rj : sameChain) ? offset : 2 * maxIdx + 1;
      const int c1 = positionBins + (sameChain && ri == rj ? clamp(tokenIndex[i] - tokenIndex[j] + maxIdx, 2 * maxIdx) : 2 * maxIdx + 1);
      const int c3 = positionBins * 2 + 1 + (sameEntity ? clamp(symId[i] - symId[j] + maxChain, 2 * maxChain) : 2 * maxChain + 1);
      const float *l = left + (size_t)i * 128 + tig * 2, *rg = right + (size_t)j * 128 + tig * 2;
      const float *w0 = Wpos + c0 * 128 + tig * 2, *w1 = Wpos + c1 * 128 + tig * 2, *w3 = Wpos + c3 * 128 + tig * 2,
                  *we = Wpos + positionBins * 2 * 128 + tig * 2;
#pragma unroll
      for (int nt = 0; nt < 16; ++nt) {
        auto at = [&](const float* p) { return *reinterpret_cast<const float2*>(p + nt * 8); };
        const float2 a = at(l), c = at(rg), p0 = at(w0), p1 = at(w1), p3 = at(w3);
        float2 v = make_float2(p0.x + p1.x + p3.x, p0.y + p1.y + p3.y);
        if (sameEntity) { const float2 e = at(we); v.x += e.x; v.y += e.y; }
        const float x = rt(rt(a.x + c.x) + acc[nt][2 * b]), y = rt(rt(a.y + c.y) + acc[nt][2 * b + 1]);
        *reinterpret_cast<P162*>(X + (b * 8 + g) * LDX + nt * 16 + tig * 4) = f2p(x + v.x, y + v.y);
      }
    }
    __syncwarp();
#pragma unroll
    for (int b = 0; b < 2; ++b) {
      const size_t r = r0 + b * 8 + g;
      if (r >= rows) continue;
#pragma unroll
      for (int q = 0; q < 4; ++q)
        reinterpret_cast<uint4*>(pair + r * 128)[q * 4 + tig] = reinterpret_cast<const uint4*>(X + (b * 8 + g) * LDX)[q * 4 + tig];
    }
    __syncwarp();
  }
}

constexpr int LDW2 = 144;
template <int WARPS>
__global__ void __launch_bounds__(WARPS * 32, 1)
queryK(const P16* __restrict__ pair, const float* __restrict__ lnS, const float* __restrict__ lnO, const half* __restrict__ W,
       const float* __restrict__ row, const float* __restrict__ col, float* __restrict__ act, int n) {
  extern __shared__ __align__(16) unsigned char sm[];
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, g = lane >> 2, tig = lane & 3;
  unsigned char* X = sm + 128 * LDW2 + warp * 16 * LDX;
  loadWeight<64>(W, sm, LDW2);
  const size_t rows = (size_t)n * n;
  cpWait<0>();
  __syncthreads();
  for (size_t r0 = ((size_t)blockIdx.x * WARPS + warp) * 16; r0 < rows; r0 += (size_t)gridDim.x * WARPS * 16) {
    norm128(pair, r0, rows, lnS, lnO, X, lane);
    __syncwarp();
    float acc[8][4];
    product<8>(acc, X, sm, LDW2, lane);
    __syncwarp();
#pragma unroll
    for (int b = 0; b < 2; ++b)
#pragma unroll
      for (int nt = 0; nt < 8; ++nt)
        *reinterpret_cast<float2*>(X + (b * 8 + g) * LDX + (nt * 8 + tig * 2) * 4) = make_float2(acc[nt][2 * b], acc[nt][2 * b + 1]);
    __syncwarp();
#pragma unroll
    for (int b = 0; b < 2; ++b) {
      const size_t r = r0 + b * 8 + g;
      if (r >= rows) continue;
      const int i = (int)(r / n), j = (int)(r - (size_t)i * n);
#pragma unroll
      for (int q = 0; q < 4; ++q) {
        const int c = q * 4 + tig;
        const float4 a = reinterpret_cast<const float4*>(X + (b * 8 + g) * LDX)[c];
        const float4 x = reinterpret_cast<const float4*>(row + (size_t)j * 64)[c], y = reinterpret_cast<const float4*>(col + (size_t)i * 64)[c];
        reinterpret_cast<float4*>(act + r * 64)[c] = make_float4(a.x + (x.x + y.x), a.y + (x.y + y.y), a.z + (x.z + y.z), a.w + (x.w + y.w));
      }
    }
    __syncwarp();
  }
}

__device__ __forceinline__ void mmaTf32(float* d, const uint32_t* a, uint32_t b0, uint32_t b1) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800      // (an sm_75 build compiles this file too)
  asm volatile("mma.sync.aligned.m16n8k8.row.col.f32.tf32.tf32.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
               : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]) : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
#endif
}
// cuBLAS rounds a TF32 product's f32 inputs to the nearest, ties to even; the instruction alone cuts the low 13 bits off
__device__ __forceinline__ float tf32(float x) {
  const uint32_t u = __float_as_uint(x);
  return __uint_as_float((u + 0xfffu + ((u >> 13) & 1u)) & ~0x1fffu);
}
constexpr int LDW3 = 272;                                // the weight turned, [128 columns][64 k] f32
template <int WARPS>
__global__ void __launch_bounds__(WARPS * 32, 1)
exitK(const float* __restrict__ act, const float* __restrict__ lnS, const float* __restrict__ lnO, const float* __restrict__ W,
      P16* __restrict__ pair, size_t rows, float repeat, float divisor) {
  extern __shared__ __align__(16) unsigned char sm[];
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, g = lane >> 2, tig = lane & 3;
  unsigned char* X = sm + 128 * LDW3 + warp * 16 * LDX;
  for (int p = threadIdx.x; p < 64 * 128; p += WARPS * 32) *reinterpret_cast<float*>(sm + (p & 127) * LDW3 + (p >> 7) * 4) = tf32(W[p]);
  __syncthreads();
  for (size_t r0 = ((size_t)blockIdx.x * WARPS + warp) * 16; r0 < rows; r0 += (size_t)gridDim.x * WARPS * 16) {
    float4 v[2][4];
#pragma unroll
    for (int b = 0; b < 2; ++b) {
      const size_t r = r0 + b * 8 + g;
#pragma unroll
      for (int i = 0; i < 4; ++i) v[b][i] = reinterpret_cast<const float4*>(act + (r < rows ? r : 0) * 64)[tig + i * 4];
    }
#pragma unroll
    for (int b = 0; b < 2; ++b) {      // (templateExit64K's LayerNorm: no clamp of the variance)
      const bool ok = r0 + b * 8 + g < rows;
      float4 s[2] = {}, q[2] = {};
#pragma unroll
      for (int i = 0; i < 4; ++i) acc4(s[i & 1], q[i & 1], v[b][i]);
      const float mean = tree(s[0], s[1]) / 64.f, sq = tree(q[0], q[1]), inv = rsqrtf(sq / 64.f - mean * mean + 1e-5f);
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        const float4 sci = __ldg(reinterpret_cast<const float4*>(lnS + tig * 4 + i * 16));
        const float4 ofi = __ldg(reinterpret_cast<const float4*>(lnO + tig * 4 + i * 16));
        auto f = [&](float x, float c, float o) { const float y = (x - mean) * inv * c + o; return ok ? tf32(fmaxf(0.f, (repeat * y) * divisor)) : 0.f; };
        reinterpret_cast<float4*>(X + (b * 8 + g) * LDX)[tig + i * 4] =
            make_float4(f(v[b][i].x, sci.x, ofi.x), f(v[b][i].y, sci.y, ofi.y), f(v[b][i].z, sci.z, ofi.z), f(v[b][i].w, sci.w, ofi.w));
      }
    }
    __syncwarp();
    float acc[16][4];
#pragma unroll
    for (int nt = 0; nt < 16; ++nt) { acc[nt][0] = 0.f; acc[nt][1] = 0.f; acc[nt][2] = 0.f; acc[nt][3] = 0.f; }
#pragma unroll
    for (int ks = 0; ks < 8; ++ks) {
      uint32_t a[4];
      ldsm4(a, X + (lane & 15) * LDX + ks * 32 + (lane >> 4) * 16);
#pragma unroll
      for (int nt = 0; nt < 16; nt += 2) {
        uint32_t vb[4];
        ldsm4(vb, sm + (nt * 8 + (lane >> 4) * 8 + (lane & 7)) * LDW3 + ks * 32 + ((lane >> 3) & 1) * 16);
        mmaTf32(acc[nt], a, vb[0], vb[1]); mmaTf32(acc[nt + 1], a, vb[2], vb[3]);
      }
    }
    __syncwarp();
#pragma unroll
    for (int b = 0; b < 2; ++b) {
      const size_t r = r0 + b * 8 + g;
#pragma unroll
      for (int q = 0; q < 4; ++q)
        reinterpret_cast<uint4*>(X + (b * 8 + g) * LDX)[q * 4 + tig] = r < rows ? reinterpret_cast<const uint4*>(pair + r * 128)[q * 4 + tig] : make_uint4(0u, 0u, 0u, 0u);
    }
    __syncwarp();
#pragma unroll
    for (int b = 0; b < 2; ++b)
#pragma unroll
      for (int nt = 0; nt < 16; ++nt) {
        P162* p = reinterpret_cast<P162*>(X + (b * 8 + g) * LDX + nt * 16 + tig * 4);
        const float2 x = p2f(*p);
        *p = f2p(x.x + acc[nt][2 * b], x.y + acc[nt][2 * b + 1]);
      }
    __syncwarp();
#pragma unroll
    for (int b = 0; b < 2; ++b) {
      const size_t r = r0 + b * 8 + g;
      if (r >= rows) continue;
#pragma unroll
      for (int q = 0; q < 4; ++q)
        reinterpret_cast<uint4*>(pair + r * 128)[q * 4 + tig] = reinterpret_cast<const uint4*>(X + (b * 8 + g) * LDX)[q * 4 + tig];
    }
    __syncwarp();
  }
}

#ifndef LF_EMB12_WARPS
#define LF_EMB12_WARPS 12
#endif
constexpr int NW = LF_EMB12_WARPS;
inline unsigned grid(size_t rows) { return (unsigned)std::min<size_t>((rows + NW * 16 - 1) / (NW * 16), (size_t)tri90::smCount()); }
// Graph-capture-safe one-time SMEM opt-in + PTX>=80 check for all three kernels (called on pass 0 before capture).
inline bool ready() {
  static LF_TLS int st = 0;      // 0: unchecked, 1: ready, -1: unavailable
  if (st) return st > 0;
  if (capturingNow()) return false;
  constexpr size_t S1 = smem(128, LDW1, NW), S2 = smem(128, LDW2, NW), S3 = smem(128, LDW3, NW);
  if (!fitsSmem(S1) || !fitsSmem(S2) || !fitsSmem(S3)) { st = -1; return false; }
  cudaFuncAttributes a1{}, a2{}, a3{};
  if (cudaFuncGetAttributes(&a1, recycleK<NW>) != cudaSuccess || a1.ptxVersion < 80 ||
      cudaFuncGetAttributes(&a2, queryK<NW>)   != cudaSuccess || a2.ptxVersion < 80 ||
      cudaFuncGetAttributes(&a3, exitK<NW>)    != cudaSuccess || a3.ptxVersion < 80) {
    (void)cudaGetLastError();
    st = -1; return false;
  }
  smemAttr(recycleK<NW>, S1);
  smemAttr(queryK<NW>, S2);
  smemAttr(exitK<NW>, S3);
  st = 1;
  return true;
}
// (a pair of 128 and an activation of 64 channels; under 128 tokens cuBLAS may split k, and rounds otherwise)
inline bool on(bool p16, int C, int n) {
  const int cc = ccOf();
#if LF_SM121_0ULP_UNLOCK
  const bool archOk = cc == 120 || cc == 121 ||
                      (LF_EMB12_SM80 && cc >= 80 && cc < 89 && bf16Kernels()) ||
                      (LF_EMB12_MODERN && (cc == 89 || cc == 90 || cc == 100) && bf16Kernels());      // (the cards it was run on)
#else
  const bool archOk = cc == 120 ||
                      (LF_EMB12_SM80 && cc >= 80 && cc < 89 && bf16Kernels()) ||
                      (LF_EMB12_MODERN && (cc == 89 || cc == 90 || cc == 100) && bf16Kernels());      // (the cards it was run on)
#endif
  return LF_EMB12 && p16 && C == 128 && n >= 128 && archOk && ready();
}
inline void recycle(float* pair, const float* lnS, const float* lnO, const half* W, const float* left, const float* right, const int* res,
                    const int* tok, const int* asym, const int* ent, const int* sym, const float* Wpos, int n, bool residueGate,
                    const float* cyclicPeriod = nullptr) {
  (void)ready(); constexpr size_t S = smem(128, LDW1, NW);
  recycleK<NW><<<grid((size_t)n * n), NW * 32, S, STREAM>>>(reinterpret_cast<P16*>(pair), lnS, lnO, W, left, right, res, tok, asym, ent, sym, Wpos, n, residueGate, cyclicPeriod);
  CK(cudaGetLastError());
}
inline void query(const float* pair, const float* lnS, const float* lnO, const half* W, const float* row, const float* col, float* act, int n) {
  (void)ready(); constexpr size_t S = smem(128, LDW2, NW);
  queryK<NW><<<grid((size_t)n * n), NW * 32, S, STREAM>>>(reinterpret_cast<const P16*>(pair), lnS, lnO, W, row, col, act, n);
  CK(cudaGetLastError());
}
inline void exit(const float* act, const float* lnS, const float* lnO, const float* W, float* pair, size_t rows, float repeat, float divisor) {
  (void)ready(); constexpr size_t S = smem(128, LDW3, NW);
  exitK<NW><<<grid(rows), NW * 32, S, STREAM>>>(act, lnS, lnO, W, reinterpret_cast<P16*>(pair), rows, repeat, divisor);
  CK(cudaGetLastError());
}
}  // namespace emb12
