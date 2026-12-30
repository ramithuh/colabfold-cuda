// tri64e.cuh - the 64-channel triangle (OpenBind-0's template stack) in three launches for eight on sm_120 and Ampere sm_80..sm_87
// (@Poko18 #549), to the byte:
// in: the pair's LayerNorm, [projection | gate] on the tensor cores, the gate and the channel-major a and b (triangle()'s
// layerNormK<float, half, 64>, cuBLAS product and triGateK); out: the centre norm, the output projection, the gate made again from
// the pair, and the residual (centerNormK<half, 64>, two products, gatedAddK<half, float>). The four planes between them, 768 B a
// pair, are neither written nor read back. The LayerNorm's add tree is opmin.cuh in8K's; products are f32-accumulated 16 k at a
// time and rounded to f16 once, as cuBLAS's.
#pragma once
#ifndef LF_TRI64_E12
#define LF_TRI64_E12 1      // 0: the unfused kernels
#endif
#ifndef LF_TRI64E_SM80
#define LF_TRI64E_SM80 1    // 0: off on Ampere (sm_80..sm_87)
#endif
namespace tri64e {
constexpr int C = 64, R = 64, LDA = 144, NG = 4 * C, LDG = 2 * NG, LDT = 144;
constexpr size_t SM_IN = (size_t)R * LDA + (size_t)C * LDG + 32 * LDT;            // 9,216 + 32,768 + 4,608 B
constexpr int LDF = 65, LDW = 2 * 2 * C + 16;
constexpr size_t SM_OUT = (size_t)R * LDA + (size_t)C * LDW + (size_t)C * LDF * 4;      // 9,216 + 17,408 + 16,640 B: two blocks an SM

// a warp's 16 rows of the tile normed, two rows at a time on groups of four lanes; x: a row's 64 floats, null for a row of zeros
struct Ln {
  float4 s[4], o[4];
  __device__ __forceinline__ Ln(const float* scale, const float* offset, int tig) {
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      s[i] = *reinterpret_cast<const float4*>(scale + tig * 4 + i * 16); o[i] = *reinterpret_cast<const float4*>(offset + tig * 4 + i * 16);
    }
  }
  static __device__ __forceinline__ void load(const float* x, float4 (&v)[4], int tig) {
#pragma unroll
    for (int i = 0; i < 4; ++i) v[i] = reinterpret_cast<const float4*>(x + tig * 4)[i * 4];
  }
  __device__ __forceinline__ void row(const float4 (&v)[4], bool ok, unsigned char* y, int tig) const {
    float u[4], w[4];
    const float *v0 = &v[0].x, *v1 = &v[1].x, *v2 = &v[2].x, *v3 = &v[3].x;
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      u[j] = (v0[j] + v2[j]) + (v1[j] + v3[j]);
      w[j] = fmaf(v2[j], v2[j], v0[j] * v0[j]) + fmaf(v3[j], v3[j], v1[j] * v1[j]);
    }
#pragma unroll
    for (int q = 2; q; q >>= 1)
#pragma unroll
      for (int j = 0; j < 4; ++j) { u[j] += __shfl_xor_sync(~0u, u[j], q); w[j] += __shfl_xor_sync(~0u, w[j], q); }
    const float sum = (u[0] + u[2]) + (u[1] + u[3]), ss = (w[0] + w[2]) + (w[1] + w[3]);
    const float mean = sum / C, inv = rsqrtf(fmaxf(ss / C - mean * mean, 0.f) + 1e-5f);
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      half2 h[2] = { __floats2half2_rn((v[i].x - mean) * inv * s[i].x + o[i].x, (v[i].y - mean) * inv * s[i].y + o[i].y),
                     __floats2half2_rn((v[i].z - mean) * inv * s[i].z + o[i].z, (v[i].w - mean) * inv * s[i].w + o[i].w) };
      if (!ok) h[0] = h[1] = __floats2half2_rn(0.f, 0.f);
      *reinterpret_cast<uint2*>(y + (tig * 4 + i * 16) * 2) = *reinterpret_cast<const uint2*>(h);
    }
  }
};
// a warp's 16 rows of A [64] by NT * 8 columns of B, from column c0
template <int NT>
__device__ __forceinline__ void product(float (&acc)[NT][4], const unsigned char* A, const unsigned char* B, int ldb, int c0, int warp, int lane) {
  const int kl = ((lane >> 3) & 1) * 8 + (lane & 7), cl = (lane >> 4) * 8;
#pragma unroll
  for (int nt = 0; nt < NT; ++nt) { acc[nt][0] = 0.f; acc[nt][1] = 0.f; acc[nt][2] = 0.f; acc[nt][3] = 0.f; }
#pragma unroll
  for (int ks = 0; ks < C / 16; ++ks) {
    uint32_t a[4];
    ldsm4(a, A + (warp * 16 + (lane & 15)) * LDA + ks * 32 + (lane >> 4) * 16);
#pragma unroll
    for (int nt = 0; nt < NT; nt += 2) {
      uint32_t vb[4];
      ldsm4t(vb, B + (ks * 16 + kl) * ldb + (c0 + nt * 8 + cl) * 2);
      mma16816(acc[nt], a, vb[0], vb[1]); mma16816(acc[nt + 1], a, vb[2], vb[3]);
    }
  }
}
__device__ __forceinline__ float2 h2(float x, float y) { return __half22float2(__floats2half2_rn(x, y)); }

__global__ void __launch_bounds__(128, 2)
inK(const float* __restrict__ pair, const float* __restrict__ mask, const float* __restrict__ lnS, const float* __restrict__ lnO,
    const half* __restrict__ wt, half* __restrict__ a, half* __restrict__ b, size_t cs, int n, int np, int tiles) {
  extern __shared__ __align__(16) unsigned char sm[];
  unsigned char *As = sm, *Bs = sm + (size_t)R * LDA, *Ts = Bs + (size_t)C * LDG;
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, g = lane >> 2, tig = lane & 3;
#pragma unroll
  for (int p = tid; p < C * LDG / 16; p += 128) cpAsync16(Bs + p * 16, wt + p * 8, true);
  cpCommit();
  const Ln ln(lnS, lnO, tig);
  for (int it = 0; it < tiles; ++it) {
    const size_t q0 = ((size_t)blockIdx.x * tiles + it) * R;
    if (q0 >= cs) break;
    float m[2];
#pragma unroll
    for (int k = 0; k < 2; ++k) {
      const int lr = warp * 16 + k * 8 + g;
      const unsigned q = (unsigned)(q0 + lr), i = q / (unsigned)np, j = q - i * (unsigned)np;
      const bool ok = i < (unsigned)n && j < (unsigned)n;
      const size_t l = ok ? (size_t)i * n + j : 0;
      m[k] = !ok ? 0.f : mask ? mask[l] : 1.f;
      float4 v[4];
      Ln::load(pair + l * C, v, tig);
      ln.row(v, ok, As + lr * LDA, tig);
    }
    if (it == 0) cpWait<0>();
    __syncthreads();
#pragma unroll
    for (int h = 0; h < 2; ++h) {      // (channels 0..31, then 32..63: their projection columns and their gate's)
      float pr[8][4], gt[8][4];
      product<8>(pr, As, Bs, LDG, h * 64, warp, lane);
      product<8>(gt, As, Bs, LDG, 2 * C + h * 64, warp, lane);
#pragma unroll
      for (int nt = 0; nt < 8; ++nt)
#pragma unroll
        for (int k = 0; k < 2; ++k) {      // (a and b of channel 4 nt + tig, row g and row g + 8)
          const float2 p = h2(pr[nt][2 * k], pr[nt][2 * k + 1]), s = h2(gt[nt][2 * k], gt[nt][2 * k + 1]);
          pr[nt][2 * k] = p.x * m[k] * sigm(s.x); pr[nt][2 * k + 1] = p.y * m[k] * sigm(s.y);
        }
#pragma unroll
      for (int w = 0; w < 2; ++w) {      // (a's 32 channels turned through the staging tile, then b's)
#pragma unroll
        for (int nt = 0; nt < 8; ++nt)
#pragma unroll
          for (int k = 0; k < 2; ++k)
            *reinterpret_cast<half*>(Ts + (nt * 4 + tig) * LDT + (warp * 16 + k * 8 + g) * 2) = __float2half_rn(pr[nt][2 * k + w]);
        __syncthreads();
        half* dst = (w ? b : a) + (size_t)(h * 32) * cs + q0;
#pragma unroll
        for (int k = 0; k < 2; ++k) {
          const int x = tid + k * 128, ch = x >> 3, at = (x & 7) * 8;
          if (q0 + at < cs) *reinterpret_cast<uint4*>(dst + (size_t)ch * cs + at) = *reinterpret_cast<const uint4*>(Ts + ch * LDT + at * 2);
        }
        __syncthreads();
      }
    }
  }
}

__global__ void __launch_bounds__(128, 2)
outK(const float* __restrict__ prod, const float* __restrict__ cnS, const float* __restrict__ cnO, const float* __restrict__ lnS,
     const float* __restrict__ lnO, const half* __restrict__ wo, const half* __restrict__ wg, float* __restrict__ pair, size_t cs, int n, int np, int tiles) {
  extern __shared__ __align__(16) unsigned char sm[];
  unsigned char *Ps = sm, *Bs = sm + (size_t)R * LDA, *Gs = Bs + (size_t)C * LDW;
  float* F = reinterpret_cast<float*>(Gs);      // (the product's tile, then, once normed into Ps, the pair's normed rows in its place)
  __shared__ float mean[R], inv[R];
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, g = lane >> 2, tig = lane & 3;
#pragma unroll
  for (int p = tid; p < C * 2 * C / 8; p += 128) {
    const int k = p >> 4, q = p & 15;
    cpAsync16(Bs + k * LDW + q * 16, (q < 8 ? wo : wg) + (size_t)k * C + (q & 7) * 8, true);
  }
  cpCommit();
  const Ln ln(lnS, lnO, tig);
  const size_t rows = (size_t)n * n;
  const float2 cs0 = *reinterpret_cast<const float2*>(cnS + (tid & 31) * 2), co0 = *reinterpret_cast<const float2*>(cnO + (tid & 31) * 2);
  for (int it = 0; it < tiles; ++it) {
    const size_t r0 = ((size_t)blockIdx.x * tiles + it) * R;
    if (r0 >= rows) break;
    // the product's planes: thread t takes row t & 63 of 32 channels
    const int lr0 = tid & 63;
    {
      const size_t r = r0 + lr0; const bool ok = r < rows;
      const unsigned p = (unsigned)(ok ? r : 0), i = p / (unsigned)n;
      const float* pr = prod + ((size_t)i * np + (p - i * (unsigned)n)) + (size_t)((tid >> 6) * 32) * cs;
#pragma unroll
      for (int c = 0; c < 32; ++c) { const float v = pr[(size_t)c * cs]; F[((tid >> 6) * 32 + c) * LDF + lr0] = ok ? v : 0.f; }
    }
    float4 v[2][4] = {};
#pragma unroll
    for (int k = 0; k < 2; ++k) {      // (past the end: zeros, not row 0, which another block may be writing)
      const size_t r = r0 + warp * 16 + k * 8 + g;
      if (r < rows) Ln::load(pair + r * C, v[k], tig);
    }
    if (it == 0) cpWait<0>();
    __syncthreads();
    if (tid < R) {      // (centerNormK's sums: one thread a row, channel after channel)
      float a = 0, b = 0;
#pragma unroll 8
      for (int c = 0; c < C; ++c) { float x = F[c * LDF + tid]; a += x; b += x * x; }
      float mn = a / C; mean[tid] = mn; inv[tid] = rsqrtf(b / C - mn * mn + 1e-5f);
    }
    __syncthreads();
#pragma unroll
    for (int k = 0; k < 16; ++k) {      // (a warp's 16 rows, a lane two channels)
      const int lr = warp * 16 + k, c = lane * 2;
      const float mn = mean[lr], iv = inv[lr];
      *reinterpret_cast<half2*>(Ps + lr * LDA + c * 2) =
          __floats2half2_rn((F[c * LDF + lr] - mn) * iv * cs0.x + co0.x, (F[(c + 1) * LDF + lr] - mn) * iv * cs0.y + co0.y);
    }
    __syncthreads();
#pragma unroll
    for (int k = 0; k < 2; ++k) { const int lr = warp * 16 + k * 8 + g; ln.row(v[k], r0 + lr < rows, Gs + lr * LDA, tig); }
    __syncwarp();
    float pr[8][4], gt[8][4];
    product<8>(pr, Ps, Bs, LDW, 0, warp, lane);
    product<8>(gt, Gs, Bs, LDW, C, warp, lane);
    __syncwarp();
#pragma unroll
    for (int nt = 0; nt < 8; ++nt)
#pragma unroll
      for (int k = 0; k < 2; ++k) {
        const size_t at = (size_t)(warp * 16 + k * 8 + g) * LDA + nt * 16 + tig * 4;
        *reinterpret_cast<half2*>(Ps + at) = __floats2half2_rn(pr[nt][2 * k], pr[nt][2 * k + 1]);
        *reinterpret_cast<half2*>(Gs + at) = __floats2half2_rn(gt[nt][2 * k], gt[nt][2 * k + 1]);
      }
    __syncwarp();
#pragma unroll
    for (int k = 0; k < 2; ++k) {
      const int lr = warp * 16 + k * 8 + g;
      if (r0 + lr >= rows) continue;
      float4* dst = reinterpret_cast<float4*>(pair + (r0 + lr) * C + tig * 4);
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        const size_t at = (size_t)lr * LDA + (tig * 4 + i * 16) * 2;
        const uint2 x = *reinterpret_cast<const uint2*>(Ps + at), y = *reinterpret_cast<const uint2*>(Gs + at);
        const float2 a0 = __half22float2(*reinterpret_cast<const half2*>(&x.x)), a1 = __half22float2(*reinterpret_cast<const half2*>(&x.y));
        const float2 g0 = __half22float2(*reinterpret_cast<const half2*>(&y.x)), g1 = __half22float2(*reinterpret_cast<const half2*>(&y.y));
        float4 p = v[k][i];
        p.x += a0.x * sigm(g0.x); p.y += a0.y * sigm(g0.y); p.z += a1.x * sigm(g1.x); p.w += a1.y * sigm(g1.y);
        dst[i * 4] = p;
      }
    }
    __syncthreads();
  }
}
// Graph-capture-safe one-time SMEM opt-in + PTX>=80 check for inK and outK.
inline bool ready() {
  static LF_TLS int st = 0;      // 0: unchecked, 1: ready, -1: unavailable
  if (st) return st > 0;
  if (capturingNow()) return false;
  if (!fitsSmem(SM_IN) || !fitsSmem(SM_OUT)) { st = -1; return false; }
  cudaFuncAttributes a1{}, a2{};
  if (cudaFuncGetAttributes(&a1, inK)  != cudaSuccess || a1.ptxVersion < 80 ||
      cudaFuncGetAttributes(&a2, outK) != cudaSuccess || a2.ptxVersion < 80) {
    (void)cudaGetLastError();
    st = -1; return false;
  }
  smemAttr(inK, SM_IN);
  smemAttr(outK, SM_OUT);
  st = 1;
  return true;
}
// (cs: a and b are written 16 bytes at a time; 32-bit pair indices)
inline bool on(int Cz, int HW, bool biased, int n, size_t cs) {
  const int cc = ccOf();
#if LF_SM121_0ULP_UNLOCK
  const bool archOk = cc == 120 || cc == 121 || (LF_TRI64E_SM80 && cc >= 80 && cc < 89);
#else
  const bool archOk = cc == 120 || (LF_TRI64E_SM80 && cc >= 80 && cc < 89);
#endif
  return LF_TRI64_E12 && Cz == C && HW == C && !biased && !PAIR16 && archOk && (cs & 7) == 0 && cs < (1ull << 32) && ready();
}
// tiles a block, one after another under one copy of the weights: up to four, as leave every SM eight blocks
inline LF_TLS int TILES = 0;      // (a test's own choice)
inline int tiles(size_t rows) { return TILES ? TILES : (int)std::max<size_t>(1, std::min<size_t>(4, rows / R / ((size_t)tri90::smCount() * 8))); }
inline void runIn(const float* pair, const float* mask, const float* lnS, const float* lnO, const half* wt, half* a, half* b, size_t cs, int n, int np) {
  (void)ready();
  const int nt = tiles(cs);
  inK<<<(unsigned)((cs + R * nt - 1) / (R * nt)), 128, SM_IN, STREAM>>>(pair, mask, lnS, lnO, wt, a, b, cs, n, np, nt);
}
inline void runOut(const float* prod, const float* cnS, const float* cnO, const float* lnS, const float* lnO, const half* wo, const half* wg,
                   float* pair, size_t cs, int n, int np) {
  (void)ready();
  const int nt = tiles((size_t)n * n);
  outK<<<(unsigned)(((size_t)n * n + R * nt - 1) / (R * nt)), 128, SM_OUT, STREAM>>>(prod, cnS, cnO, lnS, lnO, wo, wg, pair, cs, n, np, nt);
}
}  // namespace tri64e
