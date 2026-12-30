// opmin.cuh - the outer product mean's front end for a 64-channel MSA and 32 + 32 outer channels (AF3, Boltz-2, OpenBind-0,
// RoseTTAFold3 without its projection biases) in one kernel: the MSA's LayerNorm, both projections on the tensor cores, the
// alignment mask and the [row][32] L and R layouts - where there were a LayerNorm into a normalised f16 copy of the MSA, a batched
// GEMM and a mask pass over L and R (merge review R45; the donor's gopm::inK<32, false>, opus-55-opt-h100 c5e708ff).
// 🔴 THE LAYERNORM IS MAIN'S TO THE BIT: a warp a row, lane l holding channels l and l + 32, the same butterfly and E[x^2] - E[x]^2
// with 1e-5 (pairtrack.cuh layerNormK<float, half, 64>) - the donor's two-lanes-a-row sums in another order - so the normalised
// f16 rows are the ones the unfused path rounded; the products f32-accumulated as cuBLAS's, rounded to f16 once with the mask
// (0 or 1, so that the mask before or after the rounding is the same value).
#pragma once
namespace opmin {

constexpr int CM = 64, O = 32, NC = 2 * O, R = 64, LDA = CM * 2 + 16, LDB = NC * 2 + 16;
constexpr size_t SMEM = (size_t)R * LDA + (size_t)CM * LDB;      // 9,216 + 9,216 B

__global__ void __launch_bounds__(128, 6)
inK(const float* __restrict__ msa, const float* __restrict__ lnS, const float* __restrict__ lnO, const half* __restrict__ wl,
    const half* __restrict__ wr, const float* __restrict__ mask, half* __restrict__ L, half* __restrict__ Rr, size_t rows) {
  extern __shared__ __align__(16) unsigned char sm[];
  unsigned char* As = sm; unsigned char* Bs = sm + (size_t)R * LDA;
  const size_t row0 = (size_t)blockIdx.x * R;
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, g = lane >> 2, tig = lane & 3;
  // both weights [64][32] side by side as one [64][64] B tile: columns 0..31 left, 32..63 right
  for (int p = threadIdx.x; p < CM * NC / 8; p += 128) {
    const int k = p / (NC / 8), q = p % (NC / 8);
    cpAsync16(Bs + k * LDB + q * 16, (q < O / 8 ? wl : wr) + (size_t)k * O + (q % (O / 8)) * 8, true);
  }
  cpCommit();
  // the LayerNorm as layerNormK's: a warp a row, 16 rows a warp
  const float s0 = __ldg(lnS + lane), s1 = __ldg(lnS + lane + 32), o0 = __ldg(lnO + lane), o1 = __ldg(lnO + lane + 32);
  for (int lr = warp * 16; lr < warp * 16 + 16; ++lr) {
    const size_t r = row0 + lr;
    half* y = reinterpret_cast<half*>(As + lr * LDA);
    if (r >= rows) { y[lane] = __float2half_rn(0.f); y[lane + 32] = __float2half_rn(0.f); continue; }
    const float* x = msa + r * CM;
    float xv[2] = { x[lane], x[lane + 32] }, s = 0, ss = 0;
#pragma unroll
    for (int k = 0; k < 2; ++k) { s += xv[k]; ss += xv[k] * xv[k]; }
#pragma unroll
    for (int o = 16; o; o >>= 1) { s += __shfl_xor_sync(~0u, s, o); ss += __shfl_xor_sync(~0u, ss, o); }
    const float mean = s / CM, inv = rsqrtf(fmaxf(ss / CM - mean * mean, 0.f) + 1e-5f);
    y[lane] = __float2half_rn((xv[0] - mean) * inv * s0 + o0);
    y[lane + 32] = __float2half_rn((xv[1] - mean) * inv * s1 + o1);
  }
  cpWait<0>();
  __syncthreads();
  float acc[NC / 8][4];
#pragma unroll
  for (int nt = 0; nt < NC / 8; ++nt) { acc[nt][0] = 0.f; acc[nt][1] = 0.f; acc[nt][2] = 0.f; acc[nt][3] = 0.f; }
  const int kl = ((lane >> 3) & 1) * 8 + (lane & 7), cl = (lane >> 4) * 8;
#pragma unroll
  for (int ks = 0; ks < CM / 16; ++ks) {
    uint32_t a[4];
    ldsm4(a, As + (warp * 16 + (lane & 15)) * LDA + ks * 32 + (lane >> 4) * 16);
#pragma unroll
    for (int nt = 0; nt < NC / 8; nt += 2) {
      uint32_t vb[4];
      ldsm4t(vb, Bs + (ks * 16 + kl) * LDB + (nt * 8 + cl) * 2);
      mma16816(acc[nt], a, vb[0], vb[1]); mma16816(acc[nt + 1], a, vb[2], vb[3]);
    }
  }
  const size_t ra = row0 + warp * 16 + g, rb = ra + 8;
  const float ma = ra < rows ? __ldg(mask + ra) : 0.f, mb = rb < rows ? __ldg(mask + rb) : 0.f;
#pragma unroll
  for (int nt = 0; nt < NC / 8; ++nt) {
    const int c = nt * 8 + tig * 2, cc = c & (O - 1);
    half* dst = (c < O ? L : Rr) + cc;
    // (rounded to f16 first, as the GEMM wrote it, then masked: scaleRows' order)
    if (ra < rows) {
      const half2 v = __floats2half2_rn(acc[nt][0], acc[nt][1]);
      *reinterpret_cast<half2*>(dst + ra * O) = __floats2half2_rn(__low2float(v) * ma, __high2float(v) * ma);
    }
    if (rb < rows) {
      const half2 v = __floats2half2_rn(acc[nt][2], acc[nt][3]);
      *reinterpret_cast<half2*>(dst + rb * O) = __floats2half2_rn(__low2float(v) * mb, __high2float(v) * mb);
    }
  }
}

// The same front end with the attention's LayerNorm of the rows written beside it (ATT; layerNormDualK's second output), four tiles of
// 64 rows a block: on a small sm_120 card, where the trunk ran layerNormDualK, the two projections by cuBLAS and the mask pass. The
// bytes are theirs: a row on four lanes, a lane its channels 4 t .. 4 t + 3 of every 16, is ln8.cuh's grouping of the add tree a warp
// a row walks (offsets 16, 2 and 1 in the lane, 8 and 4 by shuffle).
#ifndef LF_OPM_IN12
#define LF_OPM_IN12 1
#endif
constexpr int NT8 = 4;
template <bool ATT>
__global__ void __launch_bounds__(128, ATT ? 4 : 5)      // (two LayerNorms' weights held: 96 registers spill)
in8K(const float* __restrict__ msa, const float* __restrict__ lnS, const float* __restrict__ lnO, half* __restrict__ att,
     const float* __restrict__ lnS1, const float* __restrict__ lnO1, const half* __restrict__ wl, const half* __restrict__ wr,
     const float* __restrict__ mask, half* __restrict__ L, half* __restrict__ Rr, size_t rows) {
  extern __shared__ __align__(16) unsigned char sm[];
  unsigned char* As = sm; unsigned char* Bs = sm + (size_t)R * LDA;
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, g = lane >> 2, tig = lane & 3;
#pragma unroll
  for (int p = threadIdx.x; p < CM * NC / 8; p += 128) {
    const int k = p / (NC / 8), q = p % (NC / 8);
    cpAsync16(Bs + k * LDB + q * 16, (q < O / 8 ? wl : wr) + (size_t)k * O + (q % (O / 8)) * 8, true);
  }
  cpCommit();
  float4 s0[4], o0[4], s1[4] = {}, o1[4] = {};
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    const int c = tig * 4 + i * 16;
    s0[i] = *reinterpret_cast<const float4*>(lnS + c); o0[i] = *reinterpret_cast<const float4*>(lnO + c);
    if constexpr (ATT) { s1[i] = *reinterpret_cast<const float4*>(lnS1 + c); o1[i] = *reinterpret_cast<const float4*>(lnO1 + c); }
  }
  const int kl = ((lane >> 3) & 1) * 8 + (lane & 7), cl = (lane >> 4) * 8;
  for (int it = 0; it < NT8; ++it) {
    const size_t row0 = ((size_t)blockIdx.x * NT8 + it) * R;
    if (row0 >= rows) break;
#pragma unroll
    for (int b = 0; b < 2; ++b) {
      const int lr = warp * 16 + b * 8 + g;
      const size_t r = row0 + lr;
      const bool ok = r < rows;
      const float4* x = reinterpret_cast<const float4*>(msa + (ok ? r : 0) * CM + tig * 4);
      float4 v[4];
#pragma unroll
      for (int i = 0; i < 4; ++i) v[i] = x[i * 4];
      float u[4], w[4];
      const float *v0 = &v[0].x, *v1 = &v[1].x, *v2 = &v[2].x, *v3 = &v[3].x;
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        u[j] = (v0[j] + v2[j]) + (v1[j] + v3[j]);
        w[j] = fmaf(v2[j], v2[j], v0[j] * v0[j]) + fmaf(v3[j], v3[j], v1[j] * v1[j]);
      }
#pragma unroll
      for (int o = 2; o; o >>= 1)
#pragma unroll
        for (int j = 0; j < 4; ++j) { u[j] += __shfl_xor_sync(~0u, u[j], o); w[j] += __shfl_xor_sync(~0u, w[j], o); }
      const float s = (u[0] + u[2]) + (u[1] + u[3]), ss = (w[0] + w[2]) + (w[1] + w[3]);
      const float mean = s / CM, inv = rsqrtf(fmaxf(ss / CM - mean * mean, 0.f) + 1e-5f);
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        const float n0 = (v[i].x - mean) * inv, n1 = (v[i].y - mean) * inv, n2 = (v[i].z - mean) * inv, n3 = (v[i].w - mean) * inv;
        half2 y[2] = { __floats2half2_rn(n0 * s0[i].x + o0[i].x, n1 * s0[i].y + o0[i].y),
                       __floats2half2_rn(n2 * s0[i].z + o0[i].z, n3 * s0[i].w + o0[i].w) };
        if (!ok) y[0] = y[1] = __floats2half2_rn(0.f, 0.f);
        *reinterpret_cast<uint2*>(As + lr * LDA + (tig * 4 + i * 16) * 2) = *reinterpret_cast<const uint2*>(y);
        if constexpr (ATT) if (ok) {
          const half2 z[2] = { __floats2half2_rn(n0 * s1[i].x + o1[i].x, n1 * s1[i].y + o1[i].y),
                               __floats2half2_rn(n2 * s1[i].z + o1[i].z, n3 * s1[i].w + o1[i].w) };
          *reinterpret_cast<uint2*>(att + r * CM + tig * 4 + i * 16) = *reinterpret_cast<const uint2*>(z);
        }
      }
    }
    if (it == 0) cpWait<0>();
    __syncthreads();
    float acc[NC / 8][4];
#pragma unroll
    for (int nt = 0; nt < NC / 8; ++nt) { acc[nt][0] = 0.f; acc[nt][1] = 0.f; acc[nt][2] = 0.f; acc[nt][3] = 0.f; }
#pragma unroll
    for (int ks = 0; ks < CM / 16; ++ks) {
      uint32_t a[4];
      ldsm4(a, As + (warp * 16 + (lane & 15)) * LDA + ks * 32 + (lane >> 4) * 16);
#pragma unroll
      for (int nt = 0; nt < NC / 8; nt += 2) {
        uint32_t vb[4];
        ldsm4t(vb, Bs + (ks * 16 + kl) * LDB + (nt * 8 + cl) * 2);
        mma16816(acc[nt], a, vb[0], vb[1]); mma16816(acc[nt + 1], a, vb[2], vb[3]);
      }
    }
    __syncwarp();
    // (each warp its own 16 rows of the tile, spent once its fragments are loaded: the rows out in 16-byte pieces)
    const size_t ra = row0 + warp * 16 + g, rb = ra + 8;
    const float ma = ra < rows ? __ldg(mask + ra) : 0.f, mb = rb < rows ? __ldg(mask + rb) : 0.f;
#pragma unroll
    for (int nt = 0; nt < NC / 8; ++nt) {
      const half2 va = __floats2half2_rn(acc[nt][0], acc[nt][1]), vb = __floats2half2_rn(acc[nt][2], acc[nt][3]);
      half2* o = reinterpret_cast<half2*>(As + (warp * 16 + g) * LDA + nt * 16 + tig * 4);
      *o = __floats2half2_rn(__low2float(va) * ma, __high2float(va) * ma);
      *reinterpret_cast<half2*>(reinterpret_cast<unsigned char*>(o) + 8 * LDA) = __floats2half2_rn(__low2float(vb) * mb, __high2float(vb) * mb);
    }
    __syncwarp();
#pragma unroll
    for (int b = 0; b < 2; ++b) {
      const int lr = warp * 16 + b * 8 + g;
      const size_t r = row0 + lr;
      if (r >= rows) continue;
      const uint4* o = reinterpret_cast<const uint4*>(As + lr * LDA) + tig;
      reinterpret_cast<uint4*>(L + r * O)[tig] = o[0];
      reinterpret_cast<uint4*>(Rr + r * O)[tig] = o[4];
    }
    __syncthreads();
  }
}
#ifndef LF_OPM_IN12_SM89
#define LF_OPM_IN12_SM89 1
#endif
#ifndef LF_OPM_IN12_SM86
#define LF_OPM_IN12_SM86 1
#endif
#ifndef LF_OPM_IN12_SM80
#define LF_OPM_IN12_SM80 1
#endif
inline bool on8(int Cm, int o) {
  const int cc = ccOf();
#if LF_SM121_0ULP_UNLOCK
  return LF_OPM_IN12 && (cc == 120 || cc == 121 || (LF_OPM_IN12_SM89 && cc == 89) || (LF_OPM_IN12_SM86 && cc == 86) || (LF_OPM_IN12_SM80 && cc == 80)) && Cm == CM && o == O;
#else
  return LF_OPM_IN12 && (cc == 120 || (LF_OPM_IN12_SM89 && cc == 89) || (LF_OPM_IN12_SM86 && cc == 86) || (LF_OPM_IN12_SM80 && cc == 80)) && Cm == CM && o == O;
#endif
}
inline void run8(const float* msa, const float* lnS, const float* lnO, half* att, const float* lnS1, const float* lnO1, const half* wl,
                 const half* wr, const float* mask, half* L, half* Rr, size_t rows) {
  const unsigned nb = (unsigned)((rows + R * NT8 - 1) / (R * NT8));
  if (att) in8K<true><<<nb, 128, SMEM, STREAM>>>(msa, lnS, lnO, att, lnS1, lnO1, wl, wr, mask, L, Rr, rows);
  else in8K<false><<<nb, 128, SMEM, STREAM>>>(msa, lnS, lnO, nullptr, nullptr, nullptr, wl, wr, mask, L, Rr, rows);
  CK(cudaGetLastError());
}

inline bool applies(int Cm, int o) { return ccMajor() >= 8 && Cm == CM && o == O; }
inline void run(const float* msa, const float* lnS, const float* lnO, const half* wl, const half* wr, const float* mask,
                half* L, half* Rr, size_t rows) {
  inK<<<(unsigned)((rows + R - 1) / R), 128, SMEM, STREAM>>>(msa, lnS, lnO, wl, wr, mask, L, Rr, rows);
  CK(cudaGetLastError());
}

}  // namespace opmin
