// glu80.cuh - the pair transition's widening at ANY width a multiple of 64, from a bf16 pair, on mma.sync (sm_80 on; Hopper takes
// glu90.cuh, the same algorithm on wgmma): gated = silu(LN(x) W1a) * (LN(x) W1b), [rows, I].
//
// The LayerNorm is FOLDED: LN(x) W = rstd (x (gamma W) - mean colsum(gamma W)) + beta W. The widening is then a GEMM of the raw pair
// against gamma W (bf16, made once a weight), the rows' statistics from a pass of their own, the correction, silu and the product in
// the epilogue - and nothing holds a row whole, so the K loop is a runtime count of 32-channel chunks and one kernel takes every width
// (where fused256.cuh's transitionUpK is instantiated per width: 256, 384, 512 - and stays there, measured 6-7% faster than this on an
// A100 and 2-14% on an RTX PRO 6000 at its widths; this takes the widths between). The pair is bf16 already, so folding rounds nothing
// the GEMM would not (from an f32 pair rounded to bf16 it cost Mol-1's 5CAJ pLDDT 0.3; that form is not taken).
//
// A block is 8 warps over a 128-row x 128-column tile, a warp 32 rows x 64 columns: 32 columns of W1a and the matching 32 of W1b (the
// folded weight's column order), so a thread holds a and b for the same hidden element. Both operands by cp.async through a ring of
// STAGES in shared memory, mma.sync m16n8k16 bf16.
#pragma once
#include <cuda_bf16.h>
#include "pair_tc5.cuh"
#include "wide_tc5.cuh"

namespace glu80 {
constexpr int BM = 128, BN = 128, BK = 32, LDS = BK, NTHR = 256, STAGES = 5;
constexpr int STAGE_ELEMS = (BM + BN) * LDS;
constexpr int SMEM = STAGES * STAGE_ELEMS * 2;          // 5 stages x (BM + BN) x 32 bf16, XOR-swizzled: 80 KB (0 bank conflicts)

#define G80_DEVI __device__ __forceinline__
G80_DEVI uint32_t su32(const void* p) { return (uint32_t)__cvta_generic_to_shared(p); }
G80_DEVI int sw32(int row, int c8) { return row * LDS + (c8 ^ (((row >> 1) & 3) << 3)); }
// 🔴 cp.async IS sm_80's: the helpers are guarded like flash.cuh's, or every build that includes this file for a T4
// (sm_75 - the wheel, Colab's T4) dies in ptxas. glu80::use() never launches this kernel below cc 8, so the T4 branch
// traps rather than emulating.
#if !defined(__CUDA_ARCH__) || __CUDA_ARCH__ >= 800
G80_DEVI void cp16(uint32_t dst, const void* src, bool valid) {
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n" :: "r"(dst), "l"(src), "r"(valid ? 16 : 0) : "memory");
}
G80_DEVI void cp_commit() { asm volatile("cp.async.commit_group;\n" ::: "memory"); }
template <int N> G80_DEVI void cp_wait() { asm volatile("cp.async.wait_group %0;\n" :: "n"(N) : "memory"); }
#else
G80_DEVI void cp16(uint32_t, const void*, bool) { __trap(); }
G80_DEVI void cp_commit() {}
template <int N> G80_DEVI void cp_wait() {}
#endif
G80_DEVI void ldsm4(uint32_t (&r)[4], uint32_t a) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 750
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n" : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"(a));
#endif
}
G80_DEVI void mma(float (&c)[4], const uint32_t (&a)[4], uint32_t b0, uint32_t b1) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
  asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
               : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3]) : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
#else
  (void)c; (void)a; (void)b0; (void)b1; __trap();     // (launched only from compute capability 8.0: use())
#endif
}
G80_DEVI void mmaH(float (&c)[4], const uint32_t (&a)[4], uint32_t b0, uint32_t b1) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
  asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
               : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3]) : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
#else
  (void)c; (void)a; (void)b0; (void)b1; __trap();
#endif
}
G80_DEVI float sigm(float g) { return 1.f / (1.f + __expf(-g)); }
template <class OT> G80_DEVI uint32_t pack2(float lo, float hi);
template <> G80_DEVI uint32_t pack2<__nv_bfloat16>(float lo, float hi) {
  __nv_bfloat162 v = __floats2bfloat162_rn(lo, hi); return *reinterpret_cast<uint32_t*>(&v);
}
template <> G80_DEVI uint32_t pack2<half>(float lo, float hi) { __half2 v = __floats2half2_rn(lo, hi); return *reinterpret_cast<uint32_t*>(&v); }

// x [rows][C] the bf16 pair, wt [2I][C] gamma W1 bf16 in the kernel's column order, st [rows] (mean, rstd), cs/bs [2I] the columns'
// sums (of the bf16 values the GEMM reads) and beta W1; out [rows][I]
// PLAIN: x is ALREADY the normed rows, as f16, and wt W1 itself as f16 in the same column order - no statistics, no correction
// (the MSA's transition: its rows are f32, and folding from them rounded to 16 bits is the form the header says was not taken)
// BS64 (PLAIN only): the gated rows written as silu(a) * b / 64 - BioEmu2's f16 SwiGLU, whose fc3 takes them back at alpha 64
// HX: the pair is stored in FP16 (pair16.h), so x and wt are f16 and the product is the f16 one
// ST: the ring's stages (3, 48 KB: two blocks on an SM of 100 KB). RND: a and b through f16 before the SiLU and the SiLU swigluK's, so
// the output is the f16 GEMM's and swigluK's to the bit
template <class OT, bool PLAIN = false, bool BS64 = false, bool HX = false, int ST = STAGES, bool RND = false>
__global__ void __launch_bounds__(NTHR, 2) upK(const __nv_bfloat16* __restrict__ x, const __nv_bfloat16* __restrict__ wt,
                                               const float2* __restrict__ st, const float* __restrict__ cs, const float* __restrict__ bs,
                                               OT* __restrict__ out, long long rows, int C, int I) {
  extern __shared__ __align__(16) uint8_t smem[];
  __nv_bfloat16* sm = reinterpret_cast<__nv_bfloat16*>(smem);        // [ST][(BM + BN) rows][LDS]: the pair's rows, then W's
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, wm = warp & 3, wn = warp >> 2;
  const long long m0 = (long long)blockIdx.y * BM;
  const int n0 = blockIdx.x * BN, kc = C / BK;
  // a stage: (BM + BN) rows of BK channels in 16-byte pieces, four a row - hoist thread-invariant addresses & swizzles
  constexpr int NP = (BM + BN) * 4 / NTHR;
  const int c8 = 8 * (tid & 3);
  int dstOff[NP];
  const __nv_bfloat16* gBase[NP];
  bool valid[NP];
#pragma unroll
  for (int p = 0; p < NP; ++p) {
    const int piece = tid + NTHR * p, row = piece >> 2;
    dstOff[p] = sw32(row, c8);
    if (row < BM) {
      const long long r = m0 + row;
      valid[p] = (r < rows);
      gBase[p] = x + (valid[p] ? r : 0) * C + c8;
    } else {
      valid[p] = true;
      int col = n0 + row - BM;
      // (RND: wt is ptc::kMajor's, W1's own column order - foldK's map here)
      if constexpr (RND) { const int m = col % (BN / 2); col = col / BN * (BN / 2) + col % BN / (BN / 2) * 32 + m % 32 + (m >= 32 ? I : 0); }
      gBase[p] = wt + (size_t)col * C + c8;
    }
  }
  auto issue = [&](int k) {
    __nv_bfloat16* s = sm + (k % ST) * STAGE_ELEMS;
    const size_t kOff = (size_t)k * BK;
#pragma unroll
    for (int p = 0; p < NP; ++p) cp16(su32(s + dstOff[p]), gBase[p] + kOff, valid[p]);
  };
  float acc[2][8][4];
#pragma unroll
  for (int i = 0; i < 2; ++i)
#pragma unroll
    for (int j = 0; j < 8; ++j)
#pragma unroll
      for (int e = 0; e < 4; ++e) acc[i][j][e] = 0.f;
  const int aRow0 = wm * 32 + (lane & 15), aColBase = (lane >> 4) * 8;
  const int bRowBase = wn * 64 + (lane & 7) + 8 * (lane >> 4), bColBase = ((lane >> 3) & 1) * 8;
#pragma unroll
  for (int s = 0; s < ST - 1; ++s) { if (s < kc) issue(s); cp_commit(); }
  for (int k = 0; k < kc; ++k) {
    cp_wait<ST - 2>();
    __syncthreads();                                   // stage k landed for every thread; stage k - 1 read by every warp
    if (k + ST - 1 < kc) issue(k + ST - 1);
    cp_commit();
    const __nv_bfloat16* sA = sm + (k % ST) * STAGE_ELEMS;
    const __nv_bfloat16* sB = sA + BM * LDS;
#pragma unroll
    for (int kk = 0; kk < BK; kk += 16) {
      uint32_t a[2][4];
#pragma unroll
      for (int i = 0; i < 2; ++i) ldsm4(a[i], su32(sA + sw32(aRow0 + i * 16, kk + aColBase)));
      uint32_t b[2][4];
      ldsm4(b[0], su32(sB + sw32(bRowBase, kk + bColBase)));
#pragma unroll
      for (int jj = 0; jj < 4; ++jj) {                // two n8 tiles a ldmatrix, double-buffered across mma
        if (jj + 1 < 4) ldsm4(b[(jj + 1) & 1], su32(sB + sw32(bRowBase + (jj + 1) * 16, kk + bColBase)));
#pragma unroll
        for (int i = 0; i < 2; ++i) {
          if constexpr (PLAIN || HX) {
            mmaH(acc[i][2 * jj], a[i], b[jj & 1][0], b[jj & 1][1]);
            mmaH(acc[i][2 * jj + 1], a[i], b[jj & 1][2], b[jj & 1][3]);
          } else {
            mma(acc[i][2 * jj], a[i], b[jj & 1][0], b[jj & 1][1]);
            mma(acc[i][2 * jj + 1], a[i], b[jj & 1][2], b[jj & 1][3]);
          }
        }
      }
    }
  }
  cp_wait<0>();
  // the epilogue: n8 tiles 0-3 the a columns, 4-7 their b; rows g and g + 8 of each m16, columns 2 (lane % 4) and + 1
  const int g = lane >> 2, q = 2 * (lane & 3);
  // (the gated rows through a warp's 16 x 32 tile in the finished stages' memory and 16-byte stores - ti8w's form, the RTX
  // PRO 6000 agent's 3cd92b7 - where a thread stored each pair with a four-byte store)
  __syncthreads();
  constexpr int LDO = 80;
  static_assert((NTHR / 32) * 16 * LDO <= ST * STAGE_ELEMS * 2, "the output tiles fit in the stages");
  uint8_t* Os = smem + (size_t)warp * 16 * LDO;
  float2 ca[4], cb[4], ba[4], bb[4];
  if constexpr (!PLAIN) {
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      const int na = n0 + wn * 64 + j * 8 + q, nb = na + 32;
      ca[j] = *reinterpret_cast<const float2*>(cs + na); cb[j] = *reinterpret_cast<const float2*>(cs + nb);
      ba[j] = *reinterpret_cast<const float2*>(bs + na); bb[j] = *reinterpret_cast<const float2*>(bs + nb);
    }
  }
#pragma unroll
  for (int i = 0; i < 2; ++i) {
    const long long r0 = m0 + wm * 32 + i * 16 + g;
    float2 s0 = make_float2(0.f, 1.f), s1 = s0;
    if constexpr (!PLAIN) { s0 = r0 < rows ? st[r0] : make_float2(0.f, 0.f); s1 = r0 + 8 < rows ? st[r0 + 8] : make_float2(0.f, 0.f); }
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      float h[4];
      if constexpr (PLAIN) {
#pragma unroll
        for (int e = 0; e < 4; ++e) {
          if constexpr (RND) {
            const float ya = __half2float(__float2half(acc[i][j][e])), yb = __half2float(__float2half(acc[i][j + 4][e]));
            h[e] = ya * sigmH(ya) * yb;
          } else {
            const float ya = acc[i][j][e];
            h[e] = ya * sigm(ya) * (BS64 ? acc[i][j + 4][e] * (1.f / 64.f) : acc[i][j + 4][e]);
          }
        }
      } else {
#pragma unroll
        for (int e = 0; e < 4; ++e) {
          const float2 s = e < 2 ? s0 : s1;
          const float ya = fmaf(s.y, acc[i][j][e] - s.x * ((e & 1) ? ca[j].y : ca[j].x), (e & 1) ? ba[j].y : ba[j].x);
          const float yb = fmaf(s.y, acc[i][j + 4][e] - s.x * ((e & 1) ? cb[j].y : cb[j].x), (e & 1) ? bb[j].y : bb[j].x);
          h[e] = ya * sigm(ya) * yb;
        }
      }
      *reinterpret_cast<uint32_t*>(Os + g * LDO + (j * 8 + q) * 2) = pack2<OT>(h[0], h[1]);
      *reinterpret_cast<uint32_t*>(Os + (g + 8) * LDO + (j * 8 + q) * 2) = pack2<OT>(h[2], h[3]);
    }
    __syncwarp();
    const long long rb = r0 - g;
    const int hc0 = blockIdx.x * (BN / 2) + wn * 32;
#pragma unroll
    for (int k = 0; k < 2; ++k) {
      const int p = lane + k * 32, orow = p >> 2, oc = (p & 3) * 16;
      if (rb + orow < rows)
        *reinterpret_cast<uint4*>(reinterpret_cast<unsigned char*>(out) + ((size_t)(rb + orow) * I + hc0) * 2 + oc) = *reinterpret_cast<const uint4*>(Os + orow * LDO + oc);
    }
    __syncwarp();
  }
}

// the rows' LayerNorm statistics, (mean, rstd): a warp a row, 8 channels a load, any C a multiple of 8 (cached in regs for C <= 512)
__global__ void rowStatsK(const P16* __restrict__ x, float2* __restrict__ st, long long rows, int C, float eps) {
  const long long row = (long long)blockIdx.x * (blockDim.x / 32) + threadIdx.x / 32;
  const int l = threadIdx.x & 31;
  if (row >= rows) return;
  const uint4* xr = reinterpret_cast<const uint4*>(x + row * C);
  auto sum8 = [](uint4 u, float m, bool sq) {
    const uint32_t w[4] = {u.x, u.y, u.z, u.w};
    float s = 0.f;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      const float2 v = p2f(*reinterpret_cast<const P162*>(&w[i]));
      const float lo = v.x - m, hi = v.y - m;
      s += sq ? lo * lo + hi * hi : lo + hi;
    }
    return s;
  };
  const int n8 = C >> 3;
  if (n8 <= 64) {
    const uint4 v0 = (l < n8) ? xr[l] : make_uint4(0, 0, 0, 0);
    const uint4 v1 = (l + 32 < n8) ? xr[l + 32] : make_uint4(0, 0, 0, 0);
    float s = 0.f;
    if (l < n8) s += sum8(v0, 0.f, false);
    if (l + 32 < n8) s += sum8(v1, 0.f, false);
    for (int o = 16; o; o >>= 1) s += __shfl_xor_sync(0xffffffffu, s, o);
    const float mean = s / C;
    float q = 0.f;
    if (l < n8) q += sum8(v0, mean, true);
    if (l + 32 < n8) q += sum8(v1, mean, true);
    for (int o = 16; o; o >>= 1) q += __shfl_xor_sync(0xffffffffu, q, o);
    if (l == 0) st[row] = make_float2(mean, rsqrtf(q / C + eps));
    return;
  }
  float s = 0.f;
  for (int c = l; c < n8; c += 32) s += sum8(xr[c], 0.f, false);
  for (int o = 16; o; o >>= 1) s += __shfl_xor_sync(0xffffffffu, s, o);
  const float mean = s / C;
  float q = 0.f;
  for (int c = l; c < n8; c += 32) q += sum8(xr[c], mean, true);
  for (int o = 16; o; o >>= 1) q += __shfl_xor_sync(0xffffffffu, q, o);
  if (l == 0) st[row] = make_float2(mean, rsqrtf(q / C + eps));
}

// a wide bf16 pair's triangle input on the B200's tensor cores (wide_tc5.cuh's triWideTc), its statistics first; true where it ran
inline bool triWide(const float* pair, const float* mask, const float* scale, const float* offset, const half* Wp, const half* Wgate, const half* Wl,
                    uint8_t* a8, uint8_t* b8, half* t2, int n, int np, size_t cs, int C, bool T) {
  if (!glutc::triUse(n, np, cs, C)) return false;
  const size_t rows = (size_t)n * n;
  float2* st = scratch<float2>("tri.stats", rows);
  rowStatsK<<<(unsigned)((rows + 7) / 8), 256, 0, STREAM>>>(reinterpret_cast<const P16*>(pair), st, (long long)rows, C, 1e-5f);
  CK(cudaGetLastError());
  glutc::triRun(pair, st, mask, scale, offset, Wp, Wgate, Wl, a8, b8, t2, n, np, cs, C, T);
  return true;
}

// gamma W1 bf16 in the kernel's column order, its columns' sums (of those bf16 values) and beta W1: a thread an output column. Column
// n: tile n / 128, warp column (n % 128) / 64, then 32 of W1a and the matching 32 of W1b
__global__ void foldK(const half* __restrict__ W1, const float* __restrict__ gamma, const float* __restrict__ beta, int C, int I,
                      P16* __restrict__ wt, float* __restrict__ cs, float* __restrict__ bs) {
  const int n = blockIdx.x * blockDim.x + threadIdx.x;
  if (n >= 2 * I) return;
  const int tile = n / BN, wcol = (n % BN) / 64, r = n % 64;
  const int h = tile * (BN / 2) + wcol * 32 + (r % 32);
  const int col = r < 32 ? h : I + h;            // W1 [C][2I]: the a (silu) half, then b
  float sc = 0.f, sb = 0.f;
  for (int k = 0; k < C; ++k) {
    const float wv = __half2float(W1[(size_t)k * 2 * I + col]);
    const P16 v = f1p(gamma[k] * wv);
    wt[(size_t)n * C + k] = v;
    sc += p1f(v);
    sb += beta[k] * wv;
  }
  cs[n] = sc; bs[n] = sb;
}

// Where it runs: a bf16 pair on compute capability 8.0 on other than 9.0 (Hopper's wgmma: glu90.cuh), the 32-channel K chunks and
// 64-column hidden halves whole
inline bool use(int C, int I) {
  static const int cc = ccMajor();
  return bf16Kernels() && cc != 9 && C % 64 == 0 && I % 64 == 0;
}

struct Folded { P16* w; float* cs; float* bs; };
inline Folded folded(const std::string& pre, int C, int I) {
  static LF_TLS std::map<std::string, Folded> cache;
  static LF_TLS bool hooked = false;
  if (!hooked) {
    FORGET_HOOKS.push_back([] {
      for (auto& kv : cache) { CK(cudaFreeAsync(kv.second.w, STREAM)); CK(cudaFreeAsync(kv.second.cs, STREAM)); CK(cudaFreeAsync(kv.second.bs, STREAM)); }
      cache.clear();
    });
    hooked = true;
  }
  auto it = cache.find(pre);
  if (it != cache.end()) return it->second;
  Folded f{poolAllocT<P16>((size_t)2 * I * C), poolAllocT<float>((size_t)2 * I), poolAllocT<float>((size_t)2 * I)};
  foldK<<<(unsigned)((2 * I + 127) / 128), 128, 0, STREAM>>>(Wh(pre + ".transition1"), W(pre + ".inputLayerNormScale"),
                                                               W(pre + ".inputLayerNormOffset"), C, I, f.w, f.cs, f.bs);
  return cache[pre] = f;
}

// gated [rows][I] (OT) = silu(LN(x) W1a) * (LN(x) W1b), x the bf16 pair's rows [rows][C]
template <class OT>
inline void up(const P16* x, size_t rows, int C, int I, const std::string& pre, OT* gated) {
  const Folded f = folded(pre, C, I);
  float2* st = scratch<float2>("glu80.stats", rows);
  rowStatsK<<<(unsigned)((rows + 7) / 8), 256, 0, STREAM>>>(x, st, (long long)rows, C, 1e-5f);
  if constexpr (std::is_same_v<P16, __nv_bfloat16> && std::is_same_v<OT, __nv_bfloat16>) if (glutc::run(reinterpret_cast<const __nv_bfloat16*>(x), rows, C, I, reinterpret_cast<const __nv_bfloat16*>(f.w), f.cs, f.bs, st, gated)) return;   // (the B200)
  static LF_TLS bool attr = false;
  constexpr bool HX = std::is_same_v<P16, half>;
  if (!attr) { smemAttrNamed((upK<OT, false, false, HX>), (size_t)SMEM, "glu80::upK"); attr = true; }
  upK<OT, false, false, HX><<<dim3((unsigned)(2 * I / BN), (unsigned)((rows + BM - 1) / BM)), NTHR, SMEM, STREAM>>>(
    reinterpret_cast<const __nv_bfloat16*>(x), reinterpret_cast<const __nv_bfloat16*>(f.w), st, f.cs, f.bs, gated,
                                                                                                  (long long)rows, C, I);
}

// PLAIN's weight: W1 [C][2I] f16 into the kernel's column order [2I][C] (foldK's, with no scale)
__global__ void plainK(const half* __restrict__ W1, int C, int I, half* __restrict__ wt) {
  const int n = blockIdx.x * blockDim.x + threadIdx.x;
  if (n >= 2 * I) return;
  const int tile = n / BN, wcol = (n % BN) / 64, r = n % 64;
  const int h = tile * (BN / 2) + wcol * 32 + (r % 32);
  const int col = r < 32 ? h : I + h;
  for (int k = 0; k < C; ++k) wt[(size_t)n * C + k] = W1[(size_t)k * 2 * I + col];
}
// an Ampere card (compute capability 8.x), the K chunks and hidden halves whole
inline bool usePlain(int C, int I) {
  static const int cc = ccMajor();
  return bf16Kernels() && cc == 8 && C % 64 == 0 && I % 64 == 0;
}
inline const half* plainWeight(const std::string& pre, int C, int I) {
  static LF_TLS std::map<std::string, half*> cache;
  static LF_TLS bool hooked = false;
  if (!hooked) {
    FORGET_HOOKS.push_back([] { for (auto& kv : cache) CK(cudaFreeAsync(kv.second, STREAM)); cache.clear(); });
    hooked = true;
  }
  auto it = cache.find(pre);
  if (it != cache.end()) return it->second;
  half* w = poolAllocT<half>((size_t)2 * I * C);
  plainK<<<(unsigned)((2 * I + 127) / 128), 128, 0, STREAM>>>(Wh(pre + ".transition1"), C, I, w);
  return cache[pre] = w;
}
inline const half* plainWeightW(const half* W1, int C, int I) {
  static LF_TLS std::map<const half*, half*> cache;
  static LF_TLS bool hooked = false;
  if (!hooked) {
    FORGET_HOOKS.push_back([] { for (auto& kv : cache) CK(cudaFreeAsync(kv.second, STREAM)); cache.clear(); });
    hooked = true;
  }
  auto it = cache.find(W1);
  if (it != cache.end()) return it->second;
  half* w = poolAllocT<half>((size_t)2 * I * C);
  plainK<<<(unsigned)((2 * I + 127) / 128), 128, 0, STREAM>>>(W1, C, I, w);
  return cache[W1] = w;
}
// gated [rows][I] = silu(xn W1a) * (xn W1b), xn the normed rows [rows][C] as f16, w W1 in the kernel's column order
template <class OT, bool BS64 = false>
inline void upPlainW(const half* xn, size_t rows, int C, int I, const half* w, OT* gated) {
  static LF_TLS bool attr = false;
  if (!attr) { smemAttrNamed((upK<OT, true, BS64>), (size_t)SMEM, "glu80::upK plain"); attr = true; }
  upK<OT, true, BS64><<<dim3((unsigned)(2 * I / BN), (unsigned)((rows + BM - 1) / BM)), NTHR, SMEM, STREAM>>>(
    reinterpret_cast<const __nv_bfloat16*>(xn), reinterpret_cast<const __nv_bfloat16*>(w), nullptr, nullptr, nullptr, gated, (long long)rows, C, I);
}
template <class OT>
inline void upPlain(const half* xn, size_t rows, int C, int I, const std::string& pre, OT* gated) {
  upPlainW<OT>(xn, rows, C, I, plainWeight(pre, C, I), gated);
}
// the same, bit for bit linear<half, half>'s and swiglu's: the denoiser's transition on sm_120 and sm_89 (100 KB SMEM), 3 stages (48 KB, 2 blk/SM)
#ifndef LF_DT_UPGLU12
#define LF_DT_UPGLU12 1
#endif
#ifndef LF_DT_UPGLU_SM89
#define LF_DT_UPGLU_SM89 1
#endif
inline bool useExact12(int C, int I, size_t rows = 0) {
#if LF_SM121_0ULP_UNLOCK
  return LF_DT_UPGLU12 && (ccOf() == 120 || ccOf() == 121 || (LF_DT_UPGLU_SM89 && ccOf() == 89 && rows >= 2000)) &&
         bf16Kernels() && C % 64 == 0 && I % 64 == 0;
#else
  return LF_DT_UPGLU12 && (ccOf() == 120 || (LF_DT_UPGLU_SM89 && ccOf() == 89 && rows >= 2000)) &&
         bf16Kernels() && C % 64 == 0 && I % 64 == 0;
#endif
}
// w: W1 [2I][C] (ptc::kMajor's)
inline void upExact12(const half* xn, size_t rows, int C, int I, const half* w, half* gated) {
  constexpr int ST = 3; constexpr size_t smem = ST * STAGE_ELEMS * 2;
  static LF_TLS bool attr = false;
  if (!attr) { smemAttrNamed((upK<half, true, false, false, ST, true>), smem, "glu80::upK exact"); attr = true; }
  upK<half, true, false, false, ST, true><<<dim3((unsigned)(2 * I / BN), (unsigned)((rows + BM - 1) / BM)), NTHR, smem, STREAM>>>(
    reinterpret_cast<const __nv_bfloat16*>(xn), reinterpret_cast<const __nv_bfloat16*>(w), nullptr, nullptr, nullptr, gated, (long long)rows, C, I);
}
// out [rows][N] = alpha x [rows][K] wt^T, wt [N][K] (ptc::kMajor's), f16 with f32 sums in K order: cuBLAS's f16 GEMM to the bit, on
// upK's ring. A block is 4 warps side by side over MR rows x 128 columns (a warp MR x 32), small enough for two blocks an SM - the
// token transformer's two 768-column projections where cuBLASLt's 128 x 128 tile (one block an SM) leaves its last wave mostly empty.
template <int MR, int ST>
__global__ void __launch_bounds__(128, 2) gemmK(const half* __restrict__ x, const half* __restrict__ wt, half* __restrict__ out,
                                                int rows, int K, int N, float alpha) {
  constexpr int SE = (MR + BN) * LDS, PIECES = (MR + BN) * 4, NP = (PIECES + 127) / 128, MI = MR / 16, LDO = 80;
  static_assert(MR % 16 == 0 && 4 * 16 * LDO <= ST * SE * 2, "the output tiles fit in the stages");
  extern __shared__ __align__(16) uint8_t smem[];
  half* sm = reinterpret_cast<half*>(smem);
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  const int m0 = blockIdx.y * MR, n0 = blockIdx.x * BN, kc = K / BK, c8 = 8 * (tid & 3);
  int dstOff[NP]; const half* gBase[NP]; bool valid[NP], live[NP];
#pragma unroll
  for (int p = 0; p < NP; ++p) {
    const int piece = tid + 128 * p, row = piece >> 2;
    live[p] = piece < PIECES;
    dstOff[p] = sw32(live[p] ? row : 0, c8);
    if (row < MR) { const int r = m0 + row; valid[p] = r < rows; gBase[p] = x + (size_t)(valid[p] ? r : 0) * K + c8; }
    else { valid[p] = live[p]; gBase[p] = wt + (size_t)(live[p] ? n0 + row - MR : 0) * K + c8; }
  }
  auto issue = [&](int k) {
    half* s = sm + (k % ST) * SE;
#pragma unroll
    for (int p = 0; p < NP; ++p) if (live[p]) cp16(su32(s + dstOff[p]), gBase[p] + (size_t)k * BK, valid[p]);
  };
  float acc[MI][4][4];
#pragma unroll
  for (int i = 0; i < MI; ++i)
#pragma unroll
    for (int j = 0; j < 4; ++j)
#pragma unroll
      for (int e = 0; e < 4; ++e) acc[i][j][e] = 0.f;
  const int aRow0 = lane & 15, aColBase = (lane >> 4) * 8;
  const int bRowBase = warp * 32 + (lane & 7) + 8 * (lane >> 4), bColBase = ((lane >> 3) & 1) * 8;
#pragma unroll
  for (int s = 0; s < ST - 1; ++s) { if (s < kc) issue(s); cp_commit(); }
  for (int k = 0; k < kc; ++k) {
    cp_wait<ST - 2>();
    __syncthreads();
    if (k + ST - 1 < kc) issue(k + ST - 1);
    cp_commit();
    const half* sA = sm + (k % ST) * SE;
    const half* sB = sA + MR * LDS;
#pragma unroll
    for (int kk = 0; kk < BK; kk += 16) {
      uint32_t a[MI][4], b[2][4];
#pragma unroll
      for (int i = 0; i < MI; ++i) ldsm4(a[i], su32(sA + sw32(aRow0 + i * 16, kk + aColBase)));
#pragma unroll
      for (int jj = 0; jj < 2; ++jj) ldsm4(b[jj], su32(sB + sw32(bRowBase + jj * 16, kk + bColBase)));
#pragma unroll
      for (int jj = 0; jj < 2; ++jj)
#pragma unroll
        for (int i = 0; i < MI; ++i) {
          mmaH(acc[i][2 * jj], a[i], b[jj][0], b[jj][1]);
          mmaH(acc[i][2 * jj + 1], a[i], b[jj][2], b[jj][3]);
        }
    }
  }
  cp_wait<0>();
  __syncthreads();
  // (a warp's 16 x 32 tile through the finished stages' memory and 16-byte stores, as upK's)
  const int g = lane >> 2, q = 2 * (lane & 3);
  uint8_t* Os = smem + (size_t)warp * 16 * LDO;
#pragma unroll
  for (int i = 0; i < MI; ++i) {
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      *reinterpret_cast<uint32_t*>(Os + g * LDO + (j * 8 + q) * 2) = pack2<half>(alpha * acc[i][j][0], alpha * acc[i][j][1]);
      *reinterpret_cast<uint32_t*>(Os + (g + 8) * LDO + (j * 8 + q) * 2) = pack2<half>(alpha * acc[i][j][2], alpha * acc[i][j][3]);
    }
    __syncwarp();
    const int rb = m0 + i * 16;
#pragma unroll
    for (int k = 0; k < 2; ++k) {
      const int p = lane + k * 32, orow = p >> 2, oc = (p & 3) * 16;
      if (rb + orow < rows)
        *reinterpret_cast<uint4*>(reinterpret_cast<unsigned char*>(out) + ((size_t)(rb + orow) * N + n0 + warp * 32) * 2 + oc) = *reinterpret_cast<const uint4*>(Os + orow * LDO + oc);
    }
    __syncwarp();
  }
}
// The tile's rows, or 0 for cuBLAS. An RTX PRO 4000 (70 SMs), 768 columns: where the 128 x 128 tile takes two or three waves and fills
// under 3/4 of them, and cuBLASLt's 128 x 64 does not fit two waves (1,473 to 2,176 rows and 2,945 to 3,312), the height - 96, else 144 -
// that puts every block in ONE wave of two an SM. A block's four projections in order: 1% less at 2,000 rows (400 tokens x 5 samples),
// 4% at 2,950 to 3,190; the diffusion of a fold: 1.1% less at 400 tokens, 3.7% at 600.
// Off: --define=LF_DT_GEMM12=0
#ifndef LF_DT_GEMM12
#define LF_DT_GEMM12 1
#endif
#ifndef LF_DT_GEMM12_80
#define LF_DT_GEMM12_80 0
#endif
inline int gemm12Rows(size_t rows, int N) {
  const int sms = gemm16Sms();
  if (!LF_DT_GEMM12 || ccOf() != 120 || sms != 70 || N != 768 || rows > 8000) return 0;
  const int ct = N / BN, b = ct * (int)((rows + 127) / 128), w = (b + sms - 1) / sms;
  if (w < 2 || 4 * b >= 3 * w * sms) return 0;
  if (ct * (int)((rows + 63) / 64) <= 2 * sms) return 0;       // (cuBLASLt's tile 18 fits two waves)
#if LF_DT_GEMM12_80
  // Six column tiles fit 23 row tiles in one wave of two blocks per SM.
  if (ct * (int)((rows + 79) / 80) <= 2 * sms) return 80;
#endif
  for (int bm : {96, 144}) if (ct * (int)((rows + bm - 1) / bm) <= 2 * sms) return bm;
  return 0;
}
// W [K][N] as linear() takes it; false: cuBLAS's
inline bool gemm12(const half* x, size_t rows, int K, int N, const half* W, half* out, float alpha = 1.f) {
  const int bm = gemm12Rows(rows, N);
  if (!bm || K % BK || bf16Kernels() == false || SCRATCH_DIRECT || ptc::f16WeightDropBits(3) != 0 || (((uintptr_t)x | (uintptr_t)out) & 15)) return false;
  if (!roomFor((size_t)K * N * 2)) return false;     // (a copy of the weight is kept, 151 MB over the 24 blocks: a full card takes cuBLAS's)
  const half* wt = ptc::kMajor(W, K, N);
  const dim3 grid((unsigned)(N / BN), (unsigned)((rows + bm - 1) / bm));
#if LF_DT_GEMM12_80
  if (bm == 80) {
    constexpr size_t smem = 3 * (80 + BN) * LDS * 2;
    gemmK<80, 3><<<grid, 128, smem, STREAM>>>(x, wt, out, (int)rows, K, N, alpha);
    return true;
  }
#endif
  if (bm == 96) {
    constexpr size_t smem = 3 * (96 + BN) * LDS * 2;
    static LF_TLS bool attr = false;
    if (!attr) { smemAttrNamed((gemmK<96, 3>), smem, "glu80::gemmK 96"); attr = true; }
    gemmK<96, 3><<<grid, 128, smem, STREAM>>>(x, wt, out, (int)rows, K, N, alpha);
  } else {
    constexpr size_t smem = 2 * (144 + BN) * LDS * 2;
    static LF_TLS bool attr = false;
    if (!attr) { smemAttrNamed((gemmK<144, 2>), smem, "glu80::gemmK 144"); attr = true; }
    gemmK<144, 2><<<grid, 128, smem, STREAM>>>(x, wt, out, (int)rows, K, N, alpha);
  }
  return true;
}
}  // namespace glu80
