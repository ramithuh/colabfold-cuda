// dtf16_12_tu.cu - Blackwell (sm_120a / sm_121a) exact FP16-input / FP32-accum TMA GEMMs
// for diffusion token transformer linear projections.
// Guarded strictly by #if defined(__CUDA_ARCH_FEAT_SM120_ALL) || defined(__CUDA_ARCH_FEAT_SM121_ALL)
// so multi-arch builds (sm_75..121a + compute_100) compile with 0 warnings and 0 B spills.
// Zero -lcuda dependency (runtime cuTensorMapEncodeTiled via cudaGetDriverEntryPointByVersion).
#include "dtf16_12.h"
#if LF_DT_F16_SM12
#include <cuda.h>
#include <cstdint>
#include <cstring>

namespace dtf16_12 {

#if defined(__CUDA_ARCH_FEAT_SM120_ALL) || defined(__CUDA_ARCH_FEAT_SM121_ALL)
#define DTF16_12_DEV 1
static __global__ void __launch_bounds__(32) dtf16_12ProbeK() {}
#else
#define DTF16_12_DEV 0
static __global__ void dtf16_12ProbeK() {}
#endif

struct RelaxedCaptureGuard {
  cudaStreamCaptureMode prev = cudaStreamCaptureModeRelaxed;
  bool swapped = false;
  RelaxedCaptureGuard() {
    swapped = (cudaThreadExchangeStreamCaptureMode(&prev) == cudaSuccess);
    if (!swapped) (void)cudaGetLastError();
  }
  ~RelaxedCaptureGuard() {
    if (swapped) {
      if (cudaThreadExchangeStreamCaptureMode(&prev) != cudaSuccess) (void)cudaGetLastError();
    }
  }
  RelaxedCaptureGuard(const RelaxedCaptureGuard&) = delete;
  RelaxedCaptureGuard& operator=(const RelaxedCaptureGuard&) = delete;
};

using TmaEncodeFn = CUresult (*)(CUtensorMap*, CUtensorMapDataType, cuuint32_t, void*,
                                 const cuuint64_t*, const cuuint64_t*, const cuuint32_t*, const cuuint32_t*,
                                 CUtensorMapInterleave, CUtensorMapSwizzle,
                                 CUtensorMapL2promotion, CUtensorMapFloatOOBfill);

static TmaEncodeFn resolveTmaEncoder() {
  static const TmaEncodeFn fn = []() -> TmaEncodeFn {
    void* p = nullptr;
    cudaDriverEntryPointQueryResult q{};
#if CUDART_VERSION >= 12050
    const cudaError_t e = cudaGetDriverEntryPointByVersion("cuTensorMapEncodeTiled", &p, 12000, cudaEnableDefault, &q);
#else
    const cudaError_t e = cudaGetDriverEntryPoint("cuTensorMapEncodeTiled", &p, cudaEnableDefault, &q);
#endif
    if (e == cudaSuccess && q == cudaDriverEntryPointSuccess && p) return reinterpret_cast<TmaEncodeFn>(p);
    (void)cudaGetLastError();
    return nullptr;
  }();
  return fn;
}

static int deviceSmCount() {
  int dev = 0, sms = 0;
  if (cudaGetDevice(&dev) != cudaSuccess ||
      cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, dev) != cudaSuccess) {
    (void)cudaGetLastError();
    return 0;
  }
  return sms;
}
#if LF_DT_F16_FORK_SM12
static int deviceCc() {
  int dev = 0, maj = 0, min = 0;
  if (cudaGetDevice(&dev) != cudaSuccess ||
      cudaDeviceGetAttribute(&maj, cudaDevAttrComputeCapabilityMajor, dev) != cudaSuccess ||
      cudaDeviceGetAttribute(&min, cudaDevAttrComputeCapabilityMinor, dev) != cudaSuccess) {
    (void)cudaGetLastError();
    return 0;
  }
  return maj * 10 + min;
}
#endif

#if DTF16_12_DEV
__device__ __forceinline__ uint32_t su(const void* p) { return (uint32_t)__cvta_generic_to_shared(p); }
__device__ __forceinline__ void mb_init(uint32_t b, int c) {
  asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;\n" :: "r"(b), "r"(c) : "memory");
}
__device__ __forceinline__ void mb_expect(uint32_t b, uint32_t bytes) {
  asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;\n" :: "r"(b), "r"(bytes) : "memory");
}
__device__ __forceinline__ void mb_arrive(uint32_t b) {
  asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];\n" :: "r"(b) : "memory");
}
__device__ __forceinline__ void mb_wait(uint32_t b, uint32_t par) {
  asm volatile("{\n .reg .pred P1;\n L:\n mbarrier.try_wait.parity.shared::cta.b64 P1, [%0], %1;\n @P1 bra D;\n bra L;\n D:\n }\n"
               :: "r"(b), "r"(par) : "memory");
}
__device__ __forceinline__ void tma2(uint32_t dst, const CUtensorMap* m, uint32_t bar, int c0, int c1) {
  asm volatile("cp.async.bulk.tensor.2d.shared::cta.global.mbarrier::complete_tx::bytes [%0], [%1, {%3, %4}], [%2];\n"
               :: "r"(dst), "l"(m), "r"(bar), "r"(c0), "r"(c1) : "memory");
}
__device__ __forceinline__ void fence_async_smem() { asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory"); }
__device__ __forceinline__ void ldsm4(uint32_t* r, uint32_t a) {
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
               : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"(a) : "memory");
}
__device__ __forceinline__ void stsm4(uint32_t a, uint32_t r0, uint32_t r1, uint32_t r2, uint32_t r3) {
  asm volatile("stmatrix.sync.aligned.m8n8.x4.shared.b16 [%0], {%1,%2,%3,%4};\n"
               :: "r"(a), "r"(r0), "r"(r1), "r"(r2), "r"(r3) : "memory");
}
__device__ __forceinline__ void mf16(float* c, const uint32_t* a, uint32_t b0, uint32_t b1) {
  asm("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
      : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3]) : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}
#endif

static __global__ void __launch_bounds__(256)
packSliceK(const half* __restrict__ src, half* __restrict__ dst, int K, int N, int ldw, int colOff) {
#if DTF16_12_DEV
  const size_t tot = (size_t)N * (size_t)K;
  const size_t stride = (size_t)gridDim.x * (size_t)blockDim.x;
  for (size_t i = (size_t)blockIdx.x * (size_t)blockDim.x + threadIdx.x; i < tot; i += stride) {
    const int n = (int)(i / (size_t)K);
    const int k = (int)(i - (size_t)n * (size_t)K);
    dst[i] = src[(size_t)k * (size_t)ldw + (size_t)(colOff + n)];
  }
#else
  (void)src; (void)dst; (void)K; (void)N; (void)ldw; (void)colOff;
#endif
}

template <int BM, int BN, int BK, int ST>
__host__ __device__ constexpr size_t gemmSmem() {
  return (size_t)(8 * BK) + (size_t)ST * (BM + BN) * BK + 2 * ST * 8;
}

// BK is in bytes (64 B = 32 FP16 elements, 64B TMA swizzle). Kbytes = 2 * K.
template <int BM, int BN, int WM_W, int WN_W, int ST, int MINB, int GRP>
static __global__ void __launch_bounds__(WM_W * WN_W * 32, MINB)
dtF16Gemm12K(const __grid_constant__ CUtensorMap tmA, const __grid_constant__ CUtensorMap tmB,
             half* __restrict__ Y, int M, int N, int Kbytes, int ldy, float alpha) {
#if DTF16_12_DEV
  constexpr int BK = 64, KS = 2;
  constexpr int NW = WM_W * WN_W, WM = BM / WM_W, WN = BN / WN_W, MT = WM / 16, NT = WN / 8;
  constexpr int A_BYTES = BM * BK, B_BYTES = BN * BK, STG = A_BYTES + B_BYTES;
  constexpr int PITCH = WN * 2 + 16;
  constexpr uint32_t ALIGN = 512u;
#if LF_DT_F16_FORK_SM12
  constexpr int EPI_MT = (MT <= 4) ? MT : 3;
  static_assert(MT <= 2 * EPI_MT, "dtf16_12 epilogue assumes at most 2 MT chunks");
  static_assert(NT % 2 == 0 && WM % 16 == 0 && NW * EPI_MT * 16 * PITCH <= ST * STG, "tile/epilogue layout");
#else
  static_assert(NT % 2 == 0 && WM % 16 == 0 && NW * WM * PITCH <= ST * STG, "tile/epilogue layout");
#endif
  static_assert(gemmSmem<BM, BN, BK, ST>() <= 50176u, "multi-CTA sm_120/121 SMEM budget");
  extern __shared__ __align__(1024) uint8_t smraw[];
  const uint32_t s0 = su(smraw);
  const uint32_t pad = (ALIGN - (s0 & (ALIGN - 1u))) & (ALIGN - 1u);
  const uint32_t sbase = s0 + pad;
  uint8_t* sg = smraw + pad;
  const uint32_t bars = sbase + (uint32_t)(ST * STG);
  const int tid = (int)threadIdx.x, warp = tid >> 5, lane = tid & 31;
  const int wm = warp / WN_W, wn = warp % WN_W;
  const int gridM = (M + BM - 1) / BM, gridN = (N + BN - 1) / BN;
  const int lin = (int)blockIdx.x;
  const int grpTiles = GRP * gridN;
  const int grpId = lin / grpTiles, grpRem = lin - grpId * grpTiles;
  const int mStart = grpId * GRP, mSpan = min(GRP, gridM - mStart);
  const int bm = mStart + (grpRem % mSpan), bn = grpRem / mSpan;
  const int m0 = bm * BM, n0 = bn * BN;
  const int nk = Kbytes >> 6;
  if (tid == 0) {
    for (int s = 0; s < ST; ++s) { mb_init(bars + 8 * s, 1); mb_init(bars + 8 * (ST + s), NW); }
    asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory");
  }
  __syncthreads();
  auto issue = [&](int kt) {
    const int s = kt % ST;
    const uint32_t st = sbase + (uint32_t)(s * STG), fb = bars + (uint32_t)(8 * s);
    mb_expect(fb, STG);
    tma2(st, &tmA, fb, kt << 6, m0);
    tma2(st + A_BYTES, &tmB, fb, kt << 6, n0);
  };
  if (tid == 0) {
#pragma unroll
    for (int kt = 0; kt < ST; ++kt) if (kt < nk) issue(kt);
  }
  float af[MT][NT][4];
#pragma unroll
  for (int i = 0; i < MT; ++i)
#pragma unroll
    for (int j = 0; j < NT; ++j) af[i][j][0] = af[i][j][1] = af[i][j][2] = af[i][j][3] = 0.f;

  auto offA = [&](int mt, int kk) -> uint32_t {
    const int row = wm * WM + mt * 16 + ((lane >> 3) & 1) * 8 + (lane & 7);
    const int ch = kk * 2 + (lane >> 4);
    return (uint32_t)(row * 64 + ((ch ^ ((row >> 1) & 3)) << 4));
  };
  auto offB = [&](int np, int kk) -> uint32_t {
    const int row = wn * WN + np * 8 + (lane >> 4) * 8 + (lane & 7);
    const int ch = kk * 2 + ((lane >> 3) & 1);
    return (uint32_t)(row * 64 + ((ch ^ ((row >> 1) & 3)) << 4));
  };

  for (int kt = 0; kt < nk; ++kt) {
    const int s = kt % ST;
    if (tid == 0 && kt >= 1 && kt - 1 + ST < nk) {
      mb_wait(bars + 8 * (ST + (kt - 1) % ST), (uint32_t)(((kt - 1) / ST) & 1));
      issue(kt - 1 + ST);
    }
    __syncwarp();
    mb_wait(bars + 8 * s, (uint32_t)((kt / ST) & 1));
    const uint32_t aT = sbase + (uint32_t)(s * STG), bT = aT + A_BYTES;
#if LF_DT_F16_FORK_SM12
    if constexpr (MT > 4) {
#pragma unroll
      for (int kk = 0; kk < KS; ++kk) {
        uint32_t aReg1[MT][4], bReg1[NT][2];
#pragma unroll
        for (int np = 0; np < NT; np += 2) {
          uint32_t r[4]; ldsm4(r, bT + offB(np, kk));
          bReg1[np][0] = r[0]; bReg1[np][1] = r[1]; bReg1[np + 1][0] = r[2]; bReg1[np + 1][1] = r[3];
        }
#pragma unroll
        for (int mt = 0; mt < MT; ++mt) ldsm4(aReg1[mt], aT + offA(mt, kk));
#pragma unroll
        for (int mt = 0; mt < MT; ++mt)
#pragma unroll
          for (int nt = 0; nt < NT; ++nt) mf16(af[mt][nt], aReg1[mt], bReg1[nt][0], bReg1[nt][1]);
      }
    } else
#endif
    {
      uint32_t aReg[2][MT][4], bReg[2][NT][2];
#pragma unroll
      for (int np = 0; np < NT; np += 2) {
        uint32_t r[4]; ldsm4(r, bT + offB(np, 0));
        bReg[0][np][0] = r[0]; bReg[0][np][1] = r[1]; bReg[0][np + 1][0] = r[2]; bReg[0][np + 1][1] = r[3];
      }
#pragma unroll
      for (int mt = 0; mt < MT; ++mt) ldsm4(aReg[0][mt], aT + offA(mt, 0));
#pragma unroll
      for (int kk = 0; kk < KS; ++kk) {
        const int cur = kk & 1, nxt = cur ^ 1;
        if (kk + 1 < KS) {
#pragma unroll
          for (int np = 0; np < NT; np += 2) {
            uint32_t r[4]; ldsm4(r, bT + offB(np, kk + 1));
            bReg[nxt][np][0] = r[0]; bReg[nxt][np][1] = r[1]; bReg[nxt][np + 1][0] = r[2]; bReg[nxt][np + 1][1] = r[3];
          }
#pragma unroll
          for (int mt = 0; mt < MT; ++mt) ldsm4(aReg[nxt][mt], aT + offA(mt, kk + 1));
        }
#pragma unroll
        for (int mt = 0; mt < MT; ++mt)
#pragma unroll
          for (int nt = 0; nt < NT; ++nt) mf16(af[mt][nt], aReg[cur][mt], bReg[cur][nt][0], bReg[cur][nt][1]);
      }
    }
    fence_async_smem();
    __syncwarp();
    if (lane == 0) mb_arrive(bars + 8 * (ST + s));
  }

#if LF_DT_F16_FORK_SM12
  if constexpr (MT > 4) {
    const bool scaleAlpha = (alpha != 1.f);
    __syncthreads();
    constexpr int EPI_ROWS = EPI_MT * 16;
    constexpr int CPR = WN / 8;
    const uint32_t sw = sbase + (uint32_t)(warp * EPI_ROWS * PITCH);
    uint8_t* sgw = sg + warp * EPI_ROWS * PITCH;
    auto flushChunk = [&](int mtBase, int mtCount) {
#pragma unroll
      for (int dm = 0; dm < EPI_MT; ++dm) {
        if (dm < mtCount) {
          const int mt = mtBase + dm;
          uint32_t pkRow[NT][2];
#pragma unroll
          for (int nt = 0; nt < NT; ++nt) {
            float x0 = af[mt][nt][0], y0 = af[mt][nt][1], x1 = af[mt][nt][2], y1 = af[mt][nt][3];
            if (scaleAlpha) { x0 *= alpha; y0 *= alpha; x1 *= alpha; y1 *= alpha; }
            const __half2 h0 = __floats2half2_rn(x0, y0);
            const __half2 h1 = __floats2half2_rn(x1, y1);
            memcpy(&pkRow[nt][0], &h0, 4);
            memcpy(&pkRow[nt][1], &h1, 4);
          }
#pragma unroll
          for (int np = 0; np < NT; np += 2) {
            const int mi = lane >> 3, row = dm * 16 + (mi & 1) * 8 + (lane & 7), cb = (np * 8 + (mi >> 1) * 8) * 2;
            stsm4(sw + (uint32_t)(row * PITCH + cb), pkRow[np][0], pkRow[np][1], pkRow[np + 1][0], pkRow[np + 1][1]);
          }
        }
      }
      __syncwarp();
      const int rowsChunk = mtCount * 16;
      for (int i = lane; i < rowsChunk * CPR; i += 32) {
        const int r = i / CPR, c = i % CPR, m = m0 + wm * WM + mtBase * 16 + r, n = n0 + wn * WN + c * 8;
        if (m < M && n < N) {
          const uint4 v = *reinterpret_cast<const uint4*>(sgw + r * PITCH + c * 16);
          *reinterpret_cast<uint4*>(Y + (size_t)m * (size_t)ldy + (size_t)n) = v;
        }
      }
      __syncwarp();
    };
    flushChunk(0, EPI_MT);
    flushChunk(EPI_MT, MT - EPI_MT);
  } else
#endif
  {
    uint32_t pk[MT][NT][2];
    const bool scaleAlpha = (alpha != 1.f);
#pragma unroll
    for (int mt = 0; mt < MT; ++mt) {
#pragma unroll
      for (int nt = 0; nt < NT; ++nt) {
        float x0 = af[mt][nt][0], y0 = af[mt][nt][1], x1 = af[mt][nt][2], y1 = af[mt][nt][3];
        if (scaleAlpha) { x0 *= alpha; y0 *= alpha; x1 *= alpha; y1 *= alpha; }
        const __half2 h0 = __floats2half2_rn(x0, y0);
        const __half2 h1 = __floats2half2_rn(x1, y1);
        memcpy(&pk[mt][nt][0], &h0, 4);
        memcpy(&pk[mt][nt][1], &h1, 4);
      }
    }
    __syncthreads();
    const uint32_t sw = sbase + (uint32_t)(warp * WM * PITCH);
#pragma unroll
    for (int mt = 0; mt < MT; ++mt)
#pragma unroll
      for (int np = 0; np < NT; np += 2) {
        const int mi = lane >> 3, row = mt * 16 + (mi & 1) * 8 + (lane & 7), cb = (np * 8 + (mi >> 1) * 8) * 2;
        stsm4(sw + (uint32_t)(row * PITCH + cb), pk[mt][np][0], pk[mt][np][1], pk[mt][np + 1][0], pk[mt][np + 1][1]);
      }
    __syncwarp();
    constexpr int CPR = WN / 8;
    for (int i = lane; i < WM * CPR; i += 32) {
      const int r = i / CPR, c = i % CPR, m = m0 + wm * WM + r, n = n0 + wn * WN + c * 8;
      if (m < M && n < N) {
        const uint4 v = *reinterpret_cast<const uint4*>(sg + warp * WM * PITCH + r * PITCH + c * 16);
        *reinterpret_cast<uint4*>(Y + (size_t)m * (size_t)ldy + (size_t)n) = v;
      }
    }
  }
#else
  (void)tmA; (void)tmB; (void)Y; (void)M; (void)N; (void)Kbytes; (void)ldy; (void)alpha;
#endif
}

static constexpr size_t SM_96x96_3C   = gemmSmem<96, 96, 64, 2>();   // 25,120 B (3 CTAs/SM)
static constexpr size_t SM_96x128_2C  = gemmSmem<96, 128, 64, 3>();  // 43,568 B (2 CTAs/SM)
static constexpr size_t SM_64x128_3C  = gemmSmem<64, 128, 64, 2>();  // 25,120 B (3 CTAs/SM)
static constexpr size_t SM_128x128_2C = gemmSmem<128, 128, 64, 3>(); // 49,712 B (2 CTAs/SM)
#if LF_DT_F16_FORK_SM12
static constexpr size_t SM_160x128_2C = gemmSmem<160, 128, 64, 2>(); // 37,408 B (2 CTAs/SM)
static_assert(SM_160x128_2C <= 50176u, "sm_120/121 160x128 2-CTA SMEM budget");
#endif
static_assert(SM_96x96_3C <= 33792u && SM_64x128_3C <= 33792u &&
              SM_96x128_2C <= 50176u && SM_128x128_2C <= 50176u, "sm_120/121 SMEM budget");

static bool encode2D(CUtensorMap* m, const void* p, int Kbytes, int rows, uint32_t boxR,
                     CUtensorMapL2promotion l2p) {
  auto fn = resolveTmaEncoder();
  if (!fn || !p || (((uintptr_t)p) & 15u) != 0 || Kbytes <= 0 || (Kbytes & 63) != 0 || rows <= 0) return false;
  const cuuint64_t dim[2] = {(cuuint64_t)Kbytes, (cuuint64_t)rows}, st[1] = {(cuuint64_t)Kbytes};
  const cuuint32_t box[2] = {64u, boxR}, es[2] = {1u, 1u};
  return fn(m, CU_TENSOR_MAP_DATA_TYPE_UINT8, 2, const_cast<void*>(p), dim, st, box, es,
            CU_TENSOR_MAP_INTERLEAVE_NONE, CU_TENSOR_MAP_SWIZZLE_64B,
            l2p, CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE) == CUDA_SUCCESS;
}

bool ready() {
  RelaxedCaptureGuard capGuard;
  cudaFuncAttributes p{}, a{};
  if (cudaFuncGetAttributes(&p, dtf16_12ProbeK) != cudaSuccess || p.maxThreadsPerBlock != 32 ||
      (p.ptxVersion != 120 && p.ptxVersion != 121)) {
    (void)cudaGetLastError();
    return false;
  }
  if (!resolveTmaEncoder() || deviceSmCount() <= 0) return false;
  auto k0 = dtF16Gemm12K<96, 96, 2, 2, 2, 3, 4>;
  auto k1 = dtF16Gemm12K<96, 128, 2, 4, 3, 2, 4>;
  auto k2 = dtF16Gemm12K<64, 128, 2, 2, 2, 3, 4>;
  auto k3 = dtF16Gemm12K<128, 128, 2, 4, 3, 2, 4>;
  if (cudaFuncGetAttributes(&a, k0) != cudaSuccess || cudaFuncGetAttributes(&a, k1) != cudaSuccess ||
      cudaFuncGetAttributes(&a, k2) != cudaSuccess || cudaFuncGetAttributes(&a, k3) != cudaSuccess) {
    (void)cudaGetLastError();
    return false;
  }
  if (cudaFuncSetAttribute(k0, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)SM_96x96_3C) != cudaSuccess ||
      cudaFuncSetAttribute(k1, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)SM_96x128_2C) != cudaSuccess ||
      cudaFuncSetAttribute(k2, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)SM_64x128_3C) != cudaSuccess ||
      cudaFuncSetAttribute(k3, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)SM_128x128_2C) != cudaSuccess) {
    (void)cudaGetLastError();
    return false;
  }
#if LF_DT_F16_FORK_SM12
  auto k4 = dtF16Gemm12K<160, 128, 2, 4, 2, 2, 4>;
  if (cudaFuncGetAttributes(&a, k4) != cudaSuccess ||
      cudaFuncSetAttribute(k4, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)SM_160x128_2C) != cudaSuccess) {
    (void)cudaGetLastError();
    return false;
  }
#endif
  return true;
}

void packWeightSlice(const half* wInOut, half* wtOut, int K, int N, int ldw, int colOff, cudaStream_t stream) {
  if (!wInOut || !wtOut || K <= 0 || N <= 0 || ldw < colOff + N || colOff < 0) return;
  const size_t tot = (size_t)N * (size_t)K;
  const unsigned grid = (unsigned)((tot + 255u) / 256u > 65535u ? 65535u : (tot + 255u) / 256u);
  packSliceK<<<grid, 256, 0, stream>>>(wInOut, wtOut, K, N, ldw, colOff);
}

#if LF_DT_F16_FORK_SM12
bool launchGemm(const half* X, const half* Wt, half* Y, int M, int N, int K, int ldy, float alpha, cudaStream_t stream,
                bool concurrentFork) {
#else
bool launchGemm(const half* X, const half* Wt, half* Y, int M, int N, int K, int ldy, float alpha, cudaStream_t stream) {
#endif
  if (!X || !Wt || !Y || M <= 0 || N <= 0 || K <= 0 || (K & 31) != 0 || (N & 7) != 0 ||
      ldy < N || (ldy & 7) != 0 || ((((uintptr_t)X | (uintptr_t)Wt | (uintptr_t)Y) & 15u) != 0))
    return false;
  const int sms = deviceSmCount();
  if (sms <= 0) return false;

  const int t2 = ((M + 63) / 64) * ((N + 127) / 128);
  // Under-filled grids (< 2/3 of SMs, e.g. NS=1) are faster on cuBLAS Split-K.
  if (t2 < (sms * 2) / 3) return false;

  auto waveCost2 = [&](int tiles, int w1, int w2) -> int {
    const int slots = sms * 2;
    const int full = tiles / slots, rem = tiles - full * slots;
    const int tail = (rem == 0) ? 0 : (rem <= sms ? w1 : w2);
    return full * w2 + tail;
  };
  auto waveCost3 = [&](int tiles, int w1, int w2, int w3) -> int {
    const int slots = sms * 3;
    const int full = tiles / slots, rem = tiles - full * slots;
    const int tail = (rem == 0) ? 0 : (rem <= sms ? w1 : (rem <= 2 * sms ? w2 : w3));
    return full * w3 + tail;
  };

  const int t0 = ((M + 95) / 96) * ((N + 95) / 96);
  const int t1 = ((M + 95) / 96) * ((N + 127) / 128);
  const int t3 = ((M + 127) / 128) * ((N + 127) / 128);

#if LF_DT_F16_WAVE12
  // Recalibrated sm_120a wave costs (ST=2 3-CTA 64x128/96x96 vs ST=3 2-CTA 96x128/128x128),
  // gated to high-SM sm_120 (sms >= 170: RTX 5090 / PRO 6000); sms == 70 and 148 keep stock weights.
  const bool wave12 = (sms >= 170);
  const int c0 = wave12 ? waveCost3(t0, 155, 240, 340) : waveCost3(t0, 155, 238, 318);
  const int c1 = wave12 ? waveCost2(t1, 150, 260)      : waveCost2(t1, 150, 285);
  const int c2 = wave12 ? waveCost3(t2, 145, 215, 335) : waveCost3(t2, 135, 205, 280);
  const int c3 = wave12 ? waveCost2(t3, 185, 315)      : waveCost2(t3, 198, 373);
#else
  const int c0 = waveCost3(t0, 155, 238, 318);
  const int c1 = waveCost2(t1, 150, 285);
  const int c2 = waveCost3(t2, 135, 205, 280);
  const int c3 = waveCost2(t3, 198, 373);
#endif

  int pick = 0, best = c0;
  if (c1 < best) { pick = 1; best = c1; }
  if (c2 < best) { pick = 2; best = c2; }
  if (c3 < best) { pick = 3; best = c3; }
#if LF_DT_F16_FORK_SM12
  const int t4 = ((M + 159) / 160) * ((N + 127) / 128);
  auto waveCost1 = [&](int tiles, int w1) -> int {
    return ((tiles + sms - 1) / sms) * w1;
  };
  if (concurrentFork) {
    // Keep 2-CTA/SM tiles (96x128, 128x128, 160x128: <= 49.7 KB SMEM, <= 128 regs) so 1 GEMM CTA co-resides
    // cleanly on each SM beside concurrent 2-CTA/SM fg2r64 (48 KB) or glu80::upExact12 (45 KB) without 3-CTA slot flooding.
    // Score at 1 GEMM CTA/SM (waveCost1) since the second SM slot is held by the side-stream kernel.
#if LF_DT_F16_WAVE12
    const int f1 = wave12 ? waveCost1(t1, 150) : waveCost1(t1, 150);
    const int f3 = wave12 ? waveCost1(t3, 185) : waveCost1(t3, 198);
    const int f4 = wave12 ? waveCost1(t4, 225) : waveCost1(t4, 240);
#else
    const int f1 = waveCost1(t1, 150);
    const int f3 = waveCost1(t3, 198);
    const int f4 = waveCost1(t4, 240);
#endif
    pick = 1; best = f1;
    if (f3 < best) { pick = 3; best = f3; }
    if (f4 < best) { pick = 4; best = f4; }
  } else if (deviceCc() == 121) {
    // Gate non-fork 160x128 to sm_121 (GB10) until non-fork sm_120a (5090 / PRO 6000) timings are collected.
    const int c4 = waveCost2(t4, 240, 450);
    if (c4 < best) { pick = 4; best = c4; }
  }
#endif

  const int Kbytes = 2 * K;
  CUtensorMap tmA, tmB;
  if (pick == 0) {
    if (!encode2D(&tmA, X, Kbytes, M, 96u, CU_TENSOR_MAP_L2_PROMOTION_L2_128B) ||
        !encode2D(&tmB, Wt, Kbytes, N, 96u, CU_TENSOR_MAP_L2_PROMOTION_L2_256B))
      return false;
    dtF16Gemm12K<96, 96, 2, 2, 2, 3, 4><<<(unsigned)t0, 128, SM_96x96_3C, stream>>>(
        tmA, tmB, Y, M, N, Kbytes, ldy, alpha);
  } else if (pick == 1) {
    if (!encode2D(&tmA, X, Kbytes, M, 96u, CU_TENSOR_MAP_L2_PROMOTION_L2_128B) ||
        !encode2D(&tmB, Wt, Kbytes, N, 128u, CU_TENSOR_MAP_L2_PROMOTION_L2_256B))
      return false;
    dtF16Gemm12K<96, 128, 2, 4, 3, 2, 4><<<(unsigned)t1, 256, SM_96x128_2C, stream>>>(
        tmA, tmB, Y, M, N, Kbytes, ldy, alpha);
  } else if (pick == 2) {
    if (!encode2D(&tmA, X, Kbytes, M, 64u, CU_TENSOR_MAP_L2_PROMOTION_L2_128B) ||
        !encode2D(&tmB, Wt, Kbytes, N, 128u, CU_TENSOR_MAP_L2_PROMOTION_L2_256B))
      return false;
    dtF16Gemm12K<64, 128, 2, 2, 2, 3, 4><<<(unsigned)t2, 128, SM_64x128_3C, stream>>>(
        tmA, tmB, Y, M, N, Kbytes, ldy, alpha);
#if LF_DT_F16_FORK_SM12
  } else if (pick == 4) {
    if (!encode2D(&tmA, X, Kbytes, M, 160u, CU_TENSOR_MAP_L2_PROMOTION_L2_128B) ||
        !encode2D(&tmB, Wt, Kbytes, N, 128u, CU_TENSOR_MAP_L2_PROMOTION_L2_256B))
      return false;
    dtF16Gemm12K<160, 128, 2, 4, 2, 2, 4><<<(unsigned)t4, 256, SM_160x128_2C, stream>>>(
        tmA, tmB, Y, M, N, Kbytes, ldy, alpha);
#endif
  } else {
    if (!encode2D(&tmA, X, Kbytes, M, 128u, CU_TENSOR_MAP_L2_PROMOTION_L2_128B) ||
        !encode2D(&tmB, Wt, Kbytes, N, 128u, CU_TENSOR_MAP_L2_PROMOTION_L2_256B))
      return false;
    dtF16Gemm12K<128, 128, 2, 4, 3, 2, 4><<<(unsigned)t3, 256, SM_128x128_2C, stream>>>(
        tmA, tmB, Y, M, N, Kbytes, ldy, alpha);
  }
  return true;
}

}  // namespace dtf16_12
#endif
