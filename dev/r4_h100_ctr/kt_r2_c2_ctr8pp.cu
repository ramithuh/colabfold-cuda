// kt_r2_c2_ctr8pp.cu — Standalone sm_90a Hopper kill-test harness for R2-C2 (`ctr8pp`)
//
// Compares:
//   - Stock baseline: `tc8::contractK` (4 WGs / 512 thr, NPMAX=288, BROWS=144, k3=0, L2P=NONE)
//   - Candidate A:    `ctr8pp_3wg` (3 WGs / 384 thr = 2 consumer WGs + 1 TMA producer WG,
//                     setmaxnreg 40/232, NB=208, K=224 [128B+64B+32B], swizzled stmatrix epilogue)
//   - Candidate B:    `ctr8pp_2wg` (2 WGs / 256 thr, 0 setmaxnreg, full resident A+B SMEM [155 KB],
//                     dual-lead TMA launch, NB=208, K=224 [128B+64B+32B], swizzled stmatrix epilogue)
// Across order={0,1} and L2 promotion={NONE, 128B}, under both L2-warm and HBM-cold regimes (1,184 calls).
//
// Problem:
//   p[c][r][s] = alpha * sum_{k=0..ne-1} a[c][r][k] * b[c][s][k]
//   a, b: e4m3 (uint8_t), shape [C][ld][ld], zero-padded in [ne..ld) on rows & cols
//   p:    __nv_bfloat16,  shape [C][ld][ld], FP32 accumulation
//   C = 128, ne = 200, ld = 208, cs = ld * ld = 43264
//
// Local compile (sm_90a, stub libcuda):
//   /usr/local/cuda-13.0/bin/nvcc -gencode=arch=compute_90a,code=sm_90a -O3 -std=c++17
//     -Xptxas -v -Xcompiler -Wall /tmp/faster-5090-r4/h100_r2_kt/kt_r2_c2_ctr8pp.cu
//     -L/usr/local/cuda-13.0/lib64/stubs -lcuda -o /tmp/faster-5090-r4/h100_r2_kt/kt_r2_c2_ctr8pp
// Run on H100 SXM (link real libcuda):
//   nvcc -gencode=arch=compute_90a,code=sm_90a -O3 -std=c++17 kt_r2_c2_ctr8pp.cu -lcuda -o kt_r2_c2_ctr8pp && ./kt_r2_c2_ctr8pp

#include <cuda.h>
#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

#if defined(__CUDA_ARCH__) && !defined(__CUDA_ARCH_FEAT_SM90_ALL)
#error "kt_r2_c2_ctr8pp.cu requires sm_90a (-gencode=arch=compute_90a,code=sm_90a)"
#endif

#define CK_CU(expr)                                                                         \
  do {                                                                                      \
    CUresult _r = (expr);                                                                   \
    if (_r != CUDA_SUCCESS) {                                                               \
      const char* _s = nullptr;                                                             \
      cuGetErrorString(_r, &_s);                                                            \
      fprintf(stderr, "CU ERROR %d (%s) at %s:%d: %s\n", (int)_r, _s ? _s : "?", __FILE__, \
              __LINE__, #expr);                                                             \
      exit(1);                                                                              \
    }                                                                                       \
  } while (0)

#define CK_RT(expr)                                                                         \
  do {                                                                                      \
    cudaError_t _e = (expr);                                                                \
    if (_e != cudaSuccess) {                                                                \
      fprintf(stderr, "CUDA ERROR %d (%s) at %s:%d: %s\n", (int)_e,                         \
              cudaGetErrorString(_e), __FILE__, __LINE__, #expr);                           \
      exit(1);                                                                              \
    }                                                                                       \
  } while (0)

// ============================================================================
// Common Hopper sm_90a PTX & TensorMap helpers
// ============================================================================

#define KT_DEVI __device__ __forceinline__

static inline CUtensorMap makeMap3(CUtensorMapDataType t, const void* ptr,
                                   std::array<cuuint64_t, 3> dims,
                                   std::array<cuuint64_t, 2> strides,
                                   std::array<cuuint32_t, 3> box,
                                   CUtensorMapSwizzle sw,
                                   CUtensorMapL2promotion l2p) {
  CUtensorMap m{};
  const cuuint32_t es[3] = { 1u, 1u, 1u };
  CK_CU(cuTensorMapEncodeTiled(&m, t, 3u, const_cast<void*>(ptr),
                               dims.data(), strides.data(), box.data(), es,
                               CU_TENSOR_MAP_INTERLEAVE_NONE, sw, l2p,
                               CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE));
  return m;
}

template <class... M>
KT_DEVI void pfTmaps(const M*... m) {
#if defined(__CUDA_ARCH_FEAT_SM90_ALL)
  const void* const ms[] = { static_cast<const void*>(m)... };
#pragma unroll
  for (const void* x : ms) {
    asm volatile("prefetch.tensormap [%0];\n" :: "l"(x) : "memory");
  }
#endif
}

#if defined(__CUDA_ARCH_FEAT_SM90_ALL)
KT_DEVI uint32_t su(const void* p) { return (uint32_t)__cvta_generic_to_shared(p); }

KT_DEVI void barInit(uint64_t* b, uint32_t c) {
  asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;\n" :: "r"(su(b)), "r"(c) : "memory");
}

KT_DEVI void barArrive(uint64_t* b) {
  asm volatile("{\n .reg .b64 st;\n mbarrier.arrive.shared::cta.b64 st, [%0];\n}\n"
               :: "r"(su(b)) : "memory");
}

KT_DEVI void barExpect(uint64_t* b, uint32_t bytes) {
  asm volatile("{\n .reg .b64 st;\n mbarrier.arrive.expect_tx.shared::cta.b64 st, [%0], %1;\n}\n"
               :: "r"(su(b)), "r"(bytes) : "memory");
}

KT_DEVI void barWait(uint64_t* b, uint32_t phase) {
  uint32_t ok = 0;
  while (!ok) {
    asm volatile(
        "{\n .reg .pred p;\n"
        " mbarrier.try_wait.parity.shared::cta.b64 p, [%1], %2;\n"
        " selp.u32 %0, 1, 0, p;\n}\n"
        : "=r"(ok)
        : "r"(su(b)), "r"(phase)
        : "memory");
  }
}

KT_DEVI void tma3(uint32_t dst, const CUtensorMap* m, uint64_t* bar, int c0, int c1, int c2) {
  asm volatile(
      "cp.async.bulk.tensor.3d.shared::cluster.global.mbarrier::complete_tx::bytes "
      "[%0], [%1, {%3, %4, %5}], [%2];\n"
      :: "r"(dst), "l"(m), "r"(su(bar)), "r"(c0), "r"(c1), "r"(c2)
      : "memory");
}

// K-major Hopper WGMMA SMEM descriptors (PTX ISA 8.x):
//   bits [13:0]  = (addr >> 4) & 0x3fff
//   bits [29:16] = LBO >> 4 (= 1; ignored in K-major swizzled mode)
//   bits [45:32] = SBO >> 4 (8-row core matrix stride: 1024B / 512B / 256B)
//   bits [63:62] = swizzle mode (1 = 128B, 2 = 64B, 3 = 32B)
KT_DEVI uint64_t desc128(uint32_t a) {
  return (uint64_t)((a >> 4) & 0x3fffu) | ((uint64_t)1 << 16) | ((uint64_t)(1024 >> 4) << 32) | ((uint64_t)1 << 62);
}
KT_DEVI uint64_t desc64(uint32_t a) {
  return (uint64_t)((a >> 4) & 0x3fffu) | ((uint64_t)1 << 16) | ((uint64_t)(512 >> 4) << 32) | ((uint64_t)2 << 62);
}
KT_DEVI uint64_t desc32(uint32_t a) {
  return (uint64_t)((a >> 4) & 0x3fffu) | ((uint64_t)1 << 16) | ((uint64_t)(256 >> 4) << 32) | ((uint64_t)3 << 62);
}

KT_DEVI uint32_t packB(float lo, float hi) {
  uint32_t r;
  asm("cvt.rn.bf16x2.f32 %0, %1, %2;\n" : "=r"(r) : "f"(hi), "f"(lo));
  return r;
}

// Stock tc8::contractK WGMMAs (m64n144k32 e4m3 -> f32)
KT_DEVI void mma144_0(float (&d)[72], uint64_t da, uint64_t db) {
  asm volatile(
      "wgmma.mma_async.sync.aligned.m64n144k32.f32.e4m3.e4m3 "
      "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,"
      "%24,%25,%26,%27,%28,%29,%30,%31,%32,%33,%34,%35,%36,%37,%38,%39,%40,%41,%42,%43,%44,%45,%46,%47,"
      "%48,%49,%50,%51,%52,%53,%54,%55,%56,%57,%58,%59,%60,%61,%62,%63,%64,%65,%66,%67,%68,%69,%70,%71}, "
      "%72, %73, 0, 1, 1;\n"
      : "=f"(d[0]),  "=f"(d[1]),  "=f"(d[2]),  "=f"(d[3]),  "=f"(d[4]),  "=f"(d[5]),  "=f"(d[6]),  "=f"(d[7]),
        "=f"(d[8]),  "=f"(d[9]),  "=f"(d[10]), "=f"(d[11]), "=f"(d[12]), "=f"(d[13]), "=f"(d[14]), "=f"(d[15]),
        "=f"(d[16]), "=f"(d[17]), "=f"(d[18]), "=f"(d[19]), "=f"(d[20]), "=f"(d[21]), "=f"(d[22]), "=f"(d[23]),
        "=f"(d[24]), "=f"(d[25]), "=f"(d[26]), "=f"(d[27]), "=f"(d[28]), "=f"(d[29]), "=f"(d[30]), "=f"(d[31]),
        "=f"(d[32]), "=f"(d[33]), "=f"(d[34]), "=f"(d[35]), "=f"(d[36]), "=f"(d[37]), "=f"(d[38]), "=f"(d[39]),
        "=f"(d[40]), "=f"(d[41]), "=f"(d[42]), "=f"(d[43]), "=f"(d[44]), "=f"(d[45]), "=f"(d[46]), "=f"(d[47]),
        "=f"(d[48]), "=f"(d[49]), "=f"(d[50]), "=f"(d[51]), "=f"(d[52]), "=f"(d[53]), "=f"(d[54]), "=f"(d[55]),
        "=f"(d[56]), "=f"(d[57]), "=f"(d[58]), "=f"(d[59]), "=f"(d[60]), "=f"(d[61]), "=f"(d[62]), "=f"(d[63]),
        "=f"(d[64]), "=f"(d[65]), "=f"(d[66]), "=f"(d[67]), "=f"(d[68]), "=f"(d[69]), "=f"(d[70]), "=f"(d[71])
      : "l"(da), "l"(db));
}

KT_DEVI void mma144_1(float (&d)[72], uint64_t da, uint64_t db) {
  asm volatile(
      "wgmma.mma_async.sync.aligned.m64n144k32.f32.e4m3.e4m3 "
      "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,"
      "%24,%25,%26,%27,%28,%29,%30,%31,%32,%33,%34,%35,%36,%37,%38,%39,%40,%41,%42,%43,%44,%45,%46,%47,"
      "%48,%49,%50,%51,%52,%53,%54,%55,%56,%57,%58,%59,%60,%61,%62,%63,%64,%65,%66,%67,%68,%69,%70,%71}, "
      "%72, %73, 1, 1, 1;\n"
      : "+f"(d[0]),  "+f"(d[1]),  "+f"(d[2]),  "+f"(d[3]),  "+f"(d[4]),  "+f"(d[5]),  "+f"(d[6]),  "+f"(d[7]),
        "+f"(d[8]),  "+f"(d[9]),  "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]),
        "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]),
        "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31]),
        "+f"(d[32]), "+f"(d[33]), "+f"(d[34]), "+f"(d[35]), "+f"(d[36]), "+f"(d[37]), "+f"(d[38]), "+f"(d[39]),
        "+f"(d[40]), "+f"(d[41]), "+f"(d[42]), "+f"(d[43]), "+f"(d[44]), "+f"(d[45]), "+f"(d[46]), "+f"(d[47]),
        "+f"(d[48]), "+f"(d[49]), "+f"(d[50]), "+f"(d[51]), "+f"(d[52]), "+f"(d[53]), "+f"(d[54]), "+f"(d[55]),
        "+f"(d[56]), "+f"(d[57]), "+f"(d[58]), "+f"(d[59]), "+f"(d[60]), "+f"(d[61]), "+f"(d[62]), "+f"(d[63]),
        "+f"(d[64]), "+f"(d[65]), "+f"(d[66]), "+f"(d[67]), "+f"(d[68]), "+f"(d[69]), "+f"(d[70]), "+f"(d[71])
      : "l"(da), "l"(db));
}

// ctr8pp WGMMAs (m64n208k32 e4m3 -> f32)
// CRITICAL: SD=0 uses "=f" outputs (NOT "+f") so ptxas does not serialize WGMMA or zero-init accumulators!
KT_DEVI void mma208_0(float (&d)[104], uint64_t da, uint64_t db) {
  asm volatile(
      "wgmma.mma_async.sync.aligned.m64n208k32.f32.e4m3.e4m3 "
      "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,"
      "%24,%25,%26,%27,%28,%29,%30,%31,%32,%33,%34,%35,%36,%37,%38,%39,%40,%41,%42,%43,%44,%45,%46,%47,"
      "%48,%49,%50,%51,%52,%53,%54,%55,%56,%57,%58,%59,%60,%61,%62,%63,%64,%65,%66,%67,%68,%69,%70,%71,"
      "%72,%73,%74,%75,%76,%77,%78,%79,%80,%81,%82,%83,%84,%85,%86,%87,%88,%89,%90,%91,%92,%93,%94,%95,"
      "%96,%97,%98,%99,%100,%101,%102,%103}, %104, %105, 0, 1, 1;\n"
      : "=f"(d[0]),  "=f"(d[1]),  "=f"(d[2]),  "=f"(d[3]),  "=f"(d[4]),  "=f"(d[5]),  "=f"(d[6]),  "=f"(d[7]),
        "=f"(d[8]),  "=f"(d[9]),  "=f"(d[10]), "=f"(d[11]), "=f"(d[12]), "=f"(d[13]), "=f"(d[14]), "=f"(d[15]),
        "=f"(d[16]), "=f"(d[17]), "=f"(d[18]), "=f"(d[19]), "=f"(d[20]), "=f"(d[21]), "=f"(d[22]), "=f"(d[23]),
        "=f"(d[24]), "=f"(d[25]), "=f"(d[26]), "=f"(d[27]), "=f"(d[28]), "=f"(d[29]), "=f"(d[30]), "=f"(d[31]),
        "=f"(d[32]), "=f"(d[33]), "=f"(d[34]), "=f"(d[35]), "=f"(d[36]), "=f"(d[37]), "=f"(d[38]), "=f"(d[39]),
        "=f"(d[40]), "=f"(d[41]), "=f"(d[42]), "=f"(d[43]), "=f"(d[44]), "=f"(d[45]), "=f"(d[46]), "=f"(d[47]),
        "=f"(d[48]), "=f"(d[49]), "=f"(d[50]), "=f"(d[51]), "=f"(d[52]), "=f"(d[53]), "=f"(d[54]), "=f"(d[55]),
        "=f"(d[56]), "=f"(d[57]), "=f"(d[58]), "=f"(d[59]), "=f"(d[60]), "=f"(d[61]), "=f"(d[62]), "=f"(d[63]),
        "=f"(d[64]), "=f"(d[65]), "=f"(d[66]), "=f"(d[67]), "=f"(d[68]), "=f"(d[69]), "=f"(d[70]), "=f"(d[71]),
        "=f"(d[72]), "=f"(d[73]), "=f"(d[74]), "=f"(d[75]), "=f"(d[76]), "=f"(d[77]), "=f"(d[78]), "=f"(d[79]),
        "=f"(d[80]), "=f"(d[81]), "=f"(d[82]), "=f"(d[83]), "=f"(d[84]), "=f"(d[85]), "=f"(d[86]), "=f"(d[87]),
        "=f"(d[88]), "=f"(d[89]), "=f"(d[90]), "=f"(d[91]), "=f"(d[92]), "=f"(d[93]), "=f"(d[94]), "=f"(d[95]),
        "=f"(d[96]), "=f"(d[97]), "=f"(d[98]), "=f"(d[99]), "=f"(d[100]),"=f"(d[101]),"=f"(d[102]),"=f"(d[103])
      : "l"(da), "l"(db));
}

KT_DEVI void mma208_1(float (&d)[104], uint64_t da, uint64_t db) {
  asm volatile(
      "wgmma.mma_async.sync.aligned.m64n208k32.f32.e4m3.e4m3 "
      "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,"
      "%24,%25,%26,%27,%28,%29,%30,%31,%32,%33,%34,%35,%36,%37,%38,%39,%40,%41,%42,%43,%44,%45,%46,%47,"
      "%48,%49,%50,%51,%52,%53,%54,%55,%56,%57,%58,%59,%60,%61,%62,%63,%64,%65,%66,%67,%68,%69,%70,%71,"
      "%72,%73,%74,%75,%76,%77,%78,%79,%80,%81,%82,%83,%84,%85,%86,%87,%88,%89,%90,%91,%92,%93,%94,%95,"
      "%96,%97,%98,%99,%100,%101,%102,%103}, %104, %105, 1, 1, 1;\n"
      : "+f"(d[0]),  "+f"(d[1]),  "+f"(d[2]),  "+f"(d[3]),  "+f"(d[4]),  "+f"(d[5]),  "+f"(d[6]),  "+f"(d[7]),
        "+f"(d[8]),  "+f"(d[9]),  "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]),
        "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]),
        "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31]),
        "+f"(d[32]), "+f"(d[33]), "+f"(d[34]), "+f"(d[35]), "+f"(d[36]), "+f"(d[37]), "+f"(d[38]), "+f"(d[39]),
        "+f"(d[40]), "+f"(d[41]), "+f"(d[42]), "+f"(d[43]), "+f"(d[44]), "+f"(d[45]), "+f"(d[46]), "+f"(d[47]),
        "+f"(d[48]), "+f"(d[49]), "+f"(d[50]), "+f"(d[51]), "+f"(d[52]), "+f"(d[53]), "+f"(d[54]), "+f"(d[55]),
        "+f"(d[56]), "+f"(d[57]), "+f"(d[58]), "+f"(d[59]), "+f"(d[60]), "+f"(d[61]), "+f"(d[62]), "+f"(d[63]),
        "+f"(d[64]), "+f"(d[65]), "+f"(d[66]), "+f"(d[67]), "+f"(d[68]), "+f"(d[69]), "+f"(d[70]), "+f"(d[71]),
        "+f"(d[72]), "+f"(d[73]), "+f"(d[74]), "+f"(d[75]), "+f"(d[76]), "+f"(d[77]), "+f"(d[78]), "+f"(d[79]),
        "+f"(d[80]), "+f"(d[81]), "+f"(d[82]), "+f"(d[83]), "+f"(d[84]), "+f"(d[85]), "+f"(d[86]), "+f"(d[87]),
        "+f"(d[88]), "+f"(d[89]), "+f"(d[90]), "+f"(d[91]), "+f"(d[92]), "+f"(d[93]), "+f"(d[94]), "+f"(d[95]),
        "+f"(d[96]), "+f"(d[97]), "+f"(d[98]), "+f"(d[99]), "+f"(d[100]),"+f"(d[101]),"+f"(d[102]),"+f"(d[103])
      : "l"(da), "l"(db));
}
#endif  // __CUDA_ARCH_FEAT_SM90_ALL

// ============================================================================
// 1. Faithful Stock Baseline: tc8::contractK (verbatim C276 tc8_90.cuh)
// ============================================================================

namespace stock_tc8 {

constexpr int NPMAX = 288, BROWS = 144, NWG = 4, NTHR = 128 * NWG;
constexpr int B_T = NPMAX * 128, B_T2 = NPMAX * 32, B_ALL = 2 * B_T + B_T2;
constexpr int A_T = 64 * 128, A_T2 = 64 * 32, A_STAGE = 2 * A_T + A_T2;
constexpr int C_BUF = 64 * BROWS * 2;
constexpr int SMEM = B_ALL + 4 * A_STAGE + NWG * C_BUF + 16 * 8 + 1024;
static_assert(SMEM <= 232448, "stock tc8 shared memory");

struct Params {
  CUtensorMap ma, ma2, mb, mb2, mp;
  int np;
  float alpha;
  int k3;
};

template <bool FIX_FENCE = false>
__global__ void __launch_bounds__(NTHR, 1) contractK(const __grid_constant__ Params p) {
#if defined(__CUDA_ARCH_FEAT_SM90_ALL)
  extern __shared__ __align__(1024) uint8_t smem_raw[];
  uint8_t* smem = smem_raw + ((1024u - ((uint32_t)__cvta_generic_to_shared(smem_raw) & 1023u)) & 1023u);
  uint8_t* sB = smem;
  uint8_t* sA = sB + B_ALL;
  uint8_t* sC = sA + 4 * A_STAGE;
  uint64_t* bFull = reinterpret_cast<uint64_t*>(sC + NWG * C_BUF);
  uint64_t* aFull = bFull + 4;
  uint64_t* aEmpty = aFull + 4;
  const int tid = threadIdx.x, wg = tid >> 7, c = (int)blockIdx.x;
  const int R = (p.np + 63) / 64;
  if (tid == 0) {
    pfTmaps(&p.ma, &p.ma2, &p.mb, &p.mb2, &p.mp);
    for (int i = 0; i < 3; ++i) barInit(bFull + i, 1);
    for (int i = 0; i < 4; ++i) {
      barInit(aFull + i, 1);
      barInit(aEmpty + i, 2);
    }
    asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory");
  }
  __syncthreads();

  auto issueA = [&](int rb) {
    const int pr = rb & 1, idx = rb >> 1, st = idx & 1;
    if (idx >= 2) barWait(aEmpty + 2 * pr + st, (uint32_t)(((idx >> 1) - 1) & 1));
    uint64_t* bar = aFull + 2 * pr + st;
    barExpect(bar, (uint32_t)(p.k3 ? A_STAGE : 2 * A_T));
    const uint32_t dst = su(sA) + (uint32_t)((2 * pr + st) * A_STAGE);
    tma3(dst, &p.ma, bar, 0, rb * 64, c);
    tma3(dst + A_T, &p.ma, bar, 128, rb * 64, c);
    if (p.k3) tma3(dst + 2 * A_T, &p.ma2, bar, 256, rb * 64, c);
  };
  if (tid == 0) {
    for (int rb = 0; rb < R && rb < 2; ++rb) issueA(rb);
    for (int kt = 0; kt < (p.k3 ? 3 : 2); ++kt) {
      const uint32_t tb = kt < 2 ? (uint32_t)B_T : (uint32_t)B_T2;
      const uint32_t rowB = kt < 2 ? 128u : 32u;
      barExpect(bFull + kt, tb);
      const CUtensorMap* m = kt < 2 ? &p.mb : &p.mb2;
      tma3(su(sB) + (uint32_t)(kt * B_T), m, bFull + kt, kt * 128, 0, c);
      tma3(su(sB) + (uint32_t)(kt * B_T) + BROWS * rowB, m, bFull + kt, kt * 128, BROWS, c);
    }
    for (int rb = 2; rb < R && rb < 4; ++rb) issueA(rb);
  }
  const int pr = wg >> 1, h = wg & 1, lane = tid & 31, wiw = (tid >> 5) & 3, g = lane >> 2, q = lane & 3;
  const bool issuer = (tid & 127) == 0;
  uint8_t* myC = sC + wg * C_BUF;
  const uint32_t bh = su(sB) + (uint32_t)(h * BROWS * 128);
  const uint32_t bh2 = su(sB) + (uint32_t)(2 * B_T + h * BROWS * 32);
  const int colOk = p.np - h * BROWS;
  for (int idx = 0, rb = pr; rb < R; ++idx, rb += 2) {
    const int st = idx & 1;
    barWait(aFull + 2 * pr + st, (uint32_t)((idx >> 1) & 1));
    const uint32_t a0 = su(sA) + (uint32_t)((2 * pr + st) * A_STAGE);
    float d[72];
    if (idx == 0) barWait(bFull, 0);
    asm volatile("wgmma.fence.sync.aligned;\n" ::: "memory");
    mma144_0(d, desc128(a0), desc128(bh));
#pragma unroll
    for (int ks = 1; ks < 4; ++ks) mma144_1(d, desc128(a0 + (uint32_t)(ks * 32)), desc128(bh + (uint32_t)(ks * 32)));
    asm volatile("wgmma.commit_group.sync.aligned;\n" ::: "memory");
    if (idx == 0) barWait(bFull + 1, 0);
    if constexpr (FIX_FENCE) asm volatile("wgmma.fence.sync.aligned;\n" ::: "memory");
#pragma unroll
    for (int ks = 0; ks < 4; ++ks)
      mma144_1(d, desc128(a0 + A_T + (uint32_t)(ks * 32)), desc128(bh + B_T + (uint32_t)(ks * 32)));
    asm volatile("wgmma.commit_group.sync.aligned;\n" ::: "memory");
    if (p.k3) {
      if (idx == 0) barWait(bFull + 2, 0);
      if constexpr (FIX_FENCE) asm volatile("wgmma.fence.sync.aligned;\n" ::: "memory");
      mma144_1(d, desc32(a0 + 2 * A_T), desc32(bh2));
      asm volatile("wgmma.commit_group.sync.aligned;\n" ::: "memory");
    }
    if (idx > 0) {
      if (issuer) asm volatile("cp.async.bulk.wait_group.read 0;\n" ::: "memory");
    }
    asm volatile("wgmma.wait_group.sync.aligned 0;\n" ::: "memory");
#pragma unroll
    for (int i = 0; i < 72; ++i) { asm volatile("" : "+f"(d[i]) :: "memory"); }
    asm volatile("barrier.cta.sync %0, 128;\n" :: "r"(1 + wg) : "memory");
    if (issuer) barArrive(aEmpty + 2 * pr + st);
    if (tid == 0 && idx == 0 && R > 4) issueA(4);
    const uint32_t rr = (uint32_t)(16 * wiw + g);
#pragma unroll
    for (int j = 0; j < 18; ++j) {
      *reinterpret_cast<uint32_t*>(myC + rr * 288u + (uint32_t)((8 * j + 2 * q) * 2)) =
          packB(p.alpha * d[4 * j], p.alpha * d[4 * j + 1]);
      *reinterpret_cast<uint32_t*>(myC + (rr + 8u) * 288u + (uint32_t)((8 * j + 2 * q) * 2)) =
          packB(p.alpha * d[4 * j + 2], p.alpha * d[4 * j + 3]);
    }
    asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
    asm volatile("barrier.cta.sync %0, 128;\n" :: "r"(1 + wg) : "memory");
    if (issuer) {
      if (colOk > 0) {
        asm volatile(
            "cp.async.bulk.tensor.3d.global.shared::cta.bulk_group [%0, {%2, %3, %4}], [%1];\n"
            :: "l"(&p.mp), "r"(su(myC)), "r"(h * BROWS), "r"(rb * 64), "r"(c)
            : "memory");
      }
      asm volatile("cp.async.bulk.commit_group;\n" ::: "memory");
    }
  }
  if (issuer) asm volatile("cp.async.bulk.wait_group 0;\n" ::: "memory");
#endif
}

static inline Params makeParams(int ne, int ld, size_t cs, int C, float alpha,
                                const uint8_t* a, const uint8_t* b, __nv_bfloat16* p) {
  Params pr{};
  // Exact C276 tc8_90.cuh:618-639 logic for L=ne=200, np=ld=208, l2p=NONE, k3=0
  const int np = ld;
  const int rows = (ne < np && ne > BROWS && ne > 64 * ((np + 63) / 64 - 1)) ? ne : np;
  const int pdr = (rows < np) ? rows : np;
  const int pdc = std::min(np, ((pdr + 15) / 16) * 16);
  const std::array<cuuint64_t, 3> dims = { (cuuint64_t)np, (cuuint64_t)rows, (cuuint64_t)C };
  const std::array<cuuint64_t, 2> str  = { (cuuint64_t)np, (cuuint64_t)cs };
  const CUtensorMapL2promotion l2p = CU_TENSOR_MAP_L2_PROMOTION_NONE;
  pr.ma  = makeMap3(CU_TENSOR_MAP_DATA_TYPE_UINT8, a, dims, str, { 128u, 64u, 1u }, CU_TENSOR_MAP_SWIZZLE_128B, l2p);
  pr.ma2 = makeMap3(CU_TENSOR_MAP_DATA_TYPE_UINT8, a, dims, str, { 32u, 64u, 1u }, CU_TENSOR_MAP_SWIZZLE_32B, l2p);
  pr.mb  = makeMap3(CU_TENSOR_MAP_DATA_TYPE_UINT8, b, dims, str, { 128u, (cuuint32_t)BROWS, 1u }, CU_TENSOR_MAP_SWIZZLE_128B, l2p);
  pr.mb2 = makeMap3(CU_TENSOR_MAP_DATA_TYPE_UINT8, b, dims, str, { 32u, (cuuint32_t)BROWS, 1u }, CU_TENSOR_MAP_SWIZZLE_32B, l2p);
  pr.mp  = makeMap3(CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, p,
                    { (cuuint64_t)pdc, (cuuint64_t)pdr, (cuuint64_t)C },
                    { (cuuint64_t)np * 2ull, (cuuint64_t)cs * 2ull },
                    { (cuuint32_t)BROWS, 64u, 1u }, CU_TENSOR_MAP_SWIZZLE_NONE, l2p);
  pr.np = np;
  pr.alpha = alpha;
  pr.k3 = (np > 256) ? 1 : 0;
  return pr;
}

}  // namespace stock_tc8

// ============================================================================
// 2. Candidate `ctr8pp`: E4M3 2-WG Ping-Pong Contraction (NB=208, K=224)
//    - 3 K-tiles: 128B (4×k32) + 64B (2×k32) + 32B (1×k32) -> exact 7 WGMMAs
//    - Both `ctr8pp_3wg` (384 thr, setmaxnreg 40/232, persistent-capable port of ctr16pp.cuh)
//      and  `ctr8pp_2wg` (256 thr, 0 setmaxnreg, full resident A+B SMEM, dual-lead TMA)
// ============================================================================

namespace ctr8pp {

constexpr int NB = 208;
constexpr int KT = 3;                                // k=0..127 (128B), k=128..191 (64B), k=192..223 (32B)
constexpr int B_T0 = NB * 128;                       // 26,624 B (26 KB)
constexpr int B_T1 = NB * 64;                        // 13,312 B (13 KB)
constexpr int B_T2 = NB * 32;                        //  6,656 B (6.5 KB)
constexpr int B_ALL = B_T0 + B_T1 + B_T2;            // 46,592 B
constexpr int OFF_A = (B_ALL + 1023) & ~1023;        // 47,104 B (46 KB, 1024B-aligned)

constexpr int A_T0 = 64 * 128;                       // 8,192 B (8 KB)
constexpr int A_T1 = 64 * 64;                        // 4,096 B (4 KB)
constexpr int A_T2 = 64 * 32;                        // 2,048 B (2 KB)
constexpr int A_T  = A_T0;                           // 8,192 B ring stage (3wg)
constexpr int A_RB = A_T0 + A_T1 + A_T2;             // 14,336 B contiguous per row block (2wg)

constexpr int C_T = 64 * 64 * 2;                     // 8,192 B (128B-swizzled 64x64 bf16 box)
constexpr int C_T4 = 64 * 16 * 2;                    // 2,048 B (32B-swizzled 64x16 bf16 box)
constexpr int C_ALL = 3 * C_T + C_T4;                // 26,624 B per consumer WG

// 3-WG layout (384 thr: 2 consumer WGs + 1 producer WG, NST=4 stages per consumer ring)
constexpr int NST3 = 4;
constexpr int OFF_C3 = OFF_A + 2 * NST3 * A_T;       // 112,640 B
constexpr int OFF_BAR3 = OFF_C3 + 2 * C_ALL;         // 165,888 B
constexpr int NBAR3 = 4 * NST3 + KT + 3;             // 16 + 3 + 3 = 22 barriers
constexpr int SMEM3 = OFF_BAR3 + NBAR3 * 8 + 1024;   // 167,088 B (163.2 KB)

// 2-WG layout (256 thr: 2 consumer WGs, all 4 row blocks of A + full B resident in SMEM)
constexpr int MAX_R2 = 4;
constexpr int OFF_C2 = OFF_A + MAX_R2 * A_RB;        // 104,448 B
constexpr int OFF_BAR2 = OFF_C2 + 2 * C_ALL;         // 157,696 B
constexpr int NBAR2 = KT + MAX_R2 * KT + 2;          // 3 + 12 + 2 = 17 barriers
constexpr int SMEM2 = OFF_BAR2 + NBAR2 * 8 + 1024;   // 158,856 B (155.1 KB)

static_assert(B_ALL == 46592, "B_ALL must be 46,592 B");
static_assert(SMEM3 <= 232448 && (B_T0 % 1024) == 0 && (B_T1 % 1024) == 0 && (B_T2 % 256) == 0,
              "ctr8pp 3wg smem/align");
static_assert((C_T % 1024) == 0 && (C_ALL % 1024) == 0 && (OFF_C3 % 1024) == 0,
              "ctr8pp 3wg C align");
static_assert(SMEM2 <= 232448 && (A_RB % 1024) == 0 && (OFF_C2 % 1024) == 0,
              "ctr8pp 2wg smem/align");

struct Params {
  CUtensorMap ma0, ma1, ma2, mb0, mb1, mb2, mpA, mpC;
  int items, R;
  float alpha;
};

#if defined(__CUDA_ARCH_FEAT_SM90_ALL)
// Shared epilogue: swizzled stmatrix.m8n8.x4 into 3×64-col (128B) + 1×16-col (32B) boxes + TMA 3D store
KT_DEVI void epilogueStore(const Params& p, uint8_t* myC, float (&d)[104],
                           int w, int wiw, int lane, bool lead, bool& stored, int rb, int c) {
#pragma unroll
  for (int i = 0; i < NB / 2; ++i) { asm volatile("" : "+f"(d[i]) :: "memory"); }
  if (stored && lead) { asm volatile("cp.async.bulk.wait_group.read 0;\n" ::: "memory"); }
  asm volatile("barrier.cta.sync %0, 128;\n" :: "r"(1 + w) : "memory");

  const float al = p.alpha;
  const int mi = lane & 7, mj = lane >> 4;
  const uint32_t row = (uint32_t)(16 * wiw + 8 * ((lane >> 3) & 1) + mi);
  const uint32_t cBase = su(myC);
#pragma unroll
  for (int j = 0; j < NB / 8; j += 2) {
    const int jj = j + mj;
    uint32_t addr;
    if (j < 24) {
      addr = cBase + (uint32_t)((jj >> 3) * C_T) + row * 128u + (uint32_t)(((jj & 7) ^ mi) << 4);
    } else {
      addr = cBase + (uint32_t)(3 * C_T) + row * 32u + (uint32_t)(((jj & 1) ^ (mi >> 2)) << 4);
    }
    const uint32_t r0 = packB(al * d[4 * j + 0], al * d[4 * j + 1]);
    const uint32_t r1 = packB(al * d[4 * j + 2], al * d[4 * j + 3]);
    const uint32_t r2 = packB(al * d[4 * j + 4], al * d[4 * j + 5]);
    const uint32_t r3 = packB(al * d[4 * j + 6], al * d[4 * j + 7]);
    asm volatile("stmatrix.sync.aligned.m8n8.x4.shared.b16 [%0], {%1, %2, %3, %4};\n"
                 :: "r"(addr), "r"(r0), "r"(r1), "r"(r2), "r"(r3) : "memory");
  }

  asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
  asm volatile("barrier.cta.sync %0, 128;\n" :: "r"(1 + w) : "memory");
  if (lead) {
#pragma unroll
    for (int bx = 0; bx < 3; ++bx) {
      asm volatile(
          "cp.async.bulk.tensor.3d.global.shared::cta.bulk_group [%0, {%2, %3, %4}], [%1];\n"
          :: "l"(&p.mpA), "r"(cBase + (uint32_t)(bx * C_T)), "r"(64 * bx), "r"(rb * 64), "r"(c)
          : "memory");
    }
    asm volatile(
        "cp.async.bulk.tensor.3d.global.shared::cta.bulk_group [%0, {%2, %3, %4}], [%1];\n"
        :: "l"(&p.mpC), "r"(cBase + (uint32_t)(3 * C_T)), "r"(192), "r"(rb * 64), "r"(c)
        : "memory");
    asm volatile("cp.async.bulk.commit_group;\n" ::: "memory");
  }
  stored = true;
}

template <int ORDER>
KT_DEVI void consumer3wg(const Params& p, uint8_t* smem, int w, int wiw, int lane, bool lead) {
  const uint32_t sB = su(smem);
  const uint32_t sA = su(smem + OFF_A) + (uint32_t)(w * NST3 * A_T);
  uint8_t* myC = smem + OFF_C3 + w * C_ALL;
  uint64_t* bars = reinterpret_cast<uint64_t*>(smem + OFF_BAR3);
  uint64_t* aFull = bars + w * 2 * NST3;
  uint64_t* aEmpty = aFull + NST3;
  uint64_t* bFull = bars + 4 * NST3;
  uint64_t* bFree = bFull + KT;
  uint64_t* turn = bFree + 1;

  const int bid = (int)blockIdx.x, gridN = (int)gridDim.x;
  const int nItems = (p.items - bid + gridN - 1) / gridN;
  int slot = 0, lap = 0, j = 0;
  bool stored = false;

  auto advSlot = [&]() __attribute__((always_inline)) {
    slot = (slot + 1 == NST3) ? 0 : slot + 1;
    lap += (slot == 0);
  };

  for (int it = 0; it < nItems; ++it) {
    const int c = bid + it * gridN;
    bool first = true;
    for (int rb = w; rb < p.R; rb += 2) {
      float d[NB / 2];
      if constexpr (ORDER != 0) {
        if (w == 1) barWait(turn + 1, (uint32_t)(j & 1));
        else if (j > 0) barWait(turn, (uint32_t)((j - 1) & 1));
      }

      // kt = 0: k=0..127 (128B swizzle, 4 x k32)
      {
        if (first) barWait(bFull + 0, (uint32_t)(it & 1));
        barWait(aFull + slot, (uint32_t)(lap & 1));
        asm volatile("wgmma.fence.sync.aligned;\n" ::: "memory");
        const uint32_t a0 = sA + (uint32_t)(slot * A_T);
        const uint32_t b0 = sB;
        mma208_0(d, desc128(a0),       desc128(b0));
        mma208_1(d, desc128(a0 + 32u), desc128(b0 + 32u));
        mma208_1(d, desc128(a0 + 64u), desc128(b0 + 64u));
        mma208_1(d, desc128(a0 + 96u), desc128(b0 + 96u));
        asm volatile("wgmma.commit_group.sync.aligned;\n" ::: "memory");
      }
      const int s0 = slot;
      advSlot();

      // kt = 1: k=128..191 (64B swizzle, 2 x k32)
      {
        if (first) barWait(bFull + 1, (uint32_t)(it & 1));
        barWait(aFull + slot, (uint32_t)(lap & 1));
        asm volatile("wgmma.fence.sync.aligned;\n" ::: "memory");
        const uint32_t a1 = sA + (uint32_t)(slot * A_T);
        const uint32_t b1 = sB + (uint32_t)B_T0;
        mma208_1(d, desc64(a1),       desc64(b1));
        mma208_1(d, desc64(a1 + 32u), desc64(b1 + 32u));
        asm volatile("wgmma.commit_group.sync.aligned;\n" ::: "memory");
        asm volatile("wgmma.wait_group.sync.aligned 1;\n" ::: "memory");
        if (lead) barArrive(aEmpty + s0);
      }
      const int s1 = slot;
      advSlot();

      // kt = 2: k=192..223 (32B swizzle, 1 x k32)
      {
        if (first) barWait(bFull + 2, (uint32_t)(it & 1));
        barWait(aFull + slot, (uint32_t)(lap & 1));
        asm volatile("wgmma.fence.sync.aligned;\n" ::: "memory");
        const uint32_t a2 = sA + (uint32_t)(slot * A_T);
        const uint32_t b2 = sB + (uint32_t)(B_T0 + B_T1);
        mma208_1(d, desc32(a2), desc32(b2));
        asm volatile("wgmma.commit_group.sync.aligned;\n" ::: "memory");
        asm volatile("wgmma.wait_group.sync.aligned 1;\n" ::: "memory");
        if (lead) barArrive(aEmpty + s1);
      }
      const int s2 = slot;
      advSlot();

      asm volatile("wgmma.wait_group.sync.aligned 0;\n" ::: "memory");
      if (lead) barArrive(aEmpty + s2);
      if constexpr (ORDER != 0) {
        if (lead) barArrive(turn + (1 - w));
      }
      ++j;
      first = false;
      if (rb + 2 >= p.R && lead) barArrive(bFree);

      epilogueStore(p, myC, d, w, wiw, lane, lead, stored, rb, c);
    }
  }
  if (lead) { asm volatile("cp.async.bulk.wait_group 0;\n" ::: "memory"); }
}
#endif  // __CUDA_ARCH_FEAT_SM90_ALL

template <int ORDER>
__global__ void __launch_bounds__(384, 1) ctr8pp3wgK(const __grid_constant__ Params p) {
#if defined(__CUDA_ARCH_FEAT_SM90_ALL)
  extern __shared__ __align__(1024) uint8_t smem_raw[];
  uint8_t* smem = smem_raw + ((1024u - ((uint32_t)__cvta_generic_to_shared(smem_raw) & 1023u)) & 1023u);
  uint64_t* bars = reinterpret_cast<uint64_t*>(smem + OFF_BAR3);
  const int tid = (int)threadIdx.x;
  const int wg = __shfl_sync(~0u, tid >> 7, 0);
  const int wiw = (tid >> 5) & 3;
  const int lane = tid & 31;

  if (tid == 0) {
    pfTmaps(&p.ma0, &p.ma1, &p.ma2, &p.mb0, &p.mb1, &p.mb2, &p.mpA, &p.mpC);
    for (int i = 0; i < 4 * NST3; ++i) barInit(bars + i, 1);
    for (int i = 0; i < KT; ++i) barInit(bars + 4 * NST3 + i, 1);
    barInit(bars + 4 * NST3 + KT, 2);      // bFree
    barInit(bars + 4 * NST3 + KT + 1, 1);  // turn[0]
    barInit(bars + 4 * NST3 + KT + 2, 1);  // turn[1]
    asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory");
  }
  __syncthreads();

  if (wg == 2) {
    asm volatile("setmaxnreg.dec.sync.aligned.u32 40;\n" ::: "memory");
    if (tid == 256) {
      uint64_t* bFull = bars + 4 * NST3;
      uint64_t* bFree = bFull + KT;
      const uint32_t sB = su(smem);
      const uint32_t sA0 = su(smem + OFF_A);
      const int bid = (int)blockIdx.x, gridN = (int)gridDim.x;
      const int nItems = (p.items - bid + gridN - 1) / gridN;
      int slot[2] = { 0, 0 }, lap[2] = { 0, 0 }, cnt[2] = { 0, 0 };
      for (int it = 0; it < nItems; ++it) {
        const int c = bid + it * gridN;
        if (it > 0) barWait(bFree, (uint32_t)((it - 1) & 1));
        for (int pr = 0; 2 * pr < p.R; ++pr) {
          for (int kt = 0; kt < KT; ++kt) {
            if (pr == 0) {
              if (kt == 0) {
                barExpect(bFull + 0, (uint32_t)B_T0);
                tma3(sB, &p.mb0, bFull + 0, 0, 0, c);
              } else if (kt == 1) {
                barExpect(bFull + 1, (uint32_t)B_T1);
                tma3(sB + (uint32_t)B_T0, &p.mb1, bFull + 1, 128, 0, c);
              } else {
                barExpect(bFull + 2, (uint32_t)B_T2);
                tma3(sB + (uint32_t)(B_T0 + B_T1), &p.mb2, bFull + 2, 192, 0, c);
              }
            }
            for (int w = 0; w < 2; ++w) {
              const int rb = 2 * pr + w;
              if (rb >= p.R) continue;
              uint64_t* aFull = bars + w * 2 * NST3;
              uint64_t* aEmpty = aFull + NST3;
              if (cnt[w] >= NST3) barWait(aEmpty + slot[w], (uint32_t)((lap[w] - 1) & 1));
              const uint32_t dst = sA0 + (uint32_t)((w * NST3 + slot[w]) * A_T);
              if (kt == 0) {
                barExpect(aFull + slot[w], (uint32_t)A_T0);
                tma3(dst, &p.ma0, aFull + slot[w], 0, rb * 64, c);
              } else if (kt == 1) {
                barExpect(aFull + slot[w], (uint32_t)A_T1);
                tma3(dst, &p.ma1, aFull + slot[w], 128, rb * 64, c);
              } else {
                barExpect(aFull + slot[w], (uint32_t)A_T2);
                tma3(dst, &p.ma2, aFull + slot[w], 192, rb * 64, c);
              }
              ++cnt[w];
              slot[w] = (slot[w] + 1 == NST3) ? 0 : slot[w] + 1;
              lap[w] += (slot[w] == 0);
            }
          }
        }
      }
    }
    return;
  }

  asm volatile("setmaxnreg.inc.sync.aligned.u32 232;\n" ::: "memory");
  const bool lead = (wiw == 0 && lane == 0);
  consumer3wg<ORDER>(p, smem, wg, wiw, lane, lead);
#endif
}

// 2-WG Ablation: 256 threads (2 consumer WGs, 0 producer WG, 0 setmaxnreg -> 255 regs/thr native)
// All 4 row blocks of A (56 KB) + full B (45.5 KB) + 2x swizzled C staging (52 KB) = 155 KB SMEM.
// 1 CTA per channel (grid = C = 128, exact fit on 132 SMs); dual-lead TMA launch (tid=0 & tid=128).
template <int ORDER>
__global__ void __launch_bounds__(256, 1) ctr8pp2wgK(const __grid_constant__ Params p) {
#if defined(__CUDA_ARCH_FEAT_SM90_ALL)
  extern __shared__ __align__(1024) uint8_t smem_raw[];
  uint8_t* smem = smem_raw + ((1024u - ((uint32_t)__cvta_generic_to_shared(smem_raw) & 1023u)) & 1023u);
  const uint32_t sB = su(smem);
  const uint32_t sA = su(smem + OFF_A);
  uint64_t* bars = reinterpret_cast<uint64_t*>(smem + OFF_BAR2);
  uint64_t* bFull = bars;               // [3]
  uint64_t* aFull = bars + KT;          // [4 * 3]
  uint64_t* turn  = aFull + MAX_R2 * KT; // [2]

  const int tid = (int)threadIdx.x;
  const int w = tid >> 7;
  const int wiw = (tid >> 5) & 3;
  const int lane = tid & 31;
  const bool lead = (wiw == 0 && lane == 0);
  const int c = (int)blockIdx.x;

  if (tid == 0) {
    pfTmaps(&p.ma0, &p.ma1, &p.ma2, &p.mb0, &p.mb1, &p.mb2, &p.mpA, &p.mpC);
#pragma unroll
    for (int i = 0; i < NBAR2; ++i) barInit(bars + i, 1);
    asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory");
  }
  __syncthreads();

  auto issueARb = [&](int rb) __attribute__((always_inline)) {
    const uint32_t base = sA + (uint32_t)(rb * A_RB);
    uint64_t* ab = aFull + rb * KT;
    barExpect(ab + 0, (uint32_t)A_T0);
    tma3(base, &p.ma0, ab + 0, 0, rb * 64, c);
    barExpect(ab + 1, (uint32_t)A_T1);
    tma3(base + (uint32_t)A_T0, &p.ma1, ab + 1, 128, rb * 64, c);
    barExpect(ab + 2, (uint32_t)A_T2);
    tma3(base + (uint32_t)(A_T0 + A_T1), &p.ma2, ab + 2, 192, rb * 64, c);
  };

  // Dual-lead TMA issue: tid==0 issues B[0..2] interleaved with A[0,*] then A[2,*];
  // tid==128 issues A[1,*] then A[3,*] concurrently with zero barrier contention.
  if (tid == 0) {
    // Priority: B[0] + A[0,0] first so WG0 starts WGMMA at minimal latency
    barExpect(bFull + 0, (uint32_t)B_T0);
    tma3(sB, &p.mb0, bFull + 0, 0, 0, c);
    barExpect(aFull + 0, (uint32_t)A_T0);
    tma3(sA, &p.ma0, aFull + 0, 0, 0, c);

    barExpect(bFull + 1, (uint32_t)B_T1);
    tma3(sB + (uint32_t)B_T0, &p.mb1, bFull + 1, 128, 0, c);
    barExpect(aFull + 1, (uint32_t)A_T1);
    tma3(sA + (uint32_t)A_T0, &p.ma1, aFull + 1, 128, 0, c);

    barExpect(bFull + 2, (uint32_t)B_T2);
    tma3(sB + (uint32_t)(B_T0 + B_T1), &p.mb2, bFull + 2, 192, 0, c);
    barExpect(aFull + 2, (uint32_t)A_T2);
    tma3(sA + (uint32_t)(A_T0 + A_T1), &p.ma2, aFull + 2, 192, 0, c);

    if (p.R > 2) issueARb(2);
  } else if (tid == 128) {
    if (p.R > 1) issueARb(1);
    if (p.R > 3) issueARb(3);
  }

  uint8_t* myC = smem + OFF_C2 + w * C_ALL;
  bool first = true, stored = false;
  int j = 0;

  for (int rb = w; rb < p.R; rb += 2) {
    float d[NB / 2];
    if constexpr (ORDER != 0) {
      if (w == 1) barWait(turn + 1, (uint32_t)(j & 1));
      else if (j > 0) barWait(turn, (uint32_t)((j - 1) & 1));
    }

    const uint32_t aBase = sA + (uint32_t)(rb * A_RB);
    uint64_t* ab = aFull + rb * KT;

    // kt = 0: k=0..127 (128B swizzle, 4 x k32)
    if (first) barWait(bFull + 0, 0);
    barWait(ab + 0, 0);
    asm volatile("wgmma.fence.sync.aligned;\n" ::: "memory");
    {
      const uint32_t a0 = aBase;
      const uint32_t b0 = sB;
      mma208_0(d, desc128(a0),       desc128(b0));
      mma208_1(d, desc128(a0 + 32u), desc128(b0 + 32u));
      mma208_1(d, desc128(a0 + 64u), desc128(b0 + 64u));
      mma208_1(d, desc128(a0 + 96u), desc128(b0 + 96u));
      asm volatile("wgmma.commit_group.sync.aligned;\n" ::: "memory");
    }

    // kt = 1: k=128..191 (64B swizzle, 2 x k32) — no wait_group needed (resident A!)
    if (first) barWait(bFull + 1, 0);
    barWait(ab + 1, 0);
    asm volatile("wgmma.fence.sync.aligned;\n" ::: "memory");
    {
      const uint32_t a1 = aBase + (uint32_t)A_T0;
      const uint32_t b1 = sB + (uint32_t)B_T0;
      mma208_1(d, desc64(a1),       desc64(b1));
      mma208_1(d, desc64(a1 + 32u), desc64(b1 + 32u));
      asm volatile("wgmma.commit_group.sync.aligned;\n" ::: "memory");
    }

    // kt = 2: k=192..223 (32B swizzle, 1 x k32)
    if (first) barWait(bFull + 2, 0);
    barWait(ab + 2, 0);
    asm volatile("wgmma.fence.sync.aligned;\n" ::: "memory");
    {
      const uint32_t a2 = aBase + (uint32_t)(A_T0 + A_T1);
      const uint32_t b2 = sB + (uint32_t)(B_T0 + B_T1);
      mma208_1(d, desc32(a2), desc32(b2));
      asm volatile("wgmma.commit_group.sync.aligned;\n" ::: "memory");
    }

    asm volatile("wgmma.wait_group.sync.aligned 0;\n" ::: "memory");
    if constexpr (ORDER != 0) {
      if (lead) barArrive(turn + (1 - w));
    }
    ++j;
    first = false;

    epilogueStore(p, myC, d, w, wiw, lane, lead, stored, rb, c);
  }
  if (lead) { asm volatile("cp.async.bulk.wait_group 0;\n" ::: "memory"); }
#endif
}

static inline Params makeParams(int ne, int ld, size_t cs, int C, float alpha,
                                const uint8_t* a, const uint8_t* b, __nv_bfloat16* p,
                                CUtensorMapL2promotion l2p) {
  Params q{};
  const std::array<cuuint64_t, 3> dimsAB = { (cuuint64_t)ne, (cuuint64_t)ne, (cuuint64_t)C };
  const std::array<cuuint64_t, 2> strAB  = { (cuuint64_t)ld, (cuuint64_t)cs };
  // Sector-aligned BF16 output width (208 BF16 = 416 B = 13 x 32B sectors), matching tc8::contractK
  const int pdr = ne;
  const int pdc = std::min(ld, ((ne + 15) / 16) * 16);
  const std::array<cuuint64_t, 3> dimsP = { (cuuint64_t)pdc, (cuuint64_t)pdr, (cuuint64_t)C };
  const std::array<cuuint64_t, 2> strP  = { (cuuint64_t)ld * 2ull, (cuuint64_t)cs * 2ull };

  q.ma0 = makeMap3(CU_TENSOR_MAP_DATA_TYPE_UINT8, a, dimsAB, strAB, { 128u, 64u, 1u }, CU_TENSOR_MAP_SWIZZLE_128B, l2p);
  q.ma1 = makeMap3(CU_TENSOR_MAP_DATA_TYPE_UINT8, a, dimsAB, strAB, {  64u, 64u, 1u }, CU_TENSOR_MAP_SWIZZLE_64B,  l2p);
  q.ma2 = makeMap3(CU_TENSOR_MAP_DATA_TYPE_UINT8, a, dimsAB, strAB, {  32u, 64u, 1u }, CU_TENSOR_MAP_SWIZZLE_32B,  l2p);

  q.mb0 = makeMap3(CU_TENSOR_MAP_DATA_TYPE_UINT8, b, dimsAB, strAB, { 128u, (cuuint32_t)NB, 1u }, CU_TENSOR_MAP_SWIZZLE_128B, l2p);
  q.mb1 = makeMap3(CU_TENSOR_MAP_DATA_TYPE_UINT8, b, dimsAB, strAB, {  64u, (cuuint32_t)NB, 1u }, CU_TENSOR_MAP_SWIZZLE_64B,  l2p);
  q.mb2 = makeMap3(CU_TENSOR_MAP_DATA_TYPE_UINT8, b, dimsAB, strAB, {  32u, (cuuint32_t)NB, 1u }, CU_TENSOR_MAP_SWIZZLE_32B,  l2p);

  q.mpA = makeMap3(CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, p, dimsP, strP, { 64u, 64u, 1u }, CU_TENSOR_MAP_SWIZZLE_128B, l2p);
  q.mpC = makeMap3(CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, p, dimsP, strP, { 16u, 64u, 1u }, CU_TENSOR_MAP_SWIZZLE_32B,  l2p);
  q.items = C;
  q.R = (ne + 63) / 64;
  q.alpha = alpha;
  return q;
}

}  // namespace ctr8pp

// ============================================================================
// 3. Host E4M3 / BF16 exact conversion & CPU FP32 reference
// ============================================================================

static inline float e4m3ToFloat(uint8_t bits) {
  const uint32_t sign = (bits >> 7) & 1u;
  const uint32_t exp  = (bits >> 3) & 0xFu;
  const uint32_t mant = bits & 0x7u;
  if (exp == 15u && mant == 7u) return NAN;  // E4M3FN NaN
  float v;
  if (exp == 0u) {
    v = ldexpf((float)mant, -9);
  } else {
    v = ldexpf((float)(8u + mant), (int)exp - 10);
  }
  return sign ? -v : v;
}

static inline uint16_t floatToBf16Rn(float f) {
  uint32_t u = 0;
  std::memcpy(&u, &f, sizeof(u));
  if ((u & 0x7FFFFFFFu) > 0x7F800000u) return 0x7FC0u;  // canonical NaN
  const uint32_t lsb = (u >> 16) & 1u;
  const uint32_t rounding_bias = 0x7FFFu + lsb;
  u += rounding_bias;
  return (uint16_t)(u >> 16);
}

static inline float bf16ToFloat(uint16_t h) {
  uint32_t u = (uint32_t)h << 16;
  float f = 0.0f;
  std::memcpy(&f, &u, sizeof(f));
  return f;
}

static inline uint32_t xorshift32(uint32_t& s) {
  s ^= s << 13;
  s ^= s >> 17;
  s ^= s << 5;
  return s;
}

// Generate realistic non-NaN E4M3FN bytes covering mixed signs, exponents, subnormals & zeros
static inline uint8_t randE4m3(uint32_t& rng) {
  const uint32_t r = xorshift32(rng);
  const uint32_t sign = (r & 1u) << 7;
  const uint32_t bucket = (r >> 1) & 15u;
  if (bucket == 0u) return 0x00u;  // exact zero
  // Exponents 2..9 -> magnitudes ~2^-5 .. 2^2 (realistic post-LayerNorm/SwiGLU FP8 activations)
  const uint32_t exp  = (bucket == 1u) ? 0u : (2u + ((r >> 5) % 8u));
  const uint32_t mant = (r >> 9) & 7u;
  return (uint8_t)(sign | (exp << 3) | mant);
}

// Lightweight L2 pre-touch kernel (simulates tin90 writing a, b right before contraction)
__global__ void touchAbK(const uint8_t* __restrict__ a, const uint8_t* __restrict__ b,
                         uint32_t* __restrict__ sink, size_t nBytes) {
  const size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  const size_t stride = (size_t)gridDim.x * blockDim.x;
  uint32_t acc = 0;
  const size_t nVec = nBytes / 16u;
  const uint4* av = reinterpret_cast<const uint4*>(a);
  const uint4* bv = reinterpret_cast<const uint4*>(b);
  for (size_t i = idx; i < nVec; i += stride) {
    const uint4 va = av[i];
    const uint4 vb = bv[i];
    acc ^= va.x ^ vb.x;
  }
  if ((threadIdx.x & 31) == 0 && acc == 0xDEADBEEFu) sink[blockIdx.x] = acc;
}

// Lightweight fill kernel for sentinel verification
__global__ void fillU16K(uint16_t* dst, uint16_t val, size_t n) {
  const size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  const size_t stride = (size_t)gridDim.x * blockDim.x;
  for (size_t i = idx; i < n; i += stride) dst[i] = val;
}

// ============================================================================
// 4. Variant table, Verification, and CUDA-Graph Benchmarking
// ============================================================================

enum class VariantKind {
  StockTc8,
  StockTc8Fenced,
  Ctr8pp3wgO1,
  Ctr8pp3wgO0,
  Ctr8pp2wgO1,
  Ctr8pp2wgO0
};

struct VariantSpec {
  const char* name;
  VariantKind kind;
  CUtensorMapL2promotion l2p;
  bool isBaseline;
  bool isCandidate;
};

struct BenchResult {
  const char* name;
  bool isBaseline;
  bool isCandidate;
  size_t bitDiffsVsStock;
  double maxAbsVsCpu;
  double relRmsVsCpu;
  double msL2Warm1;
  double msL2Warm2;
  double msHbmCold8;
};

int main() {
  constexpr int C = 128;
  constexpr int ne = 200;
  constexpr int ld = 208;
  constexpr size_t cs = (size_t)ld * (size_t)ld;   // 43,264
  constexpr size_t abElems = (size_t)C * cs;       // 5,537,792 B (5.28 MiB, 5.54 MB)
  constexpr size_t pElems  = (size_t)C * cs;       // 5,537,792 bf16 (11.08 MB)
  constexpr int N_CALLS = 1184;
  constexpr int N_SETS  = 8;                       // 8 x 22.15 MB = 177.2 MB >> 50 MB H100 L2
  constexpr int N_REPLAYS = 5;
  constexpr float ALPHA = 0.0053515625f;           // realistic non-pow2 FP8 dequant alpha (1.37 / 256)
  constexpr double KILL_BAR_MS = 3.5;

  CK_RT(cudaFree(0));  // initialize primary CUDA context before Driver API calls

  int dev = 0, sms = 0, ccMaj = 0, ccMin = 0, l2Bytes = 0;
  cudaDeviceProp prop{};
  CK_RT(cudaGetDevice(&dev));
  CK_RT(cudaGetDeviceProperties(&prop, dev));
  CK_RT(cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, dev));
  CK_RT(cudaDeviceGetAttribute(&ccMaj, cudaDevAttrComputeCapabilityMajor, dev));
  CK_RT(cudaDeviceGetAttribute(&ccMin, cudaDevAttrComputeCapabilityMinor, dev));
  CK_RT(cudaDeviceGetAttribute(&l2Bytes, cudaDevAttrL2CacheSize, dev));

  printf("=== R2-C2 Kill-Test: ctr8pp (L=200, C=%d, ne=%d, ld=%d) vs stock tc8::contractK ===\n",
         C, ne, ld);
  printf("Device: %s (sm_%d%d, %d SMs, L2=%.1f MB)\n",
         prop.name, ccMaj, ccMin, sms, (double)l2Bytes / (1024.0 * 1024.0));
  printf("Footprint: a=%.2f MB, b=%.2f MB (a+b=%.2f MB), p=%.2f MB, 1-set=%.2f MB, %d-set=%.2f MB\n",
         (double)abElems / 1e6, (double)abElems / 1e6, (double)(2 * abElems) / 1e6,
         (double)(pElems * 2) / 1e6, (double)(2 * abElems + 2 * pElems) / 1e6,
         N_SETS, (double)N_SETS * (double)(2 * abElems + 2 * pElems) / 1e6);
  printf("SMEM: stock_tc8=%d B, ctr8pp_3wg=%d B (B_ALL=%d B), ctr8pp_2wg=%d B (B_ALL=%d B)\n\n",
         stock_tc8::SMEM, ctr8pp::SMEM3, ctr8pp::B_ALL, ctr8pp::SMEM2, ctr8pp::B_ALL);

  // Configure dynamic SMEM attributes on all kernels
  CK_RT(cudaFuncSetAttribute(stock_tc8::contractK<false>, cudaFuncAttributeMaxDynamicSharedMemorySize, stock_tc8::SMEM));
  CK_RT(cudaFuncSetAttribute(stock_tc8::contractK<true>,  cudaFuncAttributeMaxDynamicSharedMemorySize, stock_tc8::SMEM));
  CK_RT(cudaFuncSetAttribute(ctr8pp::ctr8pp3wgK<1>, cudaFuncAttributeMaxDynamicSharedMemorySize, ctr8pp::SMEM3));
  CK_RT(cudaFuncSetAttribute(ctr8pp::ctr8pp3wgK<0>, cudaFuncAttributeMaxDynamicSharedMemorySize, ctr8pp::SMEM3));
  CK_RT(cudaFuncSetAttribute(ctr8pp::ctr8pp2wgK<1>, cudaFuncAttributeMaxDynamicSharedMemorySize, ctr8pp::SMEM2));
  CK_RT(cudaFuncSetAttribute(ctr8pp::ctr8pp2wgK<0>, cudaFuncAttributeMaxDynamicSharedMemorySize, ctr8pp::SMEM2));

  // Host inputs (zero-padded in [ne..ld) on both rows and columns)
  std::vector<uint8_t> hA(abElems, 0), hB(abElems, 0);
  uint32_t rng = 0x51A7C0DEu;
  for (int c = 0; c < C; ++c) {
    for (int r = 0; r < ne; ++r) {
      uint8_t* ar = hA.data() + (size_t)c * cs + (size_t)r * ld;
      uint8_t* br = hB.data() + (size_t)c * cs + (size_t)r * ld;
      for (int k = 0; k < ne; ++k) {
        ar[k] = randE4m3(rng);
        br[k] = randE4m3(rng);
      }
    }
  }

  // Exact CPU FP32 reference across ALL 128 x 200 x 200 = 5,120,000 live outputs
  printf("Computing exact CPU FP32 reference (%zu live outputs)...\n", (size_t)C * ne * ne);
  std::vector<float> hRefF32((size_t)C * ne * ne, 0.0f);
  std::vector<uint16_t> hRefBf16((size_t)C * ne * ne, 0);
  std::vector<float> tmpA((size_t)ne * ne), tmpB((size_t)ne * ne);
  for (int c = 0; c < C; ++c) {
    for (int r = 0; r < ne; ++r) {
      const uint8_t* ar = hA.data() + (size_t)c * cs + (size_t)r * ld;
      const uint8_t* br = hB.data() + (size_t)c * cs + (size_t)r * ld;
      float* fa = tmpA.data() + (size_t)r * ne;
      float* fb = tmpB.data() + (size_t)r * ne;
      for (int k = 0; k < ne; ++k) {
        fa[k] = e4m3ToFloat(ar[k]);
        fb[k] = e4m3ToFloat(br[k]);
      }
    }
    for (int r = 0; r < ne; ++r) {
      const float* fa = tmpA.data() + (size_t)r * ne;
      float* outF = hRefF32.data() + ((size_t)c * ne + (size_t)r) * ne;
      uint16_t* outB = hRefBf16.data() + ((size_t)c * ne + (size_t)r) * ne;
      for (int s = 0; s < ne; ++s) {
        const float* fb = tmpB.data() + (size_t)s * ne;
        float sum = 0.0f;
        for (int k = 0; k < ne; ++k) sum += fa[k] * fb[k];
        const float val = ALPHA * sum;
        outF[s] = val;
        outB[s] = floatToBf16Rn(val);
      }
    }
  }

  // Allocate N_SETS independent (a, b, p) device buffer sets + L2 flush scratch
  std::array<uint8_t*, N_SETS> dA{}, dB{};
  std::array<__nv_bfloat16*, N_SETS> dP{};
  uint32_t* dSink = nullptr;
  CK_RT(cudaMalloc(&dSink, 1024 * sizeof(uint32_t)));
  CK_RT(cudaMemset(dSink, 0, 1024 * sizeof(uint32_t)));

  for (int s = 0; s < N_SETS; ++s) {
    CK_RT(cudaMalloc(&dA[s], abElems));
    CK_RT(cudaMalloc(&dB[s], abElems));
    CK_RT(cudaMalloc(&dP[s], pElems * sizeof(__nv_bfloat16)));
    if (s == 0) {
      CK_RT(cudaMemcpy(dA[0], hA.data(), abElems, cudaMemcpyHostToDevice));
      CK_RT(cudaMemcpy(dB[0], hB.data(), abElems, cudaMemcpyHostToDevice));
    } else {
      CK_RT(cudaMemcpy(dA[s], dA[0], abElems, cudaMemcpyDeviceToDevice));
      CK_RT(cudaMemcpy(dB[s], dB[0], abElems, cudaMemcpyDeviceToDevice));
    }
    CK_RT(cudaMemset(dP[s], 0, pElems * sizeof(__nv_bfloat16)));
  }

  // Pre-build parameter structs for all buffer sets
  std::array<stock_tc8::Params, N_SETS> pStock{};
  std::array<ctr8pp::Params, N_SETS> pCtrNone{}, pCtr128{};
  for (int s = 0; s < N_SETS; ++s) {
    pStock[s]   = stock_tc8::makeParams(ne, ld, cs, C, ALPHA, dA[s], dB[s], dP[s]);
    pCtrNone[s] = ctr8pp::makeParams(ne, ld, cs, C, ALPHA, dA[s], dB[s], dP[s], CU_TENSOR_MAP_L2_PROMOTION_NONE);
    pCtr128[s]  = ctr8pp::makeParams(ne, ld, cs, C, ALPHA, dA[s], dB[s], dP[s], CU_TENSOR_MAP_L2_PROMOTION_L2_128B);
  }

  const unsigned grid3wg = (unsigned)std::min(C, sms);
  const unsigned grid2wg = (unsigned)C;
  const unsigned gridStock = (unsigned)C;

  auto launchOne = [&](const VariantSpec& v, int setIdx, cudaStream_t stream) {
    const auto& cp = (v.l2p == CU_TENSOR_MAP_L2_PROMOTION_NONE) ? pCtrNone[setIdx] : pCtr128[setIdx];
    switch (v.kind) {
      case VariantKind::StockTc8:
        stock_tc8::contractK<false><<<gridStock, stock_tc8::NTHR, stock_tc8::SMEM, stream>>>(pStock[setIdx]);
        break;
      case VariantKind::StockTc8Fenced:
        stock_tc8::contractK<true><<<gridStock, stock_tc8::NTHR, stock_tc8::SMEM, stream>>>(pStock[setIdx]);
        break;
      case VariantKind::Ctr8pp3wgO1:
        ctr8pp::ctr8pp3wgK<1><<<grid3wg, 384, ctr8pp::SMEM3, stream>>>(cp);
        break;
      case VariantKind::Ctr8pp3wgO0:
        ctr8pp::ctr8pp3wgK<0><<<grid3wg, 384, ctr8pp::SMEM3, stream>>>(cp);
        break;
      case VariantKind::Ctr8pp2wgO1:
        ctr8pp::ctr8pp2wgK<1><<<grid2wg, 256, ctr8pp::SMEM2, stream>>>(cp);
        break;
      case VariantKind::Ctr8pp2wgO0:
        ctr8pp::ctr8pp2wgK<0><<<grid2wg, 256, ctr8pp::SMEM2, stream>>>(cp);
        break;
    }
  };

  const std::vector<VariantSpec> variants = {
      { "stock_tc8 (C276 verbatim)",    VariantKind::StockTc8,       CU_TENSOR_MAP_L2_PROMOTION_NONE,    true,  false },
      { "diag_tc8_fenced (no C7520)",   VariantKind::StockTc8Fenced, CU_TENSOR_MAP_L2_PROMOTION_NONE,    false, false },
      { "ctr8pp_3wg_o1_l2none",         VariantKind::Ctr8pp3wgO1,    CU_TENSOR_MAP_L2_PROMOTION_NONE,    false, true  },
      { "ctr8pp_3wg_o1_l2128",          VariantKind::Ctr8pp3wgO1,    CU_TENSOR_MAP_L2_PROMOTION_L2_128B, false, true  },
      { "ctr8pp_3wg_o0_l2none",         VariantKind::Ctr8pp3wgO0,    CU_TENSOR_MAP_L2_PROMOTION_NONE,    false, true  },
      { "ctr8pp_3wg_o0_l2128",          VariantKind::Ctr8pp3wgO0,    CU_TENSOR_MAP_L2_PROMOTION_L2_128B, false, true  },
      { "ctr8pp_2wg_o1_l2none",         VariantKind::Ctr8pp2wgO1,    CU_TENSOR_MAP_L2_PROMOTION_NONE,    false, true  },
      { "ctr8pp_2wg_o1_l2128",          VariantKind::Ctr8pp2wgO1,    CU_TENSOR_MAP_L2_PROMOTION_L2_128B, false, true  },
      { "ctr8pp_2wg_o0_l2none",         VariantKind::Ctr8pp2wgO0,    CU_TENSOR_MAP_L2_PROMOTION_NONE,    false, true  },
      { "ctr8pp_2wg_o0_l2128",          VariantKind::Ctr8pp2wgO0,    CU_TENSOR_MAP_L2_PROMOTION_L2_128B, false, true  },
  };

  cudaStream_t stream = nullptr;
  CK_RT(cudaStreamCreate(&stream));

  // ============================================================================
  // Step 1: Verification (sentinel guard + CPU FP32 ref + 0-bit-diff vs stock)
  // ============================================================================
  printf("\n--- Verification (all 128 x 200 x 200 = 5,120,000 live BF16 outputs + sentinel OOB check) ---\n");
  constexpr uint16_t SENTINEL = 0xBEEFu;
  std::vector<uint16_t> hStockOut(pElems, 0);
  std::vector<uint16_t> hCandOut(pElems, 0);
  std::vector<BenchResult> results;
  results.reserve(variants.size());

  for (size_t vi = 0; vi < variants.size(); ++vi) {
    const auto& v = variants[vi];
    fillU16K<<<256, 256, 0, stream>>>(reinterpret_cast<uint16_t*>(dP[0]), SENTINEL, pElems);
    launchOne(v, 0, stream);
    CK_RT(cudaGetLastError());
    CK_RT(cudaStreamSynchronize(stream));

    std::vector<uint16_t>& dst = v.isBaseline ? hStockOut : hCandOut;
    CK_RT(cudaMemcpy(dst.data(), dP[0], pElems * sizeof(uint16_t), cudaMemcpyDeviceToHost));

    // Check against CPU FP32 reference, sentinel guards, and bit-exactness vs stock
    double sumSqErr = 0.0, sumSqRef = 0.0, maxAbsErr = 0.0;
    size_t bitDiffs = 0, padColNonZero = 0, oobRowClobber = 0;
    int firstDiffC = -1, firstDiffR = -1, firstDiffS = -1;
    uint16_t firstDiffStock = 0, firstDiffCand = 0;

    for (int c = 0; c < C; ++c) {
      for (int r = 0; r < ld; ++r) {
        const uint16_t* rowPtr = dst.data() + (size_t)c * cs + (size_t)r * ld;
        if (r < ne) {
          const float* refF = hRefF32.data() + ((size_t)c * ne + (size_t)r) * ne;
          const uint16_t* stPtr = hStockOut.data() + (size_t)c * cs + (size_t)r * ld;
          for (int s = 0; s < ne; ++s) {
            const float got = bf16ToFloat(rowPtr[s]);
            const float ref = refF[s];
            const double err = std::fabs((double)got - (double)ref);
            if (err > maxAbsErr) maxAbsErr = err;
            sumSqErr += err * err;
            sumSqRef += (double)ref * (double)ref;
            if (!v.isBaseline && rowPtr[s] != stPtr[s]) {
              if (bitDiffs == 0) {
                firstDiffC = c; firstDiffR = r; firstDiffS = s;
                firstDiffStock = stPtr[s]; firstDiffCand = rowPtr[s];
              }
              ++bitDiffs;
            }
          }
          for (int s = ne; s < ld; ++s) {
            if (rowPtr[s] != 0u) ++padColNonZero;
          }
        } else {
          for (int s = 0; s < ld; ++s) {
            if (rowPtr[s] != SENTINEL) ++oobRowClobber;
          }
        }
      }
    }

    const double relRms = std::sqrt(sumSqErr / std::max(sumSqRef, 1e-30));
    printf("  %-26s | vs_cpu rel_rms=%.6e max_abs=%.6e | padColNZ=%zu oobRowClob=%zu | bit_diffs_vs_stock=%zu\n",
           v.name, relRms, maxAbsErr, padColNonZero, oobRowClobber, bitDiffs);

    if (relRms > 1.5e-2 || !std::isfinite(relRms)) {
      fprintf(stderr, "FAIL: %s exceeded CPU FP32 reference tolerance (rel_rms=%.6e)\n", v.name, relRms);
      return 2;
    }
    if (padColNonZero != 0 || oobRowClobber != 0) {
      fprintf(stderr, "FAIL: %s padding/OOB violation (padColNZ=%zu, oobRowClob=%zu)\n",
              v.name, padColNonZero, oobRowClobber);
      return 3;
    }
    if (!v.isBaseline && bitDiffs != 0) {
      fprintf(stderr, "FAIL: %s has %zu bit diffs vs stock_tc8! First at (c=%d,r=%d,s=%d): stock=0x%04x cand=0x%04x\n",
              v.name, bitDiffs, firstDiffC, firstDiffR, firstDiffS, firstDiffStock, firstDiffCand);
      return 4;
    }

    BenchResult br{};
    br.name = v.name;
    br.isBaseline = v.isBaseline;
    br.isCandidate = v.isCandidate;
    br.bitDiffsVsStock = bitDiffs;
    br.maxAbsVsCpu = maxAbsErr;
    br.relRmsVsCpu = relRms;
    results.push_back(br);
  }
  printf("ALL VARIANTS VERIFIED: 0 bit diffs vs stock_tc8 across all 5,120,000 live BF16 outputs!\n");

  // ============================================================================
  // Step 2: CUDA-Graph Benchmarking (1,184 calls, median of 5 replays)
  //   Regime (a1): L2-warm 1-set (22.15 MB << 50 MB L2, pre-touched a,b)
  //   Regime (a2): L2-warm 2-set (44.30 MB <  50 MB L2, ping-pong buffer reuse)
  //   Regime (b):  HBM-cold 8-set (177.2 MB >> 50 MB L2, rotating across 8 sets)
  // ============================================================================
  cudaEvent_t evStart = nullptr, evStop = nullptr;
  CK_RT(cudaEventCreate(&evStart));
  CK_RT(cudaEventCreate(&evStop));

  auto benchRegime = [&](const VariantSpec& v, int numSets, bool preTouch) -> double {
    // Capture 1,184 back-to-back launches into a CUDA Graph (0 host launch overhead)
    cudaGraph_t graph = nullptr;
    cudaGraphExec_t exec = nullptr;
    CK_RT(cudaStreamBeginCapture(stream, cudaStreamCaptureModeGlobal));
    for (int i = 0; i < N_CALLS; ++i) {
      launchOne(v, i % numSets, stream);
    }
    CK_RT(cudaStreamEndCapture(stream, &graph));
    CK_RT(cudaGraphInstantiate(&exec, graph, nullptr, nullptr, 0));

    if (preTouch) {
      for (int s = 0; s < numSets; ++s) {
        touchAbK<<<128, 256, 0, stream>>>(dA[s], dB[s], dSink, abElems);
      }
    }
    // Warmup replay
    CK_RT(cudaGraphLaunch(exec, stream));
    CK_RT(cudaStreamSynchronize(stream));

    std::array<double, N_REPLAYS> times{};
    for (int rep = 0; rep < N_REPLAYS; ++rep) {
      if (preTouch) {
        for (int s = 0; s < numSets; ++s) {
          touchAbK<<<128, 256, 0, stream>>>(dA[s], dB[s], dSink, abElems);
        }
      }
      CK_RT(cudaEventRecord(evStart, stream));
      CK_RT(cudaGraphLaunch(exec, stream));
      CK_RT(cudaEventRecord(evStop, stream));
      CK_RT(cudaEventSynchronize(evStop));
      float ms = 0.0f;
      CK_RT(cudaEventElapsedTime(&ms, evStart, evStop));
      times[rep] = (double)ms;
    }

    CK_RT(cudaGraphExecDestroy(exec));
    CK_RT(cudaGraphDestroy(graph));

    std::sort(times.begin(), times.end());
    return times[N_REPLAYS / 2];  // median
  };

  printf("\n--- Benchmark (%d calls via CUDA Graph, median of %d replays) ---\n", N_CALLS, N_REPLAYS);
  for (size_t vi = 0; vi < variants.size(); ++vi) {
    results[vi].msL2Warm1  = benchRegime(variants[vi], 1, true);
    results[vi].msL2Warm2  = benchRegime(variants[vi], 2, true);
    results[vi].msHbmCold8 = benchRegime(variants[vi], N_SETS, false);
  }

  const double baseL2_1 = results[0].msL2Warm1;
  const double baseL2_2 = results[0].msL2Warm2;
  const double baseHbm  = results[0].msHbmCold8;

  printf("\n[Regime A1: L2-Warm 1-set (22.15 MB, post-tin90 ceiling, %d calls)]\n", N_CALLS);
  printf("  %-26s | %8s | %8s | %9s | %7s | %s\n",
         "Variant", "ms(1184)", "us/call", "delta ms", "gain %", "verdict");
  for (const auto& r : results) {
    const double delta = baseL2_1 - r.msL2Warm1;
    const double pct = 100.0 * delta / baseL2_1;
    const char* tag = r.isBaseline ? "BASELINE"
                    : !r.isCandidate ? "DIAG"
                    : (delta >= KILL_BAR_MS && r.bitDiffsVsStock == 0) ? "PASS" : "KILL";
    printf("  %-26s | %8.3f | %8.3f | %+9.3f | %+6.2f%% | %s\n",
           r.name, r.msL2Warm1, (r.msL2Warm1 * 1000.0) / N_CALLS, -delta, pct, tag);
  }

  printf("\n[Regime A2: L2-Warm 2-set (44.30 MB < 50 MB L2, %d calls)]\n", N_CALLS);
  printf("  %-26s | %8s | %8s | %9s | %7s | %s\n",
         "Variant", "ms(1184)", "us/call", "delta ms", "gain %", "verdict");
  for (const auto& r : results) {
    const double delta = baseL2_2 - r.msL2Warm2;
    const double pct = 100.0 * delta / baseL2_2;
    const char* tag = r.isBaseline ? "BASELINE"
                    : !r.isCandidate ? "DIAG"
                    : (delta >= KILL_BAR_MS && r.bitDiffsVsStock == 0) ? "PASS" : "KILL";
    printf("  %-26s | %8.3f | %8.3f | %+9.3f | %+6.2f%% | %s\n",
           r.name, r.msL2Warm2, (r.msL2Warm2 * 1000.0) / N_CALLS, -delta, pct, tag);
  }

  printf("\n[Regime B: HBM-Cold 8-set (177.2 MB >> 50 MB L2, %d calls)]\n", N_CALLS);
  printf("  %-26s | %8s | %8s | %9s | %7s | %s\n",
         "Variant", "ms(1184)", "us/call", "delta ms", "gain %", "verdict");
  for (const auto& r : results) {
    const double delta = baseHbm - r.msHbmCold8;
    const double pct = 100.0 * delta / baseHbm;
    const char* tag = r.isBaseline ? "BASELINE"
                    : !r.isCandidate ? "DIAG"
                    : (delta >= KILL_BAR_MS && r.bitDiffsVsStock == 0) ? "PASS" : "KILL";
    printf("  %-26s | %8.3f | %8.3f | %+9.3f | %+6.2f%% | %s\n",
           r.name, r.msHbmCold8, (r.msHbmCold8 * 1000.0) / N_CALLS, -delta, pct, tag);
  }

  // Summary verdict against kill bar (best ctr8pp candidate)
  size_t bestIdx = 0;
  for (size_t i = 0; i < results.size(); ++i) {
    if (!results[i].isCandidate) continue;
    if (bestIdx == 0 || results[i].msL2Warm2 < results[bestIdx].msL2Warm2) bestIdx = i;
  }
  const auto& best = results[bestIdx];
  const double bestDeltaL2_1 = baseL2_1 - best.msL2Warm1;
  const double bestDeltaL2_2 = baseL2_2 - best.msL2Warm2;
  const double bestDeltaHbm  = baseHbm  - best.msHbmCold8;
  const bool pass = (best.bitDiffsVsStock == 0) &&
                    (bestDeltaL2_2 >= KILL_BAR_MS || bestDeltaL2_1 >= KILL_BAR_MS);

  printf("\n=== SUMMARY ===\n");
  printf("Best candidate (L2-warm 2-set): %s\n", best.name);
  printf("  L2-warm 1-set: %.3f ms vs %.3f ms (delta %+.3f ms, %+.2f%%)\n",
         best.msL2Warm1, baseL2_1, -bestDeltaL2_1, 100.0 * bestDeltaL2_1 / baseL2_1);
  printf("  L2-warm 2-set: %.3f ms vs %.3f ms (delta %+.3f ms, %+.2f%%)\n",
         best.msL2Warm2, baseL2_2, -bestDeltaL2_2, 100.0 * bestDeltaL2_2 / baseL2_2);
  printf("  HBM-cold 8-set: %.3f ms vs %.3f ms (delta %+.3f ms, %+.2f%%)\n",
         best.msHbmCold8, baseHbm, -bestDeltaHbm, 100.0 * bestDeltaHbm / baseHbm);
  printf("  Bit diffs vs stock_tc8: %zu (over 5,120,000 live BF16 outputs)\n", best.bitDiffsVsStock);
  printf("OVERALL KILL-TEST VERDICT (bar: 0 bit diffs, 0 spills, >= %.1f ms speedup): %s\n",
         KILL_BAR_MS, pass ? "PASS" : "KILL");

  CK_RT(cudaEventDestroy(evStart));
  CK_RT(cudaEventDestroy(evStop));
  CK_RT(cudaStreamDestroy(stream));
  CK_RT(cudaFree(dSink));
  for (int s = 0; s < N_SETS; ++s) {
    CK_RT(cudaFree(dA[s]));
    CK_RT(cudaFree(dB[s]));
    CK_RT(cudaFree(dP[s]));
  }
  return 0;
}
