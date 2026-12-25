// kt_r2_c5_ctr600.cu — R2-C5 Kill-Test Harness for Hopper sm_90a TriMul Contractions
// Targets:
//   Suite 1 (8a2 L=600, m=608, ld=640, C=128, e4m3 -> e4m3 [1040 calls] & bf16 [144 calls]):
//     - Ref: exact C276 cuBLASLt FAST_ACCUM=1 tile=30 (nvjet_sm90_qqt{sq,st}_160x128)
//     - Cand A0/A1: tc8_pers200K (BM=128, BN=200, 194.6 KiB <= 196 KiB, channel-grouped L2 swizzle, 2x m64n200k32, PDL=1)
//     - Cand B:     tc8_608_2ctaBK (2-CTA/ch B-resident BN=304 = 152+152, BM=64, 230.4 KiB, 2x m64n152k32, PDL=1)
//   Suite 2 (16a2 L=600, m=608, ld=608 [stock] & ld=640 [128B], C=128, bf16 -> bf16 [1228 calls]):
//     - Ref: exact C276 bf16ContractLt tile=30 (nvjet_sm90_tst_160x128)
//     - Cand A1/A2: ctr16_pers200K<PASS1_C=true/false> (BM=128, BN=200, 0% col pad, channel-grouped L2 swizzle, 2x m64n200k16, PDL=1)
//     - Cand B:     ctr16_600_5ctaBK (5-CTA/ch B-resident BN=120, BM=128, 0% col pad, 228.4 KiB, 2x m64n120k16, PDL=1)
//   Suite 3 (16a2 L=400, 800, 1000, 1200, C=128, bf16 -> bf16 [1228 calls]):
//     - Ref: exact C276 ctr4s (L=400) / bf16ContractLt tile=29/184/201 (L=800/1000/1200)
//     - Cand: ctr16_pers200K<true/false> across all 4 lengths (BN=200 divides 400..1200 with 0% col pad + skipW1 + PDL=1)
//
// Compile:
//   nvcc -O3 -std=c++17 -arch=sm_90a --default-stream per-thread -Xptxas=-v \
//     -o /tmp/faster-5090-r4/h100_r2_kt/kt_r2_c5_ctr600 \
//     /tmp/faster-5090-r4/h100_r2_kt/kt_r2_c5_ctr600.cu -lcuda -lcublasLt

#include <cuda.h>
#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <cublasLt.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>

#define CK(x) do { cudaError_t _e = (x); if (_e != cudaSuccess) { fprintf(stderr, "CUDA %s:%d: %s\n", __FILE__, __LINE__, cudaGetErrorString(_e)); exit(1); } } while (0)
#define CB(x) do { cublasStatus_t _st = (x); if (_st != CUBLAS_STATUS_SUCCESS) { fprintf(stderr, "cuBLASLt %s:%d: %d\n", __FILE__, __LINE__, (int)_st); exit(1); } } while (0)
#define CU(x) do { CUresult _r = (x); if (_r != CUDA_SUCCESS) { fprintf(stderr, "CU %s:%d: %d\n", __FILE__, __LINE__, (int)_r); exit(1); } } while (0)

static CUtensorMap makeMap3(CUtensorMapDataType dt, const void* ptr,
                            std::array<uint64_t, 3> dims,
                            std::array<uint64_t, 2> strides,
                            std::array<uint32_t, 3> box,
                            CUtensorMapSwizzle sw,
                            CUtensorMapL2promotion l2p = CU_TENSOR_MAP_L2_PROMOTION_L2_128B) {
  CUtensorMap m{};
  const cuuint32_t es[3] = {1, 1, 1};
  CU(cuTensorMapEncodeTiled(&m, dt, 3, const_cast<void*>(ptr),
                            dims.data(), strides.data(), box.data(), es,
                            CU_TENSOR_MAP_INTERLEAVE_NONE, sw, l2p,
                            CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE));
  return m;
}

template <class F>
static void setMaxSmem(F fn, size_t bytes, const char* name) {
  CK(cudaFuncSetAttribute(fn, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)bytes));
  if (bytes > 196608) {
    CK(cudaFuncSetAttribute(fn, cudaFuncAttributePreferredSharedMemoryCarveout, cudaSharedmemCarveoutMaxShared));
  }
  (void)name;
}

template <class F, class P>
static void pdlLaunch(F fn, dim3 grid, dim3 block, size_t smem, const P& p, cudaStream_t stream, bool pdl = true) {
  cudaLaunchConfig_t cfg{};
  cfg.gridDim = grid;
  cfg.blockDim = block;
  cfg.dynamicSmemBytes = smem;
  cfg.stream = stream;
  cudaLaunchAttribute attr{};
  if (pdl) {
    attr.id = cudaLaunchAttributeProgrammaticStreamSerialization;
    attr.val.programmaticStreamSerializationAllowed = 1;
    cfg.attrs = &attr;
    cfg.numAttrs = 1;
  }
  CK(cudaLaunchKernelEx(&cfg, fn, p));
}

// ============================================================================
// Hopper sm_90a PTX Primitives
// ============================================================================
#define DEVI __device__ __forceinline__

DEVI uint32_t su(const void* p) { return (uint32_t)__cvta_generic_to_shared(p); }
DEVI void barInit(uint64_t* b, uint32_t c) { asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;\n" :: "r"(su(b)), "r"(c) : "memory"); }
DEVI void barArrive(uint64_t* b) { asm volatile("{\n .reg .b64 st;\n mbarrier.arrive.shared::cta.b64 st, [%0];\n}\n" :: "r"(su(b)) : "memory"); }
DEVI void barExpect(uint64_t* b, uint32_t bytes) {
  asm volatile("{\n .reg .b64 st;\n mbarrier.arrive.expect_tx.shared::cta.b64 st, [%0], %1;\n}\n" :: "r"(su(b)), "r"(bytes) : "memory");
}
DEVI void barWait(uint64_t* b, uint32_t phase) {
  uint32_t ok = 0;
  while (!ok)
    asm volatile("{\n .reg .pred p;\n mbarrier.try_wait.parity.shared::cta.b64 p, [%1], %2;\n selp.u32 %0, 1, 0, p;\n}\n"
                 : "=r"(ok) : "r"(su(b)), "r"(phase) : "memory");
}
DEVI void tma3(uint32_t dst, const CUtensorMap* m, uint64_t* bar, int c0, int c1, int c2) {
  asm volatile("cp.async.bulk.tensor.3d.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1, {%3, %4, %5}], [%2];\n"
               :: "r"(dst), "l"(m), "r"(su(bar)), "r"(c0), "r"(c1), "r"(c2) : "memory");
}
DEVI void tmaStore3(const CUtensorMap* m, uint32_t src, int c0, int c1, int c2) {
  asm volatile("cp.async.bulk.tensor.3d.global.shared::cta.bulk_group [%0, {%2, %3, %4}], [%1];\n"
               :: "l"(m), "r"(src), "r"(c0), "r"(c1), "r"(c2) : "memory");
}
template <class... M> DEVI void pfTmaps(const M*... m) {
  const void* const ms[] = {static_cast<const void*>(m)...};
#pragma unroll
  for (const void* x : ms) asm volatile("prefetch.tensormap [%0];\n" :: "l"(x) : "memory");
}
DEVI void pdlWait() { asm volatile("griddepcontrol.wait;\n" ::: "memory"); }
DEVI void pdlTrigger() { asm volatile("griddepcontrol.launch_dependents;\n" ::: "memory"); }

DEVI uint64_t desc128(uint32_t a) { return (uint64_t)((a >> 4) & 0x3fffu) | ((uint64_t)1 << 16) | ((uint64_t)(1024 >> 4) << 32) | ((uint64_t)1 << 62); }
DEVI uint64_t desc64(uint32_t a)  { return (uint64_t)((a >> 4) & 0x3fffu) | ((uint64_t)1 << 16) | ((uint64_t)(512  >> 4) << 32) | ((uint64_t)2 << 62); }
DEVI uint64_t desc32(uint32_t a)  { return (uint64_t)((a >> 4) & 0x3fffu) | ((uint64_t)1 << 16) | ((uint64_t)(256  >> 4) << 32) | ((uint64_t)3 << 62); }
DEVI uint32_t packB(float lo, float hi) { uint32_t r; asm("cvt.rn.bf16x2.f32 %0, %1, %2;\n" : "=r"(r) : "f"(hi), "f"(lo)); return r; }
DEVI uint16_t packE8(float lo, float hi) { uint16_t r; asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;\n" : "=h"(r) : "f"(hi), "f"(lo)); return r; }

// ---- WGMMA E4M3 -> F32 ----
template <int SD>
DEVI void mma208_e8(float (&d)[104], uint64_t da, uint64_t db) {
  asm volatile(
    "wgmma.mma_async.sync.aligned.m64n208k32.f32.e4m3.e4m3 "
    "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,"
    "%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31,%32,%33,%34,%35,%36,%37,%38,%39,"
    "%40,%41,%42,%43,%44,%45,%46,%47,%48,%49,%50,%51,%52,%53,%54,%55,%56,%57,%58,%59,"
    "%60,%61,%62,%63,%64,%65,%66,%67,%68,%69,%70,%71,%72,%73,%74,%75,%76,%77,%78,%79,"
    "%80,%81,%82,%83,%84,%85,%86,%87,%88,%89,%90,%91,%92,%93,%94,%95,%96,%97,%98,%99,"
    "%100,%101,%102,%103}, %104, %105, %106, 1, 1;\n"
    : "+f"(d[0]),"+f"(d[1]),"+f"(d[2]),"+f"(d[3]),"+f"(d[4]),"+f"(d[5]),"+f"(d[6]),"+f"(d[7]),"+f"(d[8]),"+f"(d[9]),
      "+f"(d[10]),"+f"(d[11]),"+f"(d[12]),"+f"(d[13]),"+f"(d[14]),"+f"(d[15]),"+f"(d[16]),"+f"(d[17]),"+f"(d[18]),"+f"(d[19]),
      "+f"(d[20]),"+f"(d[21]),"+f"(d[22]),"+f"(d[23]),"+f"(d[24]),"+f"(d[25]),"+f"(d[26]),"+f"(d[27]),"+f"(d[28]),"+f"(d[29]),
      "+f"(d[30]),"+f"(d[31]),"+f"(d[32]),"+f"(d[33]),"+f"(d[34]),"+f"(d[35]),"+f"(d[36]),"+f"(d[37]),"+f"(d[38]),"+f"(d[39]),
      "+f"(d[40]),"+f"(d[41]),"+f"(d[42]),"+f"(d[43]),"+f"(d[44]),"+f"(d[45]),"+f"(d[46]),"+f"(d[47]),"+f"(d[48]),"+f"(d[49]),
      "+f"(d[50]),"+f"(d[51]),"+f"(d[52]),"+f"(d[53]),"+f"(d[54]),"+f"(d[55]),"+f"(d[56]),"+f"(d[57]),"+f"(d[58]),"+f"(d[59]),
      "+f"(d[60]),"+f"(d[61]),"+f"(d[62]),"+f"(d[63]),"+f"(d[64]),"+f"(d[65]),"+f"(d[66]),"+f"(d[67]),"+f"(d[68]),"+f"(d[69]),
      "+f"(d[70]),"+f"(d[71]),"+f"(d[72]),"+f"(d[73]),"+f"(d[74]),"+f"(d[75]),"+f"(d[76]),"+f"(d[77]),"+f"(d[78]),"+f"(d[79]),
      "+f"(d[80]),"+f"(d[81]),"+f"(d[82]),"+f"(d[83]),"+f"(d[84]),"+f"(d[85]),"+f"(d[86]),"+f"(d[87]),"+f"(d[88]),"+f"(d[89]),
      "+f"(d[90]),"+f"(d[91]),"+f"(d[92]),"+f"(d[93]),"+f"(d[94]),"+f"(d[95]),"+f"(d[96]),"+f"(d[97]),"+f"(d[98]),"+f"(d[99]),
      "+f"(d[100]),"+f"(d[101]),"+f"(d[102]),"+f"(d[103])
    : "l"(da), "l"(db), "n"(SD));
}

template <int SD>
DEVI void mma160_e8(float (&d)[80], uint64_t da, uint64_t db) {
  asm volatile(
    "wgmma.mma_async.sync.aligned.m64n160k32.f32.e4m3.e4m3 "
    "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,"
    "%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31,%32,%33,%34,%35,%36,%37,%38,%39,"
    "%40,%41,%42,%43,%44,%45,%46,%47,%48,%49,%50,%51,%52,%53,%54,%55,%56,%57,%58,%59,"
    "%60,%61,%62,%63,%64,%65,%66,%67,%68,%69,%70,%71,%72,%73,%74,%75,%76,%77,%78,%79}, %80, %81, %82, 1, 1;\n"
    : "+f"(d[0]),"+f"(d[1]),"+f"(d[2]),"+f"(d[3]),"+f"(d[4]),"+f"(d[5]),"+f"(d[6]),"+f"(d[7]),"+f"(d[8]),"+f"(d[9]),
      "+f"(d[10]),"+f"(d[11]),"+f"(d[12]),"+f"(d[13]),"+f"(d[14]),"+f"(d[15]),"+f"(d[16]),"+f"(d[17]),"+f"(d[18]),"+f"(d[19]),
      "+f"(d[20]),"+f"(d[21]),"+f"(d[22]),"+f"(d[23]),"+f"(d[24]),"+f"(d[25]),"+f"(d[26]),"+f"(d[27]),"+f"(d[28]),"+f"(d[29]),
      "+f"(d[30]),"+f"(d[31]),"+f"(d[32]),"+f"(d[33]),"+f"(d[34]),"+f"(d[35]),"+f"(d[36]),"+f"(d[37]),"+f"(d[38]),"+f"(d[39]),
      "+f"(d[40]),"+f"(d[41]),"+f"(d[42]),"+f"(d[43]),"+f"(d[44]),"+f"(d[45]),"+f"(d[46]),"+f"(d[47]),"+f"(d[48]),"+f"(d[49]),
      "+f"(d[50]),"+f"(d[51]),"+f"(d[52]),"+f"(d[53]),"+f"(d[54]),"+f"(d[55]),"+f"(d[56]),"+f"(d[57]),"+f"(d[58]),"+f"(d[59]),
      "+f"(d[60]),"+f"(d[61]),"+f"(d[62]),"+f"(d[63]),"+f"(d[64]),"+f"(d[65]),"+f"(d[66]),"+f"(d[67]),"+f"(d[68]),"+f"(d[69]),
      "+f"(d[70]),"+f"(d[71]),"+f"(d[72]),"+f"(d[73]),"+f"(d[74]),"+f"(d[75]),"+f"(d[76]),"+f"(d[77]),"+f"(d[78]),"+f"(d[79])
    : "l"(da), "l"(db), "n"(SD));
}

template <int SD>
DEVI void mma144_e8(float (&d)[72], uint64_t da, uint64_t db) {
  asm volatile(
    "wgmma.mma_async.sync.aligned.m64n144k32.f32.e4m3.e4m3 "
    "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,"
    "%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31,%32,%33,%34,%35,%36,%37,%38,%39,"
    "%40,%41,%42,%43,%44,%45,%46,%47,%48,%49,%50,%51,%52,%53,%54,%55,%56,%57,%58,%59,"
    "%60,%61,%62,%63,%64,%65,%66,%67,%68,%69,%70,%71}, %72, %73, %74, 1, 1;\n"
    : "+f"(d[0]),"+f"(d[1]),"+f"(d[2]),"+f"(d[3]),"+f"(d[4]),"+f"(d[5]),"+f"(d[6]),"+f"(d[7]),"+f"(d[8]),"+f"(d[9]),
      "+f"(d[10]),"+f"(d[11]),"+f"(d[12]),"+f"(d[13]),"+f"(d[14]),"+f"(d[15]),"+f"(d[16]),"+f"(d[17]),"+f"(d[18]),"+f"(d[19]),
      "+f"(d[20]),"+f"(d[21]),"+f"(d[22]),"+f"(d[23]),"+f"(d[24]),"+f"(d[25]),"+f"(d[26]),"+f"(d[27]),"+f"(d[28]),"+f"(d[29]),
      "+f"(d[30]),"+f"(d[31]),"+f"(d[32]),"+f"(d[33]),"+f"(d[34]),"+f"(d[35]),"+f"(d[36]),"+f"(d[37]),"+f"(d[38]),"+f"(d[39]),
      "+f"(d[40]),"+f"(d[41]),"+f"(d[42]),"+f"(d[43]),"+f"(d[44]),"+f"(d[45]),"+f"(d[46]),"+f"(d[47]),"+f"(d[48]),"+f"(d[49]),
      "+f"(d[50]),"+f"(d[51]),"+f"(d[52]),"+f"(d[53]),"+f"(d[54]),"+f"(d[55]),"+f"(d[56]),"+f"(d[57]),"+f"(d[58]),"+f"(d[59]),
      "+f"(d[60]),"+f"(d[61]),"+f"(d[62]),"+f"(d[63]),"+f"(d[64]),"+f"(d[65]),"+f"(d[66]),"+f"(d[67]),"+f"(d[68]),"+f"(d[69]),
      "+f"(d[70]),"+f"(d[71])
    : "l"(da), "l"(db), "n"(SD));
}

// ---- WGMMA BF16 -> F32 (compile-time SD=0/1 -> ZERO C7519!) ----
template <int SD>
DEVI void mma200_bf16(float (&d)[100], uint64_t da, uint64_t db) {
  asm volatile(
    "wgmma.mma_async.sync.aligned.m64n200k16.f32.bf16.bf16 "
    "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,"
    "%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31,%32,%33,%34,%35,%36,%37,%38,%39,"
    "%40,%41,%42,%43,%44,%45,%46,%47,%48,%49,%50,%51,%52,%53,%54,%55,%56,%57,%58,%59,"
    "%60,%61,%62,%63,%64,%65,%66,%67,%68,%69,%70,%71,%72,%73,%74,%75,%76,%77,%78,%79,"
    "%80,%81,%82,%83,%84,%85,%86,%87,%88,%89,%90,%91,%92,%93,%94,%95,%96,%97,%98,%99}, %100, %101, %102, 1, 1, 0, 0;\n"
    : "+f"(d[0]),"+f"(d[1]),"+f"(d[2]),"+f"(d[3]),"+f"(d[4]),"+f"(d[5]),"+f"(d[6]),"+f"(d[7]),"+f"(d[8]),"+f"(d[9]),
      "+f"(d[10]),"+f"(d[11]),"+f"(d[12]),"+f"(d[13]),"+f"(d[14]),"+f"(d[15]),"+f"(d[16]),"+f"(d[17]),"+f"(d[18]),"+f"(d[19]),
      "+f"(d[20]),"+f"(d[21]),"+f"(d[22]),"+f"(d[23]),"+f"(d[24]),"+f"(d[25]),"+f"(d[26]),"+f"(d[27]),"+f"(d[28]),"+f"(d[29]),
      "+f"(d[30]),"+f"(d[31]),"+f"(d[32]),"+f"(d[33]),"+f"(d[34]),"+f"(d[35]),"+f"(d[36]),"+f"(d[37]),"+f"(d[38]),"+f"(d[39]),
      "+f"(d[40]),"+f"(d[41]),"+f"(d[42]),"+f"(d[43]),"+f"(d[44]),"+f"(d[45]),"+f"(d[46]),"+f"(d[47]),"+f"(d[48]),"+f"(d[49]),
      "+f"(d[50]),"+f"(d[51]),"+f"(d[52]),"+f"(d[53]),"+f"(d[54]),"+f"(d[55]),"+f"(d[56]),"+f"(d[57]),"+f"(d[58]),"+f"(d[59]),
      "+f"(d[60]),"+f"(d[61]),"+f"(d[62]),"+f"(d[63]),"+f"(d[64]),"+f"(d[65]),"+f"(d[66]),"+f"(d[67]),"+f"(d[68]),"+f"(d[69]),
      "+f"(d[70]),"+f"(d[71]),"+f"(d[72]),"+f"(d[73]),"+f"(d[74]),"+f"(d[75]),"+f"(d[76]),"+f"(d[77]),"+f"(d[78]),"+f"(d[79]),
      "+f"(d[80]),"+f"(d[81]),"+f"(d[82]),"+f"(d[83]),"+f"(d[84]),"+f"(d[85]),"+f"(d[86]),"+f"(d[87]),"+f"(d[88]),"+f"(d[89]),
      "+f"(d[90]),"+f"(d[91]),"+f"(d[92]),"+f"(d[93]),"+f"(d[94]),"+f"(d[95]),"+f"(d[96]),"+f"(d[97]),"+f"(d[98]),"+f"(d[99])
    : "l"(da), "l"(db), "n"(SD));
}

template <int SD>
DEVI void mma208_bf16(float (&d)[104], uint64_t da, uint64_t db) {
  asm volatile(
    "wgmma.mma_async.sync.aligned.m64n208k16.f32.bf16.bf16 "
    "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,"
    "%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31,%32,%33,%34,%35,%36,%37,%38,%39,"
    "%40,%41,%42,%43,%44,%45,%46,%47,%48,%49,%50,%51,%52,%53,%54,%55,%56,%57,%58,%59,"
    "%60,%61,%62,%63,%64,%65,%66,%67,%68,%69,%70,%71,%72,%73,%74,%75,%76,%77,%78,%79,"
    "%80,%81,%82,%83,%84,%85,%86,%87,%88,%89,%90,%91,%92,%93,%94,%95,%96,%97,%98,%99,"
    "%100,%101,%102,%103}, %104, %105, %106, 1, 1, 0, 0;\n"
    : "+f"(d[0]),"+f"(d[1]),"+f"(d[2]),"+f"(d[3]),"+f"(d[4]),"+f"(d[5]),"+f"(d[6]),"+f"(d[7]),"+f"(d[8]),"+f"(d[9]),
      "+f"(d[10]),"+f"(d[11]),"+f"(d[12]),"+f"(d[13]),"+f"(d[14]),"+f"(d[15]),"+f"(d[16]),"+f"(d[17]),"+f"(d[18]),"+f"(d[19]),
      "+f"(d[20]),"+f"(d[21]),"+f"(d[22]),"+f"(d[23]),"+f"(d[24]),"+f"(d[25]),"+f"(d[26]),"+f"(d[27]),"+f"(d[28]),"+f"(d[29]),
      "+f"(d[30]),"+f"(d[31]),"+f"(d[32]),"+f"(d[33]),"+f"(d[34]),"+f"(d[35]),"+f"(d[36]),"+f"(d[37]),"+f"(d[38]),"+f"(d[39]),
      "+f"(d[40]),"+f"(d[41]),"+f"(d[42]),"+f"(d[43]),"+f"(d[44]),"+f"(d[45]),"+f"(d[46]),"+f"(d[47]),"+f"(d[48]),"+f"(d[49]),
      "+f"(d[50]),"+f"(d[51]),"+f"(d[52]),"+f"(d[53]),"+f"(d[54]),"+f"(d[55]),"+f"(d[56]),"+f"(d[57]),"+f"(d[58]),"+f"(d[59]),
      "+f"(d[60]),"+f"(d[61]),"+f"(d[62]),"+f"(d[63]),"+f"(d[64]),"+f"(d[65]),"+f"(d[66]),"+f"(d[67]),"+f"(d[68]),"+f"(d[69]),
      "+f"(d[70]),"+f"(d[71]),"+f"(d[72]),"+f"(d[73]),"+f"(d[74]),"+f"(d[75]),"+f"(d[76]),"+f"(d[77]),"+f"(d[78]),"+f"(d[79]),
      "+f"(d[80]),"+f"(d[81]),"+f"(d[82]),"+f"(d[83]),"+f"(d[84]),"+f"(d[85]),"+f"(d[86]),"+f"(d[87]),"+f"(d[88]),"+f"(d[89]),
      "+f"(d[90]),"+f"(d[91]),"+f"(d[92]),"+f"(d[93]),"+f"(d[94]),"+f"(d[95]),"+f"(d[96]),"+f"(d[97]),"+f"(d[98]),"+f"(d[99]),
      "+f"(d[100]),"+f"(d[101]),"+f"(d[102]),"+f"(d[103])
    : "l"(da), "l"(db), "n"(SD));
}

template <int SD>
DEVI void mma120_bf16(float (&d)[60], uint64_t da, uint64_t db) {
  asm volatile(
    "wgmma.mma_async.sync.aligned.m64n120k16.f32.bf16.bf16 "
    "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,"
    "%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31,%32,%33,%34,%35,%36,%37,%38,%39,"
    "%40,%41,%42,%43,%44,%45,%46,%47,%48,%49,%50,%51,%52,%53,%54,%55,%56,%57,%58,%59}, %60, %61, %62, 1, 1, 0, 0;\n"
    : "+f"(d[0]),"+f"(d[1]),"+f"(d[2]),"+f"(d[3]),"+f"(d[4]),"+f"(d[5]),"+f"(d[6]),"+f"(d[7]),"+f"(d[8]),"+f"(d[9]),
      "+f"(d[10]),"+f"(d[11]),"+f"(d[12]),"+f"(d[13]),"+f"(d[14]),"+f"(d[15]),"+f"(d[16]),"+f"(d[17]),"+f"(d[18]),"+f"(d[19]),
      "+f"(d[20]),"+f"(d[21]),"+f"(d[22]),"+f"(d[23]),"+f"(d[24]),"+f"(d[25]),"+f"(d[26]),"+f"(d[27]),"+f"(d[28]),"+f"(d[29]),
      "+f"(d[30]),"+f"(d[31]),"+f"(d[32]),"+f"(d[33]),"+f"(d[34]),"+f"(d[35]),"+f"(d[36]),"+f"(d[37]),"+f"(d[38]),"+f"(d[39]),
      "+f"(d[40]),"+f"(d[41]),"+f"(d[42]),"+f"(d[43]),"+f"(d[44]),"+f"(d[45]),"+f"(d[46]),"+f"(d[47]),"+f"(d[48]),"+f"(d[49]),
      "+f"(d[50]),"+f"(d[51]),"+f"(d[52]),"+f"(d[53]),"+f"(d[54]),"+f"(d[55]),"+f"(d[56]),"+f"(d[57]),"+f"(d[58]),"+f"(d[59])
    : "l"(da), "l"(db), "n"(SD));
}

// ============================================================================
// KERNEL 1 (8a2 L=600): tc8_pers208K<OUT_E4M3, ORDER>
//   BM=128, BN=208 (16B-aligned for E4M3 TMA store! 3 x 208 = 624 >= 600), K=608 (4x128 + 64 + 32)
//   4-stage ring = 4 x 43,008 = 172,032 B + sC = 26,624 B + bars = 199,680 B <= 196 KiB!
//   ORDER=0: c = t/per, nt = r/MT, mt = r%MT (B-sticky per CTA, 9 active channels = 6.6 MB << 50 MB L2)
//   ORDER=1: c = t/per, mt = r/NT, nt = r%NT (A-sticky per CTA, 9 active channels = 6.6 MB << 50 MB L2)
// ============================================================================
namespace k_tc8_pers {
constexpr int BM = 128, BN = 208, NST = 4;
constexpr int A_T = BM * 128, B_T = BN * 128, STAGE = A_T + B_T;  // 16384 + 26624 = 43008 (42*1024)
constexpr int C_WG = 64 * BN;                                      // 13312 B (64 rows e4m3 OR 32 rows bf16)
constexpr int OFF_C = NST * STAGE;                                 // 172032
constexpr int OFF_BAR = OFF_C + 2 * C_WG;                          // 198656
constexpr int SMEM = OFF_BAR + 1024;                               // 199680 <= 200704 (196 KiB!)
static_assert(SMEM <= 200704 && (STAGE % 1024) == 0 && (C_WG % 128) == 0 && (BN % 16) == 0, "tc8_pers208 SMEM");

struct Params {
  CUtensorMap ma128, ma64, ma32, mb128, mb64, mb32, mp;
  const float* dScale;
  int L, MT, NT, tiles;
  float alpha;
};

template <bool OUT_E4M3, int ORDER>
__global__ void __launch_bounds__(384, 1) tc8_pers200K(const __grid_constant__ Params p) {
  extern __shared__ __align__(1024) uint8_t smem[];
  uint64_t* full = reinterpret_cast<uint64_t*>(smem + OFF_BAR);
  uint64_t* empty = full + NST;
  const int tid = threadIdx.x, wg = __shfl_sync(~0u, tid >> 7, 0), wiw = (tid >> 5) & 3, lane = tid & 31;
  if (tid == 0) {
    pfTmaps(&p.ma128, &p.ma64, &p.ma32, &p.mb128, &p.mb64, &p.mb32, &p.mp);
#pragma unroll
    for (int i = 0; i < NST; ++i) { barInit(full + i, 1); barInit(empty + i, 2); }
    asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory");
  }
  __syncthreads();
  pdlWait();
  const int per = p.MT * p.NT;
  if (wg == 2) {
    asm volatile("setmaxnreg.dec.sync.aligned.u32 40;\n" ::: "memory");
    if (tid == 256) {
      int seq = 0;
      for (int t = (int)blockIdx.x; t < p.tiles; t += (int)gridDim.x) {
        const int c = t / per, r = t % per;
        const int mt = (ORDER == 0) ? (r % p.MT) : (r / p.NT);
        const int nt = (ORDER == 0) ? (r / p.MT) : (r % p.NT);
#pragma unroll
        for (int kt = 0; kt < 6; ++kt, ++seq) {
          const int slot = seq & 3;
          if (seq >= NST) barWait(empty + slot, (uint32_t)(((seq - NST) >> 2) & 1));
          const uint32_t st = su(smem) + (uint32_t)(slot * STAGE);
          if (kt < 4) {
            barExpect(full + slot, (uint32_t)STAGE);
            tma3(st, &p.ma128, full + slot, kt * 128, mt * BM, c);
            tma3(st + A_T, &p.mb128, full + slot, kt * 128, nt * BN, c);
          } else if (kt == 4) {
            barExpect(full + slot, (uint32_t)(BM * 64 + BN * 64));
            tma3(st, &p.ma64, full + slot, 512, mt * BM, c);
            tma3(st + A_T, &p.mb64, full + slot, 512, nt * BN, c);
          } else {
            barExpect(full + slot, (uint32_t)(BM * 32 + BN * 32));
            tma3(st, &p.ma32, full + slot, 576, mt * BM, c);
            tma3(st + A_T, &p.mb32, full + slot, 576, nt * BN, c);
          }
        }
      }
    }
    return;
  }
  asm volatile("setmaxnreg.inc.sync.aligned.u32 232;\n" ::: "memory");
  const int w = wg, g = lane >> 2, q = lane & 3;
  const bool lead = (wiw == 0 && lane == 0);
  uint8_t* stg = smem + OFF_C + w * C_WG;
  const float sc = OUT_E4M3 ? (p.alpha * (*p.dScale)) : p.alpha;
  const uint32_t rrFull = (uint32_t)(16 * wiw + g);
  const uint32_t rrHalf = (uint32_t)(16 * (wiw & 1) + g);
  int seq = 0;
  bool stored = false;
  for (int t = (int)blockIdx.x; t < p.tiles; t += (int)gridDim.x) {
    const int c = t / per, r = t % per;
    const int mt = (ORDER == 0) ? (r % p.MT) : (r / p.NT);
    const int nt = (ORDER == 0) ? (r / p.MT) : (r % p.NT);
    const int rBase = mt * BM + 64 * w;
    float d[104];
#pragma unroll
    for (int kt = 0; kt < 6; ++kt, ++seq) {
      const int slot = seq & 3, ph = (seq >> 2) & 1;
      barWait(full + slot, (uint32_t)ph);
      asm volatile("wgmma.fence.sync.aligned;\n" ::: "memory");
      const uint32_t a0 = su(smem) + (uint32_t)(slot * STAGE) + (uint32_t)(w * 64 * (kt < 4 ? 128 : (kt == 4 ? 64 : 32)));
      const uint32_t b0 = su(smem) + (uint32_t)(slot * STAGE + A_T);
      if (kt == 0) {
        mma208_e8<0>(d, desc128(a0),      desc128(b0));
        mma208_e8<1>(d, desc128(a0 + 32), desc128(b0 + 32));
        mma208_e8<1>(d, desc128(a0 + 64), desc128(b0 + 64));
        mma208_e8<1>(d, desc128(a0 + 96), desc128(b0 + 96));
      } else if (kt < 4) {
        mma208_e8<1>(d, desc128(a0),      desc128(b0));
        mma208_e8<1>(d, desc128(a0 + 32), desc128(b0 + 32));
        mma208_e8<1>(d, desc128(a0 + 64), desc128(b0 + 64));
        mma208_e8<1>(d, desc128(a0 + 96), desc128(b0 + 96));
      } else if (kt == 4) {
        mma208_e8<1>(d, desc64(a0),      desc64(b0));
        mma208_e8<1>(d, desc64(a0 + 32), desc64(b0 + 32));
      } else {
        mma208_e8<1>(d, desc32(a0), desc32(b0));
      }
      asm volatile("wgmma.commit_group.sync.aligned;\n" ::: "memory");
      if (kt >= 1) {
        asm volatile("wgmma.wait_group.sync.aligned 1;\n" ::: "memory");
        if (lead) barArrive(empty + ((seq - 1) & 3));
      }
    }
    asm volatile("wgmma.wait_group.sync.aligned 0;\n" ::: "memory");
    if (lead) barArrive(empty + ((seq - 1) & 3));
#pragma unroll
    for (int i = 0; i < 104; ++i) asm volatile("" : "+f"(d[i]) :: "memory");
    if constexpr (OUT_E4M3) {
      if (stored && lead) asm volatile("cp.async.bulk.wait_group.read 0;\n" ::: "memory");
      asm volatile("barrier.cta.sync %0, 128;\n" :: "r"(1 + w) : "memory");
#pragma unroll
      for (int j = 0; j < 26; ++j) {
        *reinterpret_cast<uint16_t*>(stg + rrFull * BN + (8 * j + 2 * q)) = packE8(sc * d[4 * j], sc * d[4 * j + 1]);
        *reinterpret_cast<uint16_t*>(stg + (rrFull + 8) * BN + (8 * j + 2 * q)) = packE8(sc * d[4 * j + 2], sc * d[4 * j + 3]);
      }
      asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
      asm volatile("barrier.cta.sync %0, 128;\n" :: "r"(1 + w) : "memory");
      if (lead && rBase < p.L) {
        tmaStore3(&p.mp, su(stg), nt * BN, rBase, c);
        asm volatile("cp.async.bulk.commit_group;\n" ::: "memory");
      }
      stored = true;
    } else {
      if (stored && lead) asm volatile("cp.async.bulk.wait_group.read 0;\n" ::: "memory");
      asm volatile("barrier.cta.sync %0, 128;\n" :: "r"(1 + w) : "memory");
      if (wiw < 2) {
#pragma unroll
        for (int j = 0; j < 26; ++j) {
          *reinterpret_cast<uint32_t*>(stg + rrHalf * (BN * 2) + (8 * j + 2 * q) * 2) = packB(sc * d[4 * j], sc * d[4 * j + 1]);
          *reinterpret_cast<uint32_t*>(stg + (rrHalf + 8) * (BN * 2) + (8 * j + 2 * q) * 2) = packB(sc * d[4 * j + 2], sc * d[4 * j + 3]);
        }
      }
      asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
      asm volatile("barrier.cta.sync %0, 128;\n" :: "r"(1 + w) : "memory");
      if (lead && rBase < p.L) {
        tmaStore3(&p.mp, su(stg), nt * BN, rBase, c);
        asm volatile("cp.async.bulk.commit_group;\n" ::: "memory");
      }
      stored = true;
      if (rBase + 32 < p.L) {
        if (lead) asm volatile("cp.async.bulk.wait_group.read 0;\n" ::: "memory");
        asm volatile("barrier.cta.sync %0, 128;\n" :: "r"(1 + w) : "memory");
        if (wiw >= 2) {
#pragma unroll
          for (int j = 0; j < 26; ++j) {
            *reinterpret_cast<uint32_t*>(stg + rrHalf * (BN * 2) + (8 * j + 2 * q) * 2) = packB(sc * d[4 * j], sc * d[4 * j + 1]);
            *reinterpret_cast<uint32_t*>(stg + (rrHalf + 8) * (BN * 2) + (8 * j + 2 * q) * 2) = packB(sc * d[4 * j + 2], sc * d[4 * j + 3]);
          }
        }
        asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
        asm volatile("barrier.cta.sync %0, 128;\n" :: "r"(1 + w) : "memory");
        if (lead) {
          tmaStore3(&p.mp, su(stg), nt * BN, rBase + 32, c);
          asm volatile("cp.async.bulk.commit_group;\n" ::: "memory");
        }
      }
    }
  }
  if (lead) asm volatile("cp.async.bulk.wait_group 0;\n" ::: "memory");
}
}  // namespace k_tc8_pers

// ============================================================================
// KERNEL 2 (8a2 L=600): tc8_608_2ctaBK<OUT_E4M3>
//   2 CTAs/channel (256 CTAs = 1.94 waves on 132 SMs), B[304 x 608] 100% resident in SMEM!
//   WG0 = 160 cols (m64n160k32), WG1 = 144 cols (m64n144k32) -> BOTH 16B-aligned for E4M3 TMA store!
//   2 x (160 + 144) = 608, col0 in {0, 160, 304, 464} (all mult of 16!), BM = 64, 3-stage sA ring.
//   SMEM: sB=185,344 + sA(3x8192)=24,576 + sC(64x304)=19,456 + bars=1,024 = 230,400 B <= 232,448 B.
// ============================================================================
namespace k_tc8_2cta {
constexpr int BN0 = 160, BN1 = 144, BN_C = BN0 + BN1, NST = 3;
constexpr int BT128 = BN_C * 128;      // 38,912
constexpr int BT64  = BN_C * 64;       // 19,456
constexpr int BT32  = BN_C * 32;       //  9,728
constexpr int B_USED = 4 * BT128 + BT64 + BT32;  // 184,832
constexpr int B_ALL = (B_USED + 1023) & ~1023;   // 185,344
constexpr int AT128 = 64 * 128;                  //   8,192
constexpr int C_WG0 = 64 * BN0;                  //  10,240 (64 rows e4m3 OR 32 rows bf16)
constexpr int C_WG1 = 64 * BN1;                  //   9,216 (64 rows e4m3 OR 32 rows bf16)
constexpr int OFF_A = B_ALL;
constexpr int OFF_C = OFF_A + NST * AT128;       // 209,920
constexpr int OFF_BAR = OFF_C + C_WG0 + C_WG1;   // 229,376
constexpr int SMEM = OFF_BAR + 1024;             // 230,400 <= 232,448
static_assert(SMEM <= 232448 && (BN0 % 16) == 0 && (BN1 % 16) == 0 && (BN0 * 128) % 1024 == 0 && (BN1 * 128) % 1024 == 0, "tc8_2cta SMEM");

struct Params {
  CUtensorMap ma128, ma64, ma32, mb128_0, mb128_1, mb64_0, mb64_1, mb32_0, mb32_1, mp0, mp1;
  const float* dScale;
  int L, R;
  float alpha;
};

template <int BN_W, bool OUT_E4M3>
DEVI void wg2cta(const Params& p, uint32_t sA_u, uint32_t b128Base, uint32_t b64Base, uint32_t b32Base,
                 uint64_t* aFull, uint64_t* aEmpty, uint8_t* stg, const CUtensorMap* mp,
                 int w, int c, int col0, int wiw, int g, int q, bool lead) {
  constexpr int NR = BN_W / 2;
  const float sc = OUT_E4M3 ? (p.alpha * (*p.dScale)) : p.alpha;
  const uint32_t rrFull = (uint32_t)(16 * wiw + g);
  const uint32_t rrHalf = (uint32_t)(16 * (wiw & 1) + g);
  int slot = 0, lap = 0, prev = 0;
  bool stored = false;
  for (int rb = 0; rb < p.R; ++rb) {
    float d[NR];
#pragma unroll
    for (int kt = 0; kt < 6; ++kt, prev = slot, slot = (slot + 1 == NST ? 0 : slot + 1), lap += (slot == 0)) {
      barWait(aFull + slot, (uint32_t)(lap & 1));
      asm volatile("wgmma.fence.sync.aligned;\n" ::: "memory");
      const uint32_t a0 = sA_u + (uint32_t)(slot * AT128);
      if (kt == 0) {
        if constexpr (BN_W == 160) {
          mma160_e8<0>(d, desc128(a0),      desc128(b128Base));
          mma160_e8<1>(d, desc128(a0 + 32), desc128(b128Base + 32));
          mma160_e8<1>(d, desc128(a0 + 64), desc128(b128Base + 64));
          mma160_e8<1>(d, desc128(a0 + 96), desc128(b128Base + 96));
        } else {
          mma144_e8<0>(d, desc128(a0),      desc128(b128Base));
          mma144_e8<1>(d, desc128(a0 + 32), desc128(b128Base + 32));
          mma144_e8<1>(d, desc128(a0 + 64), desc128(b128Base + 64));
          mma144_e8<1>(d, desc128(a0 + 96), desc128(b128Base + 96));
        }
      } else if (kt < 4) {
        const uint32_t b0 = b128Base + (uint32_t)(kt * BT128);
        if constexpr (BN_W == 160) {
          mma160_e8<1>(d, desc128(a0),      desc128(b0));
          mma160_e8<1>(d, desc128(a0 + 32), desc128(b0 + 32));
          mma160_e8<1>(d, desc128(a0 + 64), desc128(b0 + 64));
          mma160_e8<1>(d, desc128(a0 + 96), desc128(b0 + 96));
        } else {
          mma144_e8<1>(d, desc128(a0),      desc128(b0));
          mma144_e8<1>(d, desc128(a0 + 32), desc128(b0 + 32));
          mma144_e8<1>(d, desc128(a0 + 64), desc128(b0 + 64));
          mma144_e8<1>(d, desc128(a0 + 96), desc128(b0 + 96));
        }
      } else if (kt == 4) {
        if constexpr (BN_W == 160) {
          mma160_e8<1>(d, desc64(a0),      desc64(b64Base));
          mma160_e8<1>(d, desc64(a0 + 32), desc64(b64Base + 32));
        } else {
          mma144_e8<1>(d, desc64(a0),      desc64(b64Base));
          mma144_e8<1>(d, desc64(a0 + 32), desc64(b64Base + 32));
        }
      } else {
        if constexpr (BN_W == 160) mma160_e8<1>(d, desc32(a0), desc32(b32Base));
        else                       mma144_e8<1>(d, desc32(a0), desc32(b32Base));
      }
      asm volatile("wgmma.commit_group.sync.aligned;\n" ::: "memory");
      if (kt >= 1) {
        asm volatile("wgmma.wait_group.sync.aligned 1;\n" ::: "memory");
        if (lead) barArrive(aEmpty + prev);
      }
    }
    asm volatile("wgmma.wait_group.sync.aligned 0;\n" ::: "memory");
    if (lead) barArrive(aEmpty + prev);
#pragma unroll
    for (int i = 0; i < NR; ++i) asm volatile("" : "+f"(d[i]) :: "memory");
    const int rBase = rb * 64;
    if constexpr (OUT_E4M3) {
      if (stored && lead) asm volatile("cp.async.bulk.wait_group.read 0;\n" ::: "memory");
      asm volatile("barrier.cta.sync %0, 128;\n" :: "r"(1 + w) : "memory");
#pragma unroll
      for (int j = 0; j < NR / 4; ++j) {
        *reinterpret_cast<uint16_t*>(stg + rrFull * BN_W + (8 * j + 2 * q)) = packE8(sc * d[4 * j], sc * d[4 * j + 1]);
        *reinterpret_cast<uint16_t*>(stg + (rrFull + 8) * BN_W + (8 * j + 2 * q)) = packE8(sc * d[4 * j + 2], sc * d[4 * j + 3]);
      }
      asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
      asm volatile("barrier.cta.sync %0, 128;\n" :: "r"(1 + w) : "memory");
      if (lead && col0 < p.L) {
        tmaStore3(mp, su(stg), col0, rBase, c);
        asm volatile("cp.async.bulk.commit_group;\n" ::: "memory");
      }
      stored = true;
    } else {
      if (stored && lead) asm volatile("cp.async.bulk.wait_group.read 0;\n" ::: "memory");
      asm volatile("barrier.cta.sync %0, 128;\n" :: "r"(1 + w) : "memory");
      if (wiw < 2) {
#pragma unroll
        for (int j = 0; j < NR / 4; ++j) {
          *reinterpret_cast<uint32_t*>(stg + rrHalf * (BN_W * 2) + (8 * j + 2 * q) * 2) = packB(sc * d[4 * j], sc * d[4 * j + 1]);
          *reinterpret_cast<uint32_t*>(stg + (rrHalf + 8) * (BN_W * 2) + (8 * j + 2 * q) * 2) = packB(sc * d[4 * j + 2], sc * d[4 * j + 3]);
        }
      }
      asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
      asm volatile("barrier.cta.sync %0, 128;\n" :: "r"(1 + w) : "memory");
      if (lead && col0 < p.L) {
        tmaStore3(mp, su(stg), col0, rBase, c);
        asm volatile("cp.async.bulk.commit_group;\n" ::: "memory");
      }
      stored = true;
      if (rBase + 32 < p.L) {
        if (lead) asm volatile("cp.async.bulk.wait_group.read 0;\n" ::: "memory");
        asm volatile("barrier.cta.sync %0, 128;\n" :: "r"(1 + w) : "memory");
        if (wiw >= 2) {
#pragma unroll
          for (int j = 0; j < NR / 4; ++j) {
            *reinterpret_cast<uint32_t*>(stg + rrHalf * (BN_W * 2) + (8 * j + 2 * q) * 2) = packB(sc * d[4 * j], sc * d[4 * j + 1]);
            *reinterpret_cast<uint32_t*>(stg + (rrHalf + 8) * (BN_W * 2) + (8 * j + 2 * q) * 2) = packB(sc * d[4 * j + 2], sc * d[4 * j + 3]);
          }
        }
        asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
        asm volatile("barrier.cta.sync %0, 128;\n" :: "r"(1 + w) : "memory");
        if (lead && col0 < p.L) {
          tmaStore3(mp, su(stg), col0, rBase + 32, c);
          asm volatile("cp.async.bulk.commit_group;\n" ::: "memory");
        }
      }
    }
  }
  if (lead) asm volatile("cp.async.bulk.wait_group 0;\n" ::: "memory");
}

template <bool OUT_E4M3>
__global__ void __launch_bounds__(384, 1) tc8_608_2ctaBK(const __grid_constant__ Params p) {
  extern __shared__ __align__(1024) uint8_t smem[];
  uint8_t* sB = smem;
  uint8_t* sA = smem + OFF_A;
  uint8_t* sC = smem + OFF_C;
  uint64_t* aFull = reinterpret_cast<uint64_t*>(smem + OFF_BAR);
  uint64_t* aEmpty = aFull + NST;
  const int tid = threadIdx.x, wg = __shfl_sync(~0u, tid >> 7, 0), wiw = (tid >> 5) & 3, lane = tid & 31;
  const int c = (int)blockIdx.x >> 1;
  const int halfIdx = (int)blockIdx.x & 1;
  const int colBase = halfIdx * BN_C;
  if (tid == 0) {
    pfTmaps(&p.ma128, &p.ma64, &p.ma32, &p.mb128_0, &p.mb128_1, &p.mb64_0, &p.mb64_1, &p.mb32_0, &p.mb32_1, &p.mp0, &p.mp1);
#pragma unroll
    for (int i = 0; i < NST; ++i) { barInit(aFull + i, 1); barInit(aEmpty + i, 2); }
    asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory");
  }
  __syncthreads();
  pdlWait();
  if (wg == 2) {
    asm volatile("setmaxnreg.dec.sync.aligned.u32 40;\n" ::: "memory");
    if (tid == 256) {
      int seq = 0, slot = 0, lap = 0;
      for (int rb = 0; rb < p.R; ++rb) {
#pragma unroll
        for (int kt = 0; kt < 6; ++kt, ++seq, slot = (slot + 1 == NST ? 0 : slot + 1), lap += (slot == 0)) {
          if (seq >= NST) barWait(aEmpty + slot, (uint32_t)((lap - 1) & 1));
          const uint32_t dstA = su(sA) + (uint32_t)(slot * AT128);
          if (kt < 4) {
            barExpect(aFull + slot, (uint32_t)(AT128 + (rb == 0 ? BT128 : 0)));
            tma3(dstA, &p.ma128, aFull + slot, kt * 128, rb * 64, c);
            if (rb == 0) {
              const uint32_t dstB = su(sB) + (uint32_t)(kt * BT128);
              tma3(dstB, &p.mb128_0, aFull + slot, kt * 128, colBase, c);
              tma3(dstB + BN0 * 128, &p.mb128_1, aFull + slot, kt * 128, colBase + BN0, c);
            }
          } else if (kt == 4) {
            barExpect(aFull + slot, (uint32_t)(64 * 64 + (rb == 0 ? BT64 : 0)));
            tma3(dstA, &p.ma64, aFull + slot, 512, rb * 64, c);
            if (rb == 0) {
              const uint32_t dstB = su(sB) + (uint32_t)(4 * BT128);
              tma3(dstB, &p.mb64_0, aFull + slot, 512, colBase, c);
              tma3(dstB + BN0 * 64, &p.mb64_1, aFull + slot, 512, colBase + BN0, c);
            }
          } else {
            barExpect(aFull + slot, (uint32_t)(64 * 32 + (rb == 0 ? BT32 : 0)));
            tma3(dstA, &p.ma32, aFull + slot, 576, rb * 64, c);
            if (rb == 0) {
              const uint32_t dstB = su(sB) + (uint32_t)(4 * BT128 + BT64);
              tma3(dstB, &p.mb32_0, aFull + slot, 576, colBase, c);
              tma3(dstB + BN0 * 32, &p.mb32_1, aFull + slot, 576, colBase + BN0, c);
            }
          }
        }
      }
    }
    return;
  }
  asm volatile("setmaxnreg.inc.sync.aligned.u32 232;\n" ::: "memory");
  const bool lead = (wiw == 0 && lane == 0);
  if (wg == 0) {
    wg2cta<BN0, OUT_E4M3>(p, su(sA), su(sB), su(sB) + (uint32_t)(4 * BT128), su(sB) + (uint32_t)(4 * BT128 + BT64),
                          aFull, aEmpty, sC, &p.mp0, 0, c, colBase, wiw, lane >> 2, lane & 3, lead);
  } else {
    wg2cta<BN1, OUT_E4M3>(p, su(sA), su(sB) + (uint32_t)(BN0 * 128), su(sB) + (uint32_t)(4 * BT128 + BN0 * 64),
                          su(sB) + (uint32_t)(4 * BT128 + BT64 + BN0 * 32),
                          aFull, aEmpty, sC + C_WG0, &p.mp1, 1, c, colBase + BN0, wiw, lane >> 2, lane & 3, lead);
  }
}
}  // namespace k_tc8_2cta

// ============================================================================
// KERNEL 3 (16a2 L=400, 600, 800, 1000, 1200): ctr16_pers200K<PASS1_C, ORDER>
//   BM=128, BN=200 (0% col pad across ALL 400..1200!), 100% bank-conflict-free epilogue (200*2=400B -> 4*g+q mod 32)
//   Exact K-tail (SW128 for 64-bf16 chunks + SW64/SW32 tail -> near-0% K pad!), skipW1 when mt*128+64>=L, PDL=1
//   PASS1_C=true : 1-pass 64-row TMA store (sC = 51,200 B, SMEM = 220,160 B <= 232,448 B)
//   PASS1_C=false: 2-pass 32-row TMA store (sC = 25,600 B, SMEM = 194,560 B <= 196 KiB!)
//   ORDER=0: c=t/per, nt=r/MT, mt=r%MT (B-sticky per CTA, <18 MB active L2!)
//   ORDER=1: c=t/per, mt=r/NT, nt=r%NT (A-sticky per CTA, <18 MB active L2!)
// ============================================================================
namespace k_ctr16_pers {
constexpr int BM = 128, BN = 200, NST = 4;
constexpr int A_T = BM * 128, B_T = BN * 128, STAGE = A_T + B_T;  // 41,984 B
template <bool PASS1_C> constexpr int C_WG = PASS1_C ? (64 * BN * 2) : (32 * BN * 2);
template <bool PASS1_C> constexpr int OFF_C = NST * STAGE;
template <bool PASS1_C> constexpr int OFF_BAR = OFF_C<PASS1_C> + 2 * C_WG<PASS1_C>;
template <bool PASS1_C> constexpr int SMEM = OFF_BAR<PASS1_C> + 1024;
static_assert(SMEM<true> <= 232448 && SMEM<false> <= 200704, "ctr16_pers200 SMEM");

struct Params {
  CUtensorMap ma64, ma32, ma16, mb64, mb32, mb16, mp;
  int L, MT, NT, tiles, nk64, tailKind;  // tailKind: 0=none, 1=SW32(16), 2=SW64(32), 3=SW64+SW32(48)
  float alpha;
};

template <bool PASS1_C, int ORDER>
__global__ void __launch_bounds__(384, 1) ctr16_pers200K(const __grid_constant__ Params p) {
  extern __shared__ __align__(1024) uint8_t smem[];
  uint64_t* full = reinterpret_cast<uint64_t*>(smem + OFF_BAR<PASS1_C>);
  uint64_t* empty = full + NST;
  const int tid = threadIdx.x, wg = __shfl_sync(~0u, tid >> 7, 0), wiw = (tid >> 5) & 3, lane = tid & 31;
  if (tid == 0) {
    pfTmaps(&p.ma64, &p.ma32, &p.ma16, &p.mb64, &p.mb32, &p.mb16, &p.mp);
#pragma unroll
    for (int i = 0; i < NST; ++i) { barInit(full + i, 1); barInit(empty + i, 2); }
    asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory");
  }
  __syncthreads();
  pdlWait();
  const int per = p.MT * p.NT;
  const int nTail = (p.tailKind == 0) ? 0 : (p.tailKind == 3 ? 2 : 1);
  if (wg == 2) {
    asm volatile("setmaxnreg.dec.sync.aligned.u32 40;\n" ::: "memory");
    if (tid == 256) {
      int seq = 0;
      for (int t = (int)blockIdx.x; t < p.tiles; t += (int)gridDim.x) {
        const int c = t / per, r = t % per;
        const int mt = (ORDER == 0) ? (r % p.MT) : (r / p.NT);
        const int nt = (ORDER == 0) ? (r / p.MT) : (r % p.NT);
        for (int kt = 0; kt < p.nk64; ++kt, ++seq) {
          const int slot = seq & 3;
          if (seq >= NST) barWait(empty + slot, (uint32_t)(((seq - NST) >> 2) & 1));
          const uint32_t st = su(smem) + (uint32_t)(slot * STAGE);
          barExpect(full + slot, (uint32_t)STAGE);
          tma3(st, &p.ma64, full + slot, kt * 64, mt * BM, c);
          tma3(st + A_T, &p.mb64, full + slot, kt * 64, nt * BN, c);
        }
        if (p.tailKind == 2 || p.tailKind == 3) {
          const int slot = seq & 3;
          if (seq >= NST) barWait(empty + slot, (uint32_t)(((seq - NST) >> 2) & 1));
          const uint32_t st = su(smem) + (uint32_t)(slot * STAGE);
          barExpect(full + slot, (uint32_t)(BM * 64 + BN * 64));
          tma3(st, &p.ma32, full + slot, p.nk64 * 64, mt * BM, c);
          tma3(st + A_T, &p.mb32, full + slot, p.nk64 * 64, nt * BN, c);
          ++seq;
        }
        if (p.tailKind == 1 || p.tailKind == 3) {
          const int slot = seq & 3;
          if (seq >= NST) barWait(empty + slot, (uint32_t)(((seq - NST) >> 2) & 1));
          const uint32_t st = su(smem) + (uint32_t)(slot * STAGE);
          const int kOff = p.nk64 * 64 + (p.tailKind == 3 ? 32 : 0);
          barExpect(full + slot, (uint32_t)(BM * 32 + BN * 32));
          tma3(st, &p.ma16, full + slot, kOff, mt * BM, c);
          tma3(st + A_T, &p.mb16, full + slot, kOff, nt * BN, c);
          ++seq;
        }
      }
    }
    return;
  }
  asm volatile("setmaxnreg.inc.sync.aligned.u32 232;\n" ::: "memory");
  const int w = wg, g = lane >> 2, q = lane & 3;
  const bool lead = (wiw == 0 && lane == 0);
  uint8_t* stg = smem + OFF_C<PASS1_C> + w * C_WG<PASS1_C>;
  const float al = p.alpha;
  const uint32_t rrFull = (uint32_t)(16 * wiw + g);
  const uint32_t rrHalf = (uint32_t)(16 * (wiw & 1) + g);
  int seq = 0;
  bool stored = false;
  for (int t = (int)blockIdx.x; t < p.tiles; t += (int)gridDim.x) {
    const int c = t / per, r = t % per;
    const int mt = (ORDER == 0) ? (r % p.MT) : (r / p.NT);
    const int nt = (ORDER == 0) ? (r / p.MT) : (r % p.NT);
    const int rBase = mt * BM + 64 * w;
    // Skip dead WG1 on short final row tile (e.g. L=400 mt=3, L=800 mt=6, L=1200 mt=9)
    if (rBase >= p.L) {
      const int totK = p.nk64 + nTail;
      for (int k = 0; k < totK; ++k, ++seq) {
        const int slot = seq & 3, ph = (seq >> 2) & 1;
        barWait(full + slot, (uint32_t)ph);
        if (lead) barArrive(empty + slot);
      }
      continue;
    }
    float d[100];
    // kt = 0 (SD=0 on ks=0 -> ZERO C7519!)
    {
      const int slot = seq & 3, ph = (seq >> 2) & 1;
      barWait(full + slot, (uint32_t)ph);
      asm volatile("wgmma.fence.sync.aligned;\n" ::: "memory");
      const uint32_t a0 = su(smem) + (uint32_t)(slot * STAGE) + (uint32_t)(w * 64 * 128);
      const uint32_t b0 = su(smem) + (uint32_t)(slot * STAGE + A_T);
      mma200_bf16<0>(d, desc128(a0),      desc128(b0));
      mma200_bf16<1>(d, desc128(a0 + 32), desc128(b0 + 32));
      mma200_bf16<1>(d, desc128(a0 + 64), desc128(b0 + 64));
      mma200_bf16<1>(d, desc128(a0 + 96), desc128(b0 + 96));
      asm volatile("wgmma.commit_group.sync.aligned;\n" ::: "memory");
      ++seq;
    }
    for (int kt = 1; kt < p.nk64; ++kt, ++seq) {
      const int slot = seq & 3, ph = (seq >> 2) & 1;
      barWait(full + slot, (uint32_t)ph);
      asm volatile("wgmma.fence.sync.aligned;\n" ::: "memory");
      const uint32_t a0 = su(smem) + (uint32_t)(slot * STAGE) + (uint32_t)(w * 64 * 128);
      const uint32_t b0 = su(smem) + (uint32_t)(slot * STAGE + A_T);
      mma200_bf16<1>(d, desc128(a0),      desc128(b0));
      mma200_bf16<1>(d, desc128(a0 + 32), desc128(b0 + 32));
      mma200_bf16<1>(d, desc128(a0 + 64), desc128(b0 + 64));
      mma200_bf16<1>(d, desc128(a0 + 96), desc128(b0 + 96));
      asm volatile("wgmma.commit_group.sync.aligned;\n" ::: "memory");
      asm volatile("wgmma.wait_group.sync.aligned 1;\n" ::: "memory");
      if (lead) barArrive(empty + ((seq - 1) & 3));
    }
    if (p.tailKind == 2 || p.tailKind == 3) {
      const int slot = seq & 3, ph = (seq >> 2) & 1;
      barWait(full + slot, (uint32_t)ph);
      asm volatile("wgmma.fence.sync.aligned;\n" ::: "memory");
      const uint32_t a0 = su(smem) + (uint32_t)(slot * STAGE) + (uint32_t)(w * 64 * 64);
      const uint32_t b0 = su(smem) + (uint32_t)(slot * STAGE + A_T);
      mma200_bf16<1>(d, desc64(a0),      desc64(b0));
      mma200_bf16<1>(d, desc64(a0 + 32), desc64(b0 + 32));
      asm volatile("wgmma.commit_group.sync.aligned;\n" ::: "memory");
      asm volatile("wgmma.wait_group.sync.aligned 1;\n" ::: "memory");
      if (lead) barArrive(empty + ((seq - 1) & 3));
      ++seq;
    }
    if (p.tailKind == 1 || p.tailKind == 3) {
      const int slot = seq & 3, ph = (seq >> 2) & 1;
      barWait(full + slot, (uint32_t)ph);
      asm volatile("wgmma.fence.sync.aligned;\n" ::: "memory");
      const uint32_t a0 = su(smem) + (uint32_t)(slot * STAGE) + (uint32_t)(w * 64 * 32);
      const uint32_t b0 = su(smem) + (uint32_t)(slot * STAGE + A_T);
      mma200_bf16<1>(d, desc32(a0), desc32(b0));
      asm volatile("wgmma.commit_group.sync.aligned;\n" ::: "memory");
      asm volatile("wgmma.wait_group.sync.aligned 1;\n" ::: "memory");
      if (lead) barArrive(empty + ((seq - 1) & 3));
      ++seq;
    }
    asm volatile("wgmma.wait_group.sync.aligned 0;\n" ::: "memory");
    if (lead) barArrive(empty + ((seq - 1) & 3));
#pragma unroll
    for (int i = 0; i < 100; ++i) asm volatile("" : "+f"(d[i]) :: "memory");
    if constexpr (PASS1_C) {
      if (stored && lead) asm volatile("cp.async.bulk.wait_group.read 0;\n" ::: "memory");
      asm volatile("barrier.cta.sync %0, 128;\n" :: "r"(1 + w) : "memory");
#pragma unroll
      for (int hr = 0; hr < 2; ++hr) {
        uint32_t* row = reinterpret_cast<uint32_t*>(stg + (rrFull + 8 * hr) * (BN * 2) + 4 * q);
#pragma unroll
        for (int j = 0; j < 25; ++j) {
          const float v0 = d[4 * j + 2 * hr], v1 = d[4 * j + 2 * hr + 1];
          row[4 * j] = (al == 1.f) ? packB(v0, v1) : packB(al * v0, al * v1);
        }
      }
      asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
      asm volatile("barrier.cta.sync %0, 128;\n" :: "r"(1 + w) : "memory");
      if (lead) {
        tmaStore3(&p.mp, su(stg), nt * BN, rBase, c);
        asm volatile("cp.async.bulk.commit_group;\n" ::: "memory");
      }
      stored = true;
    } else {
      if (stored && lead) asm volatile("cp.async.bulk.wait_group.read 0;\n" ::: "memory");
      asm volatile("barrier.cta.sync %0, 128;\n" :: "r"(1 + w) : "memory");
      if (wiw < 2) {
#pragma unroll
        for (int hr = 0; hr < 2; ++hr) {
          uint32_t* row = reinterpret_cast<uint32_t*>(stg + (rrHalf + 8 * hr) * (BN * 2) + 4 * q);
#pragma unroll
          for (int j = 0; j < 25; ++j) {
            const float v0 = d[4 * j + 2 * hr], v1 = d[4 * j + 2 * hr + 1];
            row[4 * j] = (al == 1.f) ? packB(v0, v1) : packB(al * v0, al * v1);
          }
        }
      }
      asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
      asm volatile("barrier.cta.sync %0, 128;\n" :: "r"(1 + w) : "memory");
      if (lead) {
        tmaStore3(&p.mp, su(stg), nt * BN, rBase, c);
        asm volatile("cp.async.bulk.commit_group;\n" ::: "memory");
      }
      stored = true;
      if (rBase + 32 < p.L) {
        if (lead) asm volatile("cp.async.bulk.wait_group.read 0;\n" ::: "memory");
        asm volatile("barrier.cta.sync %0, 128;\n" :: "r"(1 + w) : "memory");
        if (wiw >= 2) {
#pragma unroll
          for (int hr = 0; hr < 2; ++hr) {
            uint32_t* row = reinterpret_cast<uint32_t*>(stg + (rrHalf + 8 * hr) * (BN * 2) + 4 * q);
#pragma unroll
            for (int j = 0; j < 25; ++j) {
              const float v0 = d[4 * j + 2 * hr], v1 = d[4 * j + 2 * hr + 1];
              row[4 * j] = (al == 1.f) ? packB(v0, v1) : packB(al * v0, al * v1);
            }
          }
        }
        asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
        asm volatile("barrier.cta.sync %0, 128;\n" :: "r"(1 + w) : "memory");
        if (lead) {
          tmaStore3(&p.mp, su(stg), nt * BN, rBase + 32, c);
          asm volatile("cp.async.bulk.commit_group;\n" ::: "memory");
        }
      }
    }
  }
  if (lead) asm volatile("cp.async.bulk.wait_group 0;\n" ::: "memory");
}
}  // namespace k_ctr16_pers

// ============================================================================
// KERNEL 4 (16a2 L=600): ctr16_600_5ctaBK
//   5 CTAs/channel (640 CTAs = 4.85 waves), B[120 x 608] 100% resident in SMEM!
//   5 x 120 = 600 EXACT (0% col pad!), BM=128 (2 consumer WGs x m64n120k16), 4-stage sA ring, 2-pass 32-row sC
//   SMEM: sB=146,432 + sA(4x16384)=65,536 + sC(2x7680)=15,360 + bars=1,024 = 228,352 B <= 232,448 B
// ============================================================================
namespace k_ctr16_5cta {
constexpr int BM = 128, BN = 120, NST = 4;
constexpr int BT64 = BN * 128;                   // 15,360 (15*1024)
constexpr int BT32 = BN * 64;                    //  7,680 (15*512)
constexpr int B_USED = 9 * BT64 + BT32;          // 145,920
constexpr int B_ALL = (B_USED + 1023) & ~1023;   // 146,432
constexpr int AT64 = BM * 128;                   //  16,384
constexpr int C_WG = 32 * BN * 2;                //   7,680 (32 rows bf16)
constexpr int OFF_A = B_ALL;
constexpr int OFF_C = OFF_A + NST * AT64;        // 211,968
constexpr int OFF_BAR = OFF_C + 2 * C_WG;        // 227,328
constexpr int SMEM = OFF_BAR + 1024;             // 228,352 <= 232,448
static_assert(SMEM <= 232448 && (BT64 % 1024) == 0 && (BT32 % 512) == 0, "ctr16_5cta SMEM");

struct Params {
  CUtensorMap ma64, ma32, mb64, mb32, mp;
  int L, R;
  float alpha;
};

__global__ void __launch_bounds__(384, 1) ctr16_600_5ctaBK(const __grid_constant__ Params p) {
  extern __shared__ __align__(1024) uint8_t smem[];
  uint8_t* sB = smem;
  uint8_t* sA = smem + OFF_A;
  uint8_t* sC = smem + OFF_C;
  uint64_t* aFull = reinterpret_cast<uint64_t*>(smem + OFF_BAR);
  uint64_t* aEmpty = aFull + NST;
  const int tid = threadIdx.x, wg = __shfl_sync(~0u, tid >> 7, 0), wiw = (tid >> 5) & 3, lane = tid & 31;
  const int c = (int)blockIdx.x / 5;
  const int nb = (int)blockIdx.x % 5;
  const int col0 = nb * BN;
  if (tid == 0) {
    pfTmaps(&p.ma64, &p.ma32, &p.mb64, &p.mb32, &p.mp);
#pragma unroll
    for (int i = 0; i < NST; ++i) { barInit(aFull + i, 1); barInit(aEmpty + i, 2); }
    asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory");
  }
  __syncthreads();
  pdlWait();
  if (wg == 2) {
    asm volatile("setmaxnreg.dec.sync.aligned.u32 40;\n" ::: "memory");
    if (tid == 256) {
      int seq = 0;
      for (int rb = 0; rb < p.R; ++rb) {
        for (int kt = 0; kt < 10; ++kt, ++seq) {
          const int slot = seq & 3;
          if (seq >= NST) barWait(aEmpty + slot, (uint32_t)(((seq - NST) >> 2) & 1));
          const uint32_t dstA = su(sA) + (uint32_t)(slot * AT64);
          if (kt < 9) {
            barExpect(aFull + slot, (uint32_t)(AT64 + (rb == 0 ? BT64 : 0)));
            tma3(dstA, &p.ma64, aFull + slot, kt * 64, rb * BM, c);
            if (rb == 0) tma3(su(sB) + (uint32_t)(kt * BT64), &p.mb64, aFull + slot, kt * 64, col0, c);
          } else {
            barExpect(aFull + slot, (uint32_t)(BM * 64 + (rb == 0 ? BT32 : 0)));
            tma3(dstA, &p.ma32, aFull + slot, 576, rb * BM, c);
            if (rb == 0) tma3(su(sB) + (uint32_t)(9 * BT64), &p.mb32, aFull + slot, 576, col0, c);
          }
        }
      }
    }
    return;
  }
  asm volatile("setmaxnreg.inc.sync.aligned.u32 232;\n" ::: "memory");
  const int w = wg, g = lane >> 2, q = lane & 3;
  const bool lead = (wiw == 0 && lane == 0);
  uint8_t* stg = sC + w * C_WG;
  const float al = p.alpha;
  const uint32_t rrHalf = (uint32_t)(16 * (wiw & 1) + g);
  int seq = 0;
  bool stored = false;
  for (int rb = 0; rb < p.R; ++rb) {
    const int rBase = rb * BM + 64 * w;
    float d[60];
    // kt = 0 (SD=0 on ks=0)
    {
      const int slot = seq & 3, ph = (seq >> 2) & 1;
      barWait(aFull + slot, (uint32_t)ph);
      asm volatile("wgmma.fence.sync.aligned;\n" ::: "memory");
      const uint32_t a0 = su(sA) + (uint32_t)(slot * AT64) + (uint32_t)(w * 64 * 128);
      const uint32_t b0 = su(sB);
      mma120_bf16<0>(d, desc128(a0),      desc128(b0));
      mma120_bf16<1>(d, desc128(a0 + 32), desc128(b0 + 32));
      mma120_bf16<1>(d, desc128(a0 + 64), desc128(b0 + 64));
      mma120_bf16<1>(d, desc128(a0 + 96), desc128(b0 + 96));
      asm volatile("wgmma.commit_group.sync.aligned;\n" ::: "memory");
      ++seq;
    }
    for (int kt = 1; kt < 9; ++kt, ++seq) {
      const int slot = seq & 3, ph = (seq >> 2) & 1;
      barWait(aFull + slot, (uint32_t)ph);
      asm volatile("wgmma.fence.sync.aligned;\n" ::: "memory");
      const uint32_t a0 = su(sA) + (uint32_t)(slot * AT64) + (uint32_t)(w * 64 * 128);
      const uint32_t b0 = su(sB) + (uint32_t)(kt * BT64);
      mma120_bf16<1>(d, desc128(a0),      desc128(b0));
      mma120_bf16<1>(d, desc128(a0 + 32), desc128(b0 + 32));
      mma120_bf16<1>(d, desc128(a0 + 64), desc128(b0 + 64));
      mma120_bf16<1>(d, desc128(a0 + 96), desc128(b0 + 96));
      asm volatile("wgmma.commit_group.sync.aligned;\n" ::: "memory");
      asm volatile("wgmma.wait_group.sync.aligned 1;\n" ::: "memory");
      if (lead) barArrive(aEmpty + ((seq - 1) & 3));
    }
    // kt = 9 (SW64 tail, k=576..607)
    {
      const int slot = seq & 3, ph = (seq >> 2) & 1;
      barWait(aFull + slot, (uint32_t)ph);
      asm volatile("wgmma.fence.sync.aligned;\n" ::: "memory");
      const uint32_t a0 = su(sA) + (uint32_t)(slot * AT64) + (uint32_t)(w * 64 * 64);
      const uint32_t b0 = su(sB) + (uint32_t)(9 * BT64);
      mma120_bf16<1>(d, desc64(a0),      desc64(b0));
      mma120_bf16<1>(d, desc64(a0 + 32), desc64(b0 + 32));
      asm volatile("wgmma.commit_group.sync.aligned;\n" ::: "memory");
      asm volatile("wgmma.wait_group.sync.aligned 1;\n" ::: "memory");
      if (lead) barArrive(aEmpty + ((seq - 1) & 3));
      ++seq;
    }
    asm volatile("wgmma.wait_group.sync.aligned 0;\n" ::: "memory");
    if (lead) barArrive(aEmpty + ((seq - 1) & 3));
#pragma unroll
    for (int i = 0; i < 60; ++i) asm volatile("" : "+f"(d[i]) :: "memory");
    if (stored && lead) asm volatile("cp.async.bulk.wait_group.read 0;\n" ::: "memory");
    asm volatile("barrier.cta.sync %0, 128;\n" :: "r"(1 + w) : "memory");
    if (wiw < 2) {
#pragma unroll
      for (int hr = 0; hr < 2; ++hr) {
        uint32_t* row = reinterpret_cast<uint32_t*>(stg + (rrHalf + 8 * hr) * (BN * 2) + 4 * q);
#pragma unroll
        for (int j = 0; j < 15; ++j) {
          const float v0 = d[4 * j + 2 * hr], v1 = d[4 * j + 2 * hr + 1];
          row[4 * j] = (al == 1.f) ? packB(v0, v1) : packB(al * v0, al * v1);
        }
      }
    }
    asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
    asm volatile("barrier.cta.sync %0, 128;\n" :: "r"(1 + w) : "memory");
    if (lead && rBase < p.L) {
      tmaStore3(&p.mp, su(stg), col0, rBase, c);
      asm volatile("cp.async.bulk.commit_group;\n" ::: "memory");
    }
    stored = true;
    if (rBase + 32 < p.L) {
      if (lead) asm volatile("cp.async.bulk.wait_group.read 0;\n" ::: "memory");
      asm volatile("barrier.cta.sync %0, 128;\n" :: "r"(1 + w) : "memory");
      if (wiw >= 2) {
#pragma unroll
        for (int hr = 0; hr < 2; ++hr) {
          uint32_t* row = reinterpret_cast<uint32_t*>(stg + (rrHalf + 8 * hr) * (BN * 2) + 4 * q);
#pragma unroll
          for (int j = 0; j < 15; ++j) {
            const float v0 = d[4 * j + 2 * hr], v1 = d[4 * j + 2 * hr + 1];
            row[4 * j] = (al == 1.f) ? packB(v0, v1) : packB(al * v0, al * v1);
          }
        }
      }
      asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
      asm volatile("barrier.cta.sync %0, 128;\n" :: "r"(1 + w) : "memory");
      if (lead) {
        tmaStore3(&p.mp, su(stg), col0, rBase + 32, c);
        asm volatile("cp.async.bulk.commit_group;\n" ::: "memory");
      }
    }
  }
  if (lead) asm volatile("cp.async.bulk.wait_group 0;\n" ::: "memory");
}
}  // namespace k_ctr16_5cta

// ============================================================================
// STOCK C276 ctr4s::contract4sK baseline for L=400 16a2
// ============================================================================
namespace k_ctr4s_ref {
constexpr int BM = 128, BN = 208, A_T = BM * 128, B_T = BN * 128, STAGE = A_T + B_T, STG = BM * BN * 2;
constexpr int NST = 4;
constexpr int OFF_C = NST * STAGE, OFF_BAR = OFF_C + STG, SMEM = OFF_BAR + 1024;
static_assert(SMEM <= 232448, "ctr4s_ref SMEM");

struct Params { CUtensorMap ma, mb, mp; int MT, NT, tiles, kt; float alpha; };

__global__ void __launch_bounds__(384, 1) contract4sK(const __grid_constant__ Params p) {
  extern __shared__ __align__(1024) uint8_t smem[];
  uint64_t* full = reinterpret_cast<uint64_t*>(smem + OFF_BAR);
  uint64_t* empty = full + NST;
  const int tid = threadIdx.x, wg = __shfl_sync(~0u, tid >> 7, 0), wiw = (tid >> 5) & 3, lane = tid & 31;
  if (tid == 0) {
    pfTmaps(&p.ma, &p.mb, &p.mp);
    for (int i = 0; i < NST; ++i) { barInit(full + i, 1); barInit(empty + i, 2); }
    asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory");
  }
  __syncthreads();
  pdlWait();
  const int per = p.MT * p.NT;
  if (wg == 2) {
    asm volatile("setmaxnreg.dec.sync.aligned.u32 40;\n" ::: "memory");
    if (tid == 256) {
      int slot = 0, lap = 0, cnt = 0;
      for (int t = (int)blockIdx.x; t < p.tiles; t += (int)gridDim.x) {
        const int c = t / per, r = t % per, mt = r / p.NT, nt = r % p.NT;
        for (int kt = 0; kt < p.kt; ++kt) {
          if (cnt >= NST) barWait(empty + slot, (uint32_t)((lap - 1) & 1));
          const uint32_t st = su(smem) + (uint32_t)(slot * STAGE);
          barExpect(full + slot, (uint32_t)STAGE);
          tma3(st, &p.ma, full + slot, kt * 64, mt * BM, c);
          tma3(st + A_T, &p.mb, full + slot, kt * 64, nt * BN, c);
          ++cnt; slot = (slot + 1 == NST) ? 0 : slot + 1; lap += (slot == 0);
        }
      }
    }
    return;
  }
  asm volatile("setmaxnreg.inc.sync.aligned.u32 232;\n" ::: "memory");
  const int w = wg, g = lane >> 2, q = lane & 3;
  const bool lead = (wiw == 0 && lane == 0);
  uint8_t* stg = smem + OFF_C + w * (64 * BN * 2);
  const float al = p.alpha;
  int slot = 0, lap = 0;
  bool stored = false;
  for (int t = (int)blockIdx.x; t < p.tiles; t += (int)gridDim.x) {
    const int c = t / per, r = t % per, mt = r / p.NT, nt = r % p.NT;
    float d[104];
    for (int kt = 0; kt < p.kt; ++kt) {
      barWait(full + slot, (uint32_t)(lap & 1));
      asm volatile("wgmma.fence.sync.aligned;\n" ::: "memory");
      const uint32_t a0 = su(smem) + (uint32_t)(slot * STAGE) + (uint32_t)(w * 64 * 128);
      const uint32_t b0 = su(smem) + (uint32_t)(slot * STAGE + A_T);
      if (kt == 0) {
        mma208_bf16<0>(d, desc128(a0),      desc128(b0));
        mma208_bf16<1>(d, desc128(a0 + 32), desc128(b0 + 32));
        mma208_bf16<1>(d, desc128(a0 + 64), desc128(b0 + 64));
        mma208_bf16<1>(d, desc128(a0 + 96), desc128(b0 + 96));
      } else {
        mma208_bf16<1>(d, desc128(a0),      desc128(b0));
        mma208_bf16<1>(d, desc128(a0 + 32), desc128(b0 + 32));
        mma208_bf16<1>(d, desc128(a0 + 64), desc128(b0 + 64));
        mma208_bf16<1>(d, desc128(a0 + 96), desc128(b0 + 96));
      }
      asm volatile("wgmma.commit_group.sync.aligned;\n" ::: "memory");
      if (kt >= 1) {
        asm volatile("wgmma.wait_group.sync.aligned 1;\n" ::: "memory");
        if (lead) barArrive(empty + (slot == 0 ? NST - 1 : slot - 1));
      }
      slot = (slot + 1 == NST) ? 0 : slot + 1; lap += (slot == 0);
    }
    asm volatile("wgmma.wait_group.sync.aligned 0;\n" ::: "memory");
    if (lead) barArrive(empty + (slot == 0 ? NST - 1 : slot - 1));
#pragma unroll
    for (int i = 0; i < 104; ++i) asm volatile("" : "+f"(d[i]) :: "memory");
    if (stored && lead) asm volatile("cp.async.bulk.wait_group.read 0;\n" ::: "memory");
    asm volatile("barrier.cta.sync %0, 128;\n" :: "r"(1 + w) : "memory");
#pragma unroll
    for (int hr = 0; hr < 2; ++hr) {
      uint32_t* row = reinterpret_cast<uint32_t*>(stg + (16 * wiw + g + 8 * hr) * (BN * 2) + 4 * q);
#pragma unroll
      for (int j = 0; j < 26; ++j) {
        const float v0 = d[4 * j + 2 * hr], v1 = d[4 * j + 2 * hr + 1];
        row[4 * j] = (al == 1.f) ? packB(v0, v1) : packB(al * v0, al * v1);
      }
    }
    asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
    asm volatile("barrier.cta.sync %0, 128;\n" :: "r"(1 + w) : "memory");
    if (lead) {
      tmaStore3(&p.mp, su(stg), nt * BN, mt * BM + 64 * w, c);
      asm volatile("cp.async.bulk.commit_group;\n" ::: "memory");
    }
    stored = true;
  }
  if (lead) asm volatile("cp.async.bulk.wait_group 0;\n" ::: "memory");
}
}  // namespace k_ctr4s_ref

// ============================================================================
// cuBLASLt Plan Builders (Exact C276 Settings!)
// ============================================================================
struct LtPlan {
  cublasLtMatmulDesc_t op = nullptr;
  cublasLtMatrixLayout_t la = nullptr, lb = nullptr, lc = nullptr, ld = nullptr;
  cublasLtMatmulAlgo_t algo{};
  uint32_t pickedTile = 0;
  bool valid = false;
  void destroy() {
    if (op) cublasLtMatmulDescDestroy(op);
    if (la) cublasLtMatrixLayoutDestroy(la);
    if (lb && lb != la) cublasLtMatrixLayoutDestroy(lb);
    if (lc && lc != la) cublasLtMatrixLayoutDestroy(lc);
    if (ld && ld != lc && ld != la) cublasLtMatrixLayoutDestroy(ld);
    op = nullptr; la = lb = lc = ld = nullptr; valid = false;
  }
};

static LtPlan makeLtFp8(cublasLtHandle_t lt, int mm, int np, int C, bool outE4M3, float* dScalePtr, int wantTile) {
  LtPlan pl{};
  CB(cublasLtMatmulDescCreate(&pl.op, CUBLAS_COMPUTE_32F, CUDA_R_32F));
  cublasOperation_t ta = CUBLAS_OP_T, tb = CUBLAS_OP_N;
  CB(cublasLtMatmulDescSetAttribute(pl.op, CUBLASLT_MATMUL_DESC_TRANSA, &ta, sizeof(ta)));
  CB(cublasLtMatmulDescSetAttribute(pl.op, CUBLASLT_MATMUL_DESC_TRANSB, &tb, sizeof(tb)));
  int8_t fa = 1;
  CB(cublasLtMatmulDescSetAttribute(pl.op, CUBLASLT_MATMUL_DESC_FAST_ACCUM, &fa, sizeof(fa)));
  if (outE4M3) {
    CB(cublasLtMatmulDescSetAttribute(pl.op, CUBLASLT_MATMUL_DESC_D_SCALE_POINTER, &dScalePtr, sizeof(dScalePtr)));
  }
  long long cs = (long long)np * np;
  auto mkLay = [&](cudaDataType dt) {
    cublasLtMatrixLayout_t l;
    CB(cublasLtMatrixLayoutCreate(&l, dt, mm, mm, np));
    CB(cublasLtMatrixLayoutSetAttribute(l, CUBLASLT_MATRIX_LAYOUT_BATCH_COUNT, &C, sizeof(C)));
    CB(cublasLtMatrixLayoutSetAttribute(l, CUBLASLT_MATRIX_LAYOUT_STRIDED_BATCH_OFFSET, &cs, sizeof(cs)));
    return l;
  };
  pl.la = mkLay(CUDA_R_8F_E4M3);
  pl.lb = mkLay(CUDA_R_8F_E4M3);
  pl.lc = mkLay(CUDA_R_16BF);
  pl.ld = outE4M3 ? mkLay(CUDA_R_8F_E4M3) : pl.lc;
  cublasLtMatmulPreference_t pref; CB(cublasLtMatmulPreferenceCreate(&pref));
  size_t ws = 0;
  CB(cublasLtMatmulPreferenceSetAttribute(pref, CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, &ws, sizeof(ws)));
  cublasLtMatmulHeuristicResult_t res[16]; int got = 0;
  CB(cublasLtMatmulAlgoGetHeuristic(lt, pl.op, pl.la, pl.lb, pl.lc, pl.ld, pref, 16, res, &got));
  CB(cublasLtMatmulPreferenceDestroy(pref));
  int pick = -1;
  for (int i = 0; i < got; ++i) {
    if (res[i].state != CUBLAS_STATUS_SUCCESS || res[i].workspaceSize != 0) continue;
    uint32_t sk = 1; size_t sz = 0;
    if (cublasLtMatmulAlgoConfigGetAttribute(&res[i].algo, CUBLASLT_ALGO_CONFIG_SPLITK_NUM, &sk, sizeof(sk), &sz) != CUBLAS_STATUS_SUCCESS || sk > 1) continue;
    if (pick < 0) pick = i;
    uint32_t tile = 0;
    if (wantTile && cublasLtMatmulAlgoConfigGetAttribute(&res[i].algo, CUBLASLT_ALGO_CONFIG_TILE_ID, &tile, sizeof(tile), &sz) == CUBLAS_STATUS_SUCCESS && tile == (uint32_t)wantTile) {
      pick = i; break;
    }
  }
  if (pick >= 0) {
    pl.algo = res[pick].algo;
    size_t sz = 0;
    cublasLtMatmulAlgoConfigGetAttribute(&pl.algo, CUBLASLT_ALGO_CONFIG_TILE_ID, &pl.pickedTile, sizeof(pl.pickedTile), &sz);
    pl.valid = true;
  }
  return pl;
}

static LtPlan makeLtBf16(cublasLtHandle_t lt, int mm, int ld, int C, int wantTile) {
  LtPlan pl{};
  CB(cublasLtMatmulDescCreate(&pl.op, CUBLAS_COMPUTE_32F, CUDA_R_32F));
  cublasOperation_t ta = CUBLAS_OP_T, tb = CUBLAS_OP_N;
  CB(cublasLtMatmulDescSetAttribute(pl.op, CUBLASLT_MATMUL_DESC_TRANSA, &ta, sizeof(ta)));
  CB(cublasLtMatmulDescSetAttribute(pl.op, CUBLASLT_MATMUL_DESC_TRANSB, &tb, sizeof(tb)));
  long long cs = (long long)ld * ld;
  CB(cublasLtMatrixLayoutCreate(&pl.la, CUDA_R_16BF, mm, mm, ld));
  CB(cublasLtMatrixLayoutSetAttribute(pl.la, CUBLASLT_MATRIX_LAYOUT_BATCH_COUNT, &C, sizeof(C)));
  CB(cublasLtMatrixLayoutSetAttribute(pl.la, CUBLASLT_MATRIX_LAYOUT_STRIDED_BATCH_OFFSET, &cs, sizeof(cs)));
  pl.lb = pl.lc = pl.ld = pl.la;
  cublasLtMatmulPreference_t pref; CB(cublasLtMatmulPreferenceCreate(&pref));
  size_t ws = 0;
  CB(cublasLtMatmulPreferenceSetAttribute(pref, CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, &ws, sizeof(ws)));
  cublasLtMatmulHeuristicResult_t res[16]; int got = 0;
  CB(cublasLtMatmulAlgoGetHeuristic(lt, pl.op, pl.la, pl.lb, pl.lc, pl.ld, pref, 16, res, &got));
  CB(cublasLtMatmulPreferenceDestroy(pref));
  int pick = -1;
  for (int i = 0; i < got; ++i) {
    if (res[i].state != CUBLAS_STATUS_SUCCESS || res[i].workspaceSize != 0) continue;
    uint32_t sk = 1; size_t sz = 0;
    if (cublasLtMatmulAlgoConfigGetAttribute(&res[i].algo, CUBLASLT_ALGO_CONFIG_SPLITK_NUM, &sk, sizeof(sk), &sz) != CUBLAS_STATUS_SUCCESS || sk > 1) continue;
    if (pick < 0) pick = i;
    uint32_t tile = 0;
    if (wantTile && cublasLtMatmulAlgoConfigGetAttribute(&res[i].algo, CUBLASLT_ALGO_CONFIG_TILE_ID, &tile, sizeof(tile), &sz) == CUBLAS_STATUS_SUCCESS && tile == (uint32_t)wantTile) {
      pick = i; break;
    }
  }
  if (pick >= 0) {
    pl.algo = res[pick].algo;
    size_t sz = 0;
    cublasLtMatmulAlgoConfigGetAttribute(&pl.algo, CUBLASLT_ALGO_CONFIG_TILE_ID, &pl.pickedTile, sizeof(pl.pickedTile), &sz);
    pl.valid = true;
  }
  return pl;
}

// Graph timing helper: captures `perGraph` launches cycling across `nSlots` cold buffers, times `iters` graph launches
template <class Fn>
static double timeGraphUs(cudaStream_t stream, int perGraph, int iters, Fn launchSlot) {
  // Warmup 1 call eagerly before capture
  launchSlot(0);
  CK(cudaStreamSynchronize(stream));
  cudaGraph_t graph = nullptr;
  cudaGraphExec_t exec = nullptr;
  CK(cudaStreamBeginCapture(stream, cudaStreamCaptureModeGlobal));
  for (int i = 0; i < perGraph; ++i) launchSlot(i);
  CK(cudaStreamEndCapture(stream, &graph));
  CK(cudaGraphInstantiate(&exec, graph, 0));
  // 2 warm graph replays
  for (int w = 0; w < 2; ++w) CK(cudaGraphLaunch(exec, stream));
  CK(cudaStreamSynchronize(stream));
  cudaEvent_t e0, e1;
  CK(cudaEventCreate(&e0)); CK(cudaEventCreate(&e1));
  std::vector<double> samples;
  samples.reserve(iters);
  for (int it = 0; it < iters; ++it) {
    CK(cudaEventRecord(e0, stream));
    CK(cudaGraphLaunch(exec, stream));
    CK(cudaEventRecord(e1, stream));
    CK(cudaEventSynchronize(e1));
    float ms = 0.f;
    CK(cudaEventElapsedTime(&ms, e0, e1));
    samples.push_back((double)ms * 1000.0 / (double)perGraph);
  }
  CK(cudaEventDestroy(e0)); CK(cudaEventDestroy(e1));
  CK(cudaGraphExecDestroy(exec)); CK(cudaGraphDestroy(graph));
  std::sort(samples.begin(), samples.end());
  return samples[samples.size() / 2];  // median us/call
}

// ============================================================================
// Suite 1: 8a2 L=600 (m=608, ld=640, C=128, e4m3 -> e4m3 & bf16)
// ============================================================================
static void runSuite8a2(cublasLtHandle_t lt, cudaStream_t stream, int sms) {
  const int L = 600, mm = 608, ld = 640, C = 128;
  const size_t cs = (size_t)ld * ld;
  const size_t planeBytes = (size_t)C * cs;
  const int SLOTS = 2;  // 2 x 140 MB >> 50 MB L2 -> 100% HBM3 cold!
  const float alpha = 1.0f, beta = 0.0f, dScaleHost = 0.5f;

  printf("\n================ SUITE 1: 8a2 L=600 (m=%d, ld=%d, C=%d, 2-slot cold) ================\n", mm, ld, C);

  // Host init with realistic small values (pad rows/cols >= L zeroed, just like tin90)
  std::vector<uint8_t> hA(planeBytes, 0), hB(planeBytes, 0);
  std::mt19937 rng(12345);
  std::uniform_real_distribution<float> dist(-0.35f, 0.35f);
  for (int c = 0; c < C; ++c) {
    for (int r = 0; r < L; ++r) {
      for (int k = 0; k < L; ++k) {
        __nv_fp8_e4m3 va(dist(rng)), vb(dist(rng));
        hA[(size_t)c * cs + (size_t)r * ld + k] = *reinterpret_cast<uint8_t*>(&va);
        hB[(size_t)c * cs + (size_t)r * ld + k] = *reinterpret_cast<uint8_t*>(&vb);
      }
    }
  }

  uint8_t *dA[SLOTS], *dB[SLOTS], *dP8Ref, *dP8Cand[SLOTS];
  __nv_bfloat16 *dP16Ref, *dP16Cand[SLOTS];
  float* dScale = nullptr;
  CK(cudaMalloc(&dScale, sizeof(float)));
  CK(cudaMemcpy(dScale, &dScaleHost, sizeof(float), cudaMemcpyHostToDevice));
  for (int s = 0; s < SLOTS; ++s) {
    CK(cudaMalloc(&dA[s], planeBytes));
    CK(cudaMalloc(&dB[s], planeBytes));
    CK(cudaMalloc(&dP8Cand[s], planeBytes));
    CK(cudaMalloc(&dP16Cand[s], planeBytes * 2));
    CK(cudaMemcpy(dA[s], hA.data(), planeBytes, cudaMemcpyHostToDevice));
    CK(cudaMemcpy(dB[s], hB.data(), planeBytes, cudaMemcpyHostToDevice));
  }
  CK(cudaMalloc(&dP8Ref, planeBytes));
  CK(cudaMalloc(&dP16Ref, planeBytes * 2));

  // Build CPU FP32 spot-check ground truth over 512 coordinates across all 128 channels
  struct Spot { int c, r, s; float ref; };
  std::vector<Spot> spots;
  for (int i = 0; i < 512; ++i) {
    int c = i % C;
    int r = (i * 73) % L;
    int s = (i * 197 + 11) % L;
    double acc = 0.0;
    for (int k = 0; k < L; ++k) {
      __nv_fp8_e4m3 fa = *reinterpret_cast<const __nv_fp8_e4m3*>(&hA[(size_t)c * cs + (size_t)r * ld + k]);
      __nv_fp8_e4m3 fb = *reinterpret_cast<const __nv_fp8_e4m3*>(&hB[(size_t)c * cs + (size_t)s * ld + k]);
      acc += (double)(float)fa * (double)(float)fb;
    }
    spots.push_back({c, r, s, (float)(alpha * acc)});
  }

  for (int outMode = 0; outMode < 2; ++outMode) {
    const bool outE4M3 = (outMode == 0);
    const int r10Calls = outE4M3 ? 1040 : 144;
    const char* tag = outE4M3 ? "OUT_E4M3" : "OUT_BF16";
    LtPlan pl = makeLtFp8(lt, mm, ld, C, outE4M3, dScale, 30);
    if (!pl.valid) { fprintf(stderr, "LtPlan FP8 %s failed\n", tag); exit(1); }

    // Run ref on slot 0
    void* pRef = outE4M3 ? (void*)dP8Ref : (void*)dP16Ref;
    CK(cudaMemset(pRef, 0, outE4M3 ? planeBytes : planeBytes * 2));
    CB(cublasLtMatmul(lt, pl.op, &alpha, dB[0], pl.la, dA[0], pl.lb, &beta,
                      outE4M3 ? nullptr : pRef, pl.lc, pRef, pl.ld, &pl.algo, nullptr, 0, stream));
    CK(cudaStreamSynchronize(stream));

    std::vector<uint8_t> hRef8;
    std::vector<uint16_t> hRef16;
    if (outE4M3) { hRef8.resize(planeBytes); CK(cudaMemcpy(hRef8.data(), dP8Ref, planeBytes, cudaMemcpyDeviceToHost)); }
    else         { hRef16.resize(planeBytes); CK(cudaMemcpy(hRef16.data(), dP16Ref, planeBytes * 2, cudaMemcpyDeviceToHost)); }

    // Prepare TMA params for pers208 & 2ctaB (pdc = ceil16(L) = 608 avoids mid-sector TMA store clipping, matching tc8_90.cuh:623)
    const int pdc = std::min(ld, (L + 15) / 16 * 16);
    const std::array<uint64_t, 3> dimsAB = {(uint64_t)L, (uint64_t)L, (uint64_t)C};
    const std::array<uint64_t, 2> strAB  = {(uint64_t)ld, (uint64_t)cs};
    const std::array<uint64_t, 3> dimsP  = {(uint64_t)pdc, (uint64_t)L, (uint64_t)C};
    const std::array<uint64_t, 2> strP   = {(uint64_t)ld * (outE4M3 ? 1 : 2), (uint64_t)cs * (outE4M3 ? 1 : 2)};
    const auto dtP = outE4M3 ? CU_TENSOR_MAP_DATA_TYPE_UINT8 : CU_TENSOR_MAP_DATA_TYPE_BFLOAT16;

    k_tc8_pers::Params pPers[SLOTS];
    k_tc8_2cta::Params p2cta[SLOTS];
    for (int s = 0; s < SLOTS; ++s) {
      void* pOut = outE4M3 ? (void*)dP8Cand[s] : (void*)dP16Cand[s];
      auto& q = pPers[s];
      q.ma128 = makeMap3(CU_TENSOR_MAP_DATA_TYPE_UINT8, dA[s], dimsAB, strAB, {128, 128, 1}, CU_TENSOR_MAP_SWIZZLE_128B);
      q.ma64  = makeMap3(CU_TENSOR_MAP_DATA_TYPE_UINT8, dA[s], dimsAB, strAB, {64,  128, 1}, CU_TENSOR_MAP_SWIZZLE_64B);
      q.ma32  = makeMap3(CU_TENSOR_MAP_DATA_TYPE_UINT8, dA[s], dimsAB, strAB, {32,  128, 1}, CU_TENSOR_MAP_SWIZZLE_32B);
      q.mb128 = makeMap3(CU_TENSOR_MAP_DATA_TYPE_UINT8, dB[s], dimsAB, strAB, {128, 208, 1}, CU_TENSOR_MAP_SWIZZLE_128B);
      q.mb64  = makeMap3(CU_TENSOR_MAP_DATA_TYPE_UINT8, dB[s], dimsAB, strAB, {64,  208, 1}, CU_TENSOR_MAP_SWIZZLE_64B);
      q.mb32  = makeMap3(CU_TENSOR_MAP_DATA_TYPE_UINT8, dB[s], dimsAB, strAB, {32,  208, 1}, CU_TENSOR_MAP_SWIZZLE_32B);
      q.mp    = makeMap3(dtP, pOut, dimsP, strP, {208u, outE4M3 ? 64u : 32u, 1u}, CU_TENSOR_MAP_SWIZZLE_NONE);
      q.dScale = dScale; q.L = L; q.MT = (L + 127) / 128; q.NT = (L + 207) / 208; q.tiles = C * q.MT * q.NT; q.alpha = alpha;

      auto& q2 = p2cta[s];
      q2.ma128   = makeMap3(CU_TENSOR_MAP_DATA_TYPE_UINT8, dA[s], dimsAB, strAB, {128, 64, 1},  CU_TENSOR_MAP_SWIZZLE_128B);
      q2.ma64    = makeMap3(CU_TENSOR_MAP_DATA_TYPE_UINT8, dA[s], dimsAB, strAB, {64,  64, 1},  CU_TENSOR_MAP_SWIZZLE_64B);
      q2.ma32    = makeMap3(CU_TENSOR_MAP_DATA_TYPE_UINT8, dA[s], dimsAB, strAB, {32,  64, 1},  CU_TENSOR_MAP_SWIZZLE_32B);
      q2.mb128_0 = makeMap3(CU_TENSOR_MAP_DATA_TYPE_UINT8, dB[s], dimsAB, strAB, {128, 160, 1}, CU_TENSOR_MAP_SWIZZLE_128B);
      q2.mb128_1 = makeMap3(CU_TENSOR_MAP_DATA_TYPE_UINT8, dB[s], dimsAB, strAB, {128, 144, 1}, CU_TENSOR_MAP_SWIZZLE_128B);
      q2.mb64_0  = makeMap3(CU_TENSOR_MAP_DATA_TYPE_UINT8, dB[s], dimsAB, strAB, {64,  160, 1}, CU_TENSOR_MAP_SWIZZLE_64B);
      q2.mb64_1  = makeMap3(CU_TENSOR_MAP_DATA_TYPE_UINT8, dB[s], dimsAB, strAB, {64,  144, 1}, CU_TENSOR_MAP_SWIZZLE_64B);
      q2.mb32_0  = makeMap3(CU_TENSOR_MAP_DATA_TYPE_UINT8, dB[s], dimsAB, strAB, {32,  160, 1}, CU_TENSOR_MAP_SWIZZLE_32B);
      q2.mb32_1  = makeMap3(CU_TENSOR_MAP_DATA_TYPE_UINT8, dB[s], dimsAB, strAB, {32,  144, 1}, CU_TENSOR_MAP_SWIZZLE_32B);
      q2.mp0     = makeMap3(dtP, pOut, dimsP, strP, {160u, outE4M3 ? 64u : 32u, 1u}, CU_TENSOR_MAP_SWIZZLE_NONE);
      q2.mp1     = makeMap3(dtP, pOut, dimsP, strP, {144u, outE4M3 ? 64u : 32u, 1u}, CU_TENSOR_MAP_SWIZZLE_NONE);
      q2.dScale = dScale; q2.L = L; q2.R = (L + 63) / 64; q2.alpha = alpha;
    }

    auto verifyCand = [&](const char* cname) {
      if (outE4M3) {
        std::vector<uint8_t> hC(planeBytes);
        CK(cudaMemcpy(hC.data(), dP8Cand[0], planeBytes, cudaMemcpyDeviceToHost));
        double maxVsCpu = 0.0, maxVsLt = 0.0;
        size_t diffLt = 0, totalLive = (size_t)C * L * L;
        for (int c = 0; c < C; ++c)
          for (int r = 0; r < L; ++r)
            for (int s = 0; s < L; ++s) {
              size_t idx = (size_t)c * cs + (size_t)r * ld + s;
              if (hC[idx] != hRef8[idx]) {
                ++diffLt;
                float fc = (float)(*reinterpret_cast<const __nv_fp8_e4m3*>(&hC[idx]));
                float fr = (float)(*reinterpret_cast<const __nv_fp8_e4m3*>(&hRef8[idx]));
                maxVsLt = std::max(maxVsLt, (double)fabsf(fc - fr));
              }
            }
        for (const auto& sp : spots) {
          size_t idx = (size_t)sp.c * cs + (size_t)sp.r * ld + sp.s;
          float fc = (float)(*reinterpret_cast<const __nv_fp8_e4m3*>(&hC[idx]));
          __nv_fp8_e4m3 expQ(sp.ref * dScaleHost);
          maxVsCpu = std::max(maxVsCpu, (double)fabsf(fc - (float)expQ));
        }
        printf("  [VERIFY %s %s] vs_CPU_e4m3_max=%.5f, vs_cuBLASLt_FA_max=%.5f (diff=%zu/%zu)\n",
               tag, cname, maxVsCpu, maxVsLt, diffLt, totalLive);
        if (maxVsCpu > 0.25 || maxVsLt > 0.5) { fprintf(stderr, "VERIFY FAILED!\n"); exit(2); }
      } else {
        std::vector<uint16_t> hC(planeBytes);
        CK(cudaMemcpy(hC.data(), dP16Cand[0], planeBytes * 2, cudaMemcpyDeviceToHost));
        double maxVsCpu = 0.0, maxVsLt = 0.0;
        for (int c = 0; c < C; ++c)
          for (int r = 0; r < L; ++r)
            for (int s = 0; s < L; ++s) {
              size_t idx = (size_t)c * cs + (size_t)r * ld + s;
              if (hC[idx] != hRef16[idx]) {
                float fc = __bfloat162float(*reinterpret_cast<const __nv_bfloat16*>(&hC[idx]));
                float fr = __bfloat162float(*reinterpret_cast<const __nv_bfloat16*>(&hRef16[idx]));
                maxVsLt = std::max(maxVsLt, (double)fabsf(fc - fr));
              }
            }
        for (const auto& sp : spots) {
          size_t idx = (size_t)sp.c * cs + (size_t)sp.r * ld + sp.s;
          float fc = __bfloat162float(*reinterpret_cast<const __nv_bfloat16*>(&hC[idx]));
          maxVsCpu = std::max(maxVsCpu, (double)fabsf(fc - sp.ref));
        }
        printf("  [VERIFY %s %s] vs_CPU_f32_max=%.5f, vs_cuBLASLt_FA_max=%.5f\n",
               tag, cname, maxVsCpu, maxVsLt);
        if (maxVsCpu > 0.15) { fprintf(stderr, "VERIFY FAILED!\n"); exit(2); }
      }
    };

    // Verify all 3 candidates on slot 0
    void* pCand0 = outE4M3 ? (void*)dP8Cand[0] : (void*)dP16Cand[0];
    if (outE4M3) {
      setMaxSmem(k_tc8_pers::tc8_pers200K<true, 0>, k_tc8_pers::SMEM, "tc8_pers200<e8,0>");
      setMaxSmem(k_tc8_pers::tc8_pers200K<true, 1>, k_tc8_pers::SMEM, "tc8_pers200<e8,1>");
      setMaxSmem(k_tc8_2cta::tc8_608_2ctaBK<true>,  k_tc8_2cta::SMEM, "tc8_2ctaB<e8>");

      CK(cudaMemset(pCand0, 0, planeBytes));
      pdlLaunch(k_tc8_pers::tc8_pers200K<true, 0>, dim3(sms), dim3(384), k_tc8_pers::SMEM, pPers[0], stream);
      CK(cudaStreamSynchronize(stream)); verifyCand("pers200_ord0");

      CK(cudaMemset(pCand0, 0, planeBytes));
      pdlLaunch(k_tc8_pers::tc8_pers200K<true, 1>, dim3(sms), dim3(384), k_tc8_pers::SMEM, pPers[0], stream);
      CK(cudaStreamSynchronize(stream)); verifyCand("pers200_ord1");

      CK(cudaMemset(pCand0, 0, planeBytes));
      pdlLaunch(k_tc8_2cta::tc8_608_2ctaBK<true>, dim3(2 * C), dim3(384), k_tc8_2cta::SMEM, p2cta[0], stream);
      CK(cudaStreamSynchronize(stream)); verifyCand("2ctaB_304");
    } else {
      setMaxSmem(k_tc8_pers::tc8_pers200K<false, 0>, k_tc8_pers::SMEM, "tc8_pers200<bf16,0>");
      setMaxSmem(k_tc8_pers::tc8_pers200K<false, 1>, k_tc8_pers::SMEM, "tc8_pers200<bf16,1>");
      setMaxSmem(k_tc8_2cta::tc8_608_2ctaBK<false>,  k_tc8_2cta::SMEM, "tc8_2ctaB<bf16>");

      CK(cudaMemset(pCand0, 0, planeBytes * 2));
      pdlLaunch(k_tc8_pers::tc8_pers200K<false, 0>, dim3(sms), dim3(384), k_tc8_pers::SMEM, pPers[0], stream);
      CK(cudaStreamSynchronize(stream)); verifyCand("pers200_ord0");

      CK(cudaMemset(pCand0, 0, planeBytes * 2));
      pdlLaunch(k_tc8_pers::tc8_pers200K<false, 1>, dim3(sms), dim3(384), k_tc8_pers::SMEM, pPers[0], stream);
      CK(cudaStreamSynchronize(stream)); verifyCand("pers200_ord1");

      CK(cudaMemset(pCand0, 0, planeBytes * 2));
      pdlLaunch(k_tc8_2cta::tc8_608_2ctaBK<false>, dim3(2 * C), dim3(384), k_tc8_2cta::SMEM, p2cta[0], stream);
      CK(cudaStreamSynchronize(stream)); verifyCand("2ctaB_304");
    }

    // ABBA interleaved cold-buffer CUDA-graph timing
    const int PER_G = 16, ITERS = 15;
    auto runRef = [&]() {
      return timeGraphUs(stream, PER_G, ITERS, [&](int i) {
        int s = i & 1;
        void* pOut = outE4M3 ? (void*)dP8Cand[s] : (void*)dP16Cand[s];
        CB(cublasLtMatmul(lt, pl.op, &alpha, dB[s], pl.la, dA[s], pl.lb, &beta,
                          outE4M3 ? nullptr : pOut, pl.lc, pOut, pl.ld, &pl.algo, nullptr, 0, stream));
      });
    };
    auto runP0 = [&]() {
      return timeGraphUs(stream, PER_G, ITERS, [&](int i) {
        int s = i & 1;
        if (outE4M3) pdlLaunch(k_tc8_pers::tc8_pers200K<true, 0>,  dim3(sms), dim3(384), k_tc8_pers::SMEM, pPers[s], stream);
        else         pdlLaunch(k_tc8_pers::tc8_pers200K<false, 0>, dim3(sms), dim3(384), k_tc8_pers::SMEM, pPers[s], stream);
      });
    };
    auto runP1 = [&]() {
      return timeGraphUs(stream, PER_G, ITERS, [&](int i) {
        int s = i & 1;
        if (outE4M3) pdlLaunch(k_tc8_pers::tc8_pers200K<true, 1>,  dim3(sms), dim3(384), k_tc8_pers::SMEM, pPers[s], stream);
        else         pdlLaunch(k_tc8_pers::tc8_pers200K<false, 1>, dim3(sms), dim3(384), k_tc8_pers::SMEM, pPers[s], stream);
      });
    };
    auto run2B = [&]() {
      return timeGraphUs(stream, PER_G, ITERS, [&](int i) {
        int s = i & 1;
        if (outE4M3) pdlLaunch(k_tc8_2cta::tc8_608_2ctaBK<true>,  dim3(2 * C), dim3(384), k_tc8_2cta::SMEM, p2cta[s], stream);
        else         pdlLaunch(k_tc8_2cta::tc8_608_2ctaBK<false>, dim3(2 * C), dim3(384), k_tc8_2cta::SMEM, p2cta[s], stream);
      });
    };

    double r1 = runRef(), tP0 = runP0(), tP1 = runP1(), t2B = run2B(), r2 = runRef();
    double tRef = 0.5 * (r1 + r2);
    double gflops = 128.0 * 2.0 * L * L * L * 1e-9;
    double bytesMB = (outE4M3 ? 3.0 : 4.0) * 128.0 * L * L * 1e-6;
    auto report = [&](const char* name, double us) {
      double ms = us * r10Calls * 1e-3;
      double dms = (us - tRef) * r10Calls * 1e-3;
      double pct = (tRef - us) / tRef * 100.0;
      printf("  [%s %-14s] %6.2f us/call | R10(%4d): %6.2f ms (delta %+6.2f ms, %+5.2f%%) | %6.1f TF/s | %4.2f TB/s\n",
             tag, name, us, r10Calls, ms, dms, pct, gflops / (us * 1e-3), bytesMB / us);
    };
    printf("  --- %s (cuBLASLt tile=%u, R10 calls=%d, min bytes=%.1f MB) ---\n", tag, pl.pickedTile, r10Calls, bytesMB);
    report("cuBLASLt_ref", tRef);
    report("pers208_ord0", tP0);
    report("pers208_ord1", tP1);
    report("2ctaB_160_144", t2B);
    pl.destroy();
  }

  for (int s = 0; s < SLOTS; ++s) {
    CK(cudaFree(dA[s])); CK(cudaFree(dB[s])); CK(cudaFree(dP8Cand[s])); CK(cudaFree(dP16Cand[s]));
  }
  CK(cudaFree(dP8Ref)); CK(cudaFree(dP16Ref)); CK(cudaFree(dScale));
}

// ============================================================================
// Suite 2 & 3: 16a2 BF16 across L = 400, 600 (ld=608 & 640), 800, 1000, 1200
// ============================================================================
static void runSuite16a2One(cublasLtHandle_t lt, cudaStream_t stream, int sms,
                            int L, int mm, int ld, int wantTile, bool test5cta, bool useCtr4sRef) {
  const int C = 128, r10Calls = 1228;
  const size_t cs = (size_t)ld * ld;
  const size_t elems = (size_t)C * cs;
  const size_t bytes = elems * 2;
  const int SLOTS = (bytes < (size_t)400 * 1024 * 1024) ? 2 : 1;
  const float alpha = 1.0f, beta = 0.0f;

  printf("\n================ 16a2 BF16 L=%d (m=%d, ld=%d, C=%d, slots=%d) ================\n", L, mm, ld, C, SLOTS);

  // Fill host A, B (BF16, rows/cols >= L zeroed)
  std::vector<__nv_bfloat16> hA(elems, __float2bfloat16(0.f)), hB(elems, __float2bfloat16(0.f));
  std::mt19937 rng(42 + L);
  std::uniform_real_distribution<float> dist(-0.25f, 0.25f);
  for (int c = 0; c < C; ++c) {
    for (int r = 0; r < L; ++r) {
      for (int k = 0; k < L; ++k) {
        hA[(size_t)c * cs + (size_t)r * ld + k] = __float2bfloat16(dist(rng));
        hB[(size_t)c * cs + (size_t)r * ld + k] = __float2bfloat16(dist(rng));
      }
    }
  }

  __nv_bfloat16 *dA[2] = {}, *dB[2] = {}, *dP[2] = {}, *dRef = nullptr;
  for (int s = 0; s < SLOTS; ++s) {
    CK(cudaMalloc(&dA[s], bytes)); CK(cudaMalloc(&dB[s], bytes)); CK(cudaMalloc(&dP[s], bytes));
    CK(cudaMemcpy(dA[s], hA.data(), bytes, cudaMemcpyHostToDevice));
    CK(cudaMemcpy(dB[s], hB.data(), bytes, cudaMemcpyHostToDevice));
  }
  CK(cudaMalloc(&dRef, bytes));
  CK(cudaMemset(dRef, 0, bytes));

  // Build reference (ctr4s at L=400, exact C276 cuBLASLt elsewhere)
  LtPlan pl{};
  k_ctr4s_ref::Params p4s[2];
  if (useCtr4sRef) {
    setMaxSmem(k_ctr4s_ref::contract4sK, k_ctr4s_ref::SMEM, "ctr4s_ref");
    for (int s = 0; s < SLOTS; ++s) {
      const std::array<uint64_t, 3> dims = {(uint64_t)L, (uint64_t)L, (uint64_t)C};
      const std::array<uint64_t, 2> str  = {(uint64_t)ld * 2, (uint64_t)cs * 2};
      p4s[s].ma = makeMap3(CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, dA[s], dims, str, {64, 128, 1}, CU_TENSOR_MAP_SWIZZLE_128B);
      p4s[s].mb = makeMap3(CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, dB[s], dims, str, {64, 208, 1}, CU_TENSOR_MAP_SWIZZLE_128B);
      p4s[s].mp = makeMap3(CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, dP[s], dims, str, {208, 64, 1}, CU_TENSOR_MAP_SWIZZLE_NONE);
      p4s[s].MT = (L + 127) / 128; p4s[s].NT = (L + 207) / 208; p4s[s].tiles = C * p4s[s].MT * p4s[s].NT;
      p4s[s].kt = (L + 63) / 64; p4s[s].alpha = alpha;
    }
    auto pRef0 = p4s[0];
    pRef0.mp = makeMap3(CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, dRef, {(uint64_t)L, (uint64_t)L, (uint64_t)C},
                        {(uint64_t)ld * 2, (uint64_t)cs * 2}, {208, 64, 1}, CU_TENSOR_MAP_SWIZZLE_NONE);
    pdlLaunch(k_ctr4s_ref::contract4sK, dim3(sms), dim3(384), k_ctr4s_ref::SMEM, pRef0, stream);
    CK(cudaStreamSynchronize(stream));
  } else {
    pl = makeLtBf16(lt, mm, ld, C, wantTile);
    if (!pl.valid) { fprintf(stderr, "LtPlan BF16 L=%d failed\n", L); exit(1); }
    CB(cublasLtMatmul(lt, pl.op, &alpha, dB[0], pl.la, dA[0], pl.lb, &beta, dRef, pl.lc, dRef, pl.ld, &pl.algo, nullptr, 0, stream));
    CK(cudaStreamSynchronize(stream));
  }

  std::vector<uint16_t> hRef(elems);
  CK(cudaMemcpy(hRef.data(), dRef, bytes, cudaMemcpyDeviceToHost));

  // Build pers200 params
  const int nk64 = L / 64, rem = L % 64;
  const int tailKind = (rem == 0) ? 0 : (rem <= 16 ? 1 : (rem <= 32 ? 2 : 3));
  k_ctr16_pers::Params pP1[2], pP2[2];
  for (int s = 0; s < SLOTS; ++s) {
    const std::array<uint64_t, 3> dims = {(uint64_t)L, (uint64_t)L, (uint64_t)C};
    const std::array<uint64_t, 2> str  = {(uint64_t)ld * 2, (uint64_t)cs * 2};
    auto fill = [&](k_ctr16_pers::Params& q, uint32_t boxRows) {
      q.ma64 = makeMap3(CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, dA[s], dims, str, {64, 128, 1}, CU_TENSOR_MAP_SWIZZLE_128B);
      q.ma32 = makeMap3(CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, dA[s], dims, str, {32, 128, 1}, CU_TENSOR_MAP_SWIZZLE_64B);
      q.ma16 = makeMap3(CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, dA[s], dims, str, {16, 128, 1}, CU_TENSOR_MAP_SWIZZLE_32B);
      q.mb64 = makeMap3(CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, dB[s], dims, str, {64, 200, 1}, CU_TENSOR_MAP_SWIZZLE_128B);
      q.mb32 = makeMap3(CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, dB[s], dims, str, {32, 200, 1}, CU_TENSOR_MAP_SWIZZLE_64B);
      q.mb16 = makeMap3(CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, dB[s], dims, str, {16, 200, 1}, CU_TENSOR_MAP_SWIZZLE_32B);
      q.mp   = makeMap3(CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, dP[s], dims, str, {200, boxRows, 1}, CU_TENSOR_MAP_SWIZZLE_NONE);
      q.L = L; q.MT = (L + 127) / 128; q.NT = (L + 199) / 200; q.tiles = C * q.MT * q.NT;
      q.nk64 = nk64; q.tailKind = tailKind; q.alpha = alpha;
    };
    fill(pP1[s], 64);
    fill(pP2[s], 32);
  }

  k_ctr16_5cta::Params p5c[2];
  if (test5cta) {
    for (int s = 0; s < SLOTS; ++s) {
      const std::array<uint64_t, 3> dims = {(uint64_t)L, (uint64_t)L, (uint64_t)C};
      const std::array<uint64_t, 2> str  = {(uint64_t)ld * 2, (uint64_t)cs * 2};
      p5c[s].ma64 = makeMap3(CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, dA[s], dims, str, {64, 128, 1}, CU_TENSOR_MAP_SWIZZLE_128B);
      p5c[s].ma32 = makeMap3(CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, dA[s], dims, str, {32, 128, 1}, CU_TENSOR_MAP_SWIZZLE_64B);
      p5c[s].mb64 = makeMap3(CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, dB[s], dims, str, {64, 120, 1}, CU_TENSOR_MAP_SWIZZLE_128B);
      p5c[s].mb32 = makeMap3(CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, dB[s], dims, str, {32, 120, 1}, CU_TENSOR_MAP_SWIZZLE_64B);
      p5c[s].mp   = makeMap3(CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, dP[s], dims, str, {120, 32, 1}, CU_TENSOR_MAP_SWIZZLE_NONE);
      p5c[s].L = L; p5c[s].R = (L + 127) / 128; p5c[s].alpha = alpha;
    }
  }

  auto verifyBf16 = [&](const char* cname) {
    std::vector<uint16_t> hC(elems);
    CK(cudaMemcpy(hC.data(), dP[0], bytes, cudaMemcpyDeviceToHost));
    size_t bitDiff = 0, totalLive = (size_t)C * L * L;
    double maxDiff = 0.0;
    for (int c = 0; c < C; ++c)
      for (int r = 0; r < L; ++r)
        for (int s = 0; s < L; ++s) {
          size_t idx = (size_t)c * cs + (size_t)r * ld + s;
          if (hC[idx] != hRef[idx]) {
            ++bitDiff;
            float fc = __bfloat162float(*reinterpret_cast<const __nv_bfloat16*>(&hC[idx]));
            float fr = __bfloat162float(*reinterpret_cast<const __nv_bfloat16*>(&hRef[idx]));
            maxDiff = std::max(maxDiff, (double)fabsf(fc - fr));
          }
        }
    printf("  [VERIFY BF16 L=%d %-16s] bit_diff=%zu / %zu, max_abs=%.6f\n", L, cname, bitDiff, totalLive, maxDiff);
    if (bitDiff != 0 && maxDiff > 0.05) { fprintf(stderr, "VERIFY BF16 FAILED!\n"); exit(2); }
  };

  setMaxSmem(k_ctr16_pers::ctr16_pers200K<true, 0>,  k_ctr16_pers::SMEM<true>,  "ctr16_p1_o0");
  setMaxSmem(k_ctr16_pers::ctr16_pers200K<true, 1>,  k_ctr16_pers::SMEM<true>,  "ctr16_p1_o1");
  setMaxSmem(k_ctr16_pers::ctr16_pers200K<false, 0>, k_ctr16_pers::SMEM<false>, "ctr16_p2_o0");
  if (test5cta) setMaxSmem(k_ctr16_5cta::ctr16_600_5ctaBK, k_ctr16_5cta::SMEM, "ctr16_5ctaB");

  CK(cudaMemset(dP[0], 0, bytes));
  pdlLaunch(k_ctr16_pers::ctr16_pers200K<true, 0>, dim3(sms), dim3(384), k_ctr16_pers::SMEM<true>, pP1[0], stream);
  CK(cudaStreamSynchronize(stream)); verifyBf16("pers200_1p_o0");

  CK(cudaMemset(dP[0], 0, bytes));
  pdlLaunch(k_ctr16_pers::ctr16_pers200K<true, 1>, dim3(sms), dim3(384), k_ctr16_pers::SMEM<true>, pP1[0], stream);
  CK(cudaStreamSynchronize(stream)); verifyBf16("pers200_1p_o1");

  CK(cudaMemset(dP[0], 0, bytes));
  pdlLaunch(k_ctr16_pers::ctr16_pers200K<false, 0>, dim3(sms), dim3(384), k_ctr16_pers::SMEM<false>, pP2[0], stream);
  CK(cudaStreamSynchronize(stream)); verifyBf16("pers200_2p_o0");

  if (test5cta) {
    CK(cudaMemset(dP[0], 0, bytes));
    pdlLaunch(k_ctr16_5cta::ctr16_600_5ctaBK, dim3(5 * C), dim3(384), k_ctr16_5cta::SMEM, p5c[0], stream);
    CK(cudaStreamSynchronize(stream)); verifyBf16("5ctaB_120");
  }

  const int PER_G = (L <= 600) ? 12 : 6;
  const int ITERS = (L <= 600) ? 15 : 10;
  auto runRef = [&]() {
    return timeGraphUs(stream, PER_G, ITERS, [&](int i) {
      int s = (SLOTS > 1) ? (i & 1) : 0;
      if (useCtr4sRef) {
        pdlLaunch(k_ctr4s_ref::contract4sK, dim3(sms), dim3(384), k_ctr4s_ref::SMEM, p4s[s], stream);
      } else {
        CB(cublasLtMatmul(lt, pl.op, &alpha, dB[s], pl.la, dA[s], pl.lb, &beta, dP[s], pl.lc, dP[s], pl.ld, &pl.algo, nullptr, 0, stream));
      }
    });
  };
  auto runP1O0 = [&]() {
    return timeGraphUs(stream, PER_G, ITERS, [&](int i) {
      int s = (SLOTS > 1) ? (i & 1) : 0;
      pdlLaunch(k_ctr16_pers::ctr16_pers200K<true, 0>, dim3(sms), dim3(384), k_ctr16_pers::SMEM<true>, pP1[s], stream);
    });
  };
  auto runP1O1 = [&]() {
    return timeGraphUs(stream, PER_G, ITERS, [&](int i) {
      int s = (SLOTS > 1) ? (i & 1) : 0;
      pdlLaunch(k_ctr16_pers::ctr16_pers200K<true, 1>, dim3(sms), dim3(384), k_ctr16_pers::SMEM<true>, pP1[s], stream);
    });
  };
  auto runP2O0 = [&]() {
    return timeGraphUs(stream, PER_G, ITERS, [&](int i) {
      int s = (SLOTS > 1) ? (i & 1) : 0;
      pdlLaunch(k_ctr16_pers::ctr16_pers200K<false, 0>, dim3(sms), dim3(384), k_ctr16_pers::SMEM<false>, pP2[s], stream);
    });
  };
  auto run5c = [&]() {
    return timeGraphUs(stream, PER_G, ITERS, [&](int i) {
      int s = (SLOTS > 1) ? (i & 1) : 0;
      pdlLaunch(k_ctr16_5cta::ctr16_600_5ctaBK, dim3(5 * C), dim3(384), k_ctr16_5cta::SMEM, p5c[s], stream);
    });
  };

  double r1 = runRef(), t10 = runP1O0(), t11 = runP1O1(), t20 = runP2O0();
  double t5c = test5cta ? run5c() : 0.0;
  double r2 = runRef();
  double tRef = 0.5 * (r1 + r2);
  double gflops = 128.0 * 2.0 * L * L * L * 1e-9;
  double bytesMB = 3.0 * 128.0 * L * L * 2.0 * 1e-6;
  auto report = [&](const char* name, double us) {
    double ms = us * r10Calls * 1e-3;
    double dms = (us - tRef) * r10Calls * 1e-3;
    double pct = (tRef - us) / tRef * 100.0;
    printf("  [L=%4d ld=%4d %-14s] %7.2f us/call | R10(1228): %7.2f ms (delta %+7.2f ms, %+5.2f%%) | %6.1f TF/s | %4.2f TB/s\n",
           L, ld, name, us, ms, dms, pct, gflops / (us * 1e-3), bytesMB / us);
  };
  printf("  --- Ref=%s (tile=%u), min HBM=%.1f MB, compute=%.1f GFLOP ---\n",
         useCtr4sRef ? "ctr4s_ref" : "cuBLASLt", pl.pickedTile, bytesMB, gflops);
  report(useCtr4sRef ? "ctr4s_ref" : "cuBLASLt_ref", tRef);
  report("pers200_1p_o0", t10);
  report("pers200_1p_o1", t11);
  report("pers200_2p_o0", t20);
  if (test5cta) report("5ctaB_120", t5c);

  pl.destroy();
  for (int s = 0; s < SLOTS; ++s) { CK(cudaFree(dA[s])); CK(cudaFree(dB[s])); CK(cudaFree(dP[s])); }
  CK(cudaFree(dRef));
}

int main() {
  int dev = 0, sms = 0;
  CK(cudaGetDevice(&dev));
  cudaDeviceProp prop{};
  CK(cudaGetDeviceProperties(&prop, dev));
  sms = prop.multiProcessorCount;
  printf("GPU: %s (SM %d.%d, %d SMs, L2=%.1f MB)\n", prop.name, prop.major, prop.minor, sms, prop.l2CacheSize / (1024.0 * 1024.0));

  cublasLtHandle_t lt;
  CB(cublasLtCreate(&lt));
  cudaStream_t stream;
  CK(cudaStreamCreate(&stream));

  // Suite 1: 8a2 L=600 (OUT_E4M3 + OUT_BF16)
  runSuite8a2(lt, stream, sms);

  // Suite 2: 16a2 L=600 (stock ld=608 AND 128B-aligned ld=640)
  runSuite16a2One(lt, stream, sms, 600, 608, 608, 30, true,  false);
  runSuite16a2One(lt, stream, sms, 600, 608, 640, 30, false, false);

  // Suite 3: 16a2 L=400, 800, 1000, 1200 (exact C276 strides & tiles)
  runSuite16a2One(lt, stream, sms,  400,  400,  400,   0, false, true);
  runSuite16a2One(lt, stream, sms,  800,  800,  832,  29, false, false);
  runSuite16a2One(lt, stream, sms, 1000, 1008, 1024, 184, false, false);
  runSuite16a2One(lt, stream, sms, 1200, 1200, 1216, 201, false, false);

  CK(cudaStreamDestroy(stream));
  CB(cublasLtDestroy(lt));
  printf("\nALL VERIFICATIONS PASSED!\n");
  return 0;
}
