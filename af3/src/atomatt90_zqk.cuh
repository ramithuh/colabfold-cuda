// atomatt90_zqk.cuh - Hopper (sm_90a) early Zero-QK and static-bias 32x32 quarter-sparse atom attention.
// For diffusion atom blocks (32 queries x 128 keys, 4 heads, S=5, L >= 350 tokens under --approx):
//   - buildAtomZqkMetaK: precomputes per-(subset, headPair) 4-bit static quarter bitmask (deltaB = 3.0) and
//     a separate MMA-packed P_atom_static = softmax(B_atom) buffer once per fold before step 0.
//   - atomAttWin6ZeroQkQS90K (steps 0..99): sample-shared P_atom_static @ V[S=5] with double-buffered 4 KiB
//     32-key TMA quarters, zero Q/K loads, paired with 512 -> 256 (Gate + V) atomfq90 projections.
//   - atomAttWin6LateQS90K (steps 100..199): full QK^T + softmax + PV skipping inactive 32-key quarters.
// Opt-out: --define=LF_ATOM_ZQK90=0 compiles this path out completely.
#pragma once

#ifndef LF_ATOM_ZQK90
#define LF_ATOM_ZQK90 1
#endif

#if LF_ATOM_ZQK90

#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cstdint>
#include <cstring>
#include <string>

#ifndef LF_TLS
#define LF_TLS
#endif

namespace atomatt90 {
namespace zqk {

constexpr float DELTA_B = 3.0f;  // Natural-log static pair-bias threshold for 32-key quarter skipping.
constexpr int MIN_STEPS = 100;   // Minimum step count to enable proportional early Zero-QK (first steps / 2 steps).
constexpr int MIN_TOKENS = 350;  // Minimum token length L so 2 * subsets saturates all 132 Hopper SMs.

// Per-thread phase flag driven by sampler.cuh (true for diffusion steps 0..(steps/2)-1, false thereafter).
inline LF_TLS bool ACTIVE = false;

struct ActiveGuard {
  ~ActiveGuard() { ACTIVE = false; }
};

#if defined(LF_ATOM90_TU)

#if defined(__CUDA_ARCH_FEAT_SM90_ALL)
#define LF_ATOMZQK90_SM90 1
#else
#define LF_ATOMZQK90_SM90 0
#endif

constexpr float LOG2E_F = 1.44269504088896340736f;

struct ZqkParams {
  CUtensorMap mKvQ;      // [256][live rows][ns] FP16, box {64, 32, 1} SW128 (4 KiB per 32-key quarter).
  const half* qg;        // [ns * subsets * 32][256] (cols 0..127 = Q, cols 128..255 = Gate).
  const float* qBias;    // [128] or nullptr.
  const half* plH;       // MMA-packed pairLogitsH (late full-QK) or precomputed P_atom_static (early Zero-QK).
  const uint8_t* qMask;  // [subsets * 2] 4-bit active-quarter bitmask per (ss, headPair).
  half* out;             // [ns * subsets * 32][128].
  unsigned* ovf;
  int subsets, ns, kBase, kLo, kHi;
  float scale, outScale;
};

#if LF_ATOMZQK90_SM90
static __device__ __forceinline__ uint32_t su(const void* p) { return (uint32_t)__cvta_generic_to_shared(p); }
static __device__ __forceinline__ uint32_t pack2(float a, float b) {
  uint32_t r;
  asm("cvt.rn.f16x2.f32 %0, %1, %2;\n" : "=r"(r) : "f"(b), "f"(a));
  return r;
}
static __device__ __forceinline__ __half2 toH2(uint32_t u) { __half2 r; memcpy(&r, &u, 4); return r; }
static __device__ __forceinline__ uint32_t asU32(__half2 v) { uint32_t r; memcpy(&r, &v, 4); return r; }
static __device__ __forceinline__ uint32_t sg2(uint32_t u) {
  uint32_t a, t, r;
  asm("mul.rn.f16x2 %0, %1, %2;\n" : "=r"(a) : "r"(u), "r"(0x38003800u));
  asm("tanh.approx.f16x2 %0, %1;\n" : "=r"(t) : "r"(a));
  asm("fma.rn.f16x2 %0, %1, %2, %2;\n" : "=r"(r) : "r"(t), "r"(0x38003800u));
  return r;
}
static __device__ __forceinline__ void barInit(uint64_t* b, uint32_t c) {
  asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;\n" :: "r"(su(b)), "r"(c) : "memory");
}
static __device__ __forceinline__ void barExpect(uint64_t* b, uint32_t bytes) {
  asm volatile("{\n .reg .b64 st;\n mbarrier.arrive.expect_tx.shared::cta.b64 st, [%0], %1;\n}\n"
               :: "r"(su(b)), "r"(bytes) : "memory");
}
static __device__ __forceinline__ void barWait(uint64_t* b, uint32_t phase) {
  uint32_t ok = 0;
  while (!ok) {
    asm volatile("{\n .reg .pred p;\n mbarrier.try_wait.parity.shared::cta.b64 p, [%1], %2;\n selp.u32 %0, 1, 0, p;\n}\n"
                 : "=r"(ok) : "r"(su(b)), "r"(phase) : "memory");
  }
}
static __device__ __forceinline__ void tma3(uint32_t dst, const CUtensorMap* m, uint64_t* bar, int c0, int c1, int c2) {
  asm volatile("cp.async.bulk.tensor.3d.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1, {%3, %4, %5}], [%2];\n"
               :: "r"(dst), "l"(m), "r"(su(bar)), "r"(c0), "r"(c1), "r"(c2) : "memory");
}
static __device__ __forceinline__ uint64_t desc128(uint32_t a) {
  return (uint64_t)((a >> 4) & 0x3fffu) | ((uint64_t)1 << 16) | ((uint64_t)(1024 >> 4) << 32) | ((uint64_t)1 << 62);
}
static __device__ __forceinline__ void mma_qk_rs_m64n32k16_h16(
    uint32_t* d, uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint64_t db) {
  asm volatile(
    "wgmma.mma_async.sync.aligned.m64n32k16.f16.f16.f16 "
    "{%0,%1,%2,%3,%4,%5,%6,%7}, {%8,%9,%10,%11}, %12, 1, 1, 1, 0;\n"
    : "+r"(d[0]),"+r"(d[1]),"+r"(d[2]),"+r"(d[3]),"+r"(d[4]),"+r"(d[5]),"+r"(d[6]),"+r"(d[7])
    : "r"(a0),"r"(a1),"r"(a2),"r"(a3), "l"(db));
}
static __device__ __forceinline__ void mma_pv_m64n64k16_h16_acc(
    uint32_t (&d)[16], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint64_t db) {
  asm volatile(
    "wgmma.mma_async.sync.aligned.m64n64k16.f16.f16.f16 "
    "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15}, {%16,%17,%18,%19}, %20, 1, 1, 1, 1;\n"
    : "+r"(d[0]),"+r"(d[1]),"+r"(d[2]),"+r"(d[3]),"+r"(d[4]),"+r"(d[5]),"+r"(d[6]),"+r"(d[7]),
      "+r"(d[8]),"+r"(d[9]),"+r"(d[10]),"+r"(d[11]),"+r"(d[12]),"+r"(d[13]),"+r"(d[14]),"+r"(d[15])
    : "r"(a0),"r"(a1),"r"(a2),"r"(a3), "l"(db));
}
#endif  // LF_ATOMZQK90_SM90

// Per-fold precompute (once per diffusion atom block before step 0, GPU-only):
// computes 4-bit active-quarter mask qMaskOut[subsets*2] and MMA-packed P_atom_static.
__global__ void __launch_bounds__(128, 4)
buildAtomZqkMetaK(const float* __restrict__ pl, const float* __restrict__ qMask,
                  const float* __restrict__ kMask, uint8_t* __restrict__ qMaskOut,
                  uint2* __restrict__ pStaticOut, int subsets, bool keyMasked, float deltaB) {
#if LF_ATOMZQK90_SM90
  __shared__ half sP[2][32][128];
  __shared__ uint32_t sPairMask;

  const int hPair = (int)blockIdx.x;
  const int ss = (int)blockIdx.y;
  const int hBase = hPair * 2;
  const int tid = (int)threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;

  if (tid == 0) sPairMask = 0u;
  __syncthreads();

  const float* kmSub = kMask + (size_t)ss * 128;
  float km4[4];
#pragma unroll
  for (int q = 0; q < 4; ++q) km4[q] = __ldg(kmSub + q * 32 + lane);

  auto mb = [&](float qm, float km) __attribute__((always_inline)) {
    return keyMasked ? -1e9f * (1.f - km) : 1e9f * (qm - 1.f) * (km - 1.f);
  };

  // Pass 1: union active 32-key quarters across both heads (hBase, hBase+1).
  uint32_t localAct = 0u;
  for (int dh = 0; dh < 2; ++dh) {
    const int h = hBase + dh;
    for (int r = warp; r < 32; r += 4) {
      const float qm = __ldg(qMask + (size_t)ss * 32 + r);
      const float* rowPtr = pl + (((size_t)ss * 4 + h) * 32 + r) * 128;
      float v[4];
      float tmx = -1e30f;
#pragma unroll
      for (int q = 0; q < 4; ++q) {
        v[q] = __ldg(rowPtr + q * 32 + lane) + mb(qm, km4[q]);
        tmx = fmaxf(tmx, v[q]);
      }
#pragma unroll
      for (int o = 16; o > 0; o >>= 1) tmx = fmaxf(tmx, __shfl_xor_sync(~0u, tmx, o));
      if (qm != 0.f) {
#pragma unroll
        for (int q = 0; q < 4; ++q) {
          float qmx = v[q];
#pragma unroll
          for (int o = 16; o > 0; o >>= 1) qmx = fmaxf(qmx, __shfl_xor_sync(~0u, qmx, o));
          if (qmx - tmx >= -deltaB) localAct |= (1u << q);
        }
      }
    }
  }
  if (lane == 0 && localAct) atomicOr(&sPairMask, localAct);
  __syncthreads();

  uint8_t qmPair = (uint8_t)(sPairMask & 0xFu);
  if (qmPair == 0u) qmPair = 0xFu;
  if (tid == 0) qMaskOut[ss * 2 + hPair] = qmPair;

  // Pass 2: exact active-quarter softmax(B_atom) into sP[2][32][128].
  for (int dh = 0; dh < 2; ++dh) {
    const int h = hBase + dh;
    for (int r = warp; r < 32; r += 4) {
      const float qm = __ldg(qMask + (size_t)ss * 32 + r);
      const float* rowPtr = pl + (((size_t)ss * 4 + h) * 32 + r) * 128;
      float v[4];
      float rmx = -1e30f;
#pragma unroll
      for (int q = 0; q < 4; ++q) {
        if ((qmPair >> q) & 1u) {
          v[q] = __ldg(rowPtr + q * 32 + lane) + mb(qm, km4[q]);
          rmx = fmaxf(rmx, v[q]);
        } else {
          v[q] = -1e30f;
        }
      }
#pragma unroll
      for (int o = 16; o > 0; o >>= 1) rmx = fmaxf(rmx, __shfl_xor_sync(~0u, rmx, o));
      float e[4];
      float sum = 0.f;
#pragma unroll
      for (int q = 0; q < 4; ++q) {
        e[q] = ((qmPair >> q) & 1u) ? __expf(v[q] - rmx) : 0.f;
        sum += e[q];
      }
#pragma unroll
      for (int o = 16; o > 0; o >>= 1) sum += __shfl_xor_sync(~0u, sum, o);
      const float invZ = (sum > 1e-30f) ? (1.f / sum) : 0.f;
#pragma unroll
      for (int q = 0; q < 4; ++q) sP[dh][r][q * 32 + lane] = __float2half_rn(e[q] * invZ);
    }
  }
  __syncthreads();

  // Pass 3: pack sP into MMA uint2 layout matching atomAttWin6ZeroQkQS90K.
  const int pwarp = warp & 1;
  const int ntBase = (warp >> 1) * 8;
  const int g = lane >> 2, tig = lane & 3;
  const int r0 = pwarp * 16 + g, r1 = r0 + 8;
  for (int dh = 0; dh < 2; ++dh) {
    const int h = hBase + dh;
    const size_t baseOut = (((size_t)ss * 4 + h) * 32 + pwarp * 16) * 32 + lane;
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      const int nt = ntBase + i;
      const int nkey = nt * 8 + tig * 2;
      __half2 h0 = __halves2half2(sP[dh][r0][nkey], sP[dh][r0][nkey + 1]);
      __half2 h1 = __halves2half2(sP[dh][r1][nkey], sP[dh][r1][nkey + 1]);
      uint32_t u0, u1;
      memcpy(&u0, &h0, 4);
      memcpy(&u1, &h1, 4);
      pStaticOut[baseOut + (size_t)nt * 32] = make_uint2(u0, u1);
    }
  }
#else
  (void)pl; (void)qMask; (void)kMask; (void)qMaskOut; (void)pStaticOut;
  (void)subsets; (void)keyMasked; (void)deltaB;
#endif
}

// Early steps 0..99: sample-shared P_atom_static @ V[S=5] with double-buffered 4 KiB 32-key TMA quarters.
// SMEM = 2 x 16 KiB sV + 4 KiB sOut + 64 B barriers = 36,928 B (6 CTAs/SM, 0 spills).
constexpr int ATOM_ZQK_SMEM = 32768 + 4096 + 64;

__global__ void __launch_bounds__(128, 6)
atomAttWin6ZeroQkQS90K(const __grid_constant__ ZqkParams p) {
#if LF_ATOMZQK90_SM90
  extern __shared__ __align__(1024) uint8_t smem[];
  const int tid = threadIdx.x, wiw = tid >> 5, lane = tid & 31, g = lane >> 2, tig = lane & 3;
  const int hPair = (int)blockIdx.x;
  const int ss = p.subsets - 1 - (int)blockIdx.y;
  const int hBase = hPair * 2, h = hBase + (wiw >> 1);
  const bool topH = (wiw < 2);

  uint8_t* sV0  = smem;
  uint8_t* sV1  = smem + 16384;
  uint8_t* sOut = smem + 32768 + wiw * 1024;
  uint64_t* bV  = reinterpret_cast<uint64_t*>(smem + 32768 + 4096);

  const uint8_t qm = __ldg(p.qMask + ss * 2 + hPair) & 0xFu;
  const uint8_t qmSafe = qm ? qm : 0xFu;
  const int nAct = __popc((unsigned)qmSafe);
  const int ks = min(max(ss * 32 + p.kBase, p.kLo), p.kHi);

  if (tid == 0) {
    barInit(bV + 0, 1);
    barInit(bV + 1, 1);
    asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory");
  }

  // Hoist fold-constant P_atom_static loads before PDL_WAIT() to overlap upstream QKV drain.
  const uint2* pl2 = reinterpret_cast<const uint2*>(p.plH) + (((size_t)ss * 4 + h) * 32 + (wiw & 1) * 16) * 32 + lane;
  uint32_t P[32];
#pragma unroll
  for (int q = 0; q < 4; ++q) {
    if ((qmSafe >> q) & 1u) {
#pragma unroll
      for (int k = 0; k < 4; ++k) {
        const int nt = q * 4 + k;
        const uint2 u = __ldg(pl2 + nt * 32);
        P[2 * nt + 0] = u.x;
        P[2 * nt + 1] = u.y;
      }
    }
  }
  __syncthreads();
  PDL_WAIT();
  PDL_TRIGGER();

  auto issueSampleV = [&](int s, int slot) __attribute__((always_inline)) {
    if (tid == 0) {
      uint8_t* dstBase = slot ? sV1 : sV0;
      barExpect(bV + slot, (uint32_t)(nAct * 4096));
#pragma unroll
      for (int q = 0; q < 4; ++q) {
        if ((qmSafe >> q) & 1u) {
          tma3(su(dstBase + q * 4096), &p.mKvQ, bV + slot, 128 + hBase * 32, ks + q * 32, s);
        }
      }
    }
  };

  issueSampleV(0, 0);

  const uint32_t smSt = su(sOut + (lane & 7) * 64 + ((lane >> 3) ^ ((lane >> 1) & 3)) * 16);
  const uint8_t* rp = sOut + g * 64 + (tig ^ ((g >> 1) & 3)) * 16;
  const uint32_t outScH2 = pack2(p.outScale, p.outScale);

#pragma unroll 1
  for (int s = 0; s < p.ns; ++s) {
    const int curSlot = s & 1;
    const uint32_t curPhase = (uint32_t)((s >> 1) & 1);
    barWait(bV + curSlot, curPhase);

    if (s + 1 < p.ns) issueSampleV(s + 1, curSlot ^ 1);

    const uint64_t dvBase = desc128(su(curSlot ? sV1 : sV0));
    uint32_t o[16];
#pragma unroll
    for (int i = 0; i < 16; ++i) o[i] = 0u;
#pragma unroll
    for (int q = 0; q < 4; ++q) {
      if ((qmSafe >> q) & 1u) {
        const uint64_t dvQ = dvBase + (uint64_t)q * 256ull;
#pragma unroll
        for (int i = 0; i < 8; ++i) asm volatile("" : "+r"(P[8 * q + i]));
#pragma unroll
        for (int i = 0; i < 16; ++i) asm volatile("" : "+r"(o[i]));
        asm volatile("wgmma.fence.sync.aligned;\n" ::: "memory");
        mma_pv_m64n64k16_h16_acc(o, P[8 * q + 0], P[8 * q + 1], P[8 * q + 2], P[8 * q + 3], dvQ);
        mma_pv_m64n64k16_h16_acc(o, P[8 * q + 4], P[8 * q + 5], P[8 * q + 6], P[8 * q + 7], dvQ + 128ull);
      }
    }
    asm volatile("wgmma.commit_group.sync.aligned;\n" ::: "memory");

    const uint32_t i0 = (uint32_t)(s * p.subsets + ss) * 32u + (uint32_t)((wiw & 1) * 16 + g);
    const half* grow = p.qg + (size_t)i0 * 256 + 128 + h * 32 + tig * 2;
    uint32_t ga[4], gb[4];
#pragma unroll
    for (int et = 0; et < 4; ++et) {
      ga[et] = __ldg(reinterpret_cast<const uint32_t*>(grow + et * 8));
      gb[et] = __ldg(reinterpret_cast<const uint32_t*>(grow + 8 * 256 + et * 8));
    }

    asm volatile("wgmma.wait_group.sync.aligned 0;\n" ::: "memory");
#pragma unroll
    for (int i = 0; i < 16; ++i) asm volatile("" : "+r"(o[i]));

    if (s + 2 < p.ns) __syncthreads();

    bool bad = false;
    uint32_t lo[4], hi[4];
#pragma unroll
    for (int et = 0; et < 4; ++et) {
      const uint32_t ux = topH ? o[2 * et] : o[8 + 2 * et];
      const uint32_t uy = topH ? o[2 * et + 1] : o[8 + 2 * et + 1];
      bad = bad || (ux & 0x7c00u) == 0x7c00u || (ux & 0x7c000000u) == 0x7c000000u ||
                   (uy & 0x7c00u) == 0x7c00u || (uy & 0x7c000000u) == 0x7c000000u;
      uint32_t ox, oy;
      asm("mul.rn.f16x2 %0, %1, %2;\n" : "=r"(ox) : "r"(ux), "r"(outScH2));
      asm("mul.rn.f16x2 %0, %1, %2;\n" : "=r"(oy) : "r"(uy), "r"(outScH2));
      asm("mul.rn.f16x2 %0, %1, %2;\n" : "=r"(lo[et]) : "r"(ox), "r"(sg2(ga[et])));
      asm("mul.rn.f16x2 %0, %1, %2;\n" : "=r"(hi[et]) : "r"(oy), "r"(sg2(gb[et])));
    }
    if (bad && p.ovf) atomicExch(p.ovf, 1u);

    asm volatile("stmatrix.sync.aligned.m8n8.x4.shared.b16 [%0], {%1,%2,%3,%4};" :: "r"(smSt),       "r"(lo[0]), "r"(lo[1]), "r"(lo[2]), "r"(lo[3]) : "memory");
    asm volatile("stmatrix.sync.aligned.m8n8.x4.shared.b16 [%0], {%1,%2,%3,%4};" :: "r"(smSt + 512), "r"(hi[0]), "r"(hi[1]), "r"(hi[2]), "r"(hi[3]) : "memory");
    __syncwarp();
    *reinterpret_cast<uint4*>(p.out + (size_t)i0 * 128 + h * 32 + tig * 8)       = *reinterpret_cast<const uint4*>(rp);
    *reinterpret_cast<uint4*>(p.out + (size_t)(i0 + 8u) * 128 + h * 32 + tig * 8) = *reinterpret_cast<const uint4*>(rp + 512);
  }
#else
  (void)p;
#endif
}

// Late steps 100..199: full QK^T + softmax + PV skipping inactive 32-key quarters (6 CTAs/SM, 0 spills).
constexpr int ATOM_LATEQS_SMEM = 32768 + 64;

__global__ void __launch_bounds__(128, 6)
atomAttWin6LateQS90K(const __grid_constant__ ZqkParams p) {
#if LF_ATOMZQK90_SM90
  extern __shared__ __align__(1024) uint8_t smem[];
  const int tid = threadIdx.x, wiw = tid >> 5, lane = tid & 31, g = lane >> 2, tig = lane & 3;
  const int sample = (int)blockIdx.y;
  const int ss = p.subsets - 1 - (int)blockIdx.z;
  const int hPair = (int)blockIdx.x;
  const int hBase = hPair * 2, h = hBase + (wiw >> 1);
  const uint32_t i0 = (uint32_t)(sample * p.subsets + ss) * 32u + (uint32_t)((wiw & 1) * 16 + g);
  const bool topH = (wiw < 2);

  uint8_t *sK = smem, *sV = sK + 16384;
  uint64_t *bK = reinterpret_cast<uint64_t*>(smem + 32768), *bV = bK + 1;

  const uint8_t qm = __ldg(p.qMask + ss * 2 + hPair) & 0xFu;
  const uint8_t qmSafe = qm ? qm : 0xFu;
  const int nAct = __popc((unsigned)qmSafe);

  if (tid == 0) {
    barInit(bK, 1);
    barInit(bV, 1);
    asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory");
  }
  const uint2* pl2 = reinterpret_cast<const uint2*>(p.plH) + (((size_t)ss * 4 + h) * 32 + (wiw & 1) * 16) * 32 + lane;
  uint32_t d[32];
#pragma unroll
  for (int q = 0; q < 4; ++q) {
    if ((qmSafe >> q) & 1u) {
#pragma unroll
      for (int k = 0; k < 4; ++k) {
        const int nt = q * 4 + k;
        const uint2 u = __ldg(pl2 + nt * 32);
        d[2 * nt] = u.x;
        d[2 * nt + 1] = u.y;
      }
    }
  }
  float2 qbb[4];
#pragma unroll
  for (int j = 0; j < 4; ++j) {
    qbb[j] = p.qBias ? __ldg(reinterpret_cast<const float2*>(p.qBias + h * 32 + tig * 2 + j * 8)) : make_float2(0.f, 0.f);
  }
  __syncthreads();
  PDL_WAIT();
  PDL_TRIGGER();

  if (tid == 0) {
    const int ks = min(max(ss * 32 + p.kBase, p.kLo), p.kHi);
    barExpect(bK, (uint32_t)(nAct * 4096));
    barExpect(bV, (uint32_t)(nAct * 4096));
#pragma unroll
    for (int q = 0; q < 4; ++q) {
      if ((qmSafe >> q) & 1u) {
        tma3(su(sK + q * 4096), &p.mKvQ, bK, hBase * 32,       ks + q * 32, sample);
        tma3(su(sV + q * 4096), &p.mKvQ, bV, 128 + hBase * 32, ks + q * 32, sample);
      }
    }
  }

  const half* qrow = p.qg + (size_t)i0 * 256 + h * 32 + tig * 2;
  const float qs = p.scale * LOG2E_F;
  uint32_t a[4][4];
#pragma unroll
  for (int k2 = 0; k2 < 2; ++k2) {
#pragma unroll
    for (int j = 0; j < 2; ++j) {
      const float2 qb = qbb[k2 * 2 + j];
      const float2 fa = __half22float2(__ldg(reinterpret_cast<const __half2*>(qrow + k2 * 16 + j * 8)));
      const float2 fb = __half22float2(__ldg(reinterpret_cast<const __half2*>(qrow + 8 * 256 + k2 * 16 + j * 8)));
      const uint32_t x = pack2((fa.x + qb.x) * qs, (fa.y + qb.y) * qs);
      const uint32_t y = pack2((fb.x + qb.x) * qs, (fb.y + qb.y) * qs);
      a[k2][j * 2]     = topH ? x : 0u; a[k2][j * 2 + 1]     = topH ? y : 0u;
      a[k2 + 2][j * 2] = topH ? 0u : x; a[k2 + 2][j * 2 + 1] = topH ? 0u : y;
    }
  }

  barWait(bK, 0);
  const uint64_t dkBase = desc128(su(sK));
  asm volatile("wgmma.fence.sync.aligned;\n" ::: "memory");
#pragma unroll
  for (int q = 0; q < 4; ++q) {
    if ((qmSafe >> q) & 1u) {
      const uint64_t dkQ = dkBase + (uint64_t)q * 256ull;
#pragma unroll
      for (int k = 0; k < 4; ++k) {
        mma_qk_rs_m64n32k16_h16(d + 8 * q, a[k][0], a[k][1], a[k][2], a[k][3], dkQ + 2ull * (unsigned)k);
      }
    }
  }
  asm volatile("wgmma.commit_group.sync.aligned;\n" ::: "memory");
  if (topH && tig == 0) {
    asm volatile("prefetch.global.L1 [%0];\n prefetch.global.L1 [%1];\n" :: "l"(qrow + 128), "l"(qrow + 8 * 256 + 128));
  }
  asm volatile("wgmma.wait_group.sync.aligned 0;\n" ::: "memory");

  __half2 x0 = __float2half2_rn(-65504.f), x1 = x0;
#pragma unroll
  for (int q = 0; q < 4; ++q) {
    if ((qmSafe >> q) & 1u) {
#pragma unroll
      for (int k = 0; k < 4; ++k) {
        const int nt = q * 4 + k;
        x0 = __hmax2_nan(x0, toH2(d[2 * nt]));
        x1 = __hmax2_nan(x1, toH2(d[2 * nt + 1]));
      }
    }
  }
  __half2 both = __hmax2_nan(__lows2half2(x0, x1), __highs2half2(x0, x1));
  both = __hmax2_nan(both, __shfl_xor_sync(~0u, both, 1));
  both = __hmax2_nan(both, __shfl_xor_sync(~0u, both, 2));
  bool bad = ((asU32(both) & 0x7c00u) == 0x7c00u) || ((asU32(both) & 0x7c000000u) == 0x7c000000u);
  const __half2 m0 = __low2half2(both), m1 = __high2half2(both);

  float l0 = 0.f, l1 = 0.f;
#pragma unroll
  for (int q = 0; q < 4; ++q) {
    if ((qmSafe >> q) & 1u) {
#pragma unroll
      for (int t = 2 * q; t < 2 * q + 2; ++t) {
#pragma unroll
        for (int i = 0; i < 4; ++i) {
          uint32_t r;
          asm("ex2.approx.f16x2 %0, %1;\n" : "=r"(r) : "r"(asU32(__hsub2(toH2(d[4 * t + i]), (i & 1) ? m1 : m0))));
          d[4 * t + i] = r;
        }
        const float2 f0 = __half22float2(__hadd2(toH2(d[4 * t]),     toH2(d[4 * t + 2])));
        const float2 f1 = __half22float2(__hadd2(toH2(d[4 * t + 1]), toH2(d[4 * t + 3])));
        l0 += f0.x + f0.y;
        l1 += f1.x + f1.y;
      }
    }
  }

  barWait(bV, 0);
  const uint64_t dvBase = desc128(su(sV));
  uint32_t o[16];
#pragma unroll
  for (int i = 0; i < 16; ++i) o[i] = 0u;
#pragma unroll
  for (int q = 0; q < 4; ++q) {
    if ((qmSafe >> q) & 1u) {
      const uint64_t dvQ = dvBase + (uint64_t)q * 256ull;
#pragma unroll
      for (int i = 0; i < 8; ++i) asm volatile("" : "+r"(d[8 * q + i]));
#pragma unroll
      for (int i = 0; i < 16; ++i) asm volatile("" : "+r"(o[i]));
      asm volatile("wgmma.fence.sync.aligned;\n" ::: "memory");
      mma_pv_m64n64k16_h16_acc(o, d[8 * q + 0], d[8 * q + 1], d[8 * q + 2], d[8 * q + 3], dvQ);
      mma_pv_m64n64k16_h16_acc(o, d[8 * q + 4], d[8 * q + 5], d[8 * q + 6], d[8 * q + 7], dvQ + 128ull);
    }
  }
  asm volatile("wgmma.commit_group.sync.aligned;\n" ::: "memory");

  uint32_t ga[4], gb[4];
#pragma unroll
  for (int et = 0; et < 4; ++et) {
    ga[et] = __ldg(reinterpret_cast<const uint32_t*>(qrow + 128 + et * 8));
    gb[et] = __ldg(reinterpret_cast<const uint32_t*>(qrow + 8 * 256 + 128 + et * 8));
  }
  l0 += __shfl_xor_sync(~0u, l0, 1); l0 += __shfl_xor_sync(~0u, l0, 2);
  l1 += __shfl_xor_sync(~0u, l1, 1); l1 += __shfl_xor_sync(~0u, l1, 2);
  const float inv0 = fdividef(p.outScale, l0), inv1 = fdividef(p.outScale, l1);
  asm volatile("wgmma.wait_group.sync.aligned 0;\n" ::: "memory");
#pragma unroll
  for (int i = 0; i < 16; ++i) asm volatile("" : "+r"(o[i]));

  uint32_t lo[4], hi[4];
#pragma unroll
  for (int et = 0; et < 4; ++et) {
    const uint32_t ux = topH ? o[2 * et] : o[8 + 2 * et];
    const uint32_t uy = topH ? o[2 * et + 1] : o[8 + 2 * et + 1];
    bad = bad || (ux & 0x7c00u) == 0x7c00u || (ux & 0x7c000000u) == 0x7c000000u ||
                 (uy & 0x7c00u) == 0x7c00u || (uy & 0x7c000000u) == 0x7c000000u;
    const float2 fx = __half22float2(toH2(ux)), fy = __half22float2(toH2(uy));
    asm("mul.rn.f16x2 %0, %1, %2;\n" : "=r"(lo[et]) : "r"(pack2(fx.x * inv0, fx.y * inv0)), "r"(sg2(ga[et])));
    asm("mul.rn.f16x2 %0, %1, %2;\n" : "=r"(hi[et]) : "r"(pack2(fy.x * inv1, fy.y * inv1)), "r"(sg2(gb[et])));
  }
  if (bad && p.ovf) atomicExch(p.ovf, 1u);
  uint8_t* sOut = sK + wiw * 1024;
  const uint32_t sm = su(sOut + (lane & 7) * 64 + ((lane >> 3) ^ ((lane >> 1) & 3)) * 16);
  asm volatile("stmatrix.sync.aligned.m8n8.x4.shared.b16 [%0], {%1,%2,%3,%4};" :: "r"(sm),       "r"(lo[0]), "r"(lo[1]), "r"(lo[2]), "r"(lo[3]) : "memory");
  asm volatile("stmatrix.sync.aligned.m8n8.x4.shared.b16 [%0], {%1,%2,%3,%4};" :: "r"(sm + 512), "r"(hi[0]), "r"(hi[1]), "r"(hi[2]), "r"(hi[3]) : "memory");
  __syncwarp();
  const uint8_t* rp = sOut + g * 64 + (tig ^ ((g >> 1) & 3)) * 16;
  *reinterpret_cast<uint4*>(p.out + (size_t)i0 * 128 + h * 32 + tig * 8)       = *reinterpret_cast<const uint4*>(rp);
  *reinterpret_cast<uint4*>(p.out + (size_t)(i0 + 8u) * 128 + h * 32 + tig * 8) = *reinterpret_cast<const uint4*>(rp + 512);
#else
  (void)p;
#endif
}

#endif  // LF_ATOM90_TU

// Separate translation unit entry points implemented in af3/src/atom90_tu.cu.
void tu_launchAtomBuildMeta(const float* pl, const float* qMask, const float* kMask,
                            uint8_t* qMaskOut, half* pStaticOut, int subsets,
                            bool keyMasked, float deltaB, cudaStream_t stream);

void tu_launchAtomWin6Zqk(const half* qg, const float* qBias, const half* kvAtomAll, size_t q1,
                          const half* plOrPStatic, const uint8_t* atomQMask, half* out,
                          int subsets, int ns, float scale, float outScale,
                          int kBase, int kLo, int kHi, int wRows, unsigned* ovf,
                          cudaStream_t stream, bool usePdl, bool useZqk);

}  // namespace zqk
}  // namespace atomatt90

#endif  // LF_ATOM_ZQK90
