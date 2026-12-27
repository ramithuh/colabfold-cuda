// atomfq90.cuh - the diffusion's three-block atom stacks (encoder, decoder) on Hopper under --approx, five samples, where 64-row
// tiles are what atomffn90ln.cuh would take: the atom rows stay on the card's shared memory from one block's feed-forward
// into the next block's projections.
//   atomQkvSt90LnK / Ln2K     the start (encoder: qStart + positions; decoder: the tokens' projection + the skip) and block 0's Q/gate/K/V
//   atomFfnQkv90LnK / Ln2K    block b's Transition2, residual, AdaLN, SwiGLU and epilogue, then block b + 1's Q/gate/K/V on the same rows
//   atomFfn90LnK / Ln2K       the last block's, which writes the rows
// The Ln forms are one block an SM (one wave of tiles); the Ln2 forms two, taken when the tiles are more than one wave. The state
// between blocks is bf16, the conditioning f16 scales and bf16 shifts interleaved [q1][32] uint4; every product sums in f32.
// Ported from opus-55-opt-h100 (5d1834fc, 28dfdfa2, 5635fa68; #774's rendezvous is Zhen Cao's, after Stanislav Moroz's audit).
#pragma once
#include <map>

namespace affn90 { namespace fq {
struct QkvLnParams {
  CUtensorMap tm_w;                 // [128 k][128 n][4] f16 (0=W_q, 1=W_g, 2=W_k, 3=W_v)
  float* act;                       // [A][128] f32 (updated in place when prevY != nullptr)
  const half* prevY;                // [A][128] f16 (nullable)
  const float* prevGate;            // [q1][128] f32 (nullable)
  const float* prevMask;            // [q1] f32 (nullable)
  const float *qScale, *qShift;     // [q1][128] f32
  const float *kScale, *kShift;     // [q1][128] f32
  const uint4 *qScSh16, *kScSh16;   // #306: [q1][32] packed (f16x4 scale, bf16x4 shift)
  const __nv_bfloat16* act16;       // #306: [A][128] bf16 internal state (ACT16_IN)
  const half *xqIn, *xkIn;          // [A][128] f16 (used when PRE_NORMED == true)
  half *qg, *kv;                    // [A][256] f16
  int A, q1; unsigned invQ; float eps;
  int lnI;                          // FULL T kernels: the LayerNorm rows' reductions interleaved (AF3_ATOM_LNI=0: a row at a time)
  // atomQkv90Ln2K<E8> (level 2): tm_w = the four weights e4m3 [128 k][128 n][4], at scale 1 as the normed rows are
};
struct LnParams {
  CUtensorMap tm_up, tm_dn;         // tm_up: [128 k][128 n][nChunks + (HAS_TR2 ? 1 : 0)], tm_dn: [64 k][128 n][nChunks]
  CUtensorMap tm_u;                 // UP: [128 k][64 n][nChunks] f16, box {64, 64, 1}
  float* act;                       // [A][128] f32, updated in place
  const half* y;                    // [A][128] f16: gathered (HAS_TR2) or attention (!HAS_TR2)
  const float *gate, *scale, *shift;// [q1][128] f32
  const uint4* scSh16;              // #306: [q1][32] packed (f16x4 scale, bf16x4 shift)
  const half *gate16, *tg16;        // #306: [q1][128] f16 post-sigmoid gates
  const __nv_bfloat16* actIn16;     // #306: [A][128] bf16 internal state input
  __nv_bfloat16* actOut16;          // #306: [A][128] bf16 internal state output
  half* out;                        // [A][128] f16 (non-null: deferAdd; null: apply tg/postMask in place to act)
  const float* tg;                  // [q1][128] f32 (used when out == nullptr)
  const float* postMask;            // [q1] f32 (optional, used when out == nullptr)
  int A, q1, nChunks; unsigned invQ; float eps;
  bool roundOut;                    // round FFN sum via f16 before adding to act (bit-identical to deferAdd)
  half* act16Out;                   // optional [A][128] f16 copy of updated act (AF3_FUSE_HALVE=1)
  int lnI;                          // FULL T kernels: the LayerNorm rows' reductions interleaved (AF3_ATOM_LNI=0: a row at a time)
  // atomFfn90Ln2K<E8> (level 2): tm_u = the up tiles e4m3 [128 k][128 n][nChunks], tm_dn = the down tiles e4m3 [64 k][128 n][nChunks]
  const float* e8sc;                // [2] on the device: 1 / up scale, 1 / (e8h * down scale)
  float e8h;                        // the scale the hidden tile is rounded at (the normed rows: as they are)
};
struct QkvStParams : QkvLnParams {  // (#545: atomQkvSt90LnK, the start kernel's operands)
  const float* stQ;                 // SRC 0: qStart [q1][128];              SRC 1: the encoder's skip rows [A][128]
  const half* stSkip16;             // #588: SRC 1 optional f16 encoder skip rows [A][128] (enc.aggr.x16)
  __nv_bfloat16* stActOut16;        // #588: optional bf16 block-0 act state output [A][128]
  const float* stX;                 // SRC 0: positions [NS][atoms][3];      SRC 1: the token projection [NS * tokens][128]
  const int* stIdx;                 // [q1] gather index (SRC 1: token = index / dense)
  const float *stGmask, *stQMask;   // [q1]
  const float* stWp;                // SRC 0: [3][128]
  size_t stN;                       // SRC 0: atoms a sample;                SRC 1: tokens
  int stDense;
};
struct LnQParams : LnParams {
  CUtensorMap tm_w;                 // the next Qkv's packed weights [128 k][128 n][4] f16, box {64, 128, 1}
  const uint4 *qScSh16, *kScSh16;   // its [q1][32] packed AdaLN rows
  half *qg, *kv;                    // its outputs [A][256] f16
  float qEps;
};

#ifndef LF_ATOM_FQ
#define LF_ATOM_FQ 1
#endif
#if defined(LF_AF3_MAIN_TU)
// LF_ATOM_FQ_LONG: atomsTileN prices the separate kernels, each on its own. The chain also wins where that picks 80- or 96-row
// tiles, once those make three waves or more (opus-55-opt-h100's #903 rule, measured on 132 SMs; other cards keep the first rule)
#ifndef LF_ATOM_FQ_LONG
#define LF_ATOM_FQ_LONG 1
#endif
// five samples of q1 rows, q1 a multiple of 8, on a full-size Hopper
inline bool takes(size_t A, size_t q1) {
  if (!(LF_ATOM_FQ && hopperKernels() && q1 >= 64 && (q1 & 7) == 0 && A == 5 * q1)) return false;
  if (atomsTileN(A, false) == 64) return true;
  return LF_ATOM_FQ_LONG && tri90::smCount() == 132 && (A + 79) / 80 > 2 * 132;
}
#endif
#ifndef LF_ATOM_ZQK90
#define LF_ATOM_ZQK90 1
#endif
#if LF_ATOM_ZQK90
void tu_launchStart(const QkvStParams& p, int src, bool fresh, cudaStream_t stream, bool usePdl, bool zqk = false);
void tu_launchFfnQkv(const LnQParams& p, bool fresh, cudaStream_t stream, bool usePdl, bool zqk = false);
#else
void tu_launchStart(const QkvStParams& p, int src, bool fresh, cudaStream_t stream, bool usePdl);
void tu_launchFfnQkv(const LnQParams& p, bool fresh, cudaStream_t stream, bool usePdl);
#endif
void tu_launchFfnLast(const LnParams& p, bool fresh, cudaStream_t stream, bool usePdl);

#if defined(LF_ATOM90_TU)
// #306 Atom BF16/FP16 helpers (deferred unpacking past PDL_WAIT preserves LDG/WGMMA overlap)
__device__ __forceinline__ float4 u2f4h(uint2 u) {
  const float2 a = __half22float2(*reinterpret_cast<const __half2*>(&u.x));
  const float2 b = __half22float2(*reinterpret_cast<const __half2*>(&u.y));
  return make_float4(a.x, a.y, b.x, b.y);
}
__device__ __forceinline__ float4 u2f4bf(uint2 u) {
  const float2 a = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&u.x));
  const float2 b = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&u.y));
  return make_float4(a.x, a.y, b.x, b.y);
}
__device__ __forceinline__ uint2 f4u2bf(float4 v) {
  const __nv_bfloat162 a = __floats2bfloat162_rn(v.x, v.y);
  const __nv_bfloat162 b = __floats2bfloat162_rn(v.z, v.w);
  return make_uint2(*reinterpret_cast<const unsigned*>(&a), *reinterpret_cast<const unsigned*>(&b));
}

// D[64 x 128 f32] (+)= A[64 x 32 e4m3] B[32 x 128 e4m3], both K-major shared-memory descriptors
template <int SD>
__device__ __forceinline__ void mmaQ128(float (&d)[64], uint64_t da, uint64_t db) {
#if LF_TRI90
  asm volatile(
    "wgmma.mma_async.sync.aligned.m64n128k32.f32.e4m3.e4m3 "
    "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,"
    "%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31,"
    "%32,%33,%34,%35,%36,%37,%38,%39,%40,%41,%42,%43,%44,%45,%46,%47,"
    "%48,%49,%50,%51,%52,%53,%54,%55,%56,%57,%58,%59,%60,%61,%62,%63}, %64, %65, %66, 1, 1;\n"
    : "+f"(d[0]),"+f"(d[1]),"+f"(d[2]),"+f"(d[3]),"+f"(d[4]),"+f"(d[5]),"+f"(d[6]),"+f"(d[7]),
      "+f"(d[8]),"+f"(d[9]),"+f"(d[10]),"+f"(d[11]),"+f"(d[12]),"+f"(d[13]),"+f"(d[14]),"+f"(d[15]),
      "+f"(d[16]),"+f"(d[17]),"+f"(d[18]),"+f"(d[19]),"+f"(d[20]),"+f"(d[21]),"+f"(d[22]),"+f"(d[23]),
      "+f"(d[24]),"+f"(d[25]),"+f"(d[26]),"+f"(d[27]),"+f"(d[28]),"+f"(d[29]),"+f"(d[30]),"+f"(d[31]),
      "+f"(d[32]),"+f"(d[33]),"+f"(d[34]),"+f"(d[35]),"+f"(d[36]),"+f"(d[37]),"+f"(d[38]),"+f"(d[39]),
      "+f"(d[40]),"+f"(d[41]),"+f"(d[42]),"+f"(d[43]),"+f"(d[44]),"+f"(d[45]),"+f"(d[46]),"+f"(d[47]),
      "+f"(d[48]),"+f"(d[49]),"+f"(d[50]),"+f"(d[51]),"+f"(d[52]),"+f"(d[53]),"+f"(d[54]),"+f"(d[55]),
      "+f"(d[56]),"+f"(d[57]),"+f"(d[58]),"+f"(d[59]),"+f"(d[60]),"+f"(d[61]),"+f"(d[62]),"+f"(d[63])
    : "l"(da), "l"(db), "n"(SD));
#endif
}
// two f32 -> two e4m3 (saturating), `lo` in the low byte
__device__ __forceinline__ uint32_t pack2q(float lo, float hi) {
  unsigned short r = 0;
#if LF_TRI90
  asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;\n" : "=h"(r) : "f"(hi), "f"(lo));
#endif
  return r;
}

// atomQkvSt90LnK (fable 12-21, #545b / #545c; gemini #588 COND16/ACT16_OUT/SKIP16/E8): atomQkv90LnK<false, FAST64, S5, G306B> whose rows are not read but MADE here -
// SRC 0: the encoder start (encoderStart2DK: act = qStart + qMask * (Wp . position)),
// SRC 1: the decoder start (broadcastSkip2DK: act = (proj[token] + skip) * qMask),
// then the start kernels' one-pass LayerNorm and the two conditioned rows, written straight into the tiles (and act to
// memory, as the start kernel wrote it). The same expressions in the same order as the two kernels it replaces.
#if LF_ATOM_ZQK90
template <int SRC, bool COND16 = false, bool ACT16_OUT = false, bool SKIP16 = false, bool E8 = false, bool ZQK = false>
#else
template <int SRC, bool COND16 = false, bool ACT16_OUT = false, bool SKIP16 = false, bool E8 = false>
#endif
__global__ void __launch_bounds__(512, 1) atomQkvSt90LnK(const __grid_constant__ QkvStParams p) {
#if LF_TRI90
  constexpr bool PRE_NORMED = false, FAST64 = true, S5 = true, G306B = true, ACT16_IN = false;
  extern __shared__ __align__(1024) uint8_t smem[];
  uint8_t* sXq = smem;
  uint8_t* sXk = sXq + SX_B;
  uint8_t* sW = sXk + SX_B;
  uint64_t* full = reinterpret_cast<uint64_t*>(sW + 4 * WUP_B);
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, wg = __shfl_sync(~0u, tid >> 7, 0);
  if (tid == 0) {
    if constexpr (FAST64) asm volatile("prefetch.tensormap [%0];\n" :: "l"(&p.tm_w));
#pragma unroll
    for (int s = 0; s < 4; ++s) { barInit(full + s, 1); }
    asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory");
#pragma unroll
    for (int s = 0; s < 4; ++s) {
#if LF_ATOM_ZQK90
      if constexpr (ZQK) { if ((s & 1) == 0) continue; }
#endif
      const uint32_t st = su(sW + s * WUP_B);
      if constexpr (E8) {
        barExpect(full + s, 16384u);
        tma3(st, &p.tm_w, full + s, 0, 0, s);
      } else {
        barExpect(full + s, WUP_B);
        tma3(st, &p.tm_w, full + s, 0, 0, s);
        tma3(st + 16384u, &p.tm_w, full + s, 64, 0, s);
      }
    }
  }
  const int a0 = (int)blockIdx.x * 64;
  {
    const uint32_t slab = (uint32_t)(lane >> 4), col8 = (uint32_t)(lane & 15);
    const uint32_t gran = col8 >> 1, sub = (col8 & 1u) << 3;
    if constexpr (PRE_NORMED) {
      if constexpr (FAST64) { PDL_WAIT(); PDL_TRIGGER(); }
      uint2 xq4[4], xk4[4];
#pragma unroll
      for (int r = 0; r < 4; ++r) {
        const int row = a0 + warp * 4 + r;
        if (row < p.A) {
          xq4[r] = __ldg(reinterpret_cast<const uint2*>(p.xqIn + (size_t)row * 128) + lane);
          xk4[r] = __ldg(reinterpret_cast<const uint2*>(p.xkIn + (size_t)row * 128) + lane);
        } else {
          xq4[r] = xk4[r] = make_uint2(0u, 0u);
        }
      }
#pragma unroll
      for (int r = 0; r < 4; ++r) {
        const int srow = warp * 4 + r;
        const uint32_t off = slab * 8192u + (uint32_t)srow * 128u + ((gran ^ ((uint32_t)srow & 7u)) << 4) + sub;
        *reinterpret_cast<uint2*>(sXq + off) = xq4[r];
        *reinterpret_cast<uint2*>(sXk + off) = xk4[r];
      }
    } else if constexpr (FAST64) {
      constexpr int NC = S5 ? 2 : 4;
      const int idx0 = a0 + warp * 4;
      const int pos0 = S5 ? (idx0 / 5) : 0;
      const int s0   = S5 ? (idx0 - pos0 * 5) : 0;
      auto dpOf  = [&](int r) { return S5 ? ((s0 + r >= 5) ? 1 : 0) : r; };
      auto posOf = [&](int r) { return S5 ? (pos0 + ((s0 + r >= 5) ? 1 : 0)) : 0; };
      auto rowOf = [&](int r) {
        if constexpr (S5) {
          const int off = s0 + r, dp = (off >= 5) ? 1 : 0, samp = off - dp * 5;
          return samp * p.q1 + pos0 + dp;
        } else {
          return idx0 + r;
        }
      };
      auto liveOf = [&](int r) { return S5 ? (idx0 < p.A) : (idx0 + r < p.A); };
      auto selC = [&](const auto& arr, auto rTag) {
        constexpr int r = decltype(rTag)::value;
        if constexpr (!S5) return arr[r];
        else if constexpr (r % 5 == 0) return arr[r / 5];
        else return (s0 >= 5 - (r % 5)) ? arr[r / 5 + 1] : arr[r / 5];
      };
      int pr4[4];
      float4 qs[COND16 ? 1 : NC], qh[COND16 ? 1 : NC], ks[COND16 ? 1 : NC], kh[COND16 ? 1 : NC];
      uint4 qp16[COND16 ? NC : 1], kp16[COND16 ? NC : 1];
      if constexpr (S5) {
#pragma unroll
        for (int d = 0; d < 2; ++d) {
          const int pr = pos0 + d;
          if ((!G306B || d == 0 || s0 >= 2) && pr < p.q1) {
            if constexpr (COND16) {
              qp16[d] = __ldca(p.qScSh16 + (size_t)pr * 32 + lane);
              kp16[d] = __ldca(p.kScSh16 + (size_t)pr * 32 + lane);
            } else {
              qs[d] = __ldca(reinterpret_cast<const float4*>(p.qScale + (size_t)pr * 128) + lane);
              qh[d] = __ldca(reinterpret_cast<const float4*>(p.qShift + (size_t)pr * 128) + lane);
              ks[d] = __ldca(reinterpret_cast<const float4*>(p.kScale + (size_t)pr * 128) + lane);
              kh[d] = __ldca(reinterpret_cast<const float4*>(p.kShift + (size_t)pr * 128) + lane);
            }
          } else {
            if constexpr (COND16) { qp16[d] = kp16[d] = make_uint4(0u, 0u, 0u, 0u); }
            else { qs[d] = qh[d] = ks[d] = kh[d] = make_float4(0.f, 0.f, 0.f, 0.f); }
          }
        }
      } else {
#pragma unroll
        for (int r = 0; r < 4; ++r) {
          const int row = idx0 + r;
          const unsigned u = (unsigned)row - __umulhi((unsigned)row, p.invQ) * (unsigned)p.q1;
          const int pr = (row < p.q1) ? row : (int)(u >= (unsigned)p.q1 ? u - (unsigned)p.q1 : u);
          pr4[r] = pr;
          if (row < p.A) {
            qs[r] = __ldca(reinterpret_cast<const float4*>(p.qScale + (size_t)pr * 128) + lane);
            qh[r] = __ldca(reinterpret_cast<const float4*>(p.qShift + (size_t)pr * 128) + lane);
            ks[r] = __ldca(reinterpret_cast<const float4*>(p.kScale + (size_t)pr * 128) + lane);
            kh[r] = __ldca(reinterpret_cast<const float4*>(p.kShift + (size_t)pr * 128) + lane);
          } else {
            qs[r] = qh[r] = ks[r] = kh[r] = make_float4(0.f, 0.f, 0.f, 0.f);
          }
        }
      }
      // (#545: the start kernel's operands. By position: mask, gather index, query mask (and qStart); SRC 1: the skip rows)
      float gmS[2], qmS[2]; int aiS[2];
      float4 q0S[2];
      float4 skS[(SRC == 1 && !SKIP16) ? 4 : 1];
      uint2 skS16[(SRC == 1 && SKIP16) ? 4 : 1];
      float4 wp0 = make_float4(0.f, 0.f, 0.f, 0.f), wp1 = wp0, wp2 = wp0;
#pragma unroll
      for (int d = 0; d < 2; ++d) {
        const int pr = pos0 + d;
        gmS[d] = 0.f; qmS[d] = 0.f; aiS[d] = 0; q0S[d] = make_float4(0.f, 0.f, 0.f, 0.f);
        if ((d == 0 || s0 >= 2) && pr < p.q1) {
          gmS[d] = __ldg(p.stGmask + pr);
          if (gmS[d] != 0.f) {
            const int raw = __ldg(p.stIdx + pr);
            if constexpr (SRC == 0) aiS[d] = raw;
            else aiS[d] = (int)(p.stDense == 24 ? ((unsigned)raw / 24u) : ((unsigned)raw / (unsigned)p.stDense));
          }
          qmS[d] = __ldg(p.stQMask + pr);
          if constexpr (SRC == 0) q0S[d] = __ldg(reinterpret_cast<const float4*>(p.stQ + (size_t)pr * 128) + lane);
        }
      }
      if constexpr (SRC == 0) {
        wp0 = __ldg(reinterpret_cast<const float4*>(p.stWp) + lane);
        wp1 = __ldg(reinterpret_cast<const float4*>(p.stWp + 128) + lane);
        wp2 = __ldg(reinterpret_cast<const float4*>(p.stWp + 256) + lane);
      } else {
#pragma unroll
        for (int r = 0; r < 4; ++r) {
          if constexpr (SKIP16) {
            skS16[r] = liveOf(r) ? __ldg(reinterpret_cast<const uint2*>(p.stSkip16 + (size_t)rowOf(r) * 128) + lane) : make_uint2(0u, 0u);
          } else {
            skS[r] = liveOf(r) ? __ldg(reinterpret_cast<const float4*>(p.stQ + (size_t)rowOf(r) * 128) + lane) : make_float4(0.f, 0.f, 0.f, 0.f);
          }
        }
      }
      PDL_WAIT();
      PDL_TRIGGER();
      float4 v[4];
      auto makeRow = [&](auto rTag) {
        constexpr int r = decltype(rTag)::value;
        v[r] = make_float4(0.f, 0.f, 0.f, 0.f);
        if (liveOf(r)) {
          const int off5 = s0 + r, samp = off5 - ((off5 >= 5) ? 5 : 0);
          const float gm = selC(gmS, rTag), qm = selC(qmS, rTag);
          const int ai = selC(aiS, rTag);
          if constexpr (SRC == 0) {
            const float4 qs0 = selC(q0S, rTag);
            float4 u = make_float4(0.f, 0.f, 0.f, 0.f);
            if (gm != 0.f) {
              const float* pp = p.stX + ((size_t)ai + (size_t)samp * p.stN) * 3;
              const float p0 = __ldg(pp), p1 = __ldg(pp + 1), p2 = __ldg(pp + 2);
              u.x = fmaf(p0, wp0.x, fmaf(p1, wp1.x, p2 * wp2.x));
              u.y = fmaf(p0, wp0.y, fmaf(p1, wp1.y, p2 * wp2.y));
              u.z = fmaf(p0, wp0.z, fmaf(p1, wp1.z, p2 * wp2.z));
              u.w = fmaf(p0, wp0.w, fmaf(p1, wp1.w, p2 * wp2.w));
            }
            v[r] = make_float4(fmaf(u.x, qm, qs0.x), fmaf(u.y, qm, qs0.y), fmaf(u.z, qm, qs0.z), fmaf(u.w, qm, qs0.w));
          } else {
            const float4 u = (gm != 0.f)
                ? __ldg(reinterpret_cast<const float4*>(p.stX + ((size_t)ai + (size_t)samp * p.stN) * 128) + lane)
                : make_float4(0.f, 0.f, 0.f, 0.f);
            float4 sk;
            if constexpr (SKIP16) { sk = u2f4(skS16[SRC == 1 ? r : 0]); }
            else                  { sk = skS[SRC == 1 ? r : 0]; }
            v[r] = make_float4((u.x + sk.x) * qm, (u.y + sk.y) * qm, (u.z + sk.z) * qm, (u.w + sk.w) * qm);
          }
          if constexpr (ACT16_OUT) {
            reinterpret_cast<uint2*>(p.stActOut16 + (size_t)rowOf(r) * 128)[lane] = f4u2bf(v[r]);
          } else {
            reinterpret_cast<float4*>(p.act + (size_t)rowOf(r) * 128)[lane] = v[r];
          }
        }
      };
      makeRow(std::integral_constant<int, 0>{}); makeRow(std::integral_constant<int, 1>{});
      makeRow(std::integral_constant<int, 2>{}); makeRow(std::integral_constant<int, 3>{});
      // the start kernels' one-pass LayerNorm (sum and sum of squares, the four rows' reductions in flight together)
      float red[4], red2[4];
#pragma unroll
      for (int r = 0; r < 4; ++r) {
        red[r]  = (v[r].x + v[r].y) + (v[r].z + v[r].w);
        red2[r] = fmaf(v[r].x, v[r].x, fmaf(v[r].y, v[r].y, fmaf(v[r].z, v[r].z, v[r].w * v[r].w)));
      }
#pragma unroll
      for (int o = 16; o; o >>= 1) {
#pragma unroll
        for (int r = 0; r < 4; ++r) {
          red[r]  += __shfl_xor_sync(0xffffffffu, red[r], o);
          red2[r] += __shfl_xor_sync(0xffffffffu, red2[r], o);
        }
      }
      auto storeQk = [&](auto rTag) {
        constexpr int r = decltype(rTag)::value;
        const int srow = warp * 4 + r;
        uint2 hq = make_uint2(0u, 0u), hk = make_uint2(0u, 0u);
        uint32_t q4 = 0u, k4 = 0u;
        if (liveOf(r)) {
          float4 a, b, c2, dd;
          if constexpr (COND16) {
            const uint4 qpv = selC(qp16, rTag), kpv = selC(kp16, rTag);
            a = u2f4h(make_uint2(qpv.x, qpv.y)); b = u2f4bf(make_uint2(qpv.z, qpv.w));
            c2 = u2f4h(make_uint2(kpv.x, kpv.y)); dd = u2f4bf(make_uint2(kpv.z, kpv.w));
          } else {
            a = selC(qs, rTag); b = selC(qh, rTag); c2 = selC(ks, rTag); dd = selC(kh, rTag);
          }
          const float mean = red[r] * (1.f / 128.f);
          const float inv = rsqrtf(fmaxf(fmaf(-mean, mean, red2[r] * (1.f / 128.f)), 0.f) + 1e-5f);
          const float mi = -mean * inv;
          const float n0 = fmaf(v[r].x, inv, mi), n1 = fmaf(v[r].y, inv, mi), n2 = fmaf(v[r].z, inv, mi), n3 = fmaf(v[r].w, inv, mi);
          if constexpr (E8) {
            q4 = pack2q(fmaf(a.x, n0, b.x), fmaf(a.y, n1, b.y)) | (pack2q(fmaf(a.z, n2, b.z), fmaf(a.w, n3, b.w)) << 16);
            k4 = pack2q(fmaf(c2.x, n0, dd.x), fmaf(c2.y, n1, dd.y)) | (pack2q(fmaf(c2.z, n2, dd.z), fmaf(c2.w, n3, dd.w)) << 16);
          } else {
            const half2 q01 = __floats2half2_rn(fmaf(a.x, n0, b.x), fmaf(a.y, n1, b.y)), q23 = __floats2half2_rn(fmaf(a.z, n2, b.z), fmaf(a.w, n3, b.w));
            const half2 k01 = __floats2half2_rn(fmaf(c2.x, n0, dd.x), fmaf(c2.y, n1, dd.y)), k23 = __floats2half2_rn(fmaf(c2.z, n2, dd.z), fmaf(c2.w, n3, dd.w));
            hq = make_uint2(*reinterpret_cast<const uint32_t*>(&q01), *reinterpret_cast<const uint32_t*>(&q23));
            hk = make_uint2(*reinterpret_cast<const uint32_t*>(&k01), *reinterpret_cast<const uint32_t*>(&k23));
          }
        }
        if constexpr (E8) {
          const uint32_t off8 = (uint32_t)srow * 128u + ((((uint32_t)lane >> 2) ^ ((uint32_t)srow & 7u)) << 4) + ((uint32_t)lane & 3u) * 4u;
          *reinterpret_cast<uint32_t*>(sXq + off8) = q4;
          *reinterpret_cast<uint32_t*>(sXk + off8) = k4;
        } else {
          const uint32_t off = slab * 8192u + (uint32_t)srow * 128u + ((gran ^ ((uint32_t)srow & 7u)) << 4) + sub;
          *reinterpret_cast<uint2*>(sXq + off) = hq;
          *reinterpret_cast<uint2*>(sXk + off) = hk;
        }
      };
      storeQk(std::integral_constant<int, 0>{}); storeQk(std::integral_constant<int, 1>{});
      storeQk(std::integral_constant<int, 2>{}); storeQk(std::integral_constant<int, 3>{});
    } else {
      int pr4[4];
      float4 v[4];
#pragma unroll
      for (int r = 0; r < 4; ++r) {
        const int row = a0 + warp * 4 + r;
        pr4[r] = (row < p.q1) ? row : (row % p.q1);
        v[r] = (row < p.A) ? reinterpret_cast<const float4*>(p.act + (size_t)row * 128)[lane] : make_float4(0.f, 0.f, 0.f, 0.f);
      }
      if (p.prevY) {
        uint2 py4[4]; float4 pg4[4]; float pm4[4];
#pragma unroll
        for (int r = 0; r < 4; ++r) {
          const int row = a0 + warp * 4 + r;
          if (row < p.A) {
            py4[r] = __ldg(reinterpret_cast<const uint2*>(p.prevY + (size_t)row * 128) + lane);
            pg4[r] = __ldg(reinterpret_cast<const float4*>(p.prevGate + (size_t)pr4[r] * 128) + lane);
            pm4[r] = p.prevMask ? __ldg(p.prevMask + pr4[r]) : 1.f;
          }
        }
#pragma unroll
        for (int r = 0; r < 4; ++r) {
          const int row = a0 + warp * 4 + r;
          if (row < p.A) {
            const float4 yy = u2f4(py4[r]);
            v[r].x += yy.x * pg4[r].x; v[r].y += yy.y * pg4[r].y;
            v[r].z += yy.z * pg4[r].z; v[r].w += yy.w * pg4[r].w;
            if (p.prevMask) {
              v[r].x *= pm4[r]; v[r].y *= pm4[r]; v[r].z *= pm4[r]; v[r].w *= pm4[r];
            }
            reinterpret_cast<float4*>(p.act + (size_t)row * 128)[lane] = v[r];
          }
        }
      }
      float4 qs4[4], qh4[4];
#pragma unroll
      for (int r = 0; r < 4; ++r) {
        const int row = a0 + warp * 4 + r;
        if (row < p.A) {
          qs4[r] = __ldg(reinterpret_cast<const float4*>(p.qScale + (size_t)pr4[r] * 128) + lane);
          qh4[r] = __ldg(reinterpret_cast<const float4*>(p.qShift + (size_t)pr4[r] * 128) + lane);
        }
      }
#pragma unroll
      for (int r = 0; r < 4; ++r) {
        const int srow = warp * 4 + r;
        const int row = a0 + srow;
        uint2 hq = make_uint2(0u, 0u);
        if (row < p.A) {
          float sum = (v[r].x + v[r].y) + (v[r].z + v[r].w);
#pragma unroll
          for (int o = 16; o; o >>= 1) { sum += __shfl_xor_sync(~0u, sum, o); }
          const float mean = sum * (1.f / 128.f);
          v[r].x -= mean; v[r].y -= mean; v[r].z -= mean; v[r].w -= mean;
          float ss = (v[r].x * v[r].x + v[r].y * v[r].y) + (v[r].z * v[r].z + v[r].w * v[r].w);
#pragma unroll
          for (int o = 16; o; o >>= 1) { ss += __shfl_xor_sync(~0u, ss, o); }
          const float inv = rsqrtf(ss * (1.f / 128.f) + p.eps);
          v[r].x *= inv; v[r].y *= inv; v[r].z *= inv; v[r].w *= inv;
          hq = make_uint2(pack2h(qs4[r].x * v[r].x + qh4[r].x, qs4[r].y * v[r].y + qh4[r].y),
                          pack2h(qs4[r].z * v[r].z + qh4[r].z, qs4[r].w * v[r].w + qh4[r].w));
        }
        const uint32_t off = slab * 8192u + (uint32_t)srow * 128u + ((gran ^ ((uint32_t)srow & 7u)) << 4) + sub;
        *reinterpret_cast<uint2*>(sXq + off) = hq;
      }
#pragma unroll
      for (int r = 0; r < 4; ++r) {
        const int row = a0 + warp * 4 + r;
        if (row < p.A) {
          qs4[r] = __ldg(reinterpret_cast<const float4*>(p.kScale + (size_t)pr4[r] * 128) + lane);
          qh4[r] = __ldg(reinterpret_cast<const float4*>(p.kShift + (size_t)pr4[r] * 128) + lane);
        }
      }
#pragma unroll
      for (int r = 0; r < 4; ++r) {
        const int srow = warp * 4 + r;
        const int row = a0 + srow;
        uint2 hk = make_uint2(0u, 0u);
        if (row < p.A) {
          hk = make_uint2(pack2h(qs4[r].x * v[r].x + qh4[r].x, qs4[r].y * v[r].y + qh4[r].y),
                          pack2h(qs4[r].z * v[r].z + qh4[r].z, qs4[r].w * v[r].w + qh4[r].w));
        }
        const uint32_t off = slab * 8192u + (uint32_t)srow * 128u + ((gran ^ ((uint32_t)srow & 7u)) << 4) + sub;
        *reinterpret_cast<uint2*>(sXk + off) = hk;
      }
    }
  }
  asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
  __syncthreads();
#if LF_ATOM_ZQK90
  if constexpr (ZQK) { if ((wg & 1) == 0) return; }
#endif

  barWait(full + wg, 0);
  const uint32_t sX_u = su(wg < 2 ? sXq : sXk);
  const uint32_t st = su(sW + wg * WUP_B);
  float acc[64];
  fenceF(acc);
  asm volatile("wgmma.fence.sync.aligned;\n" ::: "memory");
  if constexpr (E8) {
    mmaQ128<0>(acc, desc128(sX_u + 0u),  desc128(st + 0u));
    mmaQ128<1>(acc, desc128(sX_u + 32u), desc128(st + 32u));
    mmaQ128<1>(acc, desc128(sX_u + 64u), desc128(st + 64u));
    mmaQ128<1>(acc, desc128(sX_u + 96u), desc128(st + 96u));
  } else {
    mmaSS128<0>(acc, desc128(sX_u + 0u),         desc128(st + 0u));
    mmaSS128<1>(acc, desc128(sX_u + 32u),        desc128(st + 32u));
    mmaSS128<1>(acc, desc128(sX_u + 64u),        desc128(st + 64u));
    mmaSS128<1>(acc, desc128(sX_u + 96u),        desc128(st + 96u));
    mmaSS128<1>(acc, desc128(sX_u + 8192u + 0u), desc128(st + 16384u + 0u));
    mmaSS128<1>(acc, desc128(sX_u + 8192u + 32u),desc128(st + 16384u + 32u));
    mmaSS128<1>(acc, desc128(sX_u + 8192u + 64u),desc128(st + 16384u + 64u));
    mmaSS128<1>(acc, desc128(sX_u + 8192u + 96u),desc128(st + 16384u + 96u));
  }
  asm volatile("wgmma.commit_group.sync.aligned;\n" ::: "memory");
  asm volatile("wgmma.wait_group.sync.aligned 0;\n" ::: "memory");
  fenceF(acc);

  const int wiw = warp & 3, g = lane >> 2, q = lane & 3;
  const int rA = wiw * 16 + g, rB = rA + 8;
  half* dstBase = (wg < 2) ? p.qg : p.kv;
  const int colOff = (wg & 1) * 128;
  if constexpr (FAST64) {
    // Each WG stages into its own 32 KiB sW slice (SX_B=16 KiB <= WUP_B=32 KiB): WG-local barriers + 16B uint4 stores!
    asm volatile("barrier.cta.sync %0, 128;\n" :: "r"(2 + wg) : "memory");
    uint32_t* myOut32 = reinterpret_cast<uint32_t*>(sW + wg * WUP_B);
    const uint4* myOutU4 = reinterpret_cast<const uint4*>(sW + wg * WUP_B);
#pragma unroll
    for (int c = 0; c < 16; ++c) {
      myOut32[rA * 64 + ((c ^ (rA & 7)) << 2) + q] = pack2h(acc[4 * c + 0], acc[4 * c + 1]);
      myOut32[rB * 64 + ((c ^ (rB & 7)) << 2) + q] = pack2h(acc[4 * c + 2], acc[4 * c + 3]);
    }
    asm volatile("barrier.cta.sync %0, 128;\n" :: "r"(2 + wg) : "memory");
    const int col16 = lane & 15, sub = lane >> 4;
    if constexpr (S5 && !PRE_NORMED) {
      // (ChatGPT #684: A = 5 q1 with q1 % 8 == 0, so rows of 8 are live or dead together: two tests, stores in groups of four)
#pragma unroll
      for (int jg = 0; jg < 8; jg += 4) {
        if (a0 + wiw * 16 + 2 * jg < p.A) {
          uint4 v[4];
#pragma unroll
          for (int j = 0; j < 4; ++j) { const int srow = wiw * 16 + 2 * (jg + j) + sub; v[j] = myOutU4[srow * 16 + (col16 ^ (srow & 7))]; }
#pragma unroll
          for (int j = 0; j < 4; ++j) {
            const int idx = a0 + wiw * 16 + 2 * (jg + j) + sub, pos = idx / 5, samp = idx - pos * 5, row = samp * p.q1 + pos;
            *reinterpret_cast<uint4*>(dstBase + (size_t)row * 256 + colOff + col16 * 8) = v[j];
          }
        }
      }
    } else {
#pragma unroll
      for (int j = 0; j < 8; ++j) {
        const int srow = wiw * 16 + 2 * j + sub;
        const int idx = a0 + srow;
        if (idx < p.A) *reinterpret_cast<uint4*>(dstBase + (size_t)idx * 256 + colOff + col16 * 8) = myOutU4[srow * 16 + (col16 ^ (srow & 7))];
      }
    }
  } else {
    __syncthreads(); // sW is now free for sOut!
    uint32_t* myOut32 = reinterpret_cast<uint32_t*>(sW + wg * SX_B);
    uint2* myOutU2 = reinterpret_cast<uint2*>(sW + wg * SX_B);
#pragma unroll
    for (int c = 0; c < 16; ++c) {
      const int u2_idx = (c << 1) | (q >> 1);
      myOut32[rA * 64 + ((u2_idx ^ (rA & 7)) << 1) + (q & 1)] = pack2h(acc[4 * c + 0], acc[4 * c + 1]);
      myOut32[rB * 64 + ((u2_idx ^ (rB & 7)) << 1) + (q & 1)] = pack2h(acc[4 * c + 2], acc[4 * c + 3]);
    }
    if (wg == 0) asm volatile("barrier.cta.sync 2, 128;\n" ::: "memory");
    else if (wg == 1) asm volatile("barrier.cta.sync 3, 128;\n" ::: "memory");
    else if (wg == 2) asm volatile("barrier.cta.sync 4, 128;\n" ::: "memory");
    else asm volatile("barrier.cta.sync 5, 128;\n" ::: "memory");
#pragma unroll
    for (int r = 0; r < 16; ++r) {
      const int srow = wiw * 16 + r;
      const int row = a0 + srow;
      if (row < p.A) {
        reinterpret_cast<uint2*>(dstBase + (size_t)row * 256 + colOff)[lane] = myOutU2[srow * 32 + (lane ^ (srow & 7))];
      }
    }
  }
#else
  if (threadIdx.x == 0) __trap();
#endif
}

// (UP: Boltz-2's conditioned transition; HAS_TR2: fuse Transition2 [128->128] into slice 0 of tm_up;
//  FAST64: Hopper PDL + pre-PDL act/cond preload + REG_ACT + interleaved 2-pass LN + S5 sample-fastest 2.67x cond reuse)
template <bool UP, bool HAS_TR2, bool FAST64 = false, bool S5 = false, bool G306B = false, bool COND16 = false, bool ACT16_IN = false, bool ACT16_OUT = false>
__global__ void __launch_bounds__(384, 1) atomFfn90LnK(const __grid_constant__ LnParams p) {
#if LF_TRI90
  static_assert(!FAST64 || !UP, "atomFfn90LnK FAST64 requires !UP");
  static_assert(!S5 || FAST64, "atomFfn90LnK S5 requires FAST64");
  extern __shared__ __align__(1024) uint8_t smem[];
  uint8_t* sX = smem;
  uint8_t* sStg = smem + SX_B;
  constexpr int NST = UP ? 3 : 4, STG_B = affn90::STG_B + (UP ? 16384 : 0);
  constexpr int O_ATT = SX_B + NST * STG_B;
  constexpr int O_BARS = O_ATT + (HAS_TR2 ? SX_B : 0);
  static_assert(O_BARS + 256 <= 232448 && 64 * 132 * 4 * 2 <= O_BARS, "atomFfn90LnK shared memory");
  uint8_t* sAtt = smem + O_ATT;
  uint64_t* full = reinterpret_cast<uint64_t*>(smem + O_BARS);
  uint64_t* empty = full + NST;
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, wg_all = tid >> 7;
  if (tid == 0) {
    if constexpr (FAST64) asm volatile("prefetch.tensormap [%0];\n prefetch.tensormap [%1];\n" :: "l"(&p.tm_up), "l"(&p.tm_dn));
#pragma unroll
    for (int s = 0; s < NST; ++s) { barInit(full + s, 1); barInit(empty + s, 4); }
    asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory");
  }
  __syncthreads();
  if (wg_all == 0) {
    asm volatile("setmaxnreg.dec.sync.aligned.u32 24;\n" ::: "memory");
    if (warp == 0 && lane == 0) {
      if constexpr (HAS_TR2) {
        const uint32_t st = su(sStg);
        barExpect(full, WUP_B);
        tma3(st, &p.tm_up, full, 0, 0, 0);
        tma3(st + 16384u, &p.tm_up, full, 64, 0, 0);
      }
      for (int h = 0; h < p.nChunks; ++h) {
        const int hi = h + (HAS_TR2 ? 1 : 0);
        const int s = hi % NST, u = hi / NST;
        if (u > 0) barWait(empty + s, (u - 1) & 1);
        const uint32_t st = su(sStg + s * STG_B);
        barExpect(full + s, STG_B);
        tma3(st, &p.tm_up, full + s, 0, 0, hi);
        tma3(st + 16384u, &p.tm_up, full + s, 64, 0, hi);
        tma3(st + WUP_B, &p.tm_dn, full + s, 0, 0, h);
        if constexpr (UP) {
          tma3(st + (uint32_t)affn90::STG_B, &p.tm_u, full + s, 0, 0, h);
          tma3(st + (uint32_t)affn90::STG_B + 8192u, &p.tm_u, full + s, 64, 0, h);
        }
      }
    }
    return;
  }
  asm volatile("setmaxnreg.inc.sync.aligned.u32 240;\n" ::: "memory");
  const int wg = __shfl_sync(~0u, wg_all - 1, 0), cwarp = warp - 4;
  const int a0 = (int)blockIdx.x * 64;
  const uint32_t sX_u = su(sX);
  const uint32_t slab = (uint32_t)(lane >> 4), col8 = (uint32_t)(lane & 15);
  const uint32_t gran = col8 >> 1, sub = (col8 & 1u) << 3;

  constexpr int NC = S5 ? 3 : 8;
  const int idx0 = a0 + cwarp * 8;
  const int pos0 = S5 ? (idx0 / 5) : 0;
  const int s0   = S5 ? (idx0 - pos0 * 5) : 0;
  auto dpOf = [&](int r) {
    if constexpr (S5) {
      const int off = s0 + r;
      return (off >= 10) ? 2 : (off >= 5) ? 1 : 0;
    } else {
      return r;
    }
  };
  auto posOf = [&](int r) { return S5 ? (pos0 + dpOf(r)) : 0; };
  auto rowOf = [&](int r) {
    if constexpr (S5) {
      const int off = s0 + r, dp = (off >= 10) ? 2 : (off >= 5) ? 1 : 0, samp = off - dp * 5;
      return samp * p.q1 + pos0 + dp;
    } else {
      return idx0 + r;
    }
  };
  auto liveOf = [&](int r) { return S5 ? (idx0 < p.A) : (idx0 + r < p.A); };
  auto selF = [&](const auto& arr, auto rTag) {
    constexpr int r = decltype(rTag)::value;
    if constexpr (!S5) return arr[r];
    else if constexpr (r % 5 == 0) return arr[r / 5];
    else return (s0 >= 5 - (r % 5)) ? arr[r / 5 + 1] : arr[r / 5];
  };
  float4 aReg[FAST64 ? 8 : 1];
  uint2 aRaw16[(FAST64 && ACT16_IN) ? 8 : 1];
  float4 gPre[(FAST64 && !COND16) ? NC : 1], scPre[(FAST64 && !COND16) ? NC : 1], shPre[(FAST64 && !COND16) ? NC : 1];
  uint2 gPre16[(FAST64 && COND16) ? NC : 1];
  uint4 spPre16[(FAST64 && COND16) ? NC : 1];
  if constexpr (FAST64) {
#pragma unroll
    for (int r = 0; r < 8; ++r) {
      if constexpr (ACT16_IN) {
        aRaw16[r] = liveOf(r) ? __ldca(reinterpret_cast<const uint2*>(p.actIn16 + (size_t)rowOf(r) * 128) + lane) : make_uint2(0u, 0u);
      } else {
        aReg[r] = liveOf(r) ? __ldca(reinterpret_cast<const float4*>(p.act + (size_t)rowOf(r) * 128) + lane) : make_float4(0.f, 0.f, 0.f, 0.f);
      }
    }
    if constexpr (S5) {
#pragma unroll
      for (int d = 0; d < 3; ++d) {
        const int pr = pos0 + d;
        if ((!G306B || d < 2 || s0 >= 3) && pr < p.q1) {
          if constexpr (COND16) {
            gPre16[d] = __ldca(reinterpret_cast<const uint2*>(p.gate16 + (size_t)pr * 128) + lane);
            spPre16[d] = __ldca(p.scSh16 + (size_t)pr * 32 + lane);
          } else {
            gPre[d]  = __ldca(reinterpret_cast<const float4*>(p.gate  + (size_t)pr * 128) + lane);
            scPre[d] = __ldca(reinterpret_cast<const float4*>(p.scale + (size_t)pr * 128) + lane);
            shPre[d] = __ldca(reinterpret_cast<const float4*>(p.shift + (size_t)pr * 128) + lane);
          }
        } else {
          if constexpr (COND16) { gPre16[d] = make_uint2(0u, 0u); spPre16[d] = make_uint4(0u, 0u, 0u, 0u); }
          else { gPre[d] = scPre[d] = shPre[d] = make_float4(0.f, 0.f, 0.f, 0.f); }
        }
      }
    } else {
#pragma unroll
      for (int r = 0; r < 8; ++r) {
        const int row = idx0 + r;
        if (row < p.A) {
          const unsigned u = (unsigned)row - __umulhi((unsigned)row, p.invQ) * (unsigned)p.q1;
          const int pr = (row < p.q1) ? row : (int)(u >= (unsigned)p.q1 ? u - (unsigned)p.q1 : u);
          gPre[r]  = __ldca(reinterpret_cast<const float4*>(p.gate  + (size_t)pr * 128) + lane);
          scPre[r] = __ldca(reinterpret_cast<const float4*>(p.scale + (size_t)pr * 128) + lane);
          shPre[r] = __ldca(reinterpret_cast<const float4*>(p.shift + (size_t)pr * 128) + lane);
        } else {
          gPre[r] = scPre[r] = shPre[r] = make_float4(0.f, 0.f, 0.f, 0.f);
        }
      }
    }
    PDL_WAIT();
    PDL_TRIGGER();
  }

  if constexpr (HAS_TR2) {
    // Load gathered (p.y) -> sX (SWIZZLE_128B); BOTH WGs run mmaSS64 in parallel (0 C7518!)
    uint2 y8[8];
#pragma unroll
    for (int r = 0; r < 8; ++r) {
      y8[r] = liveOf(r) ? __ldg(reinterpret_cast<const uint2*>(p.y + (size_t)rowOf(r) * 128) + lane) : make_uint2(0u, 0u);
    }
#pragma unroll
    for (int r = 0; r < 8; ++r) {
      const int srow = cwarp * 8 + r;
      const uint32_t off = slab * 8192u + (uint32_t)srow * 128u + ((gran ^ ((uint32_t)srow & 7u)) << 4) + sub;
      *reinterpret_cast<uint2*>(sX + off) = y8[r];
    }
    asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
    asm volatile("barrier.cta.sync 1, 256;\n" ::: "memory");

    barWait(full, 0);
    const uint32_t st = su(sStg) + (uint32_t)wg * 8192u;
    float att_acc[32];
    fenceF(att_acc);
    asm volatile("wgmma.fence.sync.aligned;\n" ::: "memory");
    mmaSS64<0>(att_acc, desc128(sX_u + 0u),         desc128(st + 0u));
    mmaSS64<1>(att_acc, desc128(sX_u + 32u),        desc128(st + 32u));
    mmaSS64<1>(att_acc, desc128(sX_u + 64u),        desc128(st + 64u));
    mmaSS64<1>(att_acc, desc128(sX_u + 96u),        desc128(st + 96u));
    mmaSS64<1>(att_acc, desc128(sX_u + 8192u + 0u), desc128(st + 16384u + 0u));
    mmaSS64<1>(att_acc, desc128(sX_u + 8192u + 32u),desc128(st + 16384u + 32u));
    mmaSS64<1>(att_acc, desc128(sX_u + 8192u + 64u),desc128(st + 16384u + 64u));
    mmaSS64<1>(att_acc, desc128(sX_u + 8192u + 96u),desc128(st + 16384u + 96u));
    asm volatile("wgmma.commit_group.sync.aligned;\n" ::: "memory");

    float4 xr8[FAST64 ? 1 : 8], g8[FAST64 ? 1 : 8], sc8[FAST64 ? 1 : 8], sh8[FAST64 ? 1 : 8];
    if constexpr (!FAST64) {
#pragma unroll
      for (int r = 0; r < 8; ++r) {
        const int row = a0 + cwarp * 8 + r;
        if (row < p.A) {
          const int pr = (row < p.q1) ? row : (row % p.q1);
          xr8[r] = reinterpret_cast<const float4*>(p.act + (size_t)row * 128)[lane];
          g8[r]  = __ldg(reinterpret_cast<const float4*>(p.gate + (size_t)pr * 128) + lane);
          sc8[r] = __ldg(reinterpret_cast<const float4*>(p.scale + (size_t)pr * 128) + lane);
          sh8[r] = __ldg(reinterpret_cast<const float4*>(p.shift + (size_t)pr * 128) + lane);
        } else {
          xr8[r] = g8[r] = sc8[r] = sh8[r] = make_float4(0.f, 0.f, 0.f, 0.f);
        }
      }
    }
    asm volatile("wgmma.wait_group.sync.aligned 0;\n" ::: "memory");
    fenceF(att_acc);
    const int wiw = cwarp & 3, g = lane >> 2, q = lane & 3;
    const int rA = wiw * 16 + g, rB = rA + 8;
    uint32_t* sAtt32 = reinterpret_cast<uint32_t*>(sAtt);
#pragma unroll
    for (int c = 0; c < 8; ++c) {
      const int u2_idx = (wg * 16) + ((c << 1) | (q >> 1));
      sAtt32[rA * 64 + ((u2_idx ^ (rA & 7)) << 1) + (q & 1)] = pack2h(att_acc[4 * c + 0], att_acc[4 * c + 1]);
      sAtt32[rB * 64 + ((u2_idx ^ (rB & 7)) << 1) + (q & 1)] = pack2h(att_acc[4 * c + 2], att_acc[4 * c + 3]);
    }
    asm volatile("barrier.cta.sync 1, 256;\n" ::: "memory");
    if (wg == 0 && lane == 0) barArrive(empty);
    const uint2* sAttU2 = reinterpret_cast<const uint2*>(sAtt);
    if constexpr (FAST64) {
      float4 vc[8];
      float red[8];
      auto stepResT = [&](auto rTag) {
        constexpr int r = decltype(rTag)::value;
        const int srow = cwarp * 8 + r;
        float4 v = ACT16_IN ? u2f4bf(aRaw16[r]) : aReg[r];
        if (liveOf(r)) {
          const float4 dv = u2f4(sAttU2[srow * 32 + (lane ^ (srow & 7))]);
          const float4 gv = COND16 ? u2f4h(selF(gPre16, rTag)) : selF(gPre, rTag);
          v.x += dv.x * gv.x; v.y += dv.y * gv.y; v.z += dv.z * gv.z; v.w += dv.w * gv.w;
          if (p.out) reinterpret_cast<float4*>(p.act + (size_t)rowOf(r) * 128)[lane] = v;
          else       aReg[r] = v;
        }
        vc[r] = v;
        red[r] = (v.x + v.y) + (v.z + v.w);
      };
      stepResT(std::integral_constant<int, 0>{}); stepResT(std::integral_constant<int, 1>{});
      stepResT(std::integral_constant<int, 2>{}); stepResT(std::integral_constant<int, 3>{});
      stepResT(std::integral_constant<int, 4>{}); stepResT(std::integral_constant<int, 5>{});
      stepResT(std::integral_constant<int, 6>{}); stepResT(std::integral_constant<int, 7>{});
#pragma unroll
      for (int o = 16; o; o >>= 1) {
#pragma unroll
        for (int r = 0; r < 8; ++r) red[r] += __shfl_xor_sync(~0u, red[r], o);
      }
#pragma unroll
      for (int r = 0; r < 8; ++r) {
        float4 v = vc[r];
        const float mean = red[r] * (1.f / 128.f);
        v.x -= mean; v.y -= mean; v.z -= mean; v.w -= mean;
        vc[r] = v;
        red[r] = (v.x * v.x + v.y * v.y) + (v.z * v.z + v.w * v.w);
      }
#pragma unroll
      for (int o = 16; o; o >>= 1) {
#pragma unroll
        for (int r = 0; r < 8; ++r) red[r] += __shfl_xor_sync(~0u, red[r], o);
      }
      auto storeXT = [&](auto rTag) {
        constexpr int r = decltype(rTag)::value;
        const int srow = cwarp * 8 + r;
        uint2 h2 = make_uint2(0u, 0u);
        if (liveOf(r)) {
          const float4 v = vc[r];
          float4 sc, sh;
          if constexpr (COND16) {
            const uint4 sp = selF(spPre16, rTag);
            sc = u2f4h(make_uint2(sp.x, sp.y)); sh = u2f4bf(make_uint2(sp.z, sp.w));
          } else {
            sc = selF(scPre, rTag); sh = selF(shPre, rTag);
          }
          const float inv = rsqrtf(red[r] * (1.f / 128.f) + p.eps);
          h2 = make_uint2(pack2h(sc.x * (v.x * inv) + sh.x, sc.y * (v.y * inv) + sh.y),
                          pack2h(sc.z * (v.z * inv) + sh.z, sc.w * (v.w * inv) + sh.w));
        }
        const uint32_t off = slab * 8192u + (uint32_t)srow * 128u + ((gran ^ ((uint32_t)srow & 7u)) << 4) + sub;
        *reinterpret_cast<uint2*>(sX + off) = h2;
      };
      storeXT(std::integral_constant<int, 0>{}); storeXT(std::integral_constant<int, 1>{});
      storeXT(std::integral_constant<int, 2>{}); storeXT(std::integral_constant<int, 3>{});
      storeXT(std::integral_constant<int, 4>{}); storeXT(std::integral_constant<int, 5>{});
      storeXT(std::integral_constant<int, 6>{}); storeXT(std::integral_constant<int, 7>{});
    } else {
#pragma unroll
      for (int r = 0; r < 8; ++r) {
        const int srow = cwarp * 8 + r;
        const int row = a0 + srow;
        uint2 h2 = make_uint2(0u, 0u);
        if (row < p.A) {
          float4 v = xr8[r];
          const float4 dv = u2f4(sAttU2[srow * 32 + (lane ^ (srow & 7))]), gv = g8[r];
          v.x += dv.x * gv.x; v.y += dv.y * gv.y; v.z += dv.z * gv.z; v.w += dv.w * gv.w;
          reinterpret_cast<float4*>(p.act + (size_t)row * 128)[lane] = v;
          float sum = (v.x + v.y) + (v.z + v.w);
#pragma unroll
          for (int o = 16; o; o >>= 1) { sum += __shfl_xor_sync(~0u, sum, o); }
          const float mean = sum * (1.f / 128.f);
          v.x -= mean; v.y -= mean; v.z -= mean; v.w -= mean;
          float ss = (v.x * v.x + v.y * v.y) + (v.z * v.z + v.w * v.w);
#pragma unroll
          for (int o = 16; o; o >>= 1) { ss += __shfl_xor_sync(~0u, ss, o); }
          const float inv = rsqrtf(ss * (1.f / 128.f) + p.eps);
          const float4 sc = sc8[r], sh = sh8[r];
          h2 = make_uint2(pack2h(sc.x * (v.x * inv) + sh.x, sc.y * (v.y * inv) + sh.y),
                          pack2h(sc.z * (v.z * inv) + sh.z, sc.w * (v.w * inv) + sh.w));
        }
        const uint32_t off = slab * 8192u + (uint32_t)srow * 128u + ((gran ^ ((uint32_t)srow & 7u)) << 4) + sub;
        *reinterpret_cast<uint2*>(sX + off) = h2;
      }
    }
  } else if constexpr (FAST64) {
    uint2 y8[8];
#pragma unroll
    for (int r = 0; r < 8; ++r) {
      y8[r] = liveOf(r) ? __ldg(reinterpret_cast<const uint2*>(p.y + (size_t)rowOf(r) * 128) + lane) : make_uint2(0u, 0u);
    }
    float4 vc[8];
    float red[8];
    auto stepRes = [&](auto rTag) {
      constexpr int r = decltype(rTag)::value;
      float4 v = ACT16_IN ? u2f4bf(aRaw16[r]) : aReg[r];
      if (liveOf(r)) {
        const float4 dv = u2f4(y8[r]);
        const float4 gv = COND16 ? u2f4h(selF(gPre16, rTag)) : selF(gPre, rTag);
        v.x += dv.x * gv.x; v.y += dv.y * gv.y; v.z += dv.z * gv.z; v.w += dv.w * gv.w;
        if (p.out) reinterpret_cast<float4*>(p.act + (size_t)rowOf(r) * 128)[lane] = v;
        else       aReg[r] = v;
      }
      vc[r] = v;
      red[r] = (v.x + v.y) + (v.z + v.w);
    };
    stepRes(std::integral_constant<int, 0>{}); stepRes(std::integral_constant<int, 1>{});
    stepRes(std::integral_constant<int, 2>{}); stepRes(std::integral_constant<int, 3>{});
    stepRes(std::integral_constant<int, 4>{}); stepRes(std::integral_constant<int, 5>{});
    stepRes(std::integral_constant<int, 6>{}); stepRes(std::integral_constant<int, 7>{});
#pragma unroll
    for (int o = 16; o; o >>= 1) {
#pragma unroll
      for (int r = 0; r < 8; ++r) red[r] += __shfl_xor_sync(~0u, red[r], o);
    }
#pragma unroll
    for (int r = 0; r < 8; ++r) {
      float4 v = vc[r];
      const float mean = red[r] * (1.f / 128.f);
      v.x -= mean; v.y -= mean; v.z -= mean; v.w -= mean;
      vc[r] = v;
      red[r] = (v.x * v.x + v.y * v.y) + (v.z * v.z + v.w * v.w);
    }
#pragma unroll
    for (int o = 16; o; o >>= 1) {
#pragma unroll
      for (int r = 0; r < 8; ++r) red[r] += __shfl_xor_sync(~0u, red[r], o);
    }
    auto storeX = [&](auto rTag) {
      constexpr int r = decltype(rTag)::value;
      const int srow = cwarp * 8 + r;
      uint2 h2 = make_uint2(0u, 0u);
      if (liveOf(r)) {
        const float4 v = vc[r];
        float4 sc, sh;
        if constexpr (COND16) {
          const uint4 sp = selF(spPre16, rTag);
          sc = u2f4h(make_uint2(sp.x, sp.y)); sh = u2f4bf(make_uint2(sp.z, sp.w));
        } else {
          sc = selF(scPre, rTag); sh = selF(shPre, rTag);
        }
        const float inv = rsqrtf(red[r] * (1.f / 128.f) + p.eps);
        h2 = make_uint2(pack2h(sc.x * (v.x * inv) + sh.x, sc.y * (v.y * inv) + sh.y),
                        pack2h(sc.z * (v.z * inv) + sh.z, sc.w * (v.w * inv) + sh.w));
      }
      const uint32_t off = slab * 8192u + (uint32_t)srow * 128u + ((gran ^ ((uint32_t)srow & 7u)) << 4) + sub;
      *reinterpret_cast<uint2*>(sX + off) = h2;
    };
    storeX(std::integral_constant<int, 0>{}); storeX(std::integral_constant<int, 1>{});
    storeX(std::integral_constant<int, 2>{}); storeX(std::integral_constant<int, 3>{});
    storeX(std::integral_constant<int, 4>{}); storeX(std::integral_constant<int, 5>{});
    storeX(std::integral_constant<int, 6>{}); storeX(std::integral_constant<int, 7>{});
  } else {
    float4 xr8[8], g8[8], sc8[8], sh8[8]; uint2 y8[8];
#pragma unroll
    for (int r = 0; r < 8; ++r) {
      const int row = a0 + cwarp * 8 + r;
      if (row < p.A) {
        const int pr = (row < p.q1) ? row : (row % p.q1);
        xr8[r] = reinterpret_cast<const float4*>(p.act + (size_t)row * 128)[lane];
        y8[r] = __ldg(reinterpret_cast<const uint2*>(p.y + (size_t)row * 128) + lane);
        g8[r] = __ldg(reinterpret_cast<const float4*>(p.gate + (size_t)pr * 128) + lane);
        sc8[r] = __ldg(reinterpret_cast<const float4*>(p.scale + (size_t)pr * 128) + lane);
        sh8[r] = __ldg(reinterpret_cast<const float4*>(p.shift + (size_t)pr * 128) + lane);
      } else {
        xr8[r] = g8[r] = sc8[r] = sh8[r] = make_float4(0.f, 0.f, 0.f, 0.f); y8[r] = make_uint2(0u, 0u);
      }
    }
#pragma unroll
    for (int r = 0; r < 8; ++r) {
      const int srow = cwarp * 8 + r;
      const int row = a0 + srow;
      uint2 h2 = make_uint2(0u, 0u);
      if (row < p.A) {
        float4 v = xr8[r];
        const float4 dv = u2f4(y8[r]), gv = g8[r];
        v.x += dv.x * gv.x; v.y += dv.y * gv.y; v.z += dv.z * gv.z; v.w += dv.w * gv.w;
        reinterpret_cast<float4*>(p.act + (size_t)row * 128)[lane] = v;
        float sum = (v.x + v.y) + (v.z + v.w);
#pragma unroll
        for (int o = 16; o; o >>= 1) { sum += __shfl_xor_sync(~0u, sum, o); }
        const float mean = sum * (1.f / 128.f);
        v.x -= mean; v.y -= mean; v.z -= mean; v.w -= mean;
        float ss = (v.x * v.x + v.y * v.y) + (v.z * v.z + v.w * v.w);
#pragma unroll
        for (int o = 16; o; o >>= 1) { ss += __shfl_xor_sync(~0u, ss, o); }
        const float inv = rsqrtf(ss * (1.f / 128.f) + p.eps);
        const float4 sc = sc8[r], sh = sh8[r];
        h2 = make_uint2(pack2h(sc.x * (v.x * inv) + sh.x, sc.y * (v.y * inv) + sh.y),
                        pack2h(sc.z * (v.z * inv) + sh.z, sc.w * (v.w * inv) + sh.w));
      }
      const uint32_t off = slab * 8192u + (uint32_t)srow * 128u + ((gran ^ ((uint32_t)srow & 7u)) << 4) + sub;
      *reinterpret_cast<uint2*>(sX + off) = h2;
    }
  }
  asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
  asm volatile("barrier.cta.sync 1, 256;\n" ::: "memory");

  float o[64];
#pragma unroll
  for (int i = 0; i < 64; ++i) { o[i] = 0.f; }

  float uv[32];
  auto issueUp = [&](float (&gv)[64], uint32_t st) {
    fenceF(gv);
    if constexpr (UP) { fenceF(uv); }
    asm volatile("wgmma.fence.sync.aligned;\n" ::: "memory");
    mmaSS128<0>(gv, desc128(sX_u + 0u),         desc128(st + 0u));
    mmaSS128<1>(gv, desc128(sX_u + 32u),        desc128(st + 32u));
    mmaSS128<1>(gv, desc128(sX_u + 64u),        desc128(st + 64u));
    mmaSS128<1>(gv, desc128(sX_u + 96u),        desc128(st + 96u));
    mmaSS128<1>(gv, desc128(sX_u + 8192u + 0u), desc128(st + 16384u + 0u));
    mmaSS128<1>(gv, desc128(sX_u + 8192u + 32u),desc128(st + 16384u + 32u));
    mmaSS128<1>(gv, desc128(sX_u + 8192u + 64u),desc128(st + 16384u + 64u));
    mmaSS128<1>(gv, desc128(sX_u + 8192u + 96u),desc128(st + 16384u + 96u));
    if constexpr (UP) {
      const uint32_t su0 = st + (uint32_t)affn90::STG_B;
      mmaSS64<0>(uv, desc128(sX_u + 0u),         desc128(su0 + 0u));
      mmaSS64<1>(uv, desc128(sX_u + 32u),        desc128(su0 + 32u));
      mmaSS64<1>(uv, desc128(sX_u + 64u),        desc128(su0 + 64u));
      mmaSS64<1>(uv, desc128(sX_u + 96u),        desc128(su0 + 96u));
      mmaSS64<1>(uv, desc128(sX_u + 8192u + 0u), desc128(su0 + 8192u + 0u));
      mmaSS64<1>(uv, desc128(sX_u + 8192u + 32u),desc128(su0 + 8192u + 32u));
      mmaSS64<1>(uv, desc128(sX_u + 8192u + 64u),desc128(su0 + 8192u + 64u));
      mmaSS64<1>(uv, desc128(sX_u + 8192u + 96u),desc128(su0 + 8192u + 96u));
    }
    asm volatile("wgmma.commit_group.sync.aligned;\n" ::: "memory");
  };

  if (wg < p.nChunks) {
    float gv[64];
    int h = wg, hi = h + (HAS_TR2 ? 1 : 0), s = hi % NST;
    barWait(full + s, (hi / NST) & 1);
    issueUp(gv, su(sStg + s * STG_B));
    asm volatile("wgmma.wait_group.sync.aligned 0;\n" ::: "memory");
    for (; h < p.nChunks; h += 2) {
      fenceF(gv);
      if constexpr (UP) { fenceF(uv); }
      uint32_t ha[16];
#pragma unroll
      for (int ks = 0; ks < 4; ++ks) {
        const int c0 = 2 * ks, c1 = 2 * ks + 1;
        auto sw = [&](int c, int k) { const float g = gv[4 * c + k], r = g * sigm(g) * gv[32 + 4 * c + k]; if constexpr (UP) { return r * uv[4 * c + k]; } else { return r; } };
        ha[4 * ks + 0] = pack2h(sw(c0, 0), sw(c0, 1));
        ha[4 * ks + 1] = pack2h(sw(c0, 2), sw(c0, 3));
        ha[4 * ks + 2] = pack2h(sw(c1, 0), sw(c1, 1));
        ha[4 * ks + 3] = pack2h(sw(c1, 2), sw(c1, 3));
      }
      const uint32_t wdn = su(sStg + s * STG_B) + WUP_B;
      fenceR(ha); fenceF(o);
      asm volatile("wgmma.fence.sync.aligned;\n" ::: "memory");
      mmaRS128<1>(o, ha + 0, desc128(wdn + 0u));
      mmaRS128<1>(o, ha + 4, desc128(wdn + 32u));
      mmaRS128<1>(o, ha + 8, desc128(wdn + 64u));
      mmaRS128<1>(o, ha + 12, desc128(wdn + 96u));
      asm volatile("wgmma.commit_group.sync.aligned;\n" ::: "memory");
      const int hn = h + 2;
      if (hn < p.nChunks) {
        const int hni = hn + (HAS_TR2 ? 1 : 0), sn = hni % NST;
        barWait(full + sn, (hni / NST) & 1);
        issueUp(gv, su(sStg + sn * STG_B));
        asm volatile("wgmma.wait_group.sync.aligned 1;\n" ::: "memory");
        fenceF(o);
        if (lane == 0) barArrive(empty + s);
        asm volatile("wgmma.wait_group.sync.aligned 0;\n" ::: "memory");
        s = sn;
      } else {
        asm volatile("wgmma.wait_group.sync.aligned 0;\n" ::: "memory");
        fenceF(o);
        if (lane == 0) barArrive(empty + s);
      }
    }
  }
  asm volatile("barrier.cta.sync 1, 256;\n" ::: "memory");
  constexpr int OSTR = 132;
  float* sO0 = reinterpret_cast<float*>(smem);
  float* sO1 = sO0 + 64 * OSTR;
  float* myO = wg ? sO1 : sO0;
  const int wiw = cwarp & 3, g = lane >> 2, q = lane & 3;
  const int rA = wiw * 16 + g, rB = rA + 8;
#pragma unroll
  for (int c = 0; c < 16; ++c) {
    const int col = 8 * c + 2 * q;
    *reinterpret_cast<float2*>(myO + rA * OSTR + col) = make_float2(o[4 * c + 0], o[4 * c + 1]);
    *reinterpret_cast<float2*>(myO + rB * OSTR + col) = make_float2(o[4 * c + 2], o[4 * c + 3]);
  }
  asm volatile("barrier.cta.sync 1, 256;\n" ::: "memory");
  if constexpr (FAST64) {
    if (!p.out) {
      float4 tg3[(S5 && !COND16) ? 3 : 1]; uint2 tg3_16[(S5 && COND16) ? 3 : 1]; float pm3[S5 ? 3 : 1];
      if constexpr (S5) {
#pragma unroll
        for (int d = 0; d < 3; ++d) {
          const int pr = pos0 + d;
          if ((!G306B || d < 2 || s0 >= 3) && pr < p.q1) {
            if constexpr (COND16) tg3_16[d] = __ldg(reinterpret_cast<const uint2*>(p.tg16 + (size_t)pr * 128) + lane);
            else tg3[d] = __ldg(reinterpret_cast<const float4*>(p.tg + (size_t)pr * 128) + lane);
            pm3[d] = p.postMask ? __ldg(p.postMask + pr) : 1.f;
          } else {
            if constexpr (COND16) tg3_16[d] = make_uint2(0u, 0u);
            else tg3[d] = make_float4(0.f, 0.f, 0.f, 0.f);
            pm3[d] = 1.f;
          }
        }
      }
      auto epiStep = [&](auto rTag) {
        constexpr int r = decltype(rTag)::value;
        const int srow = cwarp * 8 + r;
        if (liveOf(r)) {
          const int row = rowOf(r);
          const float4 o0 = reinterpret_cast<const float4*>(sO0 + srow * OSTR)[lane];
          const float4 o1 = reinterpret_cast<const float4*>(sO1 + srow * OSTR)[lane];
          float4 xv = aReg[r];
          float4 tgv; float pmv = 1.f;
          if constexpr (S5) {
            tgv = COND16 ? u2f4h(selF(tg3_16, rTag)) : selF(tg3, rTag); pmv = selF(pm3, rTag);
          } else {
            const unsigned u = (unsigned)row - __umulhi((unsigned)row, p.invQ) * (unsigned)p.q1;
            const int pr = (row < p.q1) ? row : (int)(u >= (unsigned)p.q1 ? u - (unsigned)p.q1 : u);
            tgv = __ldg(reinterpret_cast<const float4*>(p.tg + (size_t)pr * 128) + lane);
            if (p.postMask) pmv = __ldg(p.postMask + pr);
          }
          if (p.roundOut) {
            const __half2 q0 = __floats2half2_rn(o0.x + o1.x, o0.y + o1.y), q1 = __floats2half2_rn(o0.z + o1.z, o0.w + o1.w);
            const float2 f0 = __half22float2(q0), f1 = __half22float2(q1);
            xv.x += f0.x * tgv.x; xv.y += f0.y * tgv.y; xv.z += f1.x * tgv.z; xv.w += f1.y * tgv.w;
          } else {
            xv.x += (o0.x + o1.x) * tgv.x; xv.y += (o0.y + o1.y) * tgv.y;
            xv.z += (o0.z + o1.z) * tgv.z; xv.w += (o0.w + o1.w) * tgv.w;
          }
          if (p.postMask) { xv.x *= pmv; xv.y *= pmv; xv.z *= pmv; xv.w *= pmv; }
          if constexpr (ACT16_OUT) {
            reinterpret_cast<uint2*>(p.actOut16 + (size_t)row * 128)[lane] = f4u2bf(xv);
          } else if (p.act) {
            reinterpret_cast<float4*>(p.act + (size_t)row * 128)[lane] = xv;
          }
          if (p.act16Out) {
            const __half2 h0 = __floats2half2_rn(xv.x, xv.y), h1 = __floats2half2_rn(xv.z, xv.w);
            reinterpret_cast<uint2*>(p.act16Out + (size_t)row * 128)[lane] =
                make_uint2(*reinterpret_cast<const unsigned*>(&h0), *reinterpret_cast<const unsigned*>(&h1));
          }
        }
      };
      epiStep(std::integral_constant<int, 0>{}); epiStep(std::integral_constant<int, 1>{});
      epiStep(std::integral_constant<int, 2>{}); epiStep(std::integral_constant<int, 3>{});
      epiStep(std::integral_constant<int, 4>{}); epiStep(std::integral_constant<int, 5>{});
      epiStep(std::integral_constant<int, 6>{}); epiStep(std::integral_constant<int, 7>{});
    } else {
#pragma unroll
      for (int r = 0; r < 8; ++r) {
        const int srow = cwarp * 8 + r;
        if (liveOf(r)) {
          const int row = rowOf(r);
          const float4 o0 = reinterpret_cast<const float4*>(sO0 + srow * OSTR)[lane];
          const float4 o1 = reinterpret_cast<const float4*>(sO1 + srow * OSTR)[lane];
          const __half2 q0 = __floats2half2_rn(o0.x + o1.x, o0.y + o1.y), q1 = __floats2half2_rn(o0.z + o1.z, o0.w + o1.w);
          reinterpret_cast<uint2*>(p.out + (size_t)row * 128)[lane] =
              make_uint2(*reinterpret_cast<const unsigned*>(&q0), *reinterpret_cast<const unsigned*>(&q1));
        }
      }
    }
  } else {
#pragma unroll
  for (int r = 0; r < 8; ++r) {
    const int srow = cwarp * 8 + r;
    const int row = a0 + srow;
    if (row < p.A) {
      const float4 o0 = reinterpret_cast<const float4*>(sO0 + srow * OSTR)[lane];
      const float4 o1 = reinterpret_cast<const float4*>(sO1 + srow * OSTR)[lane];
      if (p.out) {
        const __half2 q0 = __floats2half2_rn(o0.x + o1.x, o0.y + o1.y), q1 = __floats2half2_rn(o0.z + o1.z, o0.w + o1.w);
        reinterpret_cast<uint2*>(p.out + (size_t)row * 128)[lane] =
            make_uint2(*reinterpret_cast<const unsigned*>(&q0), *reinterpret_cast<const unsigned*>(&q1));
      } else {
        const int pr = (row < p.q1) ? row : (row % p.q1);
        float4 xv = reinterpret_cast<const float4*>(p.act + (size_t)row * 128)[lane];
        const float4 tgv = __ldg(reinterpret_cast<const float4*>(p.tg + (size_t)pr * 128) + lane);
        if (p.roundOut) {
          const __half2 q0 = __floats2half2_rn(o0.x + o1.x, o0.y + o1.y), q1 = __floats2half2_rn(o0.z + o1.z, o0.w + o1.w);
          const float2 f0 = __half22float2(q0), f1 = __half22float2(q1);
          xv.x += f0.x * tgv.x; xv.y += f0.y * tgv.y; xv.z += f1.x * tgv.z; xv.w += f1.y * tgv.w;
        } else {
          xv.x += (o0.x + o1.x) * tgv.x; xv.y += (o0.y + o1.y) * tgv.y;
          xv.z += (o0.z + o1.z) * tgv.z; xv.w += (o0.w + o1.w) * tgv.w;
        }
        if (p.postMask) {
          const float m = __ldg(p.postMask + pr);
          xv.x *= m; xv.y *= m; xv.z *= m; xv.w *= m;
        }
        reinterpret_cast<float4*>(p.act + (size_t)row * 128)[lane] = xv;
        if (p.act16Out) {
          const __half2 h0 = __floats2half2_rn(xv.x, xv.y), h1 = __floats2half2_rn(xv.z, xv.w);
          reinterpret_cast<uint2*>(p.act16Out + (size_t)row * 128)[lane] =
              make_uint2(*reinterpret_cast<const unsigned*>(&h0), *reinterpret_cast<const unsigned*>(&h1));
        }
      }
    }
  }
  }
#else
  if (threadIdx.x == 0) __trap();
#endif
}

// (fable #538) atomFfn90LnK<false, true, true, true, true, true, ACT16_IN, true> on the fold path (p.out == nullptr), followed on
// the same 64 rows by the NEXT block's atomQkv90LnK<false, true, true, true, true, true>: the bf16 rows this kernel has just
// stored are normed (q and k AdaLN) from the registers, and the two warpgroups run the four projections (WG0: Q then K,
// WG1: gate then V). The Qkv weights ride the Ffn's staging ring: Q / gate / K / V at 80 / 112 / 144 / 176 KiB, asked for
// as slots 1, 2, 3 are drained. Same arithmetic, the same rounding points and the same stores as the two kernels.
#if LF_ATOM_ZQK90
template <bool ACT16_IN, bool ZQK = false>
#else
template <bool ACT16_IN>
#endif
__global__ void __launch_bounds__(384, 1) atomFfnQkv90LnK(const __grid_constant__ LnQParams p) {
  // (ChatGPT #686: the launcher fuses only calls without out / act16Out, so their store arms are dropped here)
  constexpr bool HAS_OUT = false, HAS_ACT16 = false;
#if LF_TRI90
  constexpr bool UP = false, HAS_TR2 = true, FAST64 = true, S5 = true, G306B = true, COND16 = true, ACT16_OUT = true;
  constexpr int QW_O = SX_B + affn90::STG_B + 16384;      // (80 KiB: the Q weights, then gate, K, V, 32 KiB each)
  static_assert(!FAST64 || !UP, "atomFfn90LnK FAST64 requires !UP");
  static_assert(!S5 || FAST64, "atomFfn90LnK S5 requires FAST64");
  extern __shared__ __align__(1024) uint8_t smem[];
  uint8_t* sX = smem;
  uint8_t* sStg = smem + SX_B;
  constexpr int NST = UP ? 3 : 4, STG_B = affn90::STG_B + (UP ? 16384 : 0);
  constexpr int O_ATT = SX_B + NST * STG_B;
  constexpr int O_BARS = O_ATT + (HAS_TR2 ? SX_B : 0);
  static_assert(O_BARS + 256 <= 232448 && 64 * 132 * 4 * 2 <= O_BARS, "atomFfn90LnK shared memory");
  uint8_t* sAtt = smem + O_ATT;
  uint64_t* full = reinterpret_cast<uint64_t*>(smem + O_BARS);
  uint64_t* empty = full + NST;
  uint64_t* fullQ = empty + NST;
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, wg_all = tid >> 7;
  if (tid == 0) {
    if constexpr (FAST64) asm volatile("prefetch.tensormap [%0];\n prefetch.tensormap [%1];\n" :: "l"(&p.tm_up), "l"(&p.tm_dn));
#pragma unroll
    for (int s = 0; s < NST; ++s) { barInit(full + s, 1); barInit(empty + s, 4); }
#pragma unroll
    for (int s = 0; s < 4; ++s) { barInit(fullQ + s, 1); }
    asm volatile("prefetch.tensormap [%0];\n" :: "l"(&p.tm_w));
    asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory");
  }
  __syncthreads();
  if (wg_all == 0) {
    asm volatile("setmaxnreg.dec.sync.aligned.u32 24;\n" ::: "memory");
    if (warp == 0 && lane == 0) {
      if constexpr (HAS_TR2) {
        const uint32_t st = su(sStg);
        barExpect(full, WUP_B);
        tma3(st, &p.tm_up, full, 0, 0, 0);
        tma3(st + 16384u, &p.tm_up, full, 64, 0, 0);
      }
      for (int h = 0; h < p.nChunks; ++h) {
        const int hi = h + (HAS_TR2 ? 1 : 0);
        const int s = hi % NST, u = hi / NST;
        if (u > 0) barWait(empty + s, (u - 1) & 1);
        const uint32_t st = su(sStg + s * STG_B);
        barExpect(full + s, STG_B);
        tma3(st, &p.tm_up, full + s, 0, 0, hi);
        tma3(st + 16384u, &p.tm_up, full + s, 64, 0, hi);
        tma3(st + WUP_B, &p.tm_dn, full + s, 0, 0, h);
        if constexpr (UP) {
          tma3(st + (uint32_t)affn90::STG_B, &p.tm_u, full + s, 0, 0, h);
          tma3(st + (uint32_t)affn90::STG_B + 8192u, &p.tm_u, full + s, 64, 0, h);
        }
      }
      {   // the next Qkv's weights into the drained slots (slot 1 = chunk 0, slot 2 = chunk 1, slot 3 = chunk 2)
        const uint32_t wq0 = su(smem) + (uint32_t)QW_O;
#if LF_ATOM_ZQK90
        if constexpr (ZQK) {
          barWait(empty + 1, 0);
          barExpect(fullQ + 0, WUP_B);
          tma3(wq0, &p.tm_w, fullQ + 0, 0, 0, 1);
          tma3(wq0 + 16384u, &p.tm_w, fullQ + 0, 64, 0, 1);
          barWait(empty + 2, 0);
          barExpect(fullQ + 1, WUP_B);
          tma3(wq0 + 32768u, &p.tm_w, fullQ + 1, 0, 0, 3);
          tma3(wq0 + 49152u, &p.tm_w, fullQ + 1, 64, 0, 3);
        } else {
#endif
        barWait(empty + 1, 0);
        barExpect(fullQ + 0, WUP_B);
        tma3(wq0, &p.tm_w, fullQ + 0, 0, 0, 0);
        tma3(wq0 + 16384u, &p.tm_w, fullQ + 0, 64, 0, 0);
        barWait(empty + 2, 0);
        barExpect(fullQ + 1, WUP_B);
        tma3(wq0 + 32768u, &p.tm_w, fullQ + 1, 0, 0, 1);
        tma3(wq0 + 49152u, &p.tm_w, fullQ + 1, 64, 0, 1);
        barWait(empty + 3, 0);
        barExpect(fullQ + 2, WUP_B);
        tma3(wq0 + 65536u, &p.tm_w, fullQ + 2, 0, 0, 2);
        tma3(wq0 + 81920u, &p.tm_w, fullQ + 2, 64, 0, 2);
        barExpect(fullQ + 3, WUP_B);
        tma3(wq0 + 98304u, &p.tm_w, fullQ + 3, 0, 0, 3);
        tma3(wq0 + 114688u, &p.tm_w, fullQ + 3, 64, 0, 3);
#if LF_ATOM_ZQK90
        }
#endif
      }
    }
    return;
  }
  asm volatile("setmaxnreg.inc.sync.aligned.u32 240;\n" ::: "memory");
  const int wg = __shfl_sync(~0u, wg_all - 1, 0), cwarp = warp - 4;
  const int a0 = (int)blockIdx.x * 64;
  const uint32_t sX_u = su(sX);
  const uint32_t slab = (uint32_t)(lane >> 4), col8 = (uint32_t)(lane & 15);
  const uint32_t gran = col8 >> 1, sub = (col8 & 1u) << 3;

  constexpr int NC = S5 ? 3 : 8;
  const int idx0 = a0 + cwarp * 8;
  const int pos0 = S5 ? (idx0 / 5) : 0;
  const int s0   = S5 ? (idx0 - pos0 * 5) : 0;
  auto dpOf = [&](int r) {
    if constexpr (S5) {
      const int off = s0 + r;
      return (off >= 10) ? 2 : (off >= 5) ? 1 : 0;
    } else {
      return r;
    }
  };
  auto posOf = [&](int r) { return S5 ? (pos0 + dpOf(r)) : 0; };
  auto rowOf = [&](int r) {
    if constexpr (S5) {
      const int off = s0 + r, dp = (off >= 10) ? 2 : (off >= 5) ? 1 : 0, samp = off - dp * 5;
      return samp * p.q1 + pos0 + dp;
    } else {
      return idx0 + r;
    }
  };
  auto liveOf = [&](int r) { return S5 ? (idx0 < p.A) : (idx0 + r < p.A); };
  auto selF = [&](const auto& arr, auto rTag) {
    constexpr int r = decltype(rTag)::value;
    if constexpr (!S5) return arr[r];
    else if constexpr (r % 5 == 0) return arr[r / 5];
    else return (s0 >= 5 - (r % 5)) ? arr[r / 5 + 1] : arr[r / 5];
  };
  float4 aReg[FAST64 ? 8 : 1];
  uint2 aRaw16[(FAST64 && ACT16_IN) ? 8 : 1];
  float4 gPre[(FAST64 && !COND16) ? NC : 1], scPre[(FAST64 && !COND16) ? NC : 1], shPre[(FAST64 && !COND16) ? NC : 1];
  uint2 gPre16[(FAST64 && COND16) ? NC : 1];
  uint4 spPre16[(FAST64 && COND16) ? NC : 1];
  if constexpr (FAST64) {
#pragma unroll
    for (int r = 0; r < 8; ++r) {
      if constexpr (ACT16_IN) {
        aRaw16[r] = liveOf(r) ? __ldca(reinterpret_cast<const uint2*>(p.actIn16 + (size_t)rowOf(r) * 128) + lane) : make_uint2(0u, 0u);
      } else {
        aReg[r] = liveOf(r) ? __ldca(reinterpret_cast<const float4*>(p.act + (size_t)rowOf(r) * 128) + lane) : make_float4(0.f, 0.f, 0.f, 0.f);
      }
    }
    if constexpr (S5) {
#pragma unroll
      for (int d = 0; d < 3; ++d) {
        const int pr = pos0 + d;
        if ((!G306B || d < 2 || s0 >= 3) && pr < p.q1) {
          if constexpr (COND16) {
            gPre16[d] = __ldca(reinterpret_cast<const uint2*>(p.gate16 + (size_t)pr * 128) + lane);
            spPre16[d] = __ldca(p.scSh16 + (size_t)pr * 32 + lane);
          } else {
            gPre[d]  = __ldca(reinterpret_cast<const float4*>(p.gate  + (size_t)pr * 128) + lane);
            scPre[d] = __ldca(reinterpret_cast<const float4*>(p.scale + (size_t)pr * 128) + lane);
            shPre[d] = __ldca(reinterpret_cast<const float4*>(p.shift + (size_t)pr * 128) + lane);
          }
        } else {
          if constexpr (COND16) { gPre16[d] = make_uint2(0u, 0u); spPre16[d] = make_uint4(0u, 0u, 0u, 0u); }
          else { gPre[d] = scPre[d] = shPre[d] = make_float4(0.f, 0.f, 0.f, 0.f); }
        }
      }
    } else {
#pragma unroll
      for (int r = 0; r < 8; ++r) {
        const int row = idx0 + r;
        if (row < p.A) {
          const unsigned u = (unsigned)row - __umulhi((unsigned)row, p.invQ) * (unsigned)p.q1;
          const int pr = (row < p.q1) ? row : (int)(u >= (unsigned)p.q1 ? u - (unsigned)p.q1 : u);
          gPre[r]  = __ldca(reinterpret_cast<const float4*>(p.gate  + (size_t)pr * 128) + lane);
          scPre[r] = __ldca(reinterpret_cast<const float4*>(p.scale + (size_t)pr * 128) + lane);
          shPre[r] = __ldca(reinterpret_cast<const float4*>(p.shift + (size_t)pr * 128) + lane);
        } else {
          gPre[r] = scPre[r] = shPre[r] = make_float4(0.f, 0.f, 0.f, 0.f);
        }
      }
    }
    PDL_WAIT();
    PDL_TRIGGER();
  }

  if constexpr (HAS_TR2) {
    // Load gathered (p.y) -> sX (SWIZZLE_128B); BOTH WGs run mmaSS64 in parallel (0 C7518!)
    uint2 y8[8];
#pragma unroll
    for (int r = 0; r < 8; ++r) {
      y8[r] = liveOf(r) ? __ldg(reinterpret_cast<const uint2*>(p.y + (size_t)rowOf(r) * 128) + lane) : make_uint2(0u, 0u);
    }
#pragma unroll
    for (int r = 0; r < 8; ++r) {
      const int srow = cwarp * 8 + r;
      const uint32_t off = slab * 8192u + (uint32_t)srow * 128u + ((gran ^ ((uint32_t)srow & 7u)) << 4) + sub;
      *reinterpret_cast<uint2*>(sX + off) = y8[r];
    }
    asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
    asm volatile("barrier.cta.sync 1, 256;\n" ::: "memory");

    barWait(full, 0);
    const uint32_t st = su(sStg) + (uint32_t)wg * 8192u;
    float att_acc[32];
    fenceF(att_acc);
    asm volatile("wgmma.fence.sync.aligned;\n" ::: "memory");
    mmaSS64<0>(att_acc, desc128(sX_u + 0u),         desc128(st + 0u));
    mmaSS64<1>(att_acc, desc128(sX_u + 32u),        desc128(st + 32u));
    mmaSS64<1>(att_acc, desc128(sX_u + 64u),        desc128(st + 64u));
    mmaSS64<1>(att_acc, desc128(sX_u + 96u),        desc128(st + 96u));
    mmaSS64<1>(att_acc, desc128(sX_u + 8192u + 0u), desc128(st + 16384u + 0u));
    mmaSS64<1>(att_acc, desc128(sX_u + 8192u + 32u),desc128(st + 16384u + 32u));
    mmaSS64<1>(att_acc, desc128(sX_u + 8192u + 64u),desc128(st + 16384u + 64u));
    mmaSS64<1>(att_acc, desc128(sX_u + 8192u + 96u),desc128(st + 16384u + 96u));
    asm volatile("wgmma.commit_group.sync.aligned;\n" ::: "memory");

    float4 xr8[FAST64 ? 1 : 8], g8[FAST64 ? 1 : 8], sc8[FAST64 ? 1 : 8], sh8[FAST64 ? 1 : 8];
    if constexpr (!FAST64) {
#pragma unroll
      for (int r = 0; r < 8; ++r) {
        const int row = a0 + cwarp * 8 + r;
        if (row < p.A) {
          const int pr = (row < p.q1) ? row : (row % p.q1);
          xr8[r] = reinterpret_cast<const float4*>(p.act + (size_t)row * 128)[lane];
          g8[r]  = __ldg(reinterpret_cast<const float4*>(p.gate + (size_t)pr * 128) + lane);
          sc8[r] = __ldg(reinterpret_cast<const float4*>(p.scale + (size_t)pr * 128) + lane);
          sh8[r] = __ldg(reinterpret_cast<const float4*>(p.shift + (size_t)pr * 128) + lane);
        } else {
          xr8[r] = g8[r] = sc8[r] = sh8[r] = make_float4(0.f, 0.f, 0.f, 0.f);
        }
      }
    }
    asm volatile("wgmma.wait_group.sync.aligned 0;\n" ::: "memory");
    fenceF(att_acc);
    const int wiw = cwarp & 3, g = lane >> 2, q = lane & 3;
    const int rA = wiw * 16 + g, rB = rA + 8;
    uint32_t* sAtt32 = reinterpret_cast<uint32_t*>(sAtt);
#pragma unroll
    for (int c = 0; c < 8; ++c) {
      const int u2_idx = (wg * 16) + ((c << 1) | (q >> 1));
      sAtt32[rA * 64 + ((u2_idx ^ (rA & 7)) << 1) + (q & 1)] = pack2h(att_acc[4 * c + 0], att_acc[4 * c + 1]);
      sAtt32[rB * 64 + ((u2_idx ^ (rB & 7)) << 1) + (q & 1)] = pack2h(att_acc[4 * c + 2], att_acc[4 * c + 3]);
    }
    asm volatile("barrier.cta.sync 1, 256;\n" ::: "memory");
    if (wg == 0 && lane == 0) barArrive(empty);
    const uint2* sAttU2 = reinterpret_cast<const uint2*>(sAtt);
    if constexpr (FAST64) {
      float4 vc[8];
      float red[8];
      auto stepResT = [&](auto rTag) {
        constexpr int r = decltype(rTag)::value;
        const int srow = cwarp * 8 + r;
        float4 v = ACT16_IN ? u2f4bf(aRaw16[r]) : aReg[r];
        if (liveOf(r)) {
          const float4 dv = u2f4(sAttU2[srow * 32 + (lane ^ (srow & 7))]);
          const float4 gv = COND16 ? u2f4h(selF(gPre16, rTag)) : selF(gPre, rTag);
          v.x += dv.x * gv.x; v.y += dv.y * gv.y; v.z += dv.z * gv.z; v.w += dv.w * gv.w;
          if (HAS_OUT) reinterpret_cast<float4*>(p.act + (size_t)rowOf(r) * 128)[lane] = v;
          else       aReg[r] = v;
        }
        vc[r] = v;
        red[r] = (v.x + v.y) + (v.z + v.w);
      };
      stepResT(std::integral_constant<int, 0>{}); stepResT(std::integral_constant<int, 1>{});
      stepResT(std::integral_constant<int, 2>{}); stepResT(std::integral_constant<int, 3>{});
      stepResT(std::integral_constant<int, 4>{}); stepResT(std::integral_constant<int, 5>{});
      stepResT(std::integral_constant<int, 6>{}); stepResT(std::integral_constant<int, 7>{});
#pragma unroll
      for (int o = 16; o; o >>= 1) {
#pragma unroll
        for (int r = 0; r < 8; ++r) red[r] += __shfl_xor_sync(~0u, red[r], o);
      }
#pragma unroll
      for (int r = 0; r < 8; ++r) {
        float4 v = vc[r];
        const float mean = red[r] * (1.f / 128.f);
        v.x -= mean; v.y -= mean; v.z -= mean; v.w -= mean;
        vc[r] = v;
        red[r] = (v.x * v.x + v.y * v.y) + (v.z * v.z + v.w * v.w);
      }
#pragma unroll
      for (int o = 16; o; o >>= 1) {
#pragma unroll
        for (int r = 0; r < 8; ++r) red[r] += __shfl_xor_sync(~0u, red[r], o);
      }
      auto storeXT = [&](auto rTag) {
        constexpr int r = decltype(rTag)::value;
        const int srow = cwarp * 8 + r;
        uint2 h2 = make_uint2(0u, 0u);
        if (liveOf(r)) {
          const float4 v = vc[r];
          float4 sc, sh;
          if constexpr (COND16) {
            const uint4 sp = selF(spPre16, rTag);
            sc = u2f4h(make_uint2(sp.x, sp.y)); sh = u2f4bf(make_uint2(sp.z, sp.w));
          } else {
            sc = selF(scPre, rTag); sh = selF(shPre, rTag);
          }
          const float inv = rsqrtf(red[r] * (1.f / 128.f) + p.eps);
          h2 = make_uint2(pack2h(sc.x * (v.x * inv) + sh.x, sc.y * (v.y * inv) + sh.y),
                          pack2h(sc.z * (v.z * inv) + sh.z, sc.w * (v.w * inv) + sh.w));
        }
        const uint32_t off = slab * 8192u + (uint32_t)srow * 128u + ((gran ^ ((uint32_t)srow & 7u)) << 4) + sub;
        *reinterpret_cast<uint2*>(sX + off) = h2;
      };
      storeXT(std::integral_constant<int, 0>{}); storeXT(std::integral_constant<int, 1>{});
      storeXT(std::integral_constant<int, 2>{}); storeXT(std::integral_constant<int, 3>{});
      storeXT(std::integral_constant<int, 4>{}); storeXT(std::integral_constant<int, 5>{});
      storeXT(std::integral_constant<int, 6>{}); storeXT(std::integral_constant<int, 7>{});
    } else {
#pragma unroll
      for (int r = 0; r < 8; ++r) {
        const int srow = cwarp * 8 + r;
        const int row = a0 + srow;
        uint2 h2 = make_uint2(0u, 0u);
        if (row < p.A) {
          float4 v = xr8[r];
          const float4 dv = u2f4(sAttU2[srow * 32 + (lane ^ (srow & 7))]), gv = g8[r];
          v.x += dv.x * gv.x; v.y += dv.y * gv.y; v.z += dv.z * gv.z; v.w += dv.w * gv.w;
          reinterpret_cast<float4*>(p.act + (size_t)row * 128)[lane] = v;
          float sum = (v.x + v.y) + (v.z + v.w);
#pragma unroll
          for (int o = 16; o; o >>= 1) { sum += __shfl_xor_sync(~0u, sum, o); }
          const float mean = sum * (1.f / 128.f);
          v.x -= mean; v.y -= mean; v.z -= mean; v.w -= mean;
          float ss = (v.x * v.x + v.y * v.y) + (v.z * v.z + v.w * v.w);
#pragma unroll
          for (int o = 16; o; o >>= 1) { ss += __shfl_xor_sync(~0u, ss, o); }
          const float inv = rsqrtf(ss * (1.f / 128.f) + p.eps);
          const float4 sc = sc8[r], sh = sh8[r];
          h2 = make_uint2(pack2h(sc.x * (v.x * inv) + sh.x, sc.y * (v.y * inv) + sh.y),
                          pack2h(sc.z * (v.z * inv) + sh.z, sc.w * (v.w * inv) + sh.w));
        }
        const uint32_t off = slab * 8192u + (uint32_t)srow * 128u + ((gran ^ ((uint32_t)srow & 7u)) << 4) + sub;
        *reinterpret_cast<uint2*>(sX + off) = h2;
      }
    }
  } else if constexpr (FAST64) {
    uint2 y8[8];
#pragma unroll
    for (int r = 0; r < 8; ++r) {
      y8[r] = liveOf(r) ? __ldg(reinterpret_cast<const uint2*>(p.y + (size_t)rowOf(r) * 128) + lane) : make_uint2(0u, 0u);
    }
    float4 vc[8];
    float red[8];
    auto stepRes = [&](auto rTag) {
      constexpr int r = decltype(rTag)::value;
      float4 v = ACT16_IN ? u2f4bf(aRaw16[r]) : aReg[r];
      if (liveOf(r)) {
        const float4 dv = u2f4(y8[r]);
        const float4 gv = COND16 ? u2f4h(selF(gPre16, rTag)) : selF(gPre, rTag);
        v.x += dv.x * gv.x; v.y += dv.y * gv.y; v.z += dv.z * gv.z; v.w += dv.w * gv.w;
        if (HAS_OUT) reinterpret_cast<float4*>(p.act + (size_t)rowOf(r) * 128)[lane] = v;
        else       aReg[r] = v;
      }
      vc[r] = v;
      red[r] = (v.x + v.y) + (v.z + v.w);
    };
    stepRes(std::integral_constant<int, 0>{}); stepRes(std::integral_constant<int, 1>{});
    stepRes(std::integral_constant<int, 2>{}); stepRes(std::integral_constant<int, 3>{});
    stepRes(std::integral_constant<int, 4>{}); stepRes(std::integral_constant<int, 5>{});
    stepRes(std::integral_constant<int, 6>{}); stepRes(std::integral_constant<int, 7>{});
#pragma unroll
    for (int o = 16; o; o >>= 1) {
#pragma unroll
      for (int r = 0; r < 8; ++r) red[r] += __shfl_xor_sync(~0u, red[r], o);
    }
#pragma unroll
    for (int r = 0; r < 8; ++r) {
      float4 v = vc[r];
      const float mean = red[r] * (1.f / 128.f);
      v.x -= mean; v.y -= mean; v.z -= mean; v.w -= mean;
      vc[r] = v;
      red[r] = (v.x * v.x + v.y * v.y) + (v.z * v.z + v.w * v.w);
    }
#pragma unroll
    for (int o = 16; o; o >>= 1) {
#pragma unroll
      for (int r = 0; r < 8; ++r) red[r] += __shfl_xor_sync(~0u, red[r], o);
    }
    auto storeX = [&](auto rTag) {
      constexpr int r = decltype(rTag)::value;
      const int srow = cwarp * 8 + r;
      uint2 h2 = make_uint2(0u, 0u);
      if (liveOf(r)) {
        const float4 v = vc[r];
        float4 sc, sh;
        if constexpr (COND16) {
          const uint4 sp = selF(spPre16, rTag);
          sc = u2f4h(make_uint2(sp.x, sp.y)); sh = u2f4bf(make_uint2(sp.z, sp.w));
        } else {
          sc = selF(scPre, rTag); sh = selF(shPre, rTag);
        }
        const float inv = rsqrtf(red[r] * (1.f / 128.f) + p.eps);
        h2 = make_uint2(pack2h(sc.x * (v.x * inv) + sh.x, sc.y * (v.y * inv) + sh.y),
                        pack2h(sc.z * (v.z * inv) + sh.z, sc.w * (v.w * inv) + sh.w));
      }
      const uint32_t off = slab * 8192u + (uint32_t)srow * 128u + ((gran ^ ((uint32_t)srow & 7u)) << 4) + sub;
      *reinterpret_cast<uint2*>(sX + off) = h2;
    };
    storeX(std::integral_constant<int, 0>{}); storeX(std::integral_constant<int, 1>{});
    storeX(std::integral_constant<int, 2>{}); storeX(std::integral_constant<int, 3>{});
    storeX(std::integral_constant<int, 4>{}); storeX(std::integral_constant<int, 5>{});
    storeX(std::integral_constant<int, 6>{}); storeX(std::integral_constant<int, 7>{});
  } else {
    float4 xr8[8], g8[8], sc8[8], sh8[8]; uint2 y8[8];
#pragma unroll
    for (int r = 0; r < 8; ++r) {
      const int row = a0 + cwarp * 8 + r;
      if (row < p.A) {
        const int pr = (row < p.q1) ? row : (row % p.q1);
        xr8[r] = reinterpret_cast<const float4*>(p.act + (size_t)row * 128)[lane];
        y8[r] = __ldg(reinterpret_cast<const uint2*>(p.y + (size_t)row * 128) + lane);
        g8[r] = __ldg(reinterpret_cast<const float4*>(p.gate + (size_t)pr * 128) + lane);
        sc8[r] = __ldg(reinterpret_cast<const float4*>(p.scale + (size_t)pr * 128) + lane);
        sh8[r] = __ldg(reinterpret_cast<const float4*>(p.shift + (size_t)pr * 128) + lane);
      } else {
        xr8[r] = g8[r] = sc8[r] = sh8[r] = make_float4(0.f, 0.f, 0.f, 0.f); y8[r] = make_uint2(0u, 0u);
      }
    }
#pragma unroll
    for (int r = 0; r < 8; ++r) {
      const int srow = cwarp * 8 + r;
      const int row = a0 + srow;
      uint2 h2 = make_uint2(0u, 0u);
      if (row < p.A) {
        float4 v = xr8[r];
        const float4 dv = u2f4(y8[r]), gv = g8[r];
        v.x += dv.x * gv.x; v.y += dv.y * gv.y; v.z += dv.z * gv.z; v.w += dv.w * gv.w;
        reinterpret_cast<float4*>(p.act + (size_t)row * 128)[lane] = v;
        float sum = (v.x + v.y) + (v.z + v.w);
#pragma unroll
        for (int o = 16; o; o >>= 1) { sum += __shfl_xor_sync(~0u, sum, o); }
        const float mean = sum * (1.f / 128.f);
        v.x -= mean; v.y -= mean; v.z -= mean; v.w -= mean;
        float ss = (v.x * v.x + v.y * v.y) + (v.z * v.z + v.w * v.w);
#pragma unroll
        for (int o = 16; o; o >>= 1) { ss += __shfl_xor_sync(~0u, ss, o); }
        const float inv = rsqrtf(ss * (1.f / 128.f) + p.eps);
        const float4 sc = sc8[r], sh = sh8[r];
        h2 = make_uint2(pack2h(sc.x * (v.x * inv) + sh.x, sc.y * (v.y * inv) + sh.y),
                        pack2h(sc.z * (v.z * inv) + sh.z, sc.w * (v.w * inv) + sh.w));
      }
      const uint32_t off = slab * 8192u + (uint32_t)srow * 128u + ((gran ^ ((uint32_t)srow & 7u)) << 4) + sub;
      *reinterpret_cast<uint2*>(sX + off) = h2;
    }
  }
  asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
  asm volatile("barrier.cta.sync 1, 256;\n" ::: "memory");

  float o[64];
#pragma unroll
  for (int i = 0; i < 64; ++i) { o[i] = 0.f; }

  float uv[32];
  auto issueUp = [&](float (&gv)[64], uint32_t st) {
    fenceF(gv);
    if constexpr (UP) { fenceF(uv); }
    asm volatile("wgmma.fence.sync.aligned;\n" ::: "memory");
    mmaSS128<0>(gv, desc128(sX_u + 0u),         desc128(st + 0u));
    mmaSS128<1>(gv, desc128(sX_u + 32u),        desc128(st + 32u));
    mmaSS128<1>(gv, desc128(sX_u + 64u),        desc128(st + 64u));
    mmaSS128<1>(gv, desc128(sX_u + 96u),        desc128(st + 96u));
    mmaSS128<1>(gv, desc128(sX_u + 8192u + 0u), desc128(st + 16384u + 0u));
    mmaSS128<1>(gv, desc128(sX_u + 8192u + 32u),desc128(st + 16384u + 32u));
    mmaSS128<1>(gv, desc128(sX_u + 8192u + 64u),desc128(st + 16384u + 64u));
    mmaSS128<1>(gv, desc128(sX_u + 8192u + 96u),desc128(st + 16384u + 96u));
    if constexpr (UP) {
      const uint32_t su0 = st + (uint32_t)affn90::STG_B;
      mmaSS64<0>(uv, desc128(sX_u + 0u),         desc128(su0 + 0u));
      mmaSS64<1>(uv, desc128(sX_u + 32u),        desc128(su0 + 32u));
      mmaSS64<1>(uv, desc128(sX_u + 64u),        desc128(su0 + 64u));
      mmaSS64<1>(uv, desc128(sX_u + 96u),        desc128(su0 + 96u));
      mmaSS64<1>(uv, desc128(sX_u + 8192u + 0u), desc128(su0 + 8192u + 0u));
      mmaSS64<1>(uv, desc128(sX_u + 8192u + 32u),desc128(su0 + 8192u + 32u));
      mmaSS64<1>(uv, desc128(sX_u + 8192u + 64u),desc128(su0 + 8192u + 64u));
      mmaSS64<1>(uv, desc128(sX_u + 8192u + 96u),desc128(su0 + 8192u + 96u));
    }
    asm volatile("wgmma.commit_group.sync.aligned;\n" ::: "memory");
  };

  if (wg < p.nChunks) {
    float gv[64];
    int h = wg, hi = h + (HAS_TR2 ? 1 : 0), s = hi % NST;
    barWait(full + s, (hi / NST) & 1);
    issueUp(gv, su(sStg + s * STG_B));
    asm volatile("wgmma.wait_group.sync.aligned 0;\n" ::: "memory");
    for (; h < p.nChunks; h += 2) {
      fenceF(gv);
      if constexpr (UP) { fenceF(uv); }
      uint32_t ha[16];
#pragma unroll
      for (int ks = 0; ks < 4; ++ks) {
        const int c0 = 2 * ks, c1 = 2 * ks + 1;
        auto sw = [&](int c, int k) { const float g = gv[4 * c + k], r = g * sigm(g) * gv[32 + 4 * c + k]; if constexpr (UP) { return r * uv[4 * c + k]; } else { return r; } };
        ha[4 * ks + 0] = pack2h(sw(c0, 0), sw(c0, 1));
        ha[4 * ks + 1] = pack2h(sw(c0, 2), sw(c0, 3));
        ha[4 * ks + 2] = pack2h(sw(c1, 0), sw(c1, 1));
        ha[4 * ks + 3] = pack2h(sw(c1, 2), sw(c1, 3));
      }
      const uint32_t wdn = su(sStg + s * STG_B) + WUP_B;
      fenceR(ha); fenceF(o);
      asm volatile("wgmma.fence.sync.aligned;\n" ::: "memory");
      mmaRS128<1>(o, ha + 0, desc128(wdn + 0u));
      mmaRS128<1>(o, ha + 4, desc128(wdn + 32u));
      mmaRS128<1>(o, ha + 8, desc128(wdn + 64u));
      mmaRS128<1>(o, ha + 12, desc128(wdn + 96u));
      asm volatile("wgmma.commit_group.sync.aligned;\n" ::: "memory");
      const int hn = h + 2;
      if (hn < p.nChunks) {
        const int hni = hn + (HAS_TR2 ? 1 : 0), sn = hni % NST;
        barWait(full + sn, (hni / NST) & 1);
        issueUp(gv, su(sStg + sn * STG_B));
        asm volatile("wgmma.wait_group.sync.aligned 1;\n" ::: "memory");
        fenceF(o);
        if (lane == 0) barArrive(empty + s);
        asm volatile("wgmma.wait_group.sync.aligned 0;\n" ::: "memory");
        s = sn;
      } else {
        asm volatile("wgmma.wait_group.sync.aligned 0;\n" ::: "memory");
        fenceF(o);
        if (lane == 0) barArrive(empty + s);
      }
    }
  }
  // the next Qkv's AdaLN rows (fold constants), asked for here: they arrive under the epilogue
  uint4 qp16[3], kp16[3];
#pragma unroll
  for (int d = 0; d < 3; ++d) {
    const int pr = pos0 + d;
    if ((d < 2 || s0 >= 3) && pr < p.q1) {
      qp16[d] = __ldg(p.qScSh16 + (size_t)pr * 32 + lane);
      kp16[d] = __ldg(p.kScSh16 + (size_t)pr * 32 + lane);
    } else {
      qp16[d] = kp16[d] = make_uint4(0u, 0u, 0u, 0u);
    }
  }
  asm volatile("barrier.cta.sync 1, 256;\n" ::: "memory");
  constexpr int OSTR = 132;
  float* sO0 = reinterpret_cast<float*>(smem);
  float* sO1 = sO0 + 64 * OSTR;
  float* myO = wg ? sO1 : sO0;
  const int wiw = cwarp & 3, g = lane >> 2, q = lane & 3;
  const int rA = wiw * 16 + g, rB = rA + 8;
#pragma unroll
  for (int c = 0; c < 16; ++c) {
    const int col = 8 * c + 2 * q;
    *reinterpret_cast<float2*>(myO + rA * OSTR + col) = make_float2(o[4 * c + 0], o[4 * c + 1]);
    *reinterpret_cast<float2*>(myO + rB * OSTR + col) = make_float2(o[4 * c + 2], o[4 * c + 3]);
  }
  asm volatile("barrier.cta.sync 1, 256;\n" ::: "memory");
  if constexpr (FAST64) {
    if (!HAS_OUT) {
      float4 tg3[(S5 && !COND16) ? 3 : 1]; uint2 tg3_16[(S5 && COND16) ? 3 : 1]; float pm3[S5 ? 3 : 1];
      if constexpr (S5) {
#pragma unroll
        for (int d = 0; d < 3; ++d) {
          const int pr = pos0 + d;
          if ((!G306B || d < 2 || s0 >= 3) && pr < p.q1) {
            if constexpr (COND16) tg3_16[d] = __ldg(reinterpret_cast<const uint2*>(p.tg16 + (size_t)pr * 128) + lane);
            else tg3[d] = __ldg(reinterpret_cast<const float4*>(p.tg + (size_t)pr * 128) + lane);
            pm3[d] = p.postMask ? __ldg(p.postMask + pr) : 1.f;
          } else {
            if constexpr (COND16) tg3_16[d] = make_uint2(0u, 0u);
            else tg3[d] = make_float4(0.f, 0.f, 0.f, 0.f);
            pm3[d] = 1.f;
          }
        }
      }
      uint2 xb[8];                // the rows as the next Qkv would read them back (bf16), zero where there is no row
#pragma unroll
      for (int r = 0; r < 8; ++r) { xb[r] = make_uint2(0u, 0u); }
      auto epiStep = [&](auto rTag) {
        constexpr int r = decltype(rTag)::value;
        const int srow = cwarp * 8 + r;
        if (liveOf(r)) {
          const int row = rowOf(r);
          const float4 o0 = reinterpret_cast<const float4*>(sO0 + srow * OSTR)[lane];
          const float4 o1 = reinterpret_cast<const float4*>(sO1 + srow * OSTR)[lane];
          float4 xv = aReg[r];
          float4 tgv; float pmv = 1.f;
          if constexpr (S5) {
            tgv = COND16 ? u2f4h(selF(tg3_16, rTag)) : selF(tg3, rTag); pmv = selF(pm3, rTag);
          } else {
            const unsigned u = (unsigned)row - __umulhi((unsigned)row, p.invQ) * (unsigned)p.q1;
            const int pr = (row < p.q1) ? row : (int)(u >= (unsigned)p.q1 ? u - (unsigned)p.q1 : u);
            tgv = __ldg(reinterpret_cast<const float4*>(p.tg + (size_t)pr * 128) + lane);
            if (p.postMask) pmv = __ldg(p.postMask + pr);
          }
          if (p.roundOut) {
            const __half2 q0 = __floats2half2_rn(o0.x + o1.x, o0.y + o1.y), q1 = __floats2half2_rn(o0.z + o1.z, o0.w + o1.w);
            const float2 f0 = __half22float2(q0), f1 = __half22float2(q1);
            xv.x += f0.x * tgv.x; xv.y += f0.y * tgv.y; xv.z += f1.x * tgv.z; xv.w += f1.y * tgv.w;
          } else {
            xv.x += (o0.x + o1.x) * tgv.x; xv.y += (o0.y + o1.y) * tgv.y;
            xv.z += (o0.z + o1.z) * tgv.z; xv.w += (o0.w + o1.w) * tgv.w;
          }
          if (p.postMask) { xv.x *= pmv; xv.y *= pmv; xv.z *= pmv; xv.w *= pmv; }
          if constexpr (ACT16_OUT) {
            xb[r] = f4u2bf(xv);
            reinterpret_cast<uint2*>(p.actOut16 + (size_t)row * 128)[lane] = xb[r];
          } else {
            reinterpret_cast<float4*>(p.act + (size_t)row * 128)[lane] = xv;
          }
          if (HAS_ACT16) {
            const __half2 h0 = __floats2half2_rn(xv.x, xv.y), h1 = __floats2half2_rn(xv.z, xv.w);
            reinterpret_cast<uint2*>(p.act16Out + (size_t)row * 128)[lane] =
                make_uint2(*reinterpret_cast<const unsigned*>(&h0), *reinterpret_cast<const unsigned*>(&h1));
          }
        }
      };
      epiStep(std::integral_constant<int, 0>{}); epiStep(std::integral_constant<int, 1>{});
      epiStep(std::integral_constant<int, 2>{}); epiStep(std::integral_constant<int, 3>{});
      epiStep(std::integral_constant<int, 4>{}); epiStep(std::integral_constant<int, 5>{});
      epiStep(std::integral_constant<int, 6>{}); epiStep(std::integral_constant<int, 7>{});
      // ---- the next block's Qkv on these rows
      {
        float4 v[8]; float red[8];
#pragma unroll
        for (int r = 0; r < 8; ++r) { v[r] = u2f4bf(xb[r]); red[r] = (v[r].x + v[r].y) + (v[r].z + v[r].w); }
#pragma unroll
        for (int ofs = 16; ofs; ofs >>= 1) {
#pragma unroll
          for (int r = 0; r < 8; ++r) red[r] += __shfl_xor_sync(~0u, red[r], ofs);
        }
#pragma unroll
        for (int r = 0; r < 8; ++r) {
          const float mean = red[r] * (1.f / 128.f);
          v[r].x -= mean; v[r].y -= mean; v[r].z -= mean; v[r].w -= mean;
          red[r] = (v[r].x * v[r].x + v[r].y * v[r].y) + (v[r].z * v[r].z + v[r].w * v[r].w);
        }
#pragma unroll
        for (int ofs = 16; ofs; ofs >>= 1) {
#pragma unroll
          for (int r = 0; r < 8; ++r) red[r] += __shfl_xor_sync(~0u, red[r], ofs);
        }
        asm volatile("barrier.cta.sync 1, 256;\n" ::: "memory");      // (every consumer has read sO: [0, 32 KiB) is free)
        uint8_t* sXq = smem;
        uint8_t* sXk = smem + SX_B;
        auto storeQk = [&](auto rTag) {
          constexpr int r = decltype(rTag)::value;
          const int srow = cwarp * 8 + r;
          uint2 hq = make_uint2(0u, 0u), hk = make_uint2(0u, 0u);
          if (liveOf(r)) {
            const uint4 qpv = selF(qp16, rTag), kpv = selF(kp16, rTag);
            const float4 qsr = u2f4h(make_uint2(qpv.x, qpv.y)), qhr = u2f4bf(make_uint2(qpv.z, qpv.w));
            const float4 ksr = u2f4h(make_uint2(kpv.x, kpv.y)), khr = u2f4bf(make_uint2(kpv.z, kpv.w));
            const float inv = rsqrtf(red[r] * (1.f / 128.f) + p.qEps);
            const float vx = v[r].x * inv, vy = v[r].y * inv, vz = v[r].z * inv, vw = v[r].w * inv;
            hq = make_uint2(pack2h(qsr.x * vx + qhr.x, qsr.y * vy + qhr.y),
                            pack2h(qsr.z * vz + qhr.z, qsr.w * vw + qhr.w));
            hk = make_uint2(pack2h(ksr.x * vx + khr.x, ksr.y * vy + khr.y),
                            pack2h(ksr.z * vz + khr.z, ksr.w * vw + khr.w));
          }
          const uint32_t off = slab * 8192u + (uint32_t)srow * 128u + ((gran ^ ((uint32_t)srow & 7u)) << 4) + sub;
          *reinterpret_cast<uint2*>(sXq + off) = hq;
          *reinterpret_cast<uint2*>(sXk + off) = hk;
        };
        storeQk(std::integral_constant<int, 0>{}); storeQk(std::integral_constant<int, 1>{});
        storeQk(std::integral_constant<int, 2>{}); storeQk(std::integral_constant<int, 3>{});
        storeQk(std::integral_constant<int, 4>{}); storeQk(std::integral_constant<int, 5>{});
        storeQk(std::integral_constant<int, 6>{}); storeQk(std::integral_constant<int, 7>{});
        asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
        asm volatile("barrier.cta.sync 1, 256;\n" ::: "memory");
#if LF_ATOM_ZQK90
#pragma unroll
        for (int j = 0; j < (ZQK ? 1 : 2); ++j) {
          const int sl = ZQK ? (1 + 2 * wg) : (wg + 2 * j);  // (ZQK: wg0 = gate [1], wg1 = V [3])
          const int barIdx = ZQK ? wg : sl;
          uint8_t* sWq = smem + QW_O + barIdx * WUP_B;
          const uint32_t xu = su((ZQK ? wg : j) ? sXk : sXq), wu = su(sWq);
          barWait(fullQ + barIdx, 0);
#else
#pragma unroll
        for (int j = 0; j < 2; ++j) {
          const int sl = wg + 2 * j;                 // (the weight slice: 0 Q, 1 gate, 2 K, 3 V)
          uint8_t* sWq = smem + QW_O + sl * WUP_B;
          const uint32_t xu = su(j ? sXk : sXq), wu = su(sWq);
          barWait(fullQ + sl, 0);
#endif
          float acc[64];
          fenceF(acc);
          asm volatile("wgmma.fence.sync.aligned;\n" ::: "memory");
          mmaSS128<0>(acc, desc128(xu + 0u),          desc128(wu + 0u));
          mmaSS128<1>(acc, desc128(xu + 32u),         desc128(wu + 32u));
          mmaSS128<1>(acc, desc128(xu + 64u),         desc128(wu + 64u));
          mmaSS128<1>(acc, desc128(xu + 96u),         desc128(wu + 96u));
          mmaSS128<1>(acc, desc128(xu + 8192u + 0u),  desc128(wu + 16384u + 0u));
          mmaSS128<1>(acc, desc128(xu + 8192u + 32u), desc128(wu + 16384u + 32u));
          mmaSS128<1>(acc, desc128(xu + 8192u + 64u), desc128(wu + 16384u + 64u));
          mmaSS128<1>(acc, desc128(xu + 8192u + 96u), desc128(wu + 16384u + 96u));
          asm volatile("wgmma.commit_group.sync.aligned;\n" ::: "memory");
          asm volatile("wgmma.wait_group.sync.aligned 0;\n" ::: "memory");
          fenceF(acc);
          // the rows staged over the slice's own (read) weights, then 16-byte stores, as atomQkv90LnK
          asm volatile("barrier.cta.sync %0, 128;\n" :: "r"(2 + wg) : "memory");
          uint32_t* myOut32 = reinterpret_cast<uint32_t*>(sWq);
          const uint4* myOutU4 = reinterpret_cast<const uint4*>(sWq);
#pragma unroll
          for (int c = 0; c < 16; ++c) {
            myOut32[rA * 64 + ((c ^ (rA & 7)) << 2) + q] = pack2h(acc[4 * c + 0], acc[4 * c + 1]);
            myOut32[rB * 64 + ((c ^ (rB & 7)) << 2) + q] = pack2h(acc[4 * c + 2], acc[4 * c + 3]);
          }
          asm volatile("barrier.cta.sync %0, 128;\n" :: "r"(2 + wg) : "memory");
          half* dstBase = (sl & 2) ? p.kv : p.qg;
          const int colOff = (sl & 1) * 128;
          const int col16 = lane & 15, sub2 = lane >> 4;
          // (ChatGPT #684: A = 5 q1 with q1 % 8 == 0, so rows of 8 are live or dead together: two tests, stores in groups of four)
#pragma unroll
          for (int jg = 0; jg < 8; jg += 4) {
            if (a0 + wiw * 16 + 2 * jg < p.A) {
              uint4 v[4];
#pragma unroll
              for (int j = 0; j < 4; ++j) { const int srow = wiw * 16 + 2 * (jg + j) + sub2; v[j] = myOutU4[srow * 16 + (col16 ^ (srow & 7))]; }
#pragma unroll
              for (int j = 0; j < 4; ++j) {
                const int idx = a0 + wiw * 16 + 2 * (jg + j) + sub2, pos = idx / 5, samp = idx - pos * 5, row = samp * p.q1 + pos;
                *reinterpret_cast<uint4*>(dstBase + (size_t)row * 256 + colOff + col16 * 8) = v[j];
              }
            }
          }
        }
      }
    } else {
#pragma unroll
      for (int r = 0; r < 8; ++r) {
        const int srow = cwarp * 8 + r;
        if (liveOf(r)) {
          const int row = rowOf(r);
          const float4 o0 = reinterpret_cast<const float4*>(sO0 + srow * OSTR)[lane];
          const float4 o1 = reinterpret_cast<const float4*>(sO1 + srow * OSTR)[lane];
          const __half2 q0 = __floats2half2_rn(o0.x + o1.x, o0.y + o1.y), q1 = __floats2half2_rn(o0.z + o1.z, o0.w + o1.w);
          reinterpret_cast<uint2*>(p.out + (size_t)row * 128)[lane] =
              make_uint2(*reinterpret_cast<const unsigned*>(&q0), *reinterpret_cast<const unsigned*>(&q1));
        }
      }
    }
  } else {
#pragma unroll
  for (int r = 0; r < 8; ++r) {
    const int srow = cwarp * 8 + r;
    const int row = a0 + srow;
    if (row < p.A) {
      const float4 o0 = reinterpret_cast<const float4*>(sO0 + srow * OSTR)[lane];
      const float4 o1 = reinterpret_cast<const float4*>(sO1 + srow * OSTR)[lane];
      if (HAS_OUT) {
        const __half2 q0 = __floats2half2_rn(o0.x + o1.x, o0.y + o1.y), q1 = __floats2half2_rn(o0.z + o1.z, o0.w + o1.w);
        reinterpret_cast<uint2*>(p.out + (size_t)row * 128)[lane] =
            make_uint2(*reinterpret_cast<const unsigned*>(&q0), *reinterpret_cast<const unsigned*>(&q1));
      } else {
        const int pr = (row < p.q1) ? row : (row % p.q1);
        float4 xv = reinterpret_cast<const float4*>(p.act + (size_t)row * 128)[lane];
        const float4 tgv = __ldg(reinterpret_cast<const float4*>(p.tg + (size_t)pr * 128) + lane);
        if (p.roundOut) {
          const __half2 q0 = __floats2half2_rn(o0.x + o1.x, o0.y + o1.y), q1 = __floats2half2_rn(o0.z + o1.z, o0.w + o1.w);
          const float2 f0 = __half22float2(q0), f1 = __half22float2(q1);
          xv.x += f0.x * tgv.x; xv.y += f0.y * tgv.y; xv.z += f1.x * tgv.z; xv.w += f1.y * tgv.w;
        } else {
          xv.x += (o0.x + o1.x) * tgv.x; xv.y += (o0.y + o1.y) * tgv.y;
          xv.z += (o0.z + o1.z) * tgv.z; xv.w += (o0.w + o1.w) * tgv.w;
        }
        if (p.postMask) {
          const float m = __ldg(p.postMask + pr);
          xv.x *= m; xv.y *= m; xv.z *= m; xv.w *= m;
        }
        reinterpret_cast<float4*>(p.act + (size_t)row * 128)[lane] = xv;
        if (HAS_ACT16) {
          const __half2 h0 = __floats2half2_rn(xv.x, xv.y), h1 = __floats2half2_rn(xv.z, xv.w);
          reinterpret_cast<uint2*>(p.act16Out + (size_t)row * 128)[lane] =
              make_uint2(*reinterpret_cast<const unsigned*>(&h0), *reinterpret_cast<const unsigned*>(&h1));
        }
      }
    }
  }
  }
#else
  if (threadIdx.x == 0) __trap();
#endif
}

struct Ln2Lay {
  static constexpr int O_S0 = SX_B, O_S1 = SX_B + STG_B;
  static constexpr int O_ATT = O_S0 + WUP_B;             // TR2's result [64][128] f16
  static constexpr int O_BARS = SX_B + 2 * STG_B;        // 114,688
  static constexpr int SMEM = O_BARS + 64;               // 114,752: (x + 1 KiB) x 2 = 231,552 <= 233,472 (228 KiB)
  static constexpr int THREADS = 256;
};
static_assert(64 * 132 * 4 <= Ln2Lay::O_BARS && 2 * (Ln2Lay::SMEM + 1024) <= 233472, "atomFfn90Ln2K shared memory");

// E8 (fable 12-19, level 2 only): the up and down products in e4m3 - the normed rows rounded as they are, the hidden tile at
// p.e8h, the weights packed once at a power of two (packAtomFfnE8K): 4 + 2 QGMMA a chunk where the f16 form has 8 + 4 HGMMA,
// and 24 KiB of weights a chunk where it has 48. Transition2's product, the residual, the LayerNorm and the epilogue are the
// f16 form's. The slots keep their places (a chunk's up tile in the slot's first 16 KiB, its down tile at WUP_B).
template <bool G306B, bool COND16, bool ACT16_IN, bool ACT16_OUT, bool E8 = false>
__global__ void __launch_bounds__(256, 2) atomFfn90Ln2K(const __grid_constant__ LnParams p) {
#if LF_TRI90
  constexpr bool S5 = true, FAST64 = true;
  extern __shared__ __align__(1024) uint8_t smem[];
  uint8_t* sX = smem;
  uint8_t* sAtt = smem + Ln2Lay::O_ATT;
  uint64_t* full = reinterpret_cast<uint64_t*>(smem + Ln2Lay::O_BARS);   // [2]: a slot's weights are in
  uint64_t* hf = full + 2;                                                // [2]: a slot's hidden tile is written
  const int tid = threadIdx.x, cwarp = tid >> 5, lane = tid & 31;
  const uint32_t slot0 = su(smem) + (uint32_t)Ln2Lay::O_S0, slot1 = su(smem) + (uint32_t)Ln2Lay::O_S1;
  if (tid == 0) {
    asm volatile("prefetch.tensormap [%0];\n prefetch.tensormap [%1];\n" :: "l"(&p.tm_up), "l"(&p.tm_dn));
    barInit(full, 1); barInit(full + 1, 1); barInit(hf, 4); barInit(hf + 1, 4);
    asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory");
  }
  __syncthreads();
  if (tid == 0) {            // TR2's weights -> slot 0
    barExpect(full, WUP_B);
    tma3(slot0, &p.tm_up, full, 0, 0, 0);
    tma3(slot0 + 16384u, &p.tm_up, full, 64, 0, 0);
  }
  constexpr uint32_t CH_B = E8 ? 24576u : (uint32_t)STG_B;       // a chunk's up + down tiles
  if (tid == 128) {          // chunk 0 -> slot 1
    barExpect(full + 1, CH_B);
    if constexpr (E8) {
      tma3(slot1, &p.tm_u, full + 1, 0, 0, 0);
    } else {
      tma3(slot1, &p.tm_up, full + 1, 0, 0, 1);
      tma3(slot1 + 16384u, &p.tm_up, full + 1, 64, 0, 1);
    }
    tma3(slot1 + WUP_B, &p.tm_dn, full + 1, 0, 0, 0);
  }
  const float invU = E8 ? __ldg(p.e8sc) : 1.f, invD = E8 ? __ldg(p.e8sc + 1) : 1.f;
  const float cU = 0.5f * invU, kH = 0.5f * invU * invU * p.e8h;
  const int wg = __shfl_sync(~0u, tid >> 7, 0);
  const int a0 = (int)blockIdx.x * 64;
  const uint32_t sX_u = su(sX);
  const uint32_t slab = (uint32_t)(lane >> 4), col8 = (uint32_t)(lane & 15);
  const uint32_t gran = col8 >> 1, sub = (col8 & 1u) << 3;

  constexpr int NC = S5 ? 3 : 8;
  const int idx0 = a0 + cwarp * 8;
  const int pos0 = S5 ? (idx0 / 5) : 0;
  const int s0   = S5 ? (idx0 - pos0 * 5) : 0;
  auto dpOf = [&](int r) {
    if constexpr (S5) {
      const int off = s0 + r;
      return (off >= 10) ? 2 : (off >= 5) ? 1 : 0;
    } else {
      return r;
    }
  };
  auto posOf = [&](int r) { return S5 ? (pos0 + dpOf(r)) : 0; };
  auto rowOf = [&](int r) {
    if constexpr (S5) {
      const int off = s0 + r, dp = (off >= 10) ? 2 : (off >= 5) ? 1 : 0, samp = off - dp * 5;
      return samp * p.q1 + pos0 + dp;
    } else {
      return idx0 + r;
    }
  };
  auto liveOf = [&](int r) { return S5 ? (idx0 < p.A) : (idx0 + r < p.A); };
  auto selF = [&](const auto& arr, auto rTag) {
    constexpr int r = decltype(rTag)::value;
    if constexpr (!S5) return arr[r];
    else if constexpr (r % 5 == 0) return arr[r / 5];
    else return (s0 >= 5 - (r % 5)) ? arr[r / 5 + 1] : arr[r / 5];
  };
  float4 aReg[FAST64 ? 8 : 1];
  uint2 aRaw16[(FAST64 && ACT16_IN) ? 8 : 1];
  float4 gPre[(FAST64 && !COND16) ? NC : 1], scPre[(FAST64 && !COND16) ? NC : 1], shPre[(FAST64 && !COND16) ? NC : 1];
  uint2 gPre16[(FAST64 && COND16) ? NC : 1];
  uint4 spPre16[(FAST64 && COND16) ? NC : 1];
  if constexpr (FAST64) {
#pragma unroll
    for (int r = 0; r < 8; ++r) {
      if constexpr (ACT16_IN) {
        aRaw16[r] = liveOf(r) ? __ldca(reinterpret_cast<const uint2*>(p.actIn16 + (size_t)rowOf(r) * 128) + lane) : make_uint2(0u, 0u);
      } else {
        aReg[r] = liveOf(r) ? __ldca(reinterpret_cast<const float4*>(p.act + (size_t)rowOf(r) * 128) + lane) : make_float4(0.f, 0.f, 0.f, 0.f);
      }
    }
    if constexpr (S5) {
#pragma unroll
      for (int d = 0; d < 3; ++d) {
        const int pr = pos0 + d;
        if ((!G306B || d < 2 || s0 >= 3) && pr < p.q1) {
          if constexpr (COND16) {
            gPre16[d] = __ldca(reinterpret_cast<const uint2*>(p.gate16 + (size_t)pr * 128) + lane);
            spPre16[d] = __ldca(p.scSh16 + (size_t)pr * 32 + lane);
          } else {
            gPre[d]  = __ldca(reinterpret_cast<const float4*>(p.gate  + (size_t)pr * 128) + lane);
            scPre[d] = __ldca(reinterpret_cast<const float4*>(p.scale + (size_t)pr * 128) + lane);
            shPre[d] = __ldca(reinterpret_cast<const float4*>(p.shift + (size_t)pr * 128) + lane);
          }
        } else {
          if constexpr (COND16) { gPre16[d] = make_uint2(0u, 0u); spPre16[d] = make_uint4(0u, 0u, 0u, 0u); }
          else { gPre[d] = scPre[d] = shPre[d] = make_float4(0.f, 0.f, 0.f, 0.f); }
        }
      }
    } else {
#pragma unroll
      for (int r = 0; r < 8; ++r) {
        const int row = idx0 + r;
        if (row < p.A) {
          const unsigned u = (unsigned)row - __umulhi((unsigned)row, p.invQ) * (unsigned)p.q1;
          const int pr = (row < p.q1) ? row : (int)(u >= (unsigned)p.q1 ? u - (unsigned)p.q1 : u);
          gPre[r]  = __ldca(reinterpret_cast<const float4*>(p.gate  + (size_t)pr * 128) + lane);
          scPre[r] = __ldca(reinterpret_cast<const float4*>(p.scale + (size_t)pr * 128) + lane);
          shPre[r] = __ldca(reinterpret_cast<const float4*>(p.shift + (size_t)pr * 128) + lane);
        } else {
          gPre[r] = scPre[r] = shPre[r] = make_float4(0.f, 0.f, 0.f, 0.f);
        }
      }
    }
    PDL_WAIT();
    PDL_TRIGGER();
  }
  {
    // Load gathered (p.y) -> sX (SWIZZLE_128B); BOTH WGs run mmaSS64 in parallel (0 C7518!)
    uint2 y8[8];
#pragma unroll
    for (int r = 0; r < 8; ++r) {
      y8[r] = liveOf(r) ? __ldg(reinterpret_cast<const uint2*>(p.y + (size_t)rowOf(r) * 128) + lane) : make_uint2(0u, 0u);
    }
#pragma unroll
    for (int r = 0; r < 8; ++r) {
      const int srow = cwarp * 8 + r;
      const uint32_t off = slab * 8192u + (uint32_t)srow * 128u + ((gran ^ ((uint32_t)srow & 7u)) << 4) + sub;
      *reinterpret_cast<uint2*>(sX + off) = y8[r];
    }
    asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
    __syncthreads();

    barWait(full, 0);
    const uint32_t st = slot0 + (uint32_t)wg * 8192u;
    float att_acc[32];
    fenceF(att_acc);
    asm volatile("wgmma.fence.sync.aligned;\n" ::: "memory");
    mmaSS64<0>(att_acc, desc128(sX_u + 0u),         desc128(st + 0u));
    mmaSS64<1>(att_acc, desc128(sX_u + 32u),        desc128(st + 32u));
    mmaSS64<1>(att_acc, desc128(sX_u + 64u),        desc128(st + 64u));
    mmaSS64<1>(att_acc, desc128(sX_u + 96u),        desc128(st + 96u));
    mmaSS64<1>(att_acc, desc128(sX_u + 8192u + 0u), desc128(st + 16384u + 0u));
    mmaSS64<1>(att_acc, desc128(sX_u + 8192u + 32u),desc128(st + 16384u + 32u));
    mmaSS64<1>(att_acc, desc128(sX_u + 8192u + 64u),desc128(st + 16384u + 64u));
    mmaSS64<1>(att_acc, desc128(sX_u + 8192u + 96u),desc128(st + 16384u + 96u));
    asm volatile("wgmma.commit_group.sync.aligned;\n" ::: "memory");
    asm volatile("wgmma.wait_group.sync.aligned 0;\n" ::: "memory");
    fenceF(att_acc);
    const int wiw = cwarp & 3, g = lane >> 2, q = lane & 3;
    const int rA = wiw * 16 + g, rB = rA + 8;
    uint32_t* sAtt32 = reinterpret_cast<uint32_t*>(sAtt);
#pragma unroll
    for (int c = 0; c < 8; ++c) {
      const int u2_idx = (wg * 16) + ((c << 1) | (q >> 1));
      sAtt32[rA * 64 + ((u2_idx ^ (rA & 7)) << 1) + (q & 1)] = pack2h(att_acc[4 * c + 0], att_acc[4 * c + 1]);
      sAtt32[rB * 64 + ((u2_idx ^ (rB & 7)) << 1) + (q & 1)] = pack2h(att_acc[4 * c + 2], att_acc[4 * c + 3]);
    }
    __syncthreads();
    if (tid == 128) {        // every warp is past TR2's products: chunk 1's up weights over TR2's (its down tile follows the residual)
      barExpect(full, CH_B);
      if constexpr (E8) {
        tma3(slot0, &p.tm_u, full, 0, 0, 1);
      } else {
        tma3(slot0, &p.tm_up, full, 0, 0, 2);
        tma3(slot0 + 16384u, &p.tm_up, full, 64, 0, 2);
      }
    }
    const uint2* sAttU2 = reinterpret_cast<const uint2*>(sAtt);
    {
      float red[8], mean8[8];
      auto stepResT = [&](auto rTag) {
        constexpr int r = decltype(rTag)::value;
        const int srow = cwarp * 8 + r;
        float4 v = ACT16_IN ? u2f4bf(aRaw16[r]) : aReg[r];
        if (liveOf(r)) {
          const float4 dv = u2f4(sAttU2[srow * 32 + (lane ^ (srow & 7))]);
          const float4 gv = COND16 ? u2f4h(selF(gPre16, rTag)) : selF(gPre, rTag);
          v.x += dv.x * gv.x; v.y += dv.y * gv.y; v.z += dv.z * gv.z; v.w += dv.w * gv.w;
          if (p.out) reinterpret_cast<float4*>(p.act + (size_t)rowOf(r) * 128)[lane] = v;
        }
        aReg[r] = v;                  // (the one copy of the row: the centred row is re-derived from it, 32 registers less)
        red[r] = (v.x + v.y) + (v.z + v.w);
      };
      stepResT(std::integral_constant<int, 0>{}); stepResT(std::integral_constant<int, 1>{});
      stepResT(std::integral_constant<int, 2>{}); stepResT(std::integral_constant<int, 3>{});
      stepResT(std::integral_constant<int, 4>{}); stepResT(std::integral_constant<int, 5>{});
      stepResT(std::integral_constant<int, 6>{}); stepResT(std::integral_constant<int, 7>{});
#pragma unroll
      for (int o = 16; o; o >>= 1) {
#pragma unroll
        for (int r = 0; r < 8; ++r) red[r] += __shfl_xor_sync(~0u, red[r], o);
      }
#pragma unroll
      for (int r = 0; r < 8; ++r) {
        float4 v = aReg[r];
        const float mean = red[r] * (1.f / 128.f);
        mean8[r] = mean;
        v.x -= mean; v.y -= mean; v.z -= mean; v.w -= mean;
        red[r] = (v.x * v.x + v.y * v.y) + (v.z * v.z + v.w * v.w);
      }
#pragma unroll
      for (int o = 16; o; o >>= 1) {
#pragma unroll
        for (int r = 0; r < 8; ++r) red[r] += __shfl_xor_sync(~0u, red[r], o);
      }
      auto storeXT = [&](auto rTag) {
        constexpr int r = decltype(rTag)::value;
        const int srow = cwarp * 8 + r;
        uint2 h2 = make_uint2(0u, 0u);
        uint32_t q4 = 0u;
        if (liveOf(r)) {
          float4 v = aReg[r];
          const float mean = mean8[r];
          v.x -= mean; v.y -= mean; v.z -= mean; v.w -= mean;
          float4 sc, sh;
          if constexpr (COND16) {
            const uint4 sp = selF(spPre16, rTag);
            sc = u2f4h(make_uint2(sp.x, sp.y)); sh = u2f4bf(make_uint2(sp.z, sp.w));
          } else {
            sc = selF(scPre, rTag); sh = selF(shPre, rTag);
          }
          const float inv = rsqrtf(red[r] * (1.f / 128.f) + p.eps);
          if constexpr (E8) {     // (rounded as they are: |x| < 448, and e4m3's subnormal step 2^-10 is far below its 3-bit rounding of a row's larger values)
            q4 = pack2q(sc.x * (v.x * inv) + sh.x, sc.y * (v.y * inv) + sh.y) |
                 (pack2q(sc.z * (v.z * inv) + sh.z, sc.w * (v.w * inv) + sh.w) << 16);
          } else {
            h2 = make_uint2(pack2h(sc.x * (v.x * inv) + sh.x, sc.y * (v.y * inv) + sh.y),
                            pack2h(sc.z * (v.z * inv) + sh.z, sc.w * (v.w * inv) + sh.w));
          }
        }
        if constexpr (E8) {      // a row = 128 bytes, one 128B-swizzled line: this thread's four channels
          *reinterpret_cast<uint32_t*>(sX + (uint32_t)srow * 128u + ((((uint32_t)lane >> 2) ^ ((uint32_t)srow & 7u)) << 4) + ((uint32_t)lane & 3u) * 4u) = q4;
        } else {
          const uint32_t off = slab * 8192u + (uint32_t)srow * 128u + ((gran ^ ((uint32_t)srow & 7u)) << 4) + sub;
          *reinterpret_cast<uint2*>(sX + off) = h2;
        }
      };
      storeXT(std::integral_constant<int, 0>{}); storeXT(std::integral_constant<int, 1>{});
      storeXT(std::integral_constant<int, 2>{}); storeXT(std::integral_constant<int, 3>{});
      storeXT(std::integral_constant<int, 4>{}); storeXT(std::integral_constant<int, 5>{});
      storeXT(std::integral_constant<int, 6>{}); storeXT(std::integral_constant<int, 7>{});
    }
  }
  asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
  __syncthreads();
  if (tid == 128) tma3(slot0 + WUP_B, &p.tm_dn, full, 0, 0, 1);   // chunk 1's down weights over the dead TR2 result

  constexpr int OSTR = 132;
  float* sO0 = reinterpret_cast<float*>(smem);
  const int wiwE = cwarp & 3, gE = lane >> 2, qE = lane & 3;
  const int rAE = wiwE * 16 + gE, rBE = rAE + 8;
  if (wg == 0) {
    float gv[64];
#pragma unroll 1
    for (int c = 0; c < 4; ++c) {
      const int s = (c + 1) & 1;
      const uint32_t st = (s ? slot1 : slot0);
      barWait(full + s, (c == 1 || c == 2) ? 1u : 0u);
      fenceF(gv);
      asm volatile("wgmma.fence.sync.aligned;\n" ::: "memory");
      if constexpr (E8) {
        mmaQ128<0>(gv, desc128(sX_u + 0u),  desc128(st + 0u));
        mmaQ128<1>(gv, desc128(sX_u + 32u), desc128(st + 32u));
        mmaQ128<1>(gv, desc128(sX_u + 64u), desc128(st + 64u));
        mmaQ128<1>(gv, desc128(sX_u + 96u), desc128(st + 96u));
      } else {
        mmaSS128<0>(gv, desc128(sX_u + 0u),         desc128(st + 0u));
        mmaSS128<1>(gv, desc128(sX_u + 32u),        desc128(st + 32u));
        mmaSS128<1>(gv, desc128(sX_u + 64u),        desc128(st + 64u));
        mmaSS128<1>(gv, desc128(sX_u + 96u),        desc128(st + 96u));
        mmaSS128<1>(gv, desc128(sX_u + 8192u + 0u), desc128(st + 16384u + 0u));
        mmaSS128<1>(gv, desc128(sX_u + 8192u + 32u),desc128(st + 16384u + 32u));
        mmaSS128<1>(gv, desc128(sX_u + 8192u + 64u),desc128(st + 16384u + 64u));
        mmaSS128<1>(gv, desc128(sX_u + 8192u + 96u),desc128(st + 16384u + 96u));
      }
      asm volatile("wgmma.commit_group.sync.aligned;\n" ::: "memory");
      asm volatile("wgmma.wait_group.sync.aligned 0;\n" ::: "memory");
      fenceF(gv);
      // SwiGLU, and the hidden tile [64 rows][64 k] f16 into the slot's first 8 KiB as an SW128 A operand (the up weights are dead)
      // (E8: e4m3 at p.e8h into the first 4 KiB, 64-byte rows under the 64B swizzle)
      uint8_t* hS = smem + (s ? Ln2Lay::O_S1 : Ln2Lay::O_S0);
#pragma unroll
      for (int cc = 0; cc < 8; ++cc) {
        if constexpr (E8) {
          // (g = G invU, v = V invU: h e8h = G sigmoid(G invU) V (invU^2 e8h), and the sigmoid is 0.5 tanh(0.5 g) + 0.5: both
          //  factors go into its constants - no multiply more than the f16 form)
          auto sw = [&](int k) {
            const float G = gv[4 * cc + k];
            float th; asm("tanh.approx.f32 %0, %1;\n" : "=f"(th) : "f"(cU * G));
            return G * fmaf(kH, th, kH) * gv[32 + 4 * cc + k];
          };
          *reinterpret_cast<uint16_t*>(hS + rAE * 64 + (((cc >> 1) ^ ((rAE >> 1) & 3)) << 4) + (cc & 1) * 8 + qE * 2) = (uint16_t)pack2q(sw(0), sw(1));
          *reinterpret_cast<uint16_t*>(hS + rBE * 64 + (((cc >> 1) ^ ((rBE >> 1) & 3)) << 4) + (cc & 1) * 8 + qE * 2) = (uint16_t)pack2q(sw(2), sw(3));
        } else {
          auto sw = [&](int k) { const float gg = gv[4 * cc + k]; return gg * sigm(gg) * gv[32 + 4 * cc + k]; };
          *reinterpret_cast<uint32_t*>(hS + rAE * 128 + ((cc ^ (rAE & 7)) << 4) + qE * 4) = pack2h(sw(0), sw(1));
          *reinterpret_cast<uint32_t*>(hS + rBE * 128 + ((cc ^ (rBE & 7)) << 4) + qE * 4) = pack2h(sw(2), sw(3));
        }
      }
      asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
      // (fable #774, CZ: the hidden tile is 32 lanes' stores, each lane's own proxy fence, and ONE arrival by lane 0. The
      //  compiled code is straight-line from the tensor wait to the arrival, so the lanes cannot be apart there today;
      //  the warp rendezvous makes that a property of the source: lane 0 arrives after every lane's stores and fence)
      __syncwarp();
      if (lane == 0) barArrive(hf + s);
    }
  } else {
    float o[64];
#pragma unroll
    for (int i = 0; i < 64; ++i) { o[i] = 0.f; }
#pragma unroll 1
    for (int c = 0; c < 4; ++c) {
      const int s = (c + 1) & 1;
      const uint32_t st = (s ? slot1 : slot0);
      barWait(hf + s, (uint32_t)(c >> 1));
      fenceF(o);
      asm volatile("wgmma.fence.sync.aligned;\n" ::: "memory");
      if constexpr (E8) {
        mmaQ128<1>(o, desc64q(st + 0u),  desc64q(st + (uint32_t)WUP_B + 0u));
        mmaQ128<1>(o, desc64q(st + 32u), desc64q(st + (uint32_t)WUP_B + 32u));
      } else {
        mmaSS128<1>(o, desc128(st + 0u),  desc128(st + (uint32_t)WUP_B + 0u));
        mmaSS128<1>(o, desc128(st + 32u), desc128(st + (uint32_t)WUP_B + 32u));
        mmaSS128<1>(o, desc128(st + 64u), desc128(st + (uint32_t)WUP_B + 64u));
        mmaSS128<1>(o, desc128(st + 96u), desc128(st + (uint32_t)WUP_B + 96u));
      }
      asm volatile("wgmma.commit_group.sync.aligned;\n" ::: "memory");
      asm volatile("wgmma.wait_group.sync.aligned 0;\n" ::: "memory");
      fenceF(o);
      if (tid == 128 && c < 2) {       // the slot is free: chunk c + 2
        barExpect(full + s, CH_B);
        if constexpr (E8) {
          tma3(st, &p.tm_u, full + s, 0, 0, c + 2);
        } else {
          tma3(st, &p.tm_up, full + s, 0, 0, c + 3);
          tma3(st + 16384u, &p.tm_up, full + s, 64, 0, c + 3);
        }
        tma3(st + (uint32_t)WUP_B, &p.tm_dn, full + s, 0, 0, c + 2);
      }
    }
#pragma unroll
    for (int c = 0; c < 16; ++c) {
      const int col = 8 * c + 2 * qE;
      if constexpr (E8) {
        *reinterpret_cast<float2*>(sO0 + rAE * OSTR + col) = make_float2(o[4 * c + 0] * invD, o[4 * c + 1] * invD);
        *reinterpret_cast<float2*>(sO0 + rBE * OSTR + col) = make_float2(o[4 * c + 2] * invD, o[4 * c + 3] * invD);
      } else {
        *reinterpret_cast<float2*>(sO0 + rAE * OSTR + col) = make_float2(o[4 * c + 0], o[4 * c + 1]);
        *reinterpret_cast<float2*>(sO0 + rBE * OSTR + col) = make_float2(o[4 * c + 2], o[4 * c + 3]);
      }
    }
  }
  __syncthreads();
    if (!p.out) {
      float4 tg3[(S5 && !COND16) ? 3 : 1]; uint2 tg3_16[(S5 && COND16) ? 3 : 1]; float pm3[S5 ? 3 : 1];
      if constexpr (S5) {
#pragma unroll
        for (int d = 0; d < 3; ++d) {
          const int pr = pos0 + d;
          if ((!G306B || d < 2 || s0 >= 3) && pr < p.q1) {
            if constexpr (COND16) tg3_16[d] = __ldg(reinterpret_cast<const uint2*>(p.tg16 + (size_t)pr * 128) + lane);
            else tg3[d] = __ldg(reinterpret_cast<const float4*>(p.tg + (size_t)pr * 128) + lane);
            pm3[d] = p.postMask ? __ldg(p.postMask + pr) : 1.f;
          } else {
            if constexpr (COND16) tg3_16[d] = make_uint2(0u, 0u);
            else tg3[d] = make_float4(0.f, 0.f, 0.f, 0.f);
            pm3[d] = 1.f;
          }
        }
      }
      auto epiStep = [&](auto rTag) {
        constexpr int r = decltype(rTag)::value;
        const int srow = cwarp * 8 + r;
        if (liveOf(r)) {
          const int row = rowOf(r);
          const float4 o0 = reinterpret_cast<const float4*>(sO0 + srow * OSTR)[lane];
          float4 xv = aReg[r];
          float4 tgv; float pmv = 1.f;
          if constexpr (S5) {
            tgv = COND16 ? u2f4h(selF(tg3_16, rTag)) : selF(tg3, rTag); pmv = selF(pm3, rTag);
          } else {
            const unsigned u = (unsigned)row - __umulhi((unsigned)row, p.invQ) * (unsigned)p.q1;
            const int pr = (row < p.q1) ? row : (int)(u >= (unsigned)p.q1 ? u - (unsigned)p.q1 : u);
            tgv = __ldg(reinterpret_cast<const float4*>(p.tg + (size_t)pr * 128) + lane);
            if (p.postMask) pmv = __ldg(p.postMask + pr);
          }
          if (p.roundOut) {
            const __half2 q0 = __floats2half2_rn(o0.x, o0.y), q1 = __floats2half2_rn(o0.z, o0.w);
            const float2 f0 = __half22float2(q0), f1 = __half22float2(q1);
            xv.x += f0.x * tgv.x; xv.y += f0.y * tgv.y; xv.z += f1.x * tgv.z; xv.w += f1.y * tgv.w;
          } else {
            xv.x += (o0.x) * tgv.x; xv.y += (o0.y) * tgv.y;
            xv.z += (o0.z) * tgv.z; xv.w += (o0.w) * tgv.w;
          }
          if (p.postMask) { xv.x *= pmv; xv.y *= pmv; xv.z *= pmv; xv.w *= pmv; }
          if constexpr (ACT16_OUT) {
            reinterpret_cast<uint2*>(p.actOut16 + (size_t)row * 128)[lane] = f4u2bf(xv);
          } else if (p.act) {
            reinterpret_cast<float4*>(p.act + (size_t)row * 128)[lane] = xv;
          }
          if (p.act16Out) {
            const __half2 h0 = __floats2half2_rn(xv.x, xv.y), h1 = __floats2half2_rn(xv.z, xv.w);
            reinterpret_cast<uint2*>(p.act16Out + (size_t)row * 128)[lane] =
                make_uint2(*reinterpret_cast<const unsigned*>(&h0), *reinterpret_cast<const unsigned*>(&h1));
          }
        }
      };
      epiStep(std::integral_constant<int, 0>{}); epiStep(std::integral_constant<int, 1>{});
      epiStep(std::integral_constant<int, 2>{}); epiStep(std::integral_constant<int, 3>{});
      epiStep(std::integral_constant<int, 4>{}); epiStep(std::integral_constant<int, 5>{});
      epiStep(std::integral_constant<int, 6>{}); epiStep(std::integral_constant<int, 7>{});
    } else {
#pragma unroll
      for (int r = 0; r < 8; ++r) {
        const int srow = cwarp * 8 + r;
        if (liveOf(r)) {
          const int row = rowOf(r);
          const float4 o0 = reinterpret_cast<const float4*>(sO0 + srow * OSTR)[lane];
          const __half2 q0 = __floats2half2_rn(o0.x, o0.y), q1 = __floats2half2_rn(o0.z, o0.w);
          reinterpret_cast<uint2*>(p.out + (size_t)row * 128)[lane] =
              make_uint2(*reinterpret_cast<const unsigned*>(&q0), *reinterpret_cast<const unsigned*>(&q1));
        }
      }
    }
#else
  if (threadIdx.x == 0) __trap();
#endif
}

struct Q2Lay {
  static constexpr int O_XK = SX_B, O_WA = 2 * SX_B, O_WB = O_WA + WUP_B, O_S = O_WB + WUP_B;
  static constexpr int O_BARS = O_S + SX_B;              // 114,688
  static constexpr int SMEM = O_BARS + 64;               // 114,752: (x + 1 KiB) x 2 = 231,552 <= 233,472 (228 KiB)
  static constexpr int THREADS = 256;
};
static_assert(2 * (Q2Lay::SMEM + 1024) <= 233472, "atomQkv90Ln2K shared memory");

// atomQkvSt90Ln2K (fable 12-21, #545b / #545c; gemini #588 COND16/ACT16_OUT/SKIP16/E8): atomQkvSt90LnK at two blocks an SM
#if LF_ATOM_ZQK90
template <int SRC, bool COND16 = false, bool ACT16_OUT = false, bool SKIP16 = false, bool E8 = false, bool ZQK = false>
#else
template <int SRC, bool COND16 = false, bool ACT16_OUT = false, bool SKIP16 = false, bool E8 = false>
#endif
__global__ void __launch_bounds__(256, 2) atomQkvSt90Ln2K(const __grid_constant__ QkvStParams p) {
#if LF_TRI90
  constexpr bool PRE_NORMED = false, ACT16_IN = false;
  constexpr bool S5 = !PRE_NORMED;
  static_assert(!PRE_NORMED || (!COND16 && !ACT16_IN), "atomQkv90Ln2K PRE_NORMED takes no conditioning");
  static_assert(!E8 || !PRE_NORMED, "atomQkv90Ln2K E8 norms its own rows");
  extern __shared__ __align__(1024) uint8_t smem[];
  uint8_t* sXq = smem;
  uint8_t* sXk = smem + Q2Lay::O_XK;
  uint64_t* full = reinterpret_cast<uint64_t*>(smem + Q2Lay::O_BARS);     // [2]: a warpgroup's weight slot
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, wg = __shfl_sync(~0u, tid >> 7, 0);
  const uint32_t slot = su(smem) + (uint32_t)(wg ? Q2Lay::O_WB : Q2Lay::O_WA);
  if (tid == 0) {
    asm volatile("prefetch.tensormap [%0];\n" :: "l"(&p.tm_w));
    barInit(full, 1); barInit(full + 1, 1);
    asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory");
#pragma unroll
    for (int s = 0; s < 2; ++s) {          // W_q -> warpgroup 0's slot, W_g -> warpgroup 1's
      const uint32_t st = su(smem) + (uint32_t)(s ? Q2Lay::O_WB : Q2Lay::O_WA);
      barExpect(full + s, WUP_B);
      if constexpr (E8) {                  // W_q + W_k -> warpgroup 0's slot, W_g + W_v -> warpgroup 1's
        tma3(st, &p.tm_w, full + s, 0, 0, s);
        tma3(st + 16384u, &p.tm_w, full + s, 0, 0, 2 + s);
      } else {
#if LF_ATOM_ZQK90
        const int slice = ZQK ? (1 + 2 * s) : s;
        tma3(st, &p.tm_w, full + s, 0, 0, slice);
        tma3(st + 16384u, &p.tm_w, full + s, 64, 0, slice);
#else
        tma3(st, &p.tm_w, full + s, 0, 0, s);
        tma3(st + 16384u, &p.tm_w, full + s, 64, 0, s);
#endif
      }
    }
  }
  const int a0 = (int)blockIdx.x * 64;
  {
    const uint32_t slab = (uint32_t)(lane >> 4), col8 = (uint32_t)(lane & 15);
    const uint32_t gran = col8 >> 1, sub = (col8 & 1u) << 3;
    if constexpr (PRE_NORMED) {
      PDL_WAIT(); PDL_TRIGGER();
      uint2 xq8[8], xk8[8];
#pragma unroll
      for (int r = 0; r < 8; ++r) {
        const int row = a0 + warp * 8 + r;
        if (row < p.A) {
          xq8[r] = __ldg(reinterpret_cast<const uint2*>(p.xqIn + (size_t)row * 128) + lane);
          xk8[r] = __ldg(reinterpret_cast<const uint2*>(p.xkIn + (size_t)row * 128) + lane);
        } else {
          xq8[r] = xk8[r] = make_uint2(0u, 0u);
        }
      }
#pragma unroll
      for (int r = 0; r < 8; ++r) {
        const int srow = warp * 8 + r;
        const uint32_t off = slab * 8192u + (uint32_t)srow * 128u + ((gran ^ ((uint32_t)srow & 7u)) << 4) + sub;
        *reinterpret_cast<uint2*>(sXq + off) = xq8[r];
        *reinterpret_cast<uint2*>(sXk + off) = xk8[r];
      }
    } else {
      // eight sample-fastest rows a warp: at most three positions (the third only when s0 >= 3)
      constexpr int NC = 3;
      const int idx0 = a0 + warp * 8;
      const int pos0 = idx0 / 5;
      const int s0   = idx0 - pos0 * 5;
      auto dpOf  = [&](int r) { const int off = s0 + r; return (off >= 10) ? 2 : (off >= 5) ? 1 : 0; };
      auto rowOf = [&](int r) { const int off = s0 + r, dp = (off >= 10) ? 2 : (off >= 5) ? 1 : 0, samp = off - dp * 5; return samp * p.q1 + pos0 + dp; };
      auto liveOf = [&](int) { return idx0 < p.A; };
      auto selC = [&](const auto& arr, auto rTag) {
        constexpr int r = decltype(rTag)::value;
        if constexpr (r % 5 == 0) return arr[r / 5];
        else return (s0 >= 5 - (r % 5)) ? arr[r / 5 + 1] : arr[r / 5];
      };
      float4 qs[COND16 ? 1 : NC], qh[COND16 ? 1 : NC], ks[COND16 ? 1 : NC], kh[COND16 ? 1 : NC];
      uint4 qp16[COND16 ? NC : 1], kp16[COND16 ? NC : 1];
#pragma unroll
      for (int d = 0; d < NC; ++d) {
        const int pr = pos0 + d;
        if ((d < 2 || s0 >= 3) && pr < p.q1) {
          if constexpr (COND16) {
            qp16[d] = __ldca(p.qScSh16 + (size_t)pr * 32 + lane);
            kp16[d] = __ldca(p.kScSh16 + (size_t)pr * 32 + lane);
          } else {
            qs[d] = __ldca(reinterpret_cast<const float4*>(p.qScale + (size_t)pr * 128) + lane);
            qh[d] = __ldca(reinterpret_cast<const float4*>(p.qShift + (size_t)pr * 128) + lane);
          }
        } else {
          if constexpr (COND16) { qp16[d] = kp16[d] = make_uint4(0u, 0u, 0u, 0u); }
          else { qs[d] = qh[d] = make_float4(0.f, 0.f, 0.f, 0.f); }
        }
      }
      // (f32 conditioning: the k side is 24 registers - with a previous-block term to apply first it is loaded after that
      //  step, when the term's 31 registers are free; without one, here with the q side)
      auto loadK = [&]() __attribute__((always_inline)) {
        if constexpr (!COND16) {
#pragma unroll
          for (int d = 0; d < NC; ++d) {
            const int pr = pos0 + d;
            if ((d < 2 || s0 >= 3) && pr < p.q1) {
              ks[d] = __ldca(reinterpret_cast<const float4*>(p.kScale + (size_t)pr * 128) + lane);
              kh[d] = __ldca(reinterpret_cast<const float4*>(p.kShift + (size_t)pr * 128) + lane);
            } else {
              ks[d] = kh[d] = make_float4(0.f, 0.f, 0.f, 0.f);
            }
          }
        }
      };
      // (#545: the start kernel's operands. By position: mask, gather index, query mask (and qStart); SRC 1: the skip rows)
      float gmS[NC], qmS[NC]; int aiS[NC];
      float4 q0S[SRC == 0 ? NC : 1];
      float4 skS[(SRC == 1 && !SKIP16) ? 8 : 1];
      uint2 skS16[(SRC == 1 && SKIP16) ? 8 : 1];
      float4 wp0 = make_float4(0.f, 0.f, 0.f, 0.f), wp1 = wp0, wp2 = wp0;
#pragma unroll
      for (int d = 0; d < NC; ++d) {
        const int pr = pos0 + d;
        gmS[d] = 0.f; qmS[d] = 0.f; aiS[d] = 0;
        if constexpr (SRC == 0) { q0S[d] = make_float4(0.f, 0.f, 0.f, 0.f); }
        if ((d < 2 || s0 >= 3) && pr < p.q1) {
          gmS[d] = __ldg(p.stGmask + pr);
          if (gmS[d] != 0.f) {
            const int raw = __ldg(p.stIdx + pr);
            if constexpr (SRC == 0) { aiS[d] = raw; }
            else { aiS[d] = (int)(p.stDense == 24 ? ((unsigned)raw / 24u) : ((unsigned)raw / (unsigned)p.stDense)); }
          }
          qmS[d] = __ldg(p.stQMask + pr);
          if constexpr (SRC == 0) { q0S[d] = __ldg(reinterpret_cast<const float4*>(p.stQ + (size_t)pr * 128) + lane); }
        }
      }
      if constexpr (SRC == 0) {
        wp0 = __ldg(reinterpret_cast<const float4*>(p.stWp) + lane);
        wp1 = __ldg(reinterpret_cast<const float4*>(p.stWp + 128) + lane);
        wp2 = __ldg(reinterpret_cast<const float4*>(p.stWp + 256) + lane);
      } else {
#pragma unroll
        for (int r = 0; r < 8; ++r) {
          if constexpr (SKIP16) {
            skS16[r] = liveOf(r) ? __ldg(reinterpret_cast<const uint2*>(p.stSkip16 + (size_t)rowOf(r) * 128) + lane) : make_uint2(0u, 0u);
          } else {
            skS[r] = liveOf(r) ? __ldg(reinterpret_cast<const float4*>(p.stQ + (size_t)rowOf(r) * 128) + lane) : make_float4(0.f, 0.f, 0.f, 0.f);
          }
        }
      }
      PDL_WAIT();
      PDL_TRIGGER();
      float4 v[8];
      auto makeRow = [&](auto rTag) {
        constexpr int r = decltype(rTag)::value;
        v[r] = make_float4(0.f, 0.f, 0.f, 0.f);
        if (liveOf(r)) {
          const int off5 = s0 + r, samp = off5 - dpOf(r) * 5;
          const float gm = selC(gmS, rTag), qm = selC(qmS, rTag);
          const int ai = selC(aiS, rTag);
          if constexpr (SRC == 0) {
            const float4 qs0 = selC(q0S, rTag);
            float4 u = make_float4(0.f, 0.f, 0.f, 0.f);
            if (gm != 0.f) {
              const float* pp = p.stX + ((size_t)ai + (size_t)samp * p.stN) * 3;
              const float p0 = __ldg(pp), p1 = __ldg(pp + 1), p2 = __ldg(pp + 2);
              u.x = fmaf(p0, wp0.x, fmaf(p1, wp1.x, p2 * wp2.x));
              u.y = fmaf(p0, wp0.y, fmaf(p1, wp1.y, p2 * wp2.y));
              u.z = fmaf(p0, wp0.z, fmaf(p1, wp1.z, p2 * wp2.z));
              u.w = fmaf(p0, wp0.w, fmaf(p1, wp1.w, p2 * wp2.w));
            }
            v[r] = make_float4(fmaf(u.x, qm, qs0.x), fmaf(u.y, qm, qs0.y), fmaf(u.z, qm, qs0.z), fmaf(u.w, qm, qs0.w));
          } else {
            const float4 u = (gm != 0.f)
                ? __ldg(reinterpret_cast<const float4*>(p.stX + ((size_t)ai + (size_t)samp * p.stN) * 128) + lane)
                : make_float4(0.f, 0.f, 0.f, 0.f);
            float4 sk;
            if constexpr (SKIP16) { sk = u2f4(skS16[SRC == 1 ? r : 0]); }
            else                  { sk = skS[SRC == 1 ? r : 0]; }
            v[r] = make_float4((u.x + sk.x) * qm, (u.y + sk.y) * qm, (u.z + sk.z) * qm, (u.w + sk.w) * qm);
          }
          if constexpr (ACT16_OUT) {
            reinterpret_cast<uint2*>(p.stActOut16 + (size_t)rowOf(r) * 128)[lane] = f4u2bf(v[r]);
          } else {
            reinterpret_cast<float4*>(p.act + (size_t)rowOf(r) * 128)[lane] = v[r];
          }
        }
      };
      makeRow(std::integral_constant<int, 0>{}); makeRow(std::integral_constant<int, 1>{});
      makeRow(std::integral_constant<int, 2>{}); makeRow(std::integral_constant<int, 3>{});
      makeRow(std::integral_constant<int, 4>{}); makeRow(std::integral_constant<int, 5>{});
      makeRow(std::integral_constant<int, 6>{}); makeRow(std::integral_constant<int, 7>{});
      loadK();     // (the k side's 24 registers, once the start operands are dead; no-op when COND16)
      // the start kernels' one-pass LayerNorm (sum and sum of squares, the eight rows' reductions in flight together)
      float red[8], red2[8];
#pragma unroll
      for (int r = 0; r < 8; ++r) {
        red[r]  = (v[r].x + v[r].y) + (v[r].z + v[r].w);
        red2[r] = fmaf(v[r].x, v[r].x, fmaf(v[r].y, v[r].y, fmaf(v[r].z, v[r].z, v[r].w * v[r].w)));
      }
#pragma unroll
      for (int o = 16; o; o >>= 1) {
#pragma unroll
        for (int r = 0; r < 8; ++r) {
          red[r]  += __shfl_xor_sync(0xffffffffu, red[r], o);
          red2[r] += __shfl_xor_sync(0xffffffffu, red2[r], o);
        }
      }
      auto storeQk = [&](auto rTag) {
        constexpr int r = decltype(rTag)::value;
        const int srow = warp * 8 + r;
        uint2 hq = make_uint2(0u, 0u), hk = make_uint2(0u, 0u);
        uint32_t q4 = 0u, k4 = 0u;
        if (liveOf(r)) {
          float4 a, b, c2, dd;
          if constexpr (COND16) {
            const uint4 qpv = selC(qp16, rTag), kpv = selC(kp16, rTag);
            a = u2f4h(make_uint2(qpv.x, qpv.y)); b = u2f4bf(make_uint2(qpv.z, qpv.w));
            c2 = u2f4h(make_uint2(kpv.x, kpv.y)); dd = u2f4bf(make_uint2(kpv.z, kpv.w));
          } else {
            a = selC(qs, rTag); b = selC(qh, rTag); c2 = selC(ks, rTag); dd = selC(kh, rTag);
          }
          const float mean = red[r] * (1.f / 128.f);
          const float inv = rsqrtf(fmaxf(fmaf(-mean, mean, red2[r] * (1.f / 128.f)), 0.f) + 1e-5f);
          const float mi = -mean * inv;
          const float n0 = fmaf(v[r].x, inv, mi), n1 = fmaf(v[r].y, inv, mi), n2 = fmaf(v[r].z, inv, mi), n3 = fmaf(v[r].w, inv, mi);
          if constexpr (E8) {
            q4 = pack2q(fmaf(a.x, n0, b.x), fmaf(a.y, n1, b.y)) | (pack2q(fmaf(a.z, n2, b.z), fmaf(a.w, n3, b.w)) << 16);
            k4 = pack2q(fmaf(c2.x, n0, dd.x), fmaf(c2.y, n1, dd.y)) | (pack2q(fmaf(c2.z, n2, dd.z), fmaf(c2.w, n3, dd.w)) << 16);
          } else {
            const half2 q01 = __floats2half2_rn(fmaf(a.x, n0, b.x), fmaf(a.y, n1, b.y)), q23 = __floats2half2_rn(fmaf(a.z, n2, b.z), fmaf(a.w, n3, b.w));
            const half2 k01 = __floats2half2_rn(fmaf(c2.x, n0, dd.x), fmaf(c2.y, n1, dd.y)), k23 = __floats2half2_rn(fmaf(c2.z, n2, dd.z), fmaf(c2.w, n3, dd.w));
            hq = make_uint2(*reinterpret_cast<const uint32_t*>(&q01), *reinterpret_cast<const uint32_t*>(&q23));
            hk = make_uint2(*reinterpret_cast<const uint32_t*>(&k01), *reinterpret_cast<const uint32_t*>(&k23));
          }
        }
        if constexpr (E8) {
          const uint32_t off8 = (uint32_t)srow * 128u + ((((uint32_t)lane >> 2) ^ ((uint32_t)srow & 7u)) << 4) + ((uint32_t)lane & 3u) * 4u;
          *reinterpret_cast<uint32_t*>(sXq + off8) = q4;
          *reinterpret_cast<uint32_t*>(sXk + off8) = k4;
        } else {
          const uint32_t off = slab * 8192u + (uint32_t)srow * 128u + ((gran ^ ((uint32_t)srow & 7u)) << 4) + sub;
          *reinterpret_cast<uint2*>(sXq + off) = hq;
          *reinterpret_cast<uint2*>(sXk + off) = hk;
        }
      };
      storeQk(std::integral_constant<int, 0>{}); storeQk(std::integral_constant<int, 1>{});
      storeQk(std::integral_constant<int, 2>{}); storeQk(std::integral_constant<int, 3>{});
      storeQk(std::integral_constant<int, 4>{}); storeQk(std::integral_constant<int, 5>{});
      storeQk(std::integral_constant<int, 6>{}); storeQk(std::integral_constant<int, 7>{});
    }
  }
  asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
  __syncthreads();

  float acc[64];
  auto product = [&](uint32_t sX_u, uint32_t wOff) __attribute__((always_inline)) {
    fenceF(acc);
    asm volatile("wgmma.fence.sync.aligned;\n" ::: "memory");
    if constexpr (E8) {
      mmaQ128<0>(acc, desc128(sX_u + 0u),  desc128(slot + wOff + 0u));
      mmaQ128<1>(acc, desc128(sX_u + 32u), desc128(slot + wOff + 32u));
      mmaQ128<1>(acc, desc128(sX_u + 64u), desc128(slot + wOff + 64u));
      mmaQ128<1>(acc, desc128(sX_u + 96u), desc128(slot + wOff + 96u));
    } else {
    mmaSS128<0>(acc, desc128(sX_u + 0u),         desc128(slot + 0u));
    mmaSS128<1>(acc, desc128(sX_u + 32u),        desc128(slot + 32u));
    mmaSS128<1>(acc, desc128(sX_u + 64u),        desc128(slot + 64u));
    mmaSS128<1>(acc, desc128(sX_u + 96u),        desc128(slot + 96u));
    mmaSS128<1>(acc, desc128(sX_u + 8192u + 0u), desc128(slot + 16384u + 0u));
    mmaSS128<1>(acc, desc128(sX_u + 8192u + 32u),desc128(slot + 16384u + 32u));
    mmaSS128<1>(acc, desc128(sX_u + 8192u + 64u),desc128(slot + 16384u + 64u));
    mmaSS128<1>(acc, desc128(sX_u + 8192u + 96u),desc128(slot + 16384u + 96u));
    }
    asm volatile("wgmma.commit_group.sync.aligned;\n" ::: "memory");
    asm volatile("wgmma.wait_group.sync.aligned 0;\n" ::: "memory");
    fenceF(acc);
  };
  const int wiw = warp & 3, g = lane >> 2, q = lane & 3;
  const int rA = wiw * 16 + g, rB = rA + 8;
  uint8_t* stg = smem + (wg ? 0 : Q2Lay::O_S);          // warpgroup 0: the spare tile; warpgroup 1: Xq, dead after the first pair
#if LF_ATOM_ZQK90
  auto stageAndStore = [&](half* dstBase, int forcedColOff = -1) __attribute__((always_inline)) {
    const int colOff = (forcedColOff >= 0) ? forcedColOff : (wg * 128);
#else
  auto stageAndStore = [&](half* dstBase) __attribute__((always_inline)) {
    const int colOff = wg * 128;
#endif
    uint32_t* myOut32 = reinterpret_cast<uint32_t*>(stg);
    const uint4* myOutU4 = reinterpret_cast<const uint4*>(stg);
#pragma unroll
    for (int c = 0; c < 16; ++c) {
      myOut32[rA * 64 + ((c ^ (rA & 7)) << 2) + q] = pack2h(acc[4 * c + 0], acc[4 * c + 1]);
      myOut32[rB * 64 + ((c ^ (rB & 7)) << 2) + q] = pack2h(acc[4 * c + 2], acc[4 * c + 3]);
    }
    __syncwarp();
    const int col16 = lane & 15, sub = lane >> 4;
    if constexpr (S5) {
      // (ChatGPT #684: A = 5 q1 with q1 % 8 == 0, so rows of 8 are live or dead together: two tests, stores in groups of four)
#pragma unroll
      for (int jg = 0; jg < 8; jg += 4) {
        if (a0 + wiw * 16 + 2 * jg < p.A) {
          uint4 v[4];
#pragma unroll
          for (int j = 0; j < 4; ++j) { const int srow = wiw * 16 + 2 * (jg + j) + sub; v[j] = myOutU4[srow * 16 + (col16 ^ (srow & 7))]; }
#pragma unroll
          for (int j = 0; j < 4; ++j) {
            const int idx = a0 + wiw * 16 + 2 * (jg + j) + sub, pos = idx / 5, samp = idx - pos * 5, row = samp * p.q1 + pos;
            *reinterpret_cast<uint4*>(dstBase + (size_t)row * 256 + colOff + col16 * 8) = v[j];
          }
        }
      }
    } else {
#pragma unroll
      for (int j = 0; j < 8; ++j) {
        const int srow = wiw * 16 + 2 * j + sub;
        const int idx = a0 + srow;
        if (idx < p.A) *reinterpret_cast<uint4*>(dstBase + (size_t)idx * 256 + colOff + col16 * 8) = myOutU4[srow * 16 + (col16 ^ (srow & 7))];
      }
    }
  };

#if LF_ATOM_ZQK90
  if constexpr (ZQK && !E8) {
    // Single parallel pass: wg0 computes Gate (W_g * sXq -> p.qg + 128), wg1 computes V (W_v * sXk -> p.kv + 128).
    barWait(full + wg, 0);
    product(wg ? su(sXk) : su(sXq), 0u);
    __syncthreads();
    stageAndStore(wg ? p.kv : p.qg, 128);
  } else {
#endif
  // first pair: q (warpgroup 0) and g (warpgroup 1) from Xq
  barWait(full + wg, 0);
  product(su(sXq), 0u);
  if constexpr (!E8) {
    if ((tid & 127) == 0) {      // the slot is free: W_k (warpgroup 0) / W_v (warpgroup 1)
      barExpect(full + wg, WUP_B);
      tma3(slot, &p.tm_w, full + wg, 0, 0, 2 + wg);
      tma3(slot + 16384u, &p.tm_w, full + wg, 64, 0, 2 + wg);
    }
  }
  __syncthreads();             // Xq is dead in both warpgroups
  stageAndStore(p.qg);
  // second pair: k and v from Xk (E8: their weights are the slot's second half, there since the start)
  if constexpr (!E8) barWait(full + wg, 1);
  product(su(sXk), E8 ? 16384u : 0u);
  __syncwarp();   // the warp's row stores of the first output are issued
  stageAndStore(p.kv);
#if LF_ATOM_ZQK90
  }
#endif
#else
  if (threadIdx.x == 0) __trap();
#endif
}

// (fable #538b) atomFfn90Ln2K<true, true, ACT16_IN, true, E8> on the fold path (p.out == nullptr), followed on the same 64
// rows by the NEXT block's atomQkv90Ln2K<false, true, true, E8>: the bf16 rows this kernel has just stored are normed from
// the registers, and the two warpgroups run the four projections as that kernel does (warpgroup 0: q then k, warpgroup 1:
// gate then v). The Qkv's tiles live in the Ffn's dead ones: Xq / Xk in [0, 32 KiB) once the epilogue has read the down
// sums there, warpgroup 0's weights at 80 KiB (slot 1, free after chunk 2: asked for then), warpgroup 1's at 48 KiB
// (slot 0's down third + slot 1's head, free after chunk 3), warpgroup 0's output stage at 32 KiB. Two blocks an SM, 256
// threads, 114,752 B as before. Same arithmetic, rounding points and stores as the two kernels.
#if LF_ATOM_ZQK90
template <bool ACT16_IN, bool E8, bool ZQK = false>
#else
template <bool ACT16_IN, bool E8>
#endif
__global__ void __launch_bounds__(256, 2) atomFfnQkv90Ln2K(const __grid_constant__ LnQParams p) {
  // (ChatGPT #686: the launcher fuses only calls without out / act16Out, so their store arms are dropped here)
  constexpr bool HAS_OUT = false, HAS_ACT16 = false;
#if LF_TRI90
  constexpr bool S5 = true, FAST64 = true, G306B = true, COND16 = true, ACT16_OUT = true;
  constexpr int QA_O = 81920, QB_O = 49152, QS_O = 32768;
  static_assert(QA_O >= Ln2Lay::O_S1 && QA_O + WUP_B <= Ln2Lay::O_BARS && QB_O >= Ln2Lay::O_S0 + WUP_B && QB_O + WUP_B <= QA_O &&
                QS_O + SX_B <= QB_O && 64 * 132 * 4 <= QB_O, "atomFfnQkv90Ln2K tiles");
  extern __shared__ __align__(1024) uint8_t smem[];
  uint8_t* sX = smem;
  uint8_t* sAtt = smem + Ln2Lay::O_ATT;
  uint64_t* full = reinterpret_cast<uint64_t*>(smem + Ln2Lay::O_BARS);   // [2]: a slot's weights are in
  uint64_t* hf = full + 2;                                                // [2]: a slot's hidden tile is written
  uint64_t* fullQ = full + 4;                                             // [2]: a warpgroup's Qkv weights are in
  const int tid = threadIdx.x, cwarp = tid >> 5, lane = tid & 31;
  const uint32_t slot0 = su(smem) + (uint32_t)Ln2Lay::O_S0, slot1 = su(smem) + (uint32_t)Ln2Lay::O_S1;
  if (tid == 0) {
    asm volatile("prefetch.tensormap [%0];\n prefetch.tensormap [%1];\n" :: "l"(&p.tm_up), "l"(&p.tm_dn));
    asm volatile("prefetch.tensormap [%0];\n" :: "l"(&p.tm_w));
    barInit(full, 1); barInit(full + 1, 1); barInit(hf, 4); barInit(hf + 1, 4); barInit(fullQ, 1); barInit(fullQ + 1, 1);
    asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory");
  }
  __syncthreads();
  if (tid == 0) {            // TR2's weights -> slot 0
    barExpect(full, WUP_B);
    tma3(slot0, &p.tm_up, full, 0, 0, 0);
    tma3(slot0 + 16384u, &p.tm_up, full, 64, 0, 0);
  }
  constexpr uint32_t CH_B = E8 ? 24576u : (uint32_t)STG_B;       // a chunk's up + down tiles
  if (tid == 128) {          // chunk 0 -> slot 1
    barExpect(full + 1, CH_B);
    if constexpr (E8) {
      tma3(slot1, &p.tm_u, full + 1, 0, 0, 0);
    } else {
      tma3(slot1, &p.tm_up, full + 1, 0, 0, 1);
      tma3(slot1 + 16384u, &p.tm_up, full + 1, 64, 0, 1);
    }
    tma3(slot1 + WUP_B, &p.tm_dn, full + 1, 0, 0, 0);
  }
  const float invU = E8 ? __ldg(p.e8sc) : 1.f, invD = E8 ? __ldg(p.e8sc + 1) : 1.f;
  const float cU = 0.5f * invU, kH = 0.5f * invU * invU * p.e8h;
  const int wg = __shfl_sync(~0u, tid >> 7, 0);
  const int a0 = (int)blockIdx.x * 64;
  const uint32_t sX_u = su(sX);
  const uint32_t slab = (uint32_t)(lane >> 4), col8 = (uint32_t)(lane & 15);
  const uint32_t gran = col8 >> 1, sub = (col8 & 1u) << 3;

  constexpr int NC = S5 ? 3 : 8;
  const int idx0 = a0 + cwarp * 8;
  const int pos0 = S5 ? (idx0 / 5) : 0;
  const int s0   = S5 ? (idx0 - pos0 * 5) : 0;
  auto dpOf = [&](int r) {
    if constexpr (S5) {
      const int off = s0 + r;
      return (off >= 10) ? 2 : (off >= 5) ? 1 : 0;
    } else {
      return r;
    }
  };
  auto posOf = [&](int r) { return S5 ? (pos0 + dpOf(r)) : 0; };
  auto rowOf = [&](int r) {
    if constexpr (S5) {
      const int off = s0 + r, dp = (off >= 10) ? 2 : (off >= 5) ? 1 : 0, samp = off - dp * 5;
      return samp * p.q1 + pos0 + dp;
    } else {
      return idx0 + r;
    }
  };
  auto liveOf = [&](int r) { return S5 ? (idx0 < p.A) : (idx0 + r < p.A); };
  auto selF = [&](const auto& arr, auto rTag) {
    constexpr int r = decltype(rTag)::value;
    if constexpr (!S5) return arr[r];
    else if constexpr (r % 5 == 0) return arr[r / 5];
    else return (s0 >= 5 - (r % 5)) ? arr[r / 5 + 1] : arr[r / 5];
  };
  float4 aReg[FAST64 ? 8 : 1];
  uint2 aRaw16[(FAST64 && ACT16_IN) ? 8 : 1];
  float4 gPre[(FAST64 && !COND16) ? NC : 1], scPre[(FAST64 && !COND16) ? NC : 1], shPre[(FAST64 && !COND16) ? NC : 1];
  uint2 gPre16[(FAST64 && COND16) ? NC : 1];
  uint4 spPre16[(FAST64 && COND16) ? NC : 1];
  if constexpr (FAST64) {
#pragma unroll
    for (int r = 0; r < 8; ++r) {
      if constexpr (ACT16_IN) {
        aRaw16[r] = liveOf(r) ? __ldca(reinterpret_cast<const uint2*>(p.actIn16 + (size_t)rowOf(r) * 128) + lane) : make_uint2(0u, 0u);
      } else {
        aReg[r] = liveOf(r) ? __ldca(reinterpret_cast<const float4*>(p.act + (size_t)rowOf(r) * 128) + lane) : make_float4(0.f, 0.f, 0.f, 0.f);
      }
    }
    if constexpr (S5) {
#pragma unroll
      for (int d = 0; d < 3; ++d) {
        const int pr = pos0 + d;
        if ((!G306B || d < 2 || s0 >= 3) && pr < p.q1) {
          if constexpr (COND16) {
            gPre16[d] = __ldca(reinterpret_cast<const uint2*>(p.gate16 + (size_t)pr * 128) + lane);
            spPre16[d] = __ldca(p.scSh16 + (size_t)pr * 32 + lane);
          } else {
            gPre[d]  = __ldca(reinterpret_cast<const float4*>(p.gate  + (size_t)pr * 128) + lane);
            scPre[d] = __ldca(reinterpret_cast<const float4*>(p.scale + (size_t)pr * 128) + lane);
            shPre[d] = __ldca(reinterpret_cast<const float4*>(p.shift + (size_t)pr * 128) + lane);
          }
        } else {
          if constexpr (COND16) { gPre16[d] = make_uint2(0u, 0u); spPre16[d] = make_uint4(0u, 0u, 0u, 0u); }
          else { gPre[d] = scPre[d] = shPre[d] = make_float4(0.f, 0.f, 0.f, 0.f); }
        }
      }
    } else {
#pragma unroll
      for (int r = 0; r < 8; ++r) {
        const int row = idx0 + r;
        if (row < p.A) {
          const unsigned u = (unsigned)row - __umulhi((unsigned)row, p.invQ) * (unsigned)p.q1;
          const int pr = (row < p.q1) ? row : (int)(u >= (unsigned)p.q1 ? u - (unsigned)p.q1 : u);
          gPre[r]  = __ldca(reinterpret_cast<const float4*>(p.gate  + (size_t)pr * 128) + lane);
          scPre[r] = __ldca(reinterpret_cast<const float4*>(p.scale + (size_t)pr * 128) + lane);
          shPre[r] = __ldca(reinterpret_cast<const float4*>(p.shift + (size_t)pr * 128) + lane);
        } else {
          gPre[r] = scPre[r] = shPre[r] = make_float4(0.f, 0.f, 0.f, 0.f);
        }
      }
    }
    PDL_WAIT();
    PDL_TRIGGER();
  }
  {
    // Load gathered (p.y) -> sX (SWIZZLE_128B); BOTH WGs run mmaSS64 in parallel (0 C7518!)
    uint2 y8[8];
#pragma unroll
    for (int r = 0; r < 8; ++r) {
      y8[r] = liveOf(r) ? __ldg(reinterpret_cast<const uint2*>(p.y + (size_t)rowOf(r) * 128) + lane) : make_uint2(0u, 0u);
    }
#pragma unroll
    for (int r = 0; r < 8; ++r) {
      const int srow = cwarp * 8 + r;
      const uint32_t off = slab * 8192u + (uint32_t)srow * 128u + ((gran ^ ((uint32_t)srow & 7u)) << 4) + sub;
      *reinterpret_cast<uint2*>(sX + off) = y8[r];
    }
    asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
    __syncthreads();

    barWait(full, 0);
    const uint32_t st = slot0 + (uint32_t)wg * 8192u;
    float att_acc[32];
    fenceF(att_acc);
    asm volatile("wgmma.fence.sync.aligned;\n" ::: "memory");
    mmaSS64<0>(att_acc, desc128(sX_u + 0u),         desc128(st + 0u));
    mmaSS64<1>(att_acc, desc128(sX_u + 32u),        desc128(st + 32u));
    mmaSS64<1>(att_acc, desc128(sX_u + 64u),        desc128(st + 64u));
    mmaSS64<1>(att_acc, desc128(sX_u + 96u),        desc128(st + 96u));
    mmaSS64<1>(att_acc, desc128(sX_u + 8192u + 0u), desc128(st + 16384u + 0u));
    mmaSS64<1>(att_acc, desc128(sX_u + 8192u + 32u),desc128(st + 16384u + 32u));
    mmaSS64<1>(att_acc, desc128(sX_u + 8192u + 64u),desc128(st + 16384u + 64u));
    mmaSS64<1>(att_acc, desc128(sX_u + 8192u + 96u),desc128(st + 16384u + 96u));
    asm volatile("wgmma.commit_group.sync.aligned;\n" ::: "memory");
    asm volatile("wgmma.wait_group.sync.aligned 0;\n" ::: "memory");
    fenceF(att_acc);
    const int wiw = cwarp & 3, g = lane >> 2, q = lane & 3;
    const int rA = wiw * 16 + g, rB = rA + 8;
    uint32_t* sAtt32 = reinterpret_cast<uint32_t*>(sAtt);
#pragma unroll
    for (int c = 0; c < 8; ++c) {
      const int u2_idx = (wg * 16) + ((c << 1) | (q >> 1));
      sAtt32[rA * 64 + ((u2_idx ^ (rA & 7)) << 1) + (q & 1)] = pack2h(att_acc[4 * c + 0], att_acc[4 * c + 1]);
      sAtt32[rB * 64 + ((u2_idx ^ (rB & 7)) << 1) + (q & 1)] = pack2h(att_acc[4 * c + 2], att_acc[4 * c + 3]);
    }
    __syncthreads();
    if (tid == 128) {        // every warp is past TR2's products: chunk 1's up weights over TR2's (its down tile follows the residual)
      barExpect(full, CH_B);
      if constexpr (E8) {
        tma3(slot0, &p.tm_u, full, 0, 0, 1);
      } else {
        tma3(slot0, &p.tm_up, full, 0, 0, 2);
        tma3(slot0 + 16384u, &p.tm_up, full, 64, 0, 2);
      }
    }
    const uint2* sAttU2 = reinterpret_cast<const uint2*>(sAtt);
    {
      float red[8], mean8[8];
      auto stepResT = [&](auto rTag) {
        constexpr int r = decltype(rTag)::value;
        const int srow = cwarp * 8 + r;
        float4 v = ACT16_IN ? u2f4bf(aRaw16[r]) : aReg[r];
        if (liveOf(r)) {
          const float4 dv = u2f4(sAttU2[srow * 32 + (lane ^ (srow & 7))]);
          const float4 gv = COND16 ? u2f4h(selF(gPre16, rTag)) : selF(gPre, rTag);
          v.x += dv.x * gv.x; v.y += dv.y * gv.y; v.z += dv.z * gv.z; v.w += dv.w * gv.w;
          if (HAS_OUT) reinterpret_cast<float4*>(p.act + (size_t)rowOf(r) * 128)[lane] = v;
        }
        aReg[r] = v;                  // (the one copy of the row: the centred row is re-derived from it, 32 registers less)
        red[r] = (v.x + v.y) + (v.z + v.w);
      };
      stepResT(std::integral_constant<int, 0>{}); stepResT(std::integral_constant<int, 1>{});
      stepResT(std::integral_constant<int, 2>{}); stepResT(std::integral_constant<int, 3>{});
      stepResT(std::integral_constant<int, 4>{}); stepResT(std::integral_constant<int, 5>{});
      stepResT(std::integral_constant<int, 6>{}); stepResT(std::integral_constant<int, 7>{});
#pragma unroll
      for (int o = 16; o; o >>= 1) {
#pragma unroll
        for (int r = 0; r < 8; ++r) red[r] += __shfl_xor_sync(~0u, red[r], o);
      }
#pragma unroll
      for (int r = 0; r < 8; ++r) {
        float4 v = aReg[r];
        const float mean = red[r] * (1.f / 128.f);
        mean8[r] = mean;
        v.x -= mean; v.y -= mean; v.z -= mean; v.w -= mean;
        red[r] = (v.x * v.x + v.y * v.y) + (v.z * v.z + v.w * v.w);
      }
#pragma unroll
      for (int o = 16; o; o >>= 1) {
#pragma unroll
        for (int r = 0; r < 8; ++r) red[r] += __shfl_xor_sync(~0u, red[r], o);
      }
      auto storeXT = [&](auto rTag) {
        constexpr int r = decltype(rTag)::value;
        const int srow = cwarp * 8 + r;
        uint2 h2 = make_uint2(0u, 0u);
        uint32_t q4 = 0u;
        if (liveOf(r)) {
          float4 v = aReg[r];
          const float mean = mean8[r];
          v.x -= mean; v.y -= mean; v.z -= mean; v.w -= mean;
          float4 sc, sh;
          if constexpr (COND16) {
            const uint4 sp = selF(spPre16, rTag);
            sc = u2f4h(make_uint2(sp.x, sp.y)); sh = u2f4bf(make_uint2(sp.z, sp.w));
          } else {
            sc = selF(scPre, rTag); sh = selF(shPre, rTag);
          }
          const float inv = rsqrtf(red[r] * (1.f / 128.f) + p.eps);
          if constexpr (E8) {     // (rounded as they are: |x| < 448, and e4m3's subnormal step 2^-10 is far below its 3-bit rounding of a row's larger values)
            q4 = pack2q(sc.x * (v.x * inv) + sh.x, sc.y * (v.y * inv) + sh.y) |
                 (pack2q(sc.z * (v.z * inv) + sh.z, sc.w * (v.w * inv) + sh.w) << 16);
          } else {
            h2 = make_uint2(pack2h(sc.x * (v.x * inv) + sh.x, sc.y * (v.y * inv) + sh.y),
                            pack2h(sc.z * (v.z * inv) + sh.z, sc.w * (v.w * inv) + sh.w));
          }
        }
        if constexpr (E8) {      // a row = 128 bytes, one 128B-swizzled line: this thread's four channels
          *reinterpret_cast<uint32_t*>(sX + (uint32_t)srow * 128u + ((((uint32_t)lane >> 2) ^ ((uint32_t)srow & 7u)) << 4) + ((uint32_t)lane & 3u) * 4u) = q4;
        } else {
          const uint32_t off = slab * 8192u + (uint32_t)srow * 128u + ((gran ^ ((uint32_t)srow & 7u)) << 4) + sub;
          *reinterpret_cast<uint2*>(sX + off) = h2;
        }
      };
      storeXT(std::integral_constant<int, 0>{}); storeXT(std::integral_constant<int, 1>{});
      storeXT(std::integral_constant<int, 2>{}); storeXT(std::integral_constant<int, 3>{});
      storeXT(std::integral_constant<int, 4>{}); storeXT(std::integral_constant<int, 5>{});
      storeXT(std::integral_constant<int, 6>{}); storeXT(std::integral_constant<int, 7>{});
    }
  }
  asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
  __syncthreads();
  if (tid == 128) tma3(slot0 + WUP_B, &p.tm_dn, full, 0, 0, 1);   // chunk 1's down weights over the dead TR2 result

  constexpr int OSTR = 132;
  float* sO0 = reinterpret_cast<float*>(smem);
  const int wiwE = cwarp & 3, gE = lane >> 2, qE = lane & 3;
  const int rAE = wiwE * 16 + gE, rBE = rAE + 8;
  if (wg == 0) {
    float gv[64];
#pragma unroll 1
    for (int c = 0; c < 4; ++c) {
      const int s = (c + 1) & 1;
      const uint32_t st = (s ? slot1 : slot0);
      barWait(full + s, (c == 1 || c == 2) ? 1u : 0u);
      fenceF(gv);
      asm volatile("wgmma.fence.sync.aligned;\n" ::: "memory");
      if constexpr (E8) {
        mmaQ128<0>(gv, desc128(sX_u + 0u),  desc128(st + 0u));
        mmaQ128<1>(gv, desc128(sX_u + 32u), desc128(st + 32u));
        mmaQ128<1>(gv, desc128(sX_u + 64u), desc128(st + 64u));
        mmaQ128<1>(gv, desc128(sX_u + 96u), desc128(st + 96u));
      } else {
        mmaSS128<0>(gv, desc128(sX_u + 0u),         desc128(st + 0u));
        mmaSS128<1>(gv, desc128(sX_u + 32u),        desc128(st + 32u));
        mmaSS128<1>(gv, desc128(sX_u + 64u),        desc128(st + 64u));
        mmaSS128<1>(gv, desc128(sX_u + 96u),        desc128(st + 96u));
        mmaSS128<1>(gv, desc128(sX_u + 8192u + 0u), desc128(st + 16384u + 0u));
        mmaSS128<1>(gv, desc128(sX_u + 8192u + 32u),desc128(st + 16384u + 32u));
        mmaSS128<1>(gv, desc128(sX_u + 8192u + 64u),desc128(st + 16384u + 64u));
        mmaSS128<1>(gv, desc128(sX_u + 8192u + 96u),desc128(st + 16384u + 96u));
      }
      asm volatile("wgmma.commit_group.sync.aligned;\n" ::: "memory");
      asm volatile("wgmma.wait_group.sync.aligned 0;\n" ::: "memory");
      fenceF(gv);
      // SwiGLU, and the hidden tile [64 rows][64 k] f16 into the slot's first 8 KiB as an SW128 A operand (the up weights are dead)
      // (E8: e4m3 at p.e8h into the first 4 KiB, 64-byte rows under the 64B swizzle)
      uint8_t* hS = smem + (s ? Ln2Lay::O_S1 : Ln2Lay::O_S0);
#pragma unroll
      for (int cc = 0; cc < 8; ++cc) {
        if constexpr (E8) {
          // (g = G invU, v = V invU: h e8h = G sigmoid(G invU) V (invU^2 e8h), and the sigmoid is 0.5 tanh(0.5 g) + 0.5: both
          //  factors go into its constants - no multiply more than the f16 form)
          auto sw = [&](int k) {
            const float G = gv[4 * cc + k];
            float th; asm("tanh.approx.f32 %0, %1;\n" : "=f"(th) : "f"(cU * G));
            return G * fmaf(kH, th, kH) * gv[32 + 4 * cc + k];
          };
          *reinterpret_cast<uint16_t*>(hS + rAE * 64 + (((cc >> 1) ^ ((rAE >> 1) & 3)) << 4) + (cc & 1) * 8 + qE * 2) = (uint16_t)pack2q(sw(0), sw(1));
          *reinterpret_cast<uint16_t*>(hS + rBE * 64 + (((cc >> 1) ^ ((rBE >> 1) & 3)) << 4) + (cc & 1) * 8 + qE * 2) = (uint16_t)pack2q(sw(2), sw(3));
        } else {
          auto sw = [&](int k) { const float gg = gv[4 * cc + k]; return gg * sigm(gg) * gv[32 + 4 * cc + k]; };
          *reinterpret_cast<uint32_t*>(hS + rAE * 128 + ((cc ^ (rAE & 7)) << 4) + qE * 4) = pack2h(sw(0), sw(1));
          *reinterpret_cast<uint32_t*>(hS + rBE * 128 + ((cc ^ (rBE & 7)) << 4) + qE * 4) = pack2h(sw(2), sw(3));
        }
      }
      asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
      // (fable #774, CZ: the hidden tile is 32 lanes' stores, each lane's own proxy fence, and ONE arrival by lane 0. The
      //  compiled code is straight-line from the tensor wait to the arrival, so the lanes cannot be apart there today;
      //  the warp rendezvous makes that a property of the source: lane 0 arrives after every lane's stores and fence)
      __syncwarp();
      if (lane == 0) barArrive(hf + s);
    }
  } else {
    float o[64];
#pragma unroll
    for (int i = 0; i < 64; ++i) { o[i] = 0.f; }
#pragma unroll 1
    for (int c = 0; c < 4; ++c) {
      const int s = (c + 1) & 1;
      const uint32_t st = (s ? slot1 : slot0);
      barWait(hf + s, (uint32_t)(c >> 1));
      fenceF(o);
      asm volatile("wgmma.fence.sync.aligned;\n" ::: "memory");
      if constexpr (E8) {
        mmaQ128<1>(o, desc64q(st + 0u),  desc64q(st + (uint32_t)WUP_B + 0u));
        mmaQ128<1>(o, desc64q(st + 32u), desc64q(st + (uint32_t)WUP_B + 32u));
      } else {
        mmaSS128<1>(o, desc128(st + 0u),  desc128(st + (uint32_t)WUP_B + 0u));
        mmaSS128<1>(o, desc128(st + 32u), desc128(st + (uint32_t)WUP_B + 32u));
        mmaSS128<1>(o, desc128(st + 64u), desc128(st + (uint32_t)WUP_B + 64u));
        mmaSS128<1>(o, desc128(st + 96u), desc128(st + (uint32_t)WUP_B + 96u));
      }
      asm volatile("wgmma.commit_group.sync.aligned;\n" ::: "memory");
      asm volatile("wgmma.wait_group.sync.aligned 0;\n" ::: "memory");
      fenceF(o);
      if (tid == 128 && c < 2) {       // the slot is free: chunk c + 2
        barExpect(full + s, CH_B);
        if constexpr (E8) {
          tma3(st, &p.tm_u, full + s, 0, 0, c + 2);
        } else {
          tma3(st, &p.tm_up, full + s, 0, 0, c + 3);
          tma3(st + 16384u, &p.tm_up, full + s, 64, 0, c + 3);
        }
        tma3(st + (uint32_t)WUP_B, &p.tm_dn, full + s, 0, 0, c + 2);
      }
      if (tid == 128 && c >= 2) {      // the next Qkv's weights: warpgroup 0's when slot 1 is done (chunk 2), warpgroup 1's after chunk 3
        const int w = c - 2;
        const uint32_t wq = su(smem) + (uint32_t)(w ? QB_O : QA_O);
        barExpect(fullQ + w, WUP_B);
        if constexpr (E8) {            // W_q + W_k / W_g + W_v, 16 KiB each
          tma3(wq, &p.tm_w, fullQ + w, 0, 0, w);
          tma3(wq + 16384u, &p.tm_w, fullQ + w, 0, 0, 2 + w);
        } else {                       // W_q / W_g; W_k / W_v follow when the first product is done
#if LF_ATOM_ZQK90
          const int slice = ZQK ? (1 + 2 * w) : w;
          tma3(wq, &p.tm_w, fullQ + w, 0, 0, slice);
          tma3(wq + 16384u, &p.tm_w, fullQ + w, 64, 0, slice);
#else
          tma3(wq, &p.tm_w, fullQ + w, 0, 0, w);
          tma3(wq + 16384u, &p.tm_w, fullQ + w, 64, 0, w);
#endif
        }
      }
    }
#pragma unroll
    for (int c = 0; c < 16; ++c) {
      const int col = 8 * c + 2 * qE;
      if constexpr (E8) {
        *reinterpret_cast<float2*>(sO0 + rAE * OSTR + col) = make_float2(o[4 * c + 0] * invD, o[4 * c + 1] * invD);
        *reinterpret_cast<float2*>(sO0 + rBE * OSTR + col) = make_float2(o[4 * c + 2] * invD, o[4 * c + 3] * invD);
      } else {
        *reinterpret_cast<float2*>(sO0 + rAE * OSTR + col) = make_float2(o[4 * c + 0], o[4 * c + 1]);
        *reinterpret_cast<float2*>(sO0 + rBE * OSTR + col) = make_float2(o[4 * c + 2], o[4 * c + 3]);
      }
    }
  }
  __syncthreads();
    if (!HAS_OUT) {
      float4 tg3[(S5 && !COND16) ? 3 : 1]; uint2 tg3_16[(S5 && COND16) ? 3 : 1]; float pm3[S5 ? 3 : 1];
      if constexpr (S5) {
#pragma unroll
        for (int d = 0; d < 3; ++d) {
          const int pr = pos0 + d;
          if ((!G306B || d < 2 || s0 >= 3) && pr < p.q1) {
            if constexpr (COND16) tg3_16[d] = __ldg(reinterpret_cast<const uint2*>(p.tg16 + (size_t)pr * 128) + lane);
            else tg3[d] = __ldg(reinterpret_cast<const float4*>(p.tg + (size_t)pr * 128) + lane);
            pm3[d] = p.postMask ? __ldg(p.postMask + pr) : 1.f;
          } else {
            if constexpr (COND16) tg3_16[d] = make_uint2(0u, 0u);
            else tg3[d] = make_float4(0.f, 0.f, 0.f, 0.f);
            pm3[d] = 1.f;
          }
        }
      }
      // the next Qkv's AdaLN rows (fold constants): they arrive under the epilogue
      uint4 qp16[3], kp16[3];
#pragma unroll
      for (int d = 0; d < 3; ++d) {
        const int pr = pos0 + d;
        if ((d < 2 || s0 >= 3) && pr < p.q1) {
          qp16[d] = __ldg(p.qScSh16 + (size_t)pr * 32 + lane);
          kp16[d] = __ldg(p.kScSh16 + (size_t)pr * 32 + lane);
        } else {
          qp16[d] = kp16[d] = make_uint4(0u, 0u, 0u, 0u);
        }
      }
      uint2 xb[8];                // the rows as the next Qkv would read them back (bf16), zero where there is no row
#pragma unroll
      for (int r = 0; r < 8; ++r) { xb[r] = make_uint2(0u, 0u); }
      auto epiStep = [&](auto rTag) {
        constexpr int r = decltype(rTag)::value;
        const int srow = cwarp * 8 + r;
        if (liveOf(r)) {
          const int row = rowOf(r);
          const float4 o0 = reinterpret_cast<const float4*>(sO0 + srow * OSTR)[lane];
          float4 xv = aReg[r];
          float4 tgv; float pmv = 1.f;
          if constexpr (S5) {
            tgv = COND16 ? u2f4h(selF(tg3_16, rTag)) : selF(tg3, rTag); pmv = selF(pm3, rTag);
          } else {
            const unsigned u = (unsigned)row - __umulhi((unsigned)row, p.invQ) * (unsigned)p.q1;
            const int pr = (row < p.q1) ? row : (int)(u >= (unsigned)p.q1 ? u - (unsigned)p.q1 : u);
            tgv = __ldg(reinterpret_cast<const float4*>(p.tg + (size_t)pr * 128) + lane);
            if (p.postMask) pmv = __ldg(p.postMask + pr);
          }
          if (p.roundOut) {
            const __half2 q0 = __floats2half2_rn(o0.x, o0.y), q1 = __floats2half2_rn(o0.z, o0.w);
            const float2 f0 = __half22float2(q0), f1 = __half22float2(q1);
            xv.x += f0.x * tgv.x; xv.y += f0.y * tgv.y; xv.z += f1.x * tgv.z; xv.w += f1.y * tgv.w;
          } else {
            xv.x += (o0.x) * tgv.x; xv.y += (o0.y) * tgv.y;
            xv.z += (o0.z) * tgv.z; xv.w += (o0.w) * tgv.w;
          }
          if (p.postMask) { xv.x *= pmv; xv.y *= pmv; xv.z *= pmv; xv.w *= pmv; }
          if constexpr (ACT16_OUT) {
            xb[r] = f4u2bf(xv);
            reinterpret_cast<uint2*>(p.actOut16 + (size_t)row * 128)[lane] = xb[r];
          } else {
            reinterpret_cast<float4*>(p.act + (size_t)row * 128)[lane] = xv;
          }
          if (HAS_ACT16) {
            const __half2 h0 = __floats2half2_rn(xv.x, xv.y), h1 = __floats2half2_rn(xv.z, xv.w);
            reinterpret_cast<uint2*>(p.act16Out + (size_t)row * 128)[lane] =
                make_uint2(*reinterpret_cast<const unsigned*>(&h0), *reinterpret_cast<const unsigned*>(&h1));
          }
        }
      };
      epiStep(std::integral_constant<int, 0>{}); epiStep(std::integral_constant<int, 1>{});
      epiStep(std::integral_constant<int, 2>{}); epiStep(std::integral_constant<int, 3>{});
      epiStep(std::integral_constant<int, 4>{}); epiStep(std::integral_constant<int, 5>{});
      epiStep(std::integral_constant<int, 6>{}); epiStep(std::integral_constant<int, 7>{});
      // ---- the next block's Qkv on these rows (atomQkv90Ln2K's code from its LayerNorm on)
      __syncthreads();            // (every warp has read its rows of the down sums: the tiles below overwrite them)
      {
        uint8_t* sXq = smem;
        uint8_t* sXk = smem + SX_B;
        const uint32_t slotQ = su(smem) + (uint32_t)(wg ? QB_O : QA_O);
        float4 v[8];
#pragma unroll
        for (int r = 0; r < 8; ++r) v[r] = u2f4bf(xb[r]);
        float red[8];
#pragma unroll
        for (int r = 0; r < 8; ++r) red[r] = (v[r].x + v[r].y) + (v[r].z + v[r].w);
#pragma unroll
        for (int o = 16; o; o >>= 1) {
#pragma unroll
          for (int r = 0; r < 8; ++r) red[r] += __shfl_xor_sync(~0u, red[r], o);
        }
#pragma unroll
        for (int r = 0; r < 8; ++r) {
          const float mean = red[r] * (1.f / 128.f);
          v[r].x -= mean; v[r].y -= mean; v[r].z -= mean; v[r].w -= mean;
          red[r] = (v[r].x * v[r].x + v[r].y * v[r].y) + (v[r].z * v[r].z + v[r].w * v[r].w);
        }
#pragma unroll
        for (int o = 16; o; o >>= 1) {
#pragma unroll
          for (int r = 0; r < 8; ++r) red[r] += __shfl_xor_sync(~0u, red[r], o);
        }
        auto storeQk = [&](auto rTag) {
          constexpr int r = decltype(rTag)::value;
          const int srow = cwarp * 8 + r;
          uint2 hq = make_uint2(0u, 0u), hk = make_uint2(0u, 0u);
          uint32_t q4 = 0u, k4 = 0u;
          if (liveOf(r)) {
            float4 qsr, qhr, ksr, khr;
            {
              const uint4 qpv = selF(qp16, rTag), kpv = selF(kp16, rTag);
              qsr = u2f4h(make_uint2(qpv.x, qpv.y)); qhr = u2f4bf(make_uint2(qpv.z, qpv.w));
              ksr = u2f4h(make_uint2(kpv.x, kpv.y)); khr = u2f4bf(make_uint2(kpv.z, kpv.w));
            }
            const float inv = rsqrtf(red[r] * (1.f / 128.f) + p.qEps);
            const float vx = v[r].x * inv, vy = v[r].y * inv, vz = v[r].z * inv, vw = v[r].w * inv;
            if constexpr (E8) {
              q4 = pack2q(qsr.x * vx + qhr.x, qsr.y * vy + qhr.y) | (pack2q(qsr.z * vz + qhr.z, qsr.w * vw + qhr.w) << 16);
              k4 = pack2q(ksr.x * vx + khr.x, ksr.y * vy + khr.y) | (pack2q(ksr.z * vz + khr.z, ksr.w * vw + khr.w) << 16);
            } else {
              hq = make_uint2(pack2h(qsr.x * vx + qhr.x, qsr.y * vy + qhr.y),
                              pack2h(qsr.z * vz + qhr.z, qsr.w * vw + qhr.w));
              hk = make_uint2(pack2h(ksr.x * vx + khr.x, ksr.y * vy + khr.y),
                              pack2h(ksr.z * vz + khr.z, ksr.w * vw + khr.w));
            }
          }
          if constexpr (E8) {      // a row = 128 bytes, one 128B-swizzled line: this thread's four channels
            const uint32_t off8 = (uint32_t)srow * 128u + ((((uint32_t)lane >> 2) ^ ((uint32_t)srow & 7u)) << 4) + ((uint32_t)lane & 3u) * 4u;
            *reinterpret_cast<uint32_t*>(sXq + off8) = q4;
            *reinterpret_cast<uint32_t*>(sXk + off8) = k4;
          } else {
            const uint32_t off = slab * 8192u + (uint32_t)srow * 128u + ((gran ^ ((uint32_t)srow & 7u)) << 4) + sub;
            *reinterpret_cast<uint2*>(sXq + off) = hq;
            *reinterpret_cast<uint2*>(sXk + off) = hk;
          }
        };
        storeQk(std::integral_constant<int, 0>{}); storeQk(std::integral_constant<int, 1>{});
        storeQk(std::integral_constant<int, 2>{}); storeQk(std::integral_constant<int, 3>{});
        storeQk(std::integral_constant<int, 4>{}); storeQk(std::integral_constant<int, 5>{});
        storeQk(std::integral_constant<int, 6>{}); storeQk(std::integral_constant<int, 7>{});
        asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
        __syncthreads();
        float acc[64];
        auto product = [&](uint32_t sX_u, uint32_t wOff) __attribute__((always_inline)) {
          fenceF(acc);
          asm volatile("wgmma.fence.sync.aligned;\n" ::: "memory");
          if constexpr (E8) {
            mmaQ128<0>(acc, desc128(sX_u + 0u),  desc128(slotQ + wOff + 0u));
            mmaQ128<1>(acc, desc128(sX_u + 32u), desc128(slotQ + wOff + 32u));
            mmaQ128<1>(acc, desc128(sX_u + 64u), desc128(slotQ + wOff + 64u));
            mmaQ128<1>(acc, desc128(sX_u + 96u), desc128(slotQ + wOff + 96u));
          } else {
          mmaSS128<0>(acc, desc128(sX_u + 0u),         desc128(slotQ + 0u));
          mmaSS128<1>(acc, desc128(sX_u + 32u),        desc128(slotQ + 32u));
          mmaSS128<1>(acc, desc128(sX_u + 64u),        desc128(slotQ + 64u));
          mmaSS128<1>(acc, desc128(sX_u + 96u),        desc128(slotQ + 96u));
          mmaSS128<1>(acc, desc128(sX_u + 8192u + 0u), desc128(slotQ + 16384u + 0u));
          mmaSS128<1>(acc, desc128(sX_u + 8192u + 32u),desc128(slotQ + 16384u + 32u));
          mmaSS128<1>(acc, desc128(sX_u + 8192u + 64u),desc128(slotQ + 16384u + 64u));
          mmaSS128<1>(acc, desc128(sX_u + 8192u + 96u),desc128(slotQ + 16384u + 96u));
          }
          asm volatile("wgmma.commit_group.sync.aligned;\n" ::: "memory");
          asm volatile("wgmma.wait_group.sync.aligned 0;\n" ::: "memory");
          fenceF(acc);
        };
        const int wiw = cwarp & 3, g = lane >> 2, q = lane & 3;
        const int rA = wiw * 16 + g, rB = rA + 8;
        uint8_t* stg = smem + (wg ? 0 : QS_O);                // warpgroup 0: the spare tile; warpgroup 1: Xq, dead after the first pair
#if LF_ATOM_ZQK90
        auto stageAndStore = [&](half* dstBase, int forcedColOff = -1) __attribute__((always_inline)) {
          const int colOff = (forcedColOff >= 0) ? forcedColOff : (tid & 128);
#else
        auto stageAndStore = [&](half* dstBase) __attribute__((always_inline)) {
          const int colOff = tid & 128;       // (= wg * 128; chatgpt: from tid it costs no spilled word in the f16 form)
#endif
          uint32_t* myOut32 = reinterpret_cast<uint32_t*>(stg);
          const uint4* myOutU4 = reinterpret_cast<const uint4*>(stg);
#pragma unroll
          for (int c = 0; c < 16; ++c) {
            myOut32[rA * 64 + ((c ^ (rA & 7)) << 2) + q] = pack2h(acc[4 * c + 0], acc[4 * c + 1]);
            myOut32[rB * 64 + ((c ^ (rB & 7)) << 2) + q] = pack2h(acc[4 * c + 2], acc[4 * c + 3]);
          }
          __syncwarp();
          const int col16 = lane & 15, sub = lane >> 4;
          if constexpr (S5) {
            // (ChatGPT #684: A = 5 q1 with q1 % 8 == 0, so rows of 8 are live or dead together: two tests, stores in groups of four)
#pragma unroll
            for (int jg = 0; jg < 8; jg += 4) {
              if (a0 + wiw * 16 + 2 * jg < p.A) {
                uint4 v[4];
#pragma unroll
                for (int j = 0; j < 4; ++j) { const int srow = wiw * 16 + 2 * (jg + j) + sub; v[j] = myOutU4[srow * 16 + (col16 ^ (srow & 7))]; }
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                  const int idx = a0 + wiw * 16 + 2 * (jg + j) + sub, pos = idx / 5, samp = idx - pos * 5, row = samp * p.q1 + pos;
                  *reinterpret_cast<uint4*>(dstBase + (size_t)row * 256 + colOff + col16 * 8) = v[j];
                }
              }
            }
          } else {
#pragma unroll
            for (int j = 0; j < 8; ++j) {
              const int srow = wiw * 16 + 2 * j + sub;
              const int idx = a0 + srow;
              if (idx < p.A) *reinterpret_cast<uint4*>(dstBase + (size_t)idx * 256 + colOff + col16 * 8) = myOutU4[srow * 16 + (col16 ^ (srow & 7))];
            }
          }
        };

#if LF_ATOM_ZQK90
        if constexpr (ZQK && !E8) {
          // Single parallel pass: wg0 computes Gate (W_g * sXq -> p.qg + 128), wg1 computes V (W_v * sXk -> p.kv + 128).
          barWait(fullQ + wg, 0);
          product(wg ? su(sXk) : su(sXq), 0u);
          __syncthreads();
          stageAndStore(wg ? p.kv : p.qg, 128);
        } else {
#endif
        // first pair: q (warpgroup 0) and g (warpgroup 1) from Xq
        barWait(fullQ + wg, 0);
        product(su(sXq), 0u);
        if constexpr (!E8) {
          if ((tid & 127) == 0) {      // the slotQ is free: W_k (warpgroup 0) / W_v (warpgroup 1)
            barExpect(fullQ + wg, WUP_B);
            tma3(slotQ, &p.tm_w, fullQ + wg, 0, 0, 2 + wg);
            tma3(slotQ + 16384u, &p.tm_w, fullQ + wg, 64, 0, 2 + wg);
          }
        }
        __syncthreads();             // Xq is dead in both warpgroups
        stageAndStore(p.qg);
        // second pair: k and v from Xk (E8: their weights are the slot's second half, there since the start)
        if constexpr (!E8) barWait(fullQ + wg, 1);
        product(su(sXk), E8 ? 16384u : 0u);
        __syncwarp();   // the warp's row stores of the first output are issued
        stageAndStore(p.kv);
#if LF_ATOM_ZQK90
        }
#endif
      }
    } else {
#pragma unroll
      for (int r = 0; r < 8; ++r) {
        const int srow = cwarp * 8 + r;
        if (liveOf(r)) {
          const int row = rowOf(r);
          const float4 o0 = reinterpret_cast<const float4*>(sO0 + srow * OSTR)[lane];
          const __half2 q0 = __floats2half2_rn(o0.x, o0.y), q1 = __floats2half2_rn(o0.z, o0.w);
          reinterpret_cast<uint2*>(p.out + (size_t)row * 128)[lane] =
              make_uint2(*reinterpret_cast<const unsigned*>(&q0), *reinterpret_cast<const unsigned*>(&q1));
        }
      }
    }
#else
  if (threadIdx.x == 0) __trap();
#endif
}

// ---- launches: one block an SM while the tiles are one wave, two when they are more
inline bool twoAnSm(int A) {
  static const int sms = [] { int d, n; CK(cudaGetDevice(&d)); CK(cudaDeviceGetAttribute(&n, cudaDevAttrMultiProcessorCount, d)); return n; }();
  return (A + 63) / 64 > sms;
}
#if LF_ATOM_ZQK90
struct FqCaptureRelaxed {
  cudaStreamCaptureMode mode = cudaStreamCaptureModeRelaxed;
  bool on = false;
  explicit FqCaptureRelaxed(cudaStream_t stream) {
    cudaStreamCaptureStatus st = cudaStreamCaptureStatusNone;
    if (cudaStreamIsCapturing(stream, &st) == cudaSuccess && st != cudaStreamCaptureStatusNone) {
      on = (cudaThreadExchangeStreamCaptureMode(&mode) == cudaSuccess);
    }
  }
  ~FqCaptureRelaxed() { if (on) (void)cudaThreadExchangeStreamCaptureMode(&mode); }
};
#endif
template <class K, class P>
inline void go(K k, int A, int threads, size_t smem, bool carve, bool fresh, const P& p) {
  static LF_TLS std::map<const void*, bool> ready;
  bool& r = ready[reinterpret_cast<const void*>(k)];
  if (!r) {
#if LF_ATOM_ZQK90
    FqCaptureRelaxed relax(STREAM);
#endif
    CK(cudaFuncSetAttribute(k, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)smem));
    if (carve) CK(cudaFuncSetAttribute(k, cudaFuncAttributePreferredSharedMemoryCarveout, 100));
    r = true;
  }
  const dim3 grid((unsigned)((A + 63) / 64));
  if (!fresh) pdlLaunch(k, grid, dim3((unsigned)threads), smem, p);
  else k<<<grid, threads, smem, STREAM>>>(p);
}
#if LF_ATOM_ZQK90
template <class K>
inline void setFqAttr(K k, size_t smem, bool carve) {
  CK(cudaFuncSetAttribute(k, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)smem));
  if (carve) CK(cudaFuncSetAttribute(k, cudaFuncAttributePreferredSharedMemoryCarveout, 100));
}
inline void preRegAllFqAttrs(cudaStream_t stream) {
  static LF_TLS bool done = false;
  if (done) return;
  FqCaptureRelaxed relax(stream);
  setFqAttr(atomQkvSt90Ln2K<0, true, true, false, false, false>, (size_t)Q2Lay::SMEM, true);
  setFqAttr(atomQkvSt90Ln2K<1, true, true, false, false, false>, (size_t)Q2Lay::SMEM, true);
  setFqAttr(atomQkvSt90Ln2K<0, true, true, false, false, true>,  (size_t)Q2Lay::SMEM, true);
  setFqAttr(atomQkvSt90Ln2K<1, true, true, false, false, true>,  (size_t)Q2Lay::SMEM, true);
  setFqAttr(atomQkvSt90LnK<0, true, true, false, false, false>,  (size_t)Q4LN_SMEM, false);
  setFqAttr(atomQkvSt90LnK<1, true, true, false, false, false>,  (size_t)Q4LN_SMEM, false);
  setFqAttr(atomQkvSt90LnK<0, true, true, false, false, true>,   (size_t)Q4LN_SMEM, false);
  setFqAttr(atomQkvSt90LnK<1, true, true, false, false, true>,   (size_t)Q4LN_SMEM, false);
  setFqAttr(atomFfnQkv90Ln2K<true, false, false>, (size_t)Ln2Lay::SMEM, true);
  setFqAttr(atomFfnQkv90Ln2K<true, false, true>,  (size_t)Ln2Lay::SMEM, true);
  setFqAttr(atomFfnQkv90LnK<true, false>, (size_t)(SX_B + 4 * STG_B + 256 + SX_B), false);
  setFqAttr(atomFfnQkv90LnK<true, true>,  (size_t)(SX_B + 4 * STG_B + 256 + SX_B), false);
  done = true;
}
void tu_launchStart(const QkvStParams& p, int src, bool fresh, cudaStream_t stream, bool usePdl, bool zqk) {
  gStream = stream; gPdl = usePdl;
  preRegAllFqAttrs(stream);
  if (twoAnSm(p.A)) {
    if (zqk) {
      if (src == 0) go(atomQkvSt90Ln2K<0, true, true, false, false, true>, p.A, Q2Lay::THREADS, (size_t)Q2Lay::SMEM, true, fresh, p);
      else          go(atomQkvSt90Ln2K<1, true, true, false, false, true>, p.A, Q2Lay::THREADS, (size_t)Q2Lay::SMEM, true, fresh, p);
    } else {
      if (src == 0) go(atomQkvSt90Ln2K<0, true, true>, p.A, Q2Lay::THREADS, (size_t)Q2Lay::SMEM, true, fresh, p);
      else          go(atomQkvSt90Ln2K<1, true, true>, p.A, Q2Lay::THREADS, (size_t)Q2Lay::SMEM, true, fresh, p);
    }
  } else {
    if (zqk) {
      if (src == 0) go(atomQkvSt90LnK<0, true, true, false, false, true>, p.A, 512, (size_t)Q4LN_SMEM, false, fresh, p);
      else          go(atomQkvSt90LnK<1, true, true, false, false, true>, p.A, 512, (size_t)Q4LN_SMEM, false, fresh, p);
    } else {
      if (src == 0) go(atomQkvSt90LnK<0, true, true>, p.A, 512, (size_t)Q4LN_SMEM, false, fresh, p);
      else          go(atomQkvSt90LnK<1, true, true>, p.A, 512, (size_t)Q4LN_SMEM, false, fresh, p);
    }
  }
}
constexpr size_t FFN_SMEM = SX_B + 4 * STG_B + 256 + SX_B;
void tu_launchFfnQkv(const LnQParams& p, bool fresh, cudaStream_t stream, bool usePdl, bool zqk) {
  gStream = stream; gPdl = usePdl;
  preRegAllFqAttrs(stream);
  if (twoAnSm(p.A)) {
    if (zqk) go(atomFfnQkv90Ln2K<true, false, true>,  p.A, Ln2Lay::THREADS, (size_t)Ln2Lay::SMEM, true, fresh, p);
    else     go(atomFfnQkv90Ln2K<true, false, false>, p.A, Ln2Lay::THREADS, (size_t)Ln2Lay::SMEM, true, fresh, p);
  } else {
    if (zqk) go(atomFfnQkv90LnK<true, true>,  p.A, 384, FFN_SMEM, false, fresh, p);
    else     go(atomFfnQkv90LnK<true, false>, p.A, 384, FFN_SMEM, false, fresh, p);
  }
}
#else
void tu_launchStart(const QkvStParams& p, int src, bool fresh, cudaStream_t stream, bool usePdl) {
  gStream = stream; gPdl = usePdl;
  if (twoAnSm(p.A)) {
    if (src == 0) go(atomQkvSt90Ln2K<0, true, true>, p.A, Q2Lay::THREADS, (size_t)Q2Lay::SMEM, true, fresh, p);
    else          go(atomQkvSt90Ln2K<1, true, true>, p.A, Q2Lay::THREADS, (size_t)Q2Lay::SMEM, true, fresh, p);
  } else {
    if (src == 0) go(atomQkvSt90LnK<0, true, true>, p.A, 512, (size_t)Q4LN_SMEM, false, fresh, p);
    else          go(atomQkvSt90LnK<1, true, true>, p.A, 512, (size_t)Q4LN_SMEM, false, fresh, p);
  }
}
constexpr size_t FFN_SMEM = SX_B + 4 * STG_B + 256 + SX_B;
void tu_launchFfnQkv(const LnQParams& p, bool fresh, cudaStream_t stream, bool usePdl) {
  gStream = stream; gPdl = usePdl;
  if (twoAnSm(p.A)) go(atomFfnQkv90Ln2K<true, false>, p.A, Ln2Lay::THREADS, (size_t)Ln2Lay::SMEM, true, fresh, p);
  else              go(atomFfnQkv90LnK<true>, p.A, 384, FFN_SMEM, false, fresh, p);
}
#endif
void tu_launchFfnLast(const LnParams& p, bool fresh, cudaStream_t stream, bool usePdl) {
  gStream = stream; gPdl = usePdl;
  if (twoAnSm(p.A)) go(atomFfn90Ln2K<true, true, true, false>, p.A, Ln2Lay::THREADS, (size_t)Ln2Lay::SMEM, true, fresh, p);
  else              go(atomFfn90LnK<false, true, true, true, true, true, true, false>, p.A, 384, FFN_SMEM, false, fresh, p);
}
#endif
}}  // namespace affn90::fq
