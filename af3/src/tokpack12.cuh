// tokpack12.cuh - the denoiser's token attention (48-wide heads) with its query tiles packed across heads and samples: sm_120 with
// fewer than 114 SMs. flashGridHalf gives every (head, sample) pair blocks of its own, so 200 tokens (13 tiles of 16 queries) x 5 samples
// are 160 blocks, half of them part empty, for the 140 places of 70 SMs: a second wave of 20. Here a block's eight warps take the next
// eight tiles of the whole launch, and a block that crosses from one pair into the next stages the keys and values of both: 130 blocks,
// one wave. For the room (48 KB, two blocks an SM) K, V and the bias lie unpadded, and the bias has one stage, refilled behind a barrier
// once the scores are seeded from it. The arithmetic is flashGridHalf's, in its order, on its 48-key tiles: the same bytes.
// --define=LF_TOK_PACK12=0: off
#include "sm121_0ulp.h"
#ifndef LF_TOK_PACK12
#define LF_TOK_PACK12 1
#endif
#ifndef LF_TOK_PACK_SM89
#define LF_TOK_PACK_SM89 1
#endif
#if LF_TOK_PACK12
namespace tokpack12 {
constexpr int D = 48, BK = 48, WARPS = 8, KV = BK * D * 2, STAGE = 4 * KV, BIAS = WARPS * 16 * BK * 2, SMEM = 2 * STAGE + BIAS;
static_assert(2 * (SMEM + 1024) <= 100 << 10, "two blocks an SM");
static_assert(WARPS * 16 * D * 2 <= STAGE, "the epilogue's gate fits a stage");
// a chunk (8 values) of a 96-byte row, bank-conflict free over any 8 rows (fg2r48l2's swizzle)
__device__ __forceinline__ int off(int row, int c8) { return row * 96 + ((c8 ^ ((row >> 2) & 1)) << 4); }

template <bool OUT8>
__global__ void __launch_bounds__(WARPS * 32, 2) packK(const half* __restrict__ qkvg, const half* __restrict__ bias, int biasStride,
    half* __restrict__ out, int n, int heads, int rows, float scale, const float* qBias) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ == 1200 || (LF_SM121_0ULP_UNLOCK && __CUDA_ARCH__ == 1210) || (LF_TOK_PACK_SM89 && __CUDA_ARCH__ == 890))
  extern __shared__ __align__(16) unsigned char smem[];
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, g = lane >> 2, tig = lane & 3;
  const int T = (n + 15) >> 4, units = rows * heads, first = blockIdx.x * WARPS, u0 = first / T;
  const int mine = first + warp, unit = mine / T, i00 = (mine - unit * T) * 16;     // this warp's pair, and its first query
  const bool warpLive = unit < units;
  const bool two = u0 + 1 < units && first + WARPS > (u0 + 1) * T;
  const int Wd = heads * D, W4 = 4 * Wd;
  auto baseOf = [&](int u) { return qkvg + (size_t)(u % rows) * n * W4 + (u / rows) * D; };
  const half* base = baseOf(warpLive ? unit : u0);
  const int h = (warpLive ? unit : u0) / rows;
  const half* biasHead = bias + (size_t)h * n * biasStride;
  unsigned char* Bs = smem + 2 * STAGE;
  const int kvSlot = (unit - u0) * 2 * KV;

  constexpr int KV_PER = (2 * BK * 6 + WARPS * 32 - 1) / (WARPS * 32);
  const half* kvCur[KV_PER]; int kvMeta[KV_PER];       // its byte in the stage | its key in the tile << 16 (0x7FFF: nothing to load)
#pragma unroll
  for (int k = 0; k < KV_PER; ++k) {
    const int u = k * WARPS * 32 + tid, s = u >= BK * 6, v = u - s * BK * 6, jj = v / 6, c8 = v - jj * 6;
    const bool ok = u < (two ? 2 : 1) * BK * 6;
    kvMeta[k] = ok ? s * 2 * KV + off(jj, c8) | jj << 16 : 0x7FFF << 16;
    kvCur[k] = baseOf(ok ? u0 + s : u0) + (ok ? jj * W4 + c8 * 8 : 0) + Wd;
  }
  const half* bCur[3]; int bMeta[3];                                // ...the bias's: its byte | its first key << 16
#pragma unroll
  for (int k = 0; k < 3; ++k) {
    const int u = k * 32 + lane, r = u / 6, c8 = u - r * 6;
    const bool ok = warpLive && i00 + r < n;
    bMeta[k] = off(warp * 16 + r, c8) | (ok ? c8 * 8 : 0x7FFF) << 16;
    bCur[k] = biasHead + (ok ? (size_t)(i00 + r) * biasStride + c8 * 8 : 0);
  }
  auto issueKV = [&](int j0, int st) {
#pragma unroll
    for (int k = 0; k < KV_PER; ++k) {
      const int kj = kvMeta[k] >> 16, at = kvMeta[k] & 0xFFFF;
      if (kj == 0x7FFF) continue;
      const bool ok = j0 + kj < n;
      const half* src = ok ? kvCur[k] : qkvg;
      cpAsync16((half*)(smem + st * STAGE + at), src, ok);
      cpAsync16((half*)(smem + st * STAGE + KV + at), src + Wd, ok);
      kvCur[k] += BK * W4;
    }
  };
  auto issueB = [&](int j0) {
#pragma unroll
    for (int k = 0; k < 3; ++k) {
      const bool ok = j0 + (bMeta[k] >> 16) < n;      // (n is far under 0x7FFF: see use)
      cpAsync16((half*)(Bs + (bMeta[k] & 0xFFFF)), ok ? bCur[k] : bias, ok);
      bCur[k] += BK;
    }
    cpCommit();
  };
  const int tiles = (n + BK - 1) / BK;
  issueKV(0, 0); issueB(0);

  const int i0 = i00 + g, i1 = i0 + 8;
  auto q2 = [&](int i, int e) -> uint32_t {
    if (!warpLive || i >= n) return 0u;
    float2 f = __half22float2(*reinterpret_cast<const half2*>(base + (size_t)i * W4 + e));
    if (qBias) { f.x += qBias[h * D + e]; f.y += qBias[h * D + e + 1]; }
    return pack2(f.x * scale * LOG2E, f.y * scale * LOG2E);
  };
  uint32_t qa[3][4];
#pragma unroll
  for (int ks = 0; ks < 3; ++ks) {
    const int e = ks * 16 + tig * 2;
    qa[ks][0] = q2(i0, e); qa[ks][1] = q2(i1, e); qa[ks][2] = q2(i0, e + 8); qa[ks][3] = q2(i1, e + 8);
  }
  float o[6][4] = {};
  float m0 = -INFINITY, m1 = -INFINITY, lsum0 = 0.f, lsum2 = 0.f;
  for (int tile = 0; tile < tiles; ++tile) {
    const int st = tile & 1;
    cpWait<0>();
    __syncthreads();
    // the scores start from the bias, all of the tile's at once: its one stage is then free for the next tile's
    float sv[6][4];
    if (warpLive) {
      const int row = warp * 16 + (lane & 15);
#pragma unroll
      for (int nt = 0; nt < 6; nt += 2) {
        uint32_t r4[4];
        ldsm4(r4, Bs + off(row, nt + (lane >> 4)));
#pragma unroll
        for (int s = 0; s < 2; ++s) {
          float2 u = __half22float2(asH2(r4[2 * s])), v = __half22float2(asH2(r4[2 * s + 1]));
          if (tile == tiles - 1) {
            const int jg = tile * BK + (nt + s) * 8 + tig * 2;
            if (jg >= n) u.x = v.x = -INFINITY;
            if (jg + 1 >= n) u.y = v.y = -INFINITY;
          }
          sv[nt + s][0] = u.x; sv[nt + s][1] = u.y; sv[nt + s][2] = v.x; sv[nt + s][3] = v.y;
        }
      }
    }
    if (tile + 1 < tiles) {
      issueKV((tile + 1) * BK, st ^ 1);
      __syncthreads();
      issueB((tile + 1) * BK);
    } else {
      if (warpLive) {
#pragma unroll
        for (int k = 0; k < 3; ++k) {
          const int u = k * 32 + lane, r = u / 6, c = (u - r * 6) * 8;
          const bool ok = i00 + r < n;
          cpAsync16((half*)(smem + (st ^ 1) * STAGE + (warp * 16 + r) * 96) + c, ok ? base + (size_t)(i00 + r) * W4 + 3 * Wd + c : base, ok);
        }
      }
      cpCommit();
    }
    if (!warpLive) continue;
    const unsigned char *K = smem + st * STAGE + kvSlot, *V = K + KV;
#pragma unroll
    for (int nt = 0; nt < 6; nt += 2) {
      uint32_t kb0[4], kb1[4], kb2[4];
      ldsm4(kb0, K + off(nt * 8 + (lane & 7), lane >> 3));
      ldsm4(kb1, K + off((nt + 1) * 8 + (lane & 7), lane >> 3));
      ldsm4(kb2, K + off((nt + (lane >> 4)) * 8 + (lane & 7), 4 + ((lane >> 3) & 1)));
      mma16816(sv[nt], qa[0], kb0[0], kb0[1]);
      mma16816(sv[nt], qa[1], kb0[2], kb0[3]);
      mma16816(sv[nt + 1], qa[0], kb1[0], kb1[1]);
      mma16816(sv[nt + 1], qa[1], kb1[2], kb1[3]);
      mma16816(sv[nt], qa[2], kb2[0], kb2[1]);
      mma16816(sv[nt + 1], qa[2], kb2[2], kb2[3]);
    }
    float t0 = fmaxf(sv[0][0], sv[0][1]), t1 = fmaxf(sv[0][2], sv[0][3]);
#pragma unroll
    for (int nt = 1; nt < 6; ++nt) { t0 = fmaxf(t0, fmaxf(sv[nt][0], sv[nt][1])); t1 = fmaxf(t1, fmaxf(sv[nt][2], sv[nt][3])); }
    t0 = fmaxf(t0, __shfl_xor_sync(~0u, t0, 1)); t0 = fmaxf(t0, __shfl_xor_sync(~0u, t0, 2));
    t1 = fmaxf(t1, __shfl_xor_sync(~0u, t1, 1)); t1 = fmaxf(t1, __shfl_xor_sync(~0u, t1, 2));
    uint32_t vb[2][4];
    ldsm4t(vb[0], V + off(lane & 15, lane >> 4));
    const float n0 = fmaxf(m0, t0), n1 = fmaxf(m1, t1);
    if (tile) {
      const float c0 = exp2f(m0 - n0), c1 = exp2f(m1 - n1);
#pragma unroll
      for (int et = 0; et < 6; ++et) { o[et][0] *= c0; o[et][1] *= c0; o[et][2] *= c1; o[et][3] *= c1; }
      lsum0 *= c0; lsum2 *= c1;
    }
    m0 = n0; m1 = n1;
#pragma unroll
    for (int t = 0; t < 3; ++t) {
      uint32_t pa[4] = { ex2h2(pack2(sv[2 * t][0] - n0, sv[2 * t][1] - n0)), ex2h2(pack2(sv[2 * t][2] - n1, sv[2 * t][3] - n1)),
                         ex2h2(pack2(sv[2 * t + 1][0] - n0, sv[2 * t + 1][1] - n0)),
                         ex2h2(pack2(sv[2 * t + 1][2] - n1, sv[2 * t + 1][3] - n1)) };
      mma16816_lsum(lsum0, lsum2, pa, ONES_H2, ONES_H2);
#pragma unroll
      for (int et = 0; et < 6; et += 2) {
        const int cur = (t * 3 + (et >> 1)) & 1;
        if (et + 2 < 6) ldsm4t(vb[cur ^ 1], V + off(t * 16 + (lane & 15), et + 2 + (lane >> 4)));
        else if (t + 1 < 3) ldsm4t(vb[cur ^ 1], V + off((t + 1) * 16 + (lane & 15), lane >> 4));
        mma16816(o[et], pa, vb[cur][0], vb[cur][1]);
        mma16816(o[et + 1], pa, vb[cur][2], vb[cur][3]);
      }
    }
  }
  if (!warpLive) return;
  const float inv0 = (OUT8 ? 2.f : 1.f) / lsum0, inv1 = (OUT8 ? 2.f : 1.f) / lsum2;
  cpWait<0>();
  __syncwarp();
  half* G = (half*)(smem + (tiles & 1) * STAGE + warp * 16 * 96);
#pragma unroll
  for (int et = 0; et < 6; ++et) {
    const int e = et * 8 + tig * 2;
    float2 a = __half22float2(*reinterpret_cast<const half2*>(G + g * D + e));
    float2 b2 = __half22float2(*reinterpret_cast<const half2*>(G + (g + 8) * D + e));
    *reinterpret_cast<half2*>(G + g * D + e) = __floats2half2_rn(o[et][0] * inv0 * sigm(a.x), o[et][1] * inv0 * sigm(a.y));
    *reinterpret_cast<half2*>(G + (g + 8) * D + e) = __floats2half2_rn(o[et][2] * inv1 * sigm(b2.x), o[et][3] * inv1 * sigm(b2.y));
  }
  __syncwarp();
#pragma unroll
  for (int k = 0; k < 3; ++k) {
    const int u = k * 32 + lane, r = u / 6, c = (u - r * 6) * 8, i = i00 + r;
    if (i >= n) continue;
    const size_t at = ((size_t)(unit - h * rows) * n + i) * Wd + h * D + c;
    const uint4 v = *reinterpret_cast<const uint4*>(G + r * D + c);
    if constexpr (OUT8) *reinterpret_cast<uint2*>(reinterpret_cast<uint8_t*>(out) + at) = e4m3Pack8(v);
    else *reinterpret_cast<uint4*>(out + at) = v;
  }
#endif
}

inline int blocksFor(int n, size_t units) { return (int)(((size_t)((n + 15) / 16) * units + WARPS - 1) / WARPS); }
// taken where it needs fewer waves than flashGridHalf's four- and eight-warp blocks (tokWide12), all two an SM; a block spans two pairs at most from
// 113 queries. The first call outside a graph capture asks for the kernel (a binary without sm_120 code holds an empty one)
template <bool OUT8> bool use(int n, int stride, size_t units) {
  const int cc = ccOf();
  const size_t sms = gemm16Sms();
#if LF_SM121_0ULP_UNLOCK
  if (!(((cc == 120 || cc == 121) && sms < 114) || (LF_TOK_PACK_SM89 && cc == 89 && sms < 150)) || n < 113 || n > 1100 || (stride & 7) || units > 65535) return false;
#else
  if (!((cc == 120 && sms < 114) || (LF_TOK_PACK_SM89 && cc == 89 && sms < 150)) || n < 113 || n > 1100 || (stride & 7) || units > 65535) return false;
#endif
  static LF_TLS int ok = -1;
  if (ok < 0) {
    if (capturingNow()) return false;
    cudaFuncAttributes a{};
    ok = cudaFuncGetAttributes(&a, packK<OUT8>) == cudaSuccess &&
         (cc == 89 ? (LF_TOK_PACK_SM89 && a.ptxVersion >= 89) : a.ptxVersion >= 120);
  }
  auto waves = [&](size_t blocks) { return (blocks + 2 * sms - 1) / (2 * sms); };
  return ok > 0 && waves(blocksFor(n, units)) < waves((size_t)((n + 127) / 128) * units);
}
template <bool OUT8> void launch(const half* qkvg, const half* bias, int stride, half* out, int n, int heads, size_t rows, float scale, const float* qBias) {
  static LF_TLS bool attr = false;
  if (!attr) { smemAttr((packK<OUT8>), SMEM); attr = true; }
  packK<OUT8><<<blocksFor(n, rows * heads), WARPS * 32, SMEM, STREAM>>>(qkvg, bias, stride, out, n, heads, (int)rows, scale, qBias);
}
}  // namespace tokpack12
#endif
