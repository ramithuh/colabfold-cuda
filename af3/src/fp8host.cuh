// The host half of AF3's e4m3 pair-track kernels (fp8pair.cu, through fp8pair.h): when a form applies, the e4m3 weights
// (once a weight, by name, forgotten with the derived weights), the geometry, the launch. On a card with the FP8 tensor
// cores (fp8Tensor) at 128 channels; measured on a Colab RTX PRO 6000 (dev/af3.md,
// "The pair track on e4m3 MMAs, on an FP8 card").
#pragma once
#include "fp8pair.h"

namespace f8a {
using F8 = __nv_fp8_e4m3;
constexpr float XN_SCALE = 16.f, MID_SCALE = 8.f;      // (= fp8kern.cuh's: the LayerNorm'd rows' and the intermediate's e4m3 scales)
#if LF_PTRANS8H_SM12 || LF_TG_H16_SM12 || (LF_WIDEGEMM80 && (LF_TRANSDOWN_H16_SM12 || LF_GRIDIN_H16_SM12))
inline unsigned* pvHaccAcquire();   // defined in pairtrack.cuh right after flash.cuh (fl90::pvOvfDev / PV_HACC_*)
#endif
struct E4 { const F8* wt = nullptr; float inv = 1.f; };   // (not "W": the weight accessor W(name) is called below)
__global__ void f8aAbsMaxHalfK(const half* __restrict__ w, size_t n, unsigned* __restrict__ out) {
  unsigned m = 0u;
  for (size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x; i < n; i += (size_t)gridDim.x * blockDim.x) {
    const unsigned a = __float_as_uint(__half2float(w[i])) & 0x7FFFFFFFu;
    if (a > m) m = a;
  }
  for (int o = 16; o; o >>= 1) {
    const unsigned v = __shfl_xor_sync(~0u, m, o);
    if (v > m) m = v;
  }
  if ((threadIdx.x & 31) == 0 && m != 0u) atomicMax(out, m > 0x7F800000u ? 0x7FC00000u : m);
}
// an f16 [in][out] weight -> e4m3 [out][in] (K-contiguous) at scale s
__global__ void f8aToF8TK(const half* __restrict__ w, F8* __restrict__ wt, int in, int out, float s) {
  const size_t t = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (t >= (size_t)in * out) return;
  const int o = (int)(t / in), k = (int)(t % in);
  wt[t] = F8(__half2float(w[(size_t)k * out + o]) * s);
}
// tileTriIn's f16 tiles at 16 columns ([tile][k][16]) -> e4m3 [tile][16 n][C k] at scale s (5 C C entries)
__global__ void f8aTriTilesK(const half* __restrict__ wt, F8* __restrict__ out, int C, float s) {
  const size_t t = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (t >= (size_t)5 * C * C) return;
  const int tile = (int)(t / ((size_t)16 * C)), rem = (int)(t % ((size_t)16 * C)), nn = rem / C, k = rem % C;
  out[t] = F8(__half2float(wt[(size_t)tile * C * 16 + (size_t)k * 16 + nn]) * s);
}
// the power-of-two scale that fills e4m3's range (448 / max|w| rounded down) of n halves at w, and its inverse
inline float scaleOf(const half* w, size_t n, float& inv) {
  unsigned* dm = scratch<unsigned>("f8a.absmax", 1);
  CK(cudaMemsetAsync(dm, 0, 4, STREAM));
  f8aAbsMaxHalfK<<<256, 256, 0, STREAM>>>(w, n, dm);
  unsigned hm = 0;
  CK(cudaMemcpyAsync(&hm, dm, 4, cudaMemcpyDeviceToHost, STREAM));
  CK(cudaStreamSynchronize(STREAM));
  if ((hm & 0x7F800000u) == 0x7F800000u) { inv = std::nanf(""); return std::nanf(""); }
  float mx; memcpy(&mx, &hm, 4);
  int k = 0;
  if (mx > 0.f) { while (mx * ldexpf(1.f, k + 1) <= 448.f) ++k; while (mx * ldexpf(1.f, k) > 448.f) --k; }
  inv = ldexpf(1.f, -k);
  return ldexpf(1.f, k);
}
inline std::map<std::string, E4>& cache() {
  static LF_TLS std::map<std::string, E4> c;
  static LF_TLS bool hooked = false;
  if (!hooked) {
    FORGET_HOOKS.push_back([] {
      // weight and triTiles8 each own one poolAllocT allocation per entry.
      for (auto& [key, r] : c) CK(cudaFreeAsync(const_cast<F8*>(r.wt), STREAM));
      c.clear();
    });
    hooked = true;
  }
  return c;
}
// an f16 [in][out] weight by name as e4m3 [out][in]
inline const E4& weight(const std::string& key, const half* w, int in, int out) {
  auto& c = cache();
  auto it = c.find(key);
  if (it != c.end()) return it->second;
  E4 r; const float s = scaleOf(w, (size_t)in * out, r.inv);
  F8* o = poolAllocT<F8>((size_t)in * out);
  f8aToF8TK<<<blocks((size_t)in * out), 256, 0, STREAM>>>(w, o, in, out, s);
  r.wt = o;
  return c[key] = r;
}
// the triangle's tiled f16 weights (triInTiles) as e4m3 tiles
inline const E4& triTiles8(const std::string& key, const half* wt, int C) {
  auto& c = cache();
  auto it = c.find(key);
  if (it != c.end()) return it->second;
  const size_t n = (size_t)5 * C * C;
  E4 r; const float s = scaleOf(wt, n, r.inv);
  F8* o = poolAllocT<F8>(n);
  f8aTriTilesK<<<blocks(n), 256, 0, STREAM>>>(wt, o, C, s);
  r.wt = o;
  return c[key] = r;
}
inline bool on() { return fp8Tensor(); }
// the grid attention's LN + q/k/v/gate (and the pair bias) through gridIn8K: gridIn128's call at C 128 and 32-wide heads;
// false where the form does not apply. qb: the gate's bias, offset as gridInRaw takes it (gateBias - 3 C)
inline bool gridIn8(const std::string& pre, const std::string& wq, const float* pair, half* out, int n, size_t q0, size_t rows, bool tr,
                    const std::string& wb, half* bias, int heads, int stride, bool swap, uint8_t* kv8, const float* qb,
                    size_t wlo, size_t whi, int C, int NQ) {
  if (!on() || C != 128 || NQ != 512 || (bias && heads > 16)) return false;
  const int warps = rows >= (size_t)128 * 188 ? 8 : 4;
  if (!fitsSmem(gridIn8Smem(warps))) return false;
  const E4& w = weight(wq + "#8", Wh(wq), C, NQ);
  const E4* b = bias ? &weight(wb + "#8", Wh(wb), C, 16) : nullptr;
  CK(launchGridIn8(PAIR16, warps, pair, W(pre + ".actNormScale"), W(pre + ".actNormOffset"), w.wt, w.inv / XN_SCALE, out, n, q0, rows, tr,
                b ? b->wt : nullptr, b ? b->inv / XN_SCALE : 0.f, bias, heads, stride, swap, qb, kv8, nullptr, wlo, whi, STREAM));
  return true;
}
#ifndef LF_TRI_WHOLE_FIT_FIX
#define LF_TRI_WHOLE_FIT_FIX 0
#endif
#if LF_TRIIN8_BLOCKED || LF_TRI_WHOLE_FIT_FIX
inline bool triTiles8Ready(const std::string& pre) { return cache().count(pre + ".triIn#8") != 0; }
#endif
inline bool triIn8Applies(int C) { return on() && C == 128 && fitsSmem(triIn8Smem()); }
// the triangle multiplication's input through triIn8K (a and b e4m3, t2 f16 or e4m3): false where it does not apply
inline bool triIn8(const std::string& pre, const half* wt, const float* pair, const float* mask, F8* a, F8* b, void* t2, bool t2e4m3,
                   int n, int np, size_t cs, RectMap rm, int C) {
  if (!triIn8Applies(C)) return false;
#if LF_TRIIN8_BLOCKED || LF_TRI_WHOLE_FIT_FIX
  if (capturingNow() && !triTiles8Ready(pre)) return false;
#endif
  const E4& w = triTiles8(pre + ".triIn#8", wt, C);
  Rect r; r.i0 = rm.i0; r.J = rm.J; r.j0 = rm.j0; r.size = rm.size; r.T = rm.T; r.ab0 = rm.ab0; r.ab1 = rm.ab1;
  CK(launchTriIn8(PAIR16, pair, mask, W(pre + ".leftNormInputScale"), W(pre + ".leftNormInputOffset"), w.wt, w.inv / XN_SCALE, a, b, t2, t2e4m3,
               n, np, cs, r, STREAM));
  return true;
}
// the triangle's output with its gate made there (triout8g.cuh): asked BEFORE triIn8, which then writes no gate. prod, pair: 16-byte aligned.
// (whole block, RTX PRO 4000: +0.9% at 208 to 224 tokens, level at 232 and 240, -0.7% at 256, -1.7% at 263, -2.4% at 400, -2.9% at 1,000)
inline size_t deviceL2Bytes() {
  static LF_TLS size_t l2 = 0;
  if (!l2) {
    int dev = 0, sz = 0;
    if (cudaGetDevice(&dev) == cudaSuccess && cudaDeviceGetAttribute(&sz, cudaDevAttrL2CacheSize, dev) == cudaSuccess && sz > 0)
      l2 = (size_t)sz;
    else
      l2 = 64u << 20;
  }
  return l2;
}
inline bool triOutG8CardOk() {
  const int cc = ccOf();
#if LF_SM121_0ULP_UNLOCK
  return ((cc == 120 || cc == 121) && (gemm16Sms() < 114 || (LF_TRIOUT_G8_HI_SM12 && gemm16Sms() >= 170))) ||
#else
  return (cc == 120 && (gemm16Sms() < 114 || (LF_TRIOUT_G8_HI_SM12 && gemm16Sms() >= 170))) ||
#endif
         (LF_TRIOUT_G8_SM89 && cc == 89);
}
inline bool triOutG8SizeOk(int np) {
  if (np < 240 || (np % 16) != 0) return false;
  // On high-SM sm_120 (170/188 SMs, 96-128 MiB L2), skip L2-resident sizes where cached t2 is cheaper than recomputing the gate.
  if (LF_TRIOUT_G8_HI_SM12 && ccOf() == 120 && gemm16Sms() >= 170)
    return (size_t)np * (size_t)np * 896u > deviceL2Bytes();
  return true;
}
#if LF_TRI_WHOLE_FIT_FIX
inline bool triOutG8Ready() {
  if (!LF_TRIOUT_G8 || LF_PAIR_FP16 || !PAIR16 || !triOutG8CardOk() ||
      !fitsSmem(triOutG8Smem())) return false;
  static LF_TLS int ready = -1;
  if (ready < 0) {
    if (capturingNow()) return false;          // (a kernel first met inside a capture is refused in the graph; pass 0 is eager)
    ready = triOutG8Compiled();
  }
  return ready == 1;
}
inline bool triOutG8CanRun(const void* pair, int np, int C) {
  return C == 128 && triOutG8SizeOk(np) && triIn8Applies(C) &&
         (((uintptr_t)pair) & 15) == 0 && triOutG8Ready();
}
inline bool triOutG8Takes(const void* prod, const void* pair, int np, int C) {
  return (((uintptr_t)prod) & 15) == 0 && triOutG8CanRun(pair, np, C);
}
#else
inline bool triOutG8Takes(const void* prod, const void* pair, int np, int C) {
  if (!LF_TRIOUT_G8 || LF_PAIR_FP16 || !PAIR16 || !triOutG8CardOk() || C != 128 || !triOutG8SizeOk(np) || !triIn8Applies(C) ||
      !fitsSmem(triOutG8Smem()) || (((uintptr_t)prod | (uintptr_t)pair) & 15)) return false;
  static LF_TLS int ready = -1;
  if (ready < 0) {
    if (capturingNow()) return false;          // (a kernel first met inside a capture is refused in the graph; pass 0 is eager)
    ready = triOutG8Compiled();
  }
  return ready == 1;
}
#endif
inline void triOutG8(const std::string& pre, const half* wt, const __nv_bfloat16* prod, float* pair, int n, int np, bool tr) {
  const E4& w = triTiles8(pre + ".triIn#8", wt, 128);
  launchTriOutG8(prod, W(pre + ".centerNormScale"), W(pre + ".centerNormOffset"), triangleOutTiles(Wh(pre + ".outputProjection"), 128, 32),
                 W(pre + ".leftNormInputScale"), W(pre + ".leftNormInputOffset"), w.wt + 4 * 128 * 128, w.inv / XN_SCALE, pair, n, np, tr, gemm16Sms(), STREAM);
}
// Fused outgoing triOutG8K + incoming triIn8K (sm_89 / sm_120 <114 SMs, 0 extra VRAM, bit-exact).
struct FuseTinG8 {
  bool want = false, done = false;
  const float* mask = nullptr;
  const float* inLnScale = nullptr;
  const float* inLnOffset = nullptr;
  const F8* WtIn8 = nullptr;
  float alphaIn = 0.f;
  F8* a8 = nullptr;
  F8* b8 = nullptr;
  int n = 0, np = 0;
};
inline LF_TLS FuseTinG8 FUSE_TIN_G8;
inline bool toutTinG8SizeOk(int n) {
  // Fuse once 2x pair exceeds L2 (avoids L2-resident small-L overhead where unfused triIn8K already hits L2)
  return (size_t)n * (size_t)n * 512 > deviceL2Bytes();
}
inline bool toutTinG8Ready() {
  if (ccOf() != 89 || !fitsSmem(toutTinG8Smem())) return false;      // (level on the RTX PRO 6000)
  static LF_TLS int ready = -1;
  if (ready < 0) {
    if (capturingNow()) return false;
    ready = toutTinG8Compiled();
  }
  return ready == 1;
}
inline bool toutTinG8Takes(const void* prod, const void* pair, const void* a8, const void* b8, int n, int np) {
  return LF_TRIOUT_G8 && LF_TOUT_TIN_G8 && FUSE_TIN_G8.want &&
         FUSE_TIN_G8.n == n && FUSE_TIN_G8.np == np && FUSE_TIN_G8.WtIn8 &&
         (np & 7) == 0 && np >= ((n + 15) & ~15) &&
         !(((uintptr_t)prod | (uintptr_t)pair | (uintptr_t)a8 | (uintptr_t)b8) & 15);
}
inline void toutTinG8(const std::string& pre, const half* wt, const __nv_bfloat16* prodT, float* pair, F8* a8, F8* b8, int n, int np) {
  const E4& w = triTiles8(pre + ".triIn#8", wt, 128);
  launchToutTinG8(prodT, W(pre + ".centerNormScale"), W(pre + ".centerNormOffset"), triangleOutTiles(Wh(pre + ".outputProjection"), 128, 32),
                  W(pre + ".leftNormInputScale"), W(pre + ".leftNormInputOffset"), w.wt + 4 * 128 * 128, w.inv / XN_SCALE,
                  pair, FUSE_TIN_G8.mask, FUSE_TIN_G8.inLnScale, FUSE_TIN_G8.inLnOffset, FUSE_TIN_G8.WtIn8, FUSE_TIN_G8.alphaIn,
                  a8, b8, n, np, STREAM);
  FUSE_TIN_G8.a8 = a8;
  FUSE_TIN_G8.b8 = b8;
  FUSE_TIN_G8.done = true;
}
// Fused incoming triOutG8K + row gp12::gridInP16K<true, true, H> (sm_89, bit-exact).
struct FuseGinG8 {
  bool want = false, done = false, h16 = false;
  const float* gLnScale = nullptr;
  const float* gLnOffset = nullptr;
  const half* Wq = nullptr;
  const half* Wb = nullptr;
  const float* qb = nullptr;
  half* out = nullptr;
  uint8_t* kv8 = nullptr;
  uint8_t* vt8 = nullptr;
  half* bias = nullptr;
  unsigned* pvOvf = nullptr;
  float q8s = 0.f;
  int n = 0, heads = 0, stride = 0;
#if LF_GRID_QG_PACK
  bool qgPack = false;
#endif
#if LF_VSMOOTH_SM89
  const float* vCorr = nullptr;
#endif
};
inline LF_TLS FuseGinG8 FUSE_GIN_G8;
inline bool toutGinP16SizeOk(int n) {
  // A fused grid input forces every row into one chunk. Respect grid.chain's upper limit.
  return n <= 2048 && (size_t)n * (size_t)n * 512 > deviceL2Bytes();
}
inline bool toutGinP16Ready(bool h16) {
  if (!fitsSmem(toutGinP16Smem())) return false;
  static LF_TLS int readyF = -1, readyH = -1;
  int& r = h16 ? readyH : readyF;
  if (r < 0) {
    if (capturingNow()) return false;
    r = toutGinP16Compiled(h16);
  }
  return r == 1;
}
inline bool toutGinP16Takes(const void* prod, const void* pair, int n) {
  auto& f = FUSE_GIN_G8;
  if (!LF_TRIOUT_G8 || !LF_TOUT_GIN_P16 || !LF_TRIOUT_G8_SM89 || !f.want || f.n != n || (f.h16 && !f.pvOvf)) return false;
  if (((uintptr_t)prod | (uintptr_t)pair | (uintptr_t)f.gLnScale | (uintptr_t)f.gLnOffset |
       (uintptr_t)f.Wq | (uintptr_t)f.Wb) & 15) return false;
  if ((uintptr_t)f.qb & 7) return false;

  // The incoming triangle has committed to the whole, unscaled product. Only now
  // reserve the four inputs and the full gathered output (R = n in gridAttention).
  constexpr int Wd = 128;
  const size_t pairs = (size_t)n * n, nk = ((size_t)n + 63) / 64 * 64;
#if LF_GRID_QG_PACK
  const size_t qStride = 3 * Wd / 2;
  if (toutGinP16QStride() != qStride) return false;
  const char* vtName = "attn.vt8";
#else
  const size_t qStride = 4 * Wd;
  const char* vtName = "tg.vt8";
#endif
  const size_t q = (pairs + 128) * qStride, k = pairs * Wd, v = (size_t)n * Wd * nk;
  const size_t b = (size_t)f.heads * n * f.stride;
#if LF_GRID_QG_PACK
  const char* key = strcmp(MEM_PHASE, "confidence") == 0 ? "tg.fuseG8.conf" : "tg.fuseG8";
  if (!leverForScratch(key, { {"tg.qkvg", q * sizeof(half)}, {"tg.kv8", k}, {vtName, v},
                               {"tg.bias", b * sizeof(half)}, {"grid.gathered", pairs * Wd * sizeof(half)} })) return false;
#else
  if (!leverForScratch("tg.fuseG8", { {"tg.qkvg", q * sizeof(half)}, {"tg.kv8", k}, {vtName, v},
                                       {"tg.bias", b * sizeof(half)}, {"grid.gathered", pairs * Wd * sizeof(half)} })) return false;
#endif
#if LF_GRID_QG_PACK
  f.qgPack = true;
#endif
  f.bias = scratch<half>("tg.bias", b);
  f.out = scratch<half>("tg.qkvg", q);
  f.kv8 = scratch<uint8_t>("tg.kv8", k);
  f.vt8 = scratch<uint8_t>(vtName, v);
  return !(((uintptr_t)f.out | (uintptr_t)f.kv8 | (uintptr_t)f.vt8 | (uintptr_t)f.bias) & 15);
}
inline void toutGinP16(const std::string& pre, const half* wt, const __nv_bfloat16* prod, float* pair, int n, int np) {
  const E4& w = triTiles8(pre + ".triIn#8", wt, 128);
  launchToutGinP16(FUSE_GIN_G8.h16, prod, W(pre + ".centerNormScale"), W(pre + ".centerNormOffset"),
                   triangleOutTiles(Wh(pre + ".outputProjection"), 128, 32),
                   W(pre + ".leftNormInputScale"), W(pre + ".leftNormInputOffset"),
                   w.wt + 4 * 128 * 128, w.inv / XN_SCALE, pair,
                   FUSE_GIN_G8.gLnScale, FUSE_GIN_G8.gLnOffset, FUSE_GIN_G8.Wq, FUSE_GIN_G8.Wb, FUSE_GIN_G8.qb,
                   FUSE_GIN_G8.out, FUSE_GIN_G8.kv8, FUSE_GIN_G8.vt8, FUSE_GIN_G8.bias,
                   FUSE_GIN_G8.heads, FUSE_GIN_G8.stride, FUSE_GIN_G8.q8s, n, np, FUSE_GIN_G8.pvOvf, STREAM
#if LF_VSMOOTH_SM89
                   , FUSE_GIN_G8.vCorr
#endif
                   );
  FUSE_GIN_G8.done = true;
}
// the pair transition x += SwiGLU(LN(x) W1) W2 at C 128 through pairTransition8K's SwiGLU form; false where it does not apply
inline bool transition8(float* x, size_t rows, int C, int I, const std::string& pre) {
  constexpr int WM = 8;
  // (--approx only, and never on a B200. Its e4m3 first product pushes pTM up: against the f16 kernel, OpenBind-0 on an L40S,
  // three seeds, +0.015 over ten mid-confidence FoldBench proteins (up in 9) and +0.007 over ten more (up in 8). The f16
  // kernel costs an L40S 1-2% of a fold; on a B200 its own (pair_tc5.cuh) is the faster of the two: OpenBind-0 at 1,000 tokens
  // 3,338 -> 3,066 ms, five passes)
  if (!on() || !haccAllowed() || ccMajor() == 10 || C != 128 || I % 32 || !fitsSmem(transition8Smem(WM))) return false;
  const E4& w1 = weight(pre + ".transition1#8", Wh(pre + ".transition1"), C, 2 * I);     // [2 I][C]: a's rows then b's
#if LF_PTRANS8H_SM12 && !LF_PAIR_FP16
  if (lfmath::allowApprox() && ((LF_HACC_SM89 && ccOf() == 89) || ccOf() == 120 || ccOf() == 121) && fitsSmem(transition8hSmem()) && transition8hReady()) {
    if (unsigned* ovf = pvHaccAcquire()) {
      CK(launchTransition8h(PAIR16, x, W(pre + ".inputLayerNormScale"), W(pre + ".inputLayerNormOffset"),
                         w1.wt, Wh(pre + ".transition2"), rows, I, w1.inv / XN_SCALE_H, ovf, STREAM));
      return true;
    }
  }
#endif
  CK(launchTransition8(PAIR16, WM, x, W(pre + ".inputLayerNormScale"), W(pre + ".inputLayerNormOffset"), w1.wt, Wh(pre + ".transition2"), rows, I,
                    w1.inv / XN_SCALE, STREAM));
  return true;
}
}  // namespace f8a
