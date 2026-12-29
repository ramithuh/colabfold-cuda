// dtf16_12host.cuh - host dispatcher and TLS K-major weight-slice cache for
// Blackwell (sm_120a / sm_121a) exact FP16-F32 TMA diffusion GEMMs (dtf16_12_tu.cu).
// Included inside diffusion.cuh when LF_DT_F16_SM12 != 0 && LF_AF3_MAIN_TU && LF_FL90 && !LF_EF2_BUILD.
#pragma once
#include "dtf16_12.h"
#ifndef LF_DT_F16_SM12_MIN_SMS
#define LF_DT_F16_SM12_MIN_SMS 150   // timed on an RTX 5090 (170) and an RTX PRO 6000 (188)
#endif
// (the queries and keys beside 8-bit values: an RTX PRO 6000's diffusion, OpenBind-0, takes 5% less at 2,000 rows and 2% more at 5,000; an RTX 5090's 0.8% less at 2,800)
#ifndef LF_DT_F16_SM12_SLICE_MAX
#define LF_DT_F16_SM12_SLICE_MAX 3000
#endif
#if LF_DT_F16_SM12 && defined(LF_AF3_MAIN_TU) && defined(LF_FL90) && !defined(LF_EF2_BUILD)
#include <climits>
#include <map>
#include <tuple>

namespace dtf16_12 {

inline LF_TLS bool CONCURRENT_FORK = false;
struct ForkGuard {
  bool prev;
  explicit ForkGuard(bool on) : prev(CONCURRENT_FORK) { CONCURRENT_FORK = on; }
  ~ForkGuard() { CONCURRENT_FORK = prev; }
  ForkGuard(const ForkGuard&) = delete;
  ForkGuard& operator=(const ForkGuard&) = delete;
};

inline bool ensureReady() {
  static LF_TLS int state = -1;
  if (state < 0) {
    if (capturingNow()) return false;
    state = ready() ? 1 : 0;
  }
  return state == 1;
}

inline bool active() {
  const int cc = ccOf();
  if (cc != 120 && cc != 121) return false;
#if !LF_DT_F16_FORK_SM12
  // (a smaller card keeps the cuBLASLt tiles timed for it, and the shapes where cuBLAS splits k: gemm16LtLinear)
  if (gemm16Sms() < LF_DT_F16_SM12_MIN_SMS) return false;
#endif
  if (ptc::f16WeightDropBits(3) != 0) return false;
  if (!fitsSmem(49712u)) return false;
  return true;
}

#if LF_DT_F16_FORK_SM12
// On <150-SM Blackwell (sm_121a DGX Spark GB10 48 SMs, sm_120a RTX PRO 4000 70 SMs), restrict strictly
// to shapes where stock linear() / runQkvHybrid already uses splitk == 1 (common.cuh gemm16LtLinear),
// avoiding rows < 1000 K == 1536 where cuBLAS Split-K changes last digits.
inline bool cardShape0UlpOk(size_t rows, int K, int N, bool allowLtShape) {
  if (gemm16Sms() >= LF_DT_F16_SM12_MIN_SMS) return true;
  if (rows >= 1000 && K >= 384 && N >= 768) return true;
  if (allowLtShape && ccOf() == 120 && LF_F16_TILES && LF_F16_LT && K == 768 &&
      ((N >= 1536 && rows >= 256) || (N == 768 && rows >= 400))) return true;
  return false;
}
#endif

inline const half* packedSlice(const half* wPtr, int K, int N, int ldw, int colOff) {
  using Key = std::tuple<const half*, int, int, int, int>;
  static LF_TLS std::map<Key, half*> cache;
  static LF_TLS bool hooked = false;
  if (!hooked) {
    FORGET_HOOKS.push_back([] {
      for (auto& [k, v] : cache) {
        if (v) CK(lfFree(v));
      }
      cache.clear();
    });
    hooked = true;
  }
  const Key key{wPtr, K, N, ldw, colOff};
  auto it = cache.find(key);
  if (it != cache.end()) return it->second;
  if (capturingNow()) return nullptr;
  const size_t bytes = (size_t)N * (size_t)K * sizeof(half);
  if (!roomFor(bytes)) return nullptr;
  half* wt = nullptr;
  if (keptMalloc(&wt, bytes) != cudaSuccess) {
    (void)cudaGetLastError();
    return nullptr;
  }
  packWeightSlice(wPtr, wt, K, N, ldw, colOff, STREAM);
  if (const cudaError_t e = cudaGetLastError(); e != cudaSuccess) { CK(lfFree(wt)); CK(e); }   // (never keep a copy that was not made)
  pdlMarkPack();
  cache[key] = wt;
  return wt;
}

// Direct slice entry point (used for exact Q+K [0..2*Wd) inside hybrid QKVg with ldw=ldy=4*Wd).
inline bool runSlice(const half* X, const half* wPtr, half* Y, size_t rows, int K, int N,
                     int ldw, int colOff, int ldy, float alpha = 1.f) {
  if (rows > LF_DT_F16_SM12_SLICE_MAX) return false;
  if (!active() || rows < 256 || K <= 0 || (K & 31) != 0 || N < 64 || (N & 7) != 0 ||
      colOff < 0 || ldw < colOff + N || ldy < N || (ldy & 7) != 0 ||
      !X || !wPtr || !Y || X == Y || (((uintptr_t)X | (uintptr_t)Y) & 15u) != 0 ||
      rows > (size_t)INT_MAX / (size_t)std::max(K, ldy))
    return false;
  if (!ensureReady()) return false;
  const int sms = tri90::smCount();
  if (sms <= 0 || (((int)rows + 63) / 64) * ((N + 127) / 128) < (sms * 2) / 3) return false;
#if LF_DT_F16_FORK_SM12
  if (!cardShape0UlpOk(rows, K, N, false)) return false;
  const int t128 = (((int)rows + 127) / 128) * ((N + 127) / 128);
  if (CONCURRENT_FORK && (sms >= LF_DT_F16_SM12_MIN_SMS ? (rows < 1536 && t128 < 3 * sms) : (rows < 1000 || t128 < sms)))
    return false;
#else
  if (CONCURRENT_FORK && (((int)rows + 127) / 128) * ((N + 127) / 128) < 3 * sms) return false;
#endif
  const half* wt = packedSlice(wPtr, K, N, ldw, colOff);
  if (!wt) return false;
#if LF_DT_F16_FORK_SM12
  const bool ran = launchGemm(X, wt, Y, (int)rows, N, K, ldy, alpha, STREAM, CONCURRENT_FORK);
#else
  const bool ran = launchGemm(X, wt, Y, (int)rows, N, K, ldy, alpha, STREAM);
#endif
  if (ran) CK(cudaGetLastError());
  return ran;
}

// Named-weight full projection entry point (used inside diffLinear16F<half> for exact FP16-F32).
// Lazy Wh(wName) is called strictly after all shape/arch/readiness guards pass.
inline bool run(const half* X, half* Y, size_t rows, int K, int N, const std::string& wName,
                float alpha = 1.f) {
  if (!active() || rows < 256 || K <= 0 || (K & 31) != 0 || N < 64 || (N & 7) != 0 ||
      !X || !Y || X == Y || (((uintptr_t)X | (uintptr_t)Y) & 15u) != 0 ||
      rows > (size_t)INT_MAX / (size_t)std::max(K, N) ||
      lenW(wName) != (size_t)K * (size_t)N)
    return false;
  if (!ensureReady()) return false;
  const int sms = tri90::smCount();
  if (sms <= 0 || (((int)rows + 63) / 64) * ((N + 127) / 128) < (sms * 2) / 3) return false;
#if LF_DT_F16_FORK_SM12
  if (!cardShape0UlpOk(rows, K, N, true)) return false;
  const int t128 = (((int)rows + 127) / 128) * ((N + 127) / 128);
  if (CONCURRENT_FORK && (sms >= LF_DT_F16_SM12_MIN_SMS ? (rows < 1536 && t128 < 3 * sms) : (rows < 1000 || t128 < sms)))
    return false;
#else
  if (CONCURRENT_FORK && (((int)rows + 127) / 128) * ((N + 127) / 128) < 3 * sms) return false;
#endif
  const half* wPtr = Wh(wName);
  const half* wt = packedSlice(wPtr, K, N, N, 0);
  if (!wt) return false;
#if LF_DT_F16_FORK_SM12
  const bool ran = launchGemm(X, wt, Y, (int)rows, N, K, N, alpha, STREAM, CONCURRENT_FORK);
#else
  const bool ran = launchGemm(X, wt, Y, (int)rows, N, K, N, alpha, STREAM);
#endif
  if (ran) CK(cudaGetLastError());
  return ran;
}

}  // namespace dtf16_12
#endif
