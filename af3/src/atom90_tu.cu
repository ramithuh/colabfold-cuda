// Separate translation unit for Hopper atom QKV + FFN kernels (atomffn90ln.cuh + atomffn90t.cuh).
#include "tu_common.cuh"

namespace {
thread_local cudaStream_t gStream = cudaStreamPerThread;
thread_local bool gPdl = true;
}

#define STREAM gStream
#define CK(x) do { cudaError_t e_ = (x); if (e_ != cudaSuccess) { \
  fprintf(stderr, "CUDA %s at %s:%d\n", cudaGetErrorString(e_), __FILE__, __LINE__); exit(1); } } while (0)
#if defined(__CUDA_ARCH_FEAT_SM90_ALL)
#define LF_TRI90 1
#else
#define LF_TRI90 0
#endif

template <class K, class... Args>
static inline void pdlLaunch(K kernel, dim3 grid, dim3 block, size_t smem, Args&&... args) {
  lf_tu::launchPdl(kernel, grid, block, smem, gStream, gPdl, std::forward<Args>(args)...);
}

#define LF_ATOM90_TU 1
#include "atomffn90ln.cuh"
#include "atomatt90.cuh"
#ifndef LF_ATOM_ZQK90
#define LF_ATOM_ZQK90 1
#endif
#if LF_ATOM_ZQK90
#include "atomatt90_zqk.cuh"
#endif

namespace affn90 {

void tu_launchQkvLn(const QkvLnParams& p, int A, int q1, bool preNormed, bool fresh, cudaStream_t stream, bool usePdl) {
  gStream = stream; gPdl = usePdl;
  static bool attr = false;
  if (!attr) {
    CK(cudaFuncSetAttribute(atomQkv90LnK<false>, cudaFuncAttributeMaxDynamicSharedMemorySize, Q4LN_SMEM));
    CK(cudaFuncSetAttribute(atomQkv90LnK<true>, cudaFuncAttributeMaxDynamicSharedMemorySize, Q4LN_SMEM));
    attr = true;
  }
  static const int tOn = 1;
  static const bool qkvPre = true;
  static const bool fullEnv = true;
  static const int twoCtaEnv = 1;
  const bool haccEnvTop = haccAllowed();
  static const int smsQ = [] { int d, n; CK(cudaGetDevice(&d)); CK(cudaDeviceGetAttribute(&n, cudaDevAttrMultiProcessorCount, d)); return n; }();
#ifndef LF_ATOM_QKV2_WAVE
#define LF_ATOM_QKV2_WAVE 1
#endif
#if LF_ATOM_QKV2_WAVE
  // atomQkv90Ln2K runs 2 CTAs/SM (2*smsQ CTAs/wave) vs 1 CTA/SM for atomQkv90LnTK (NA=80).
  const size_t w64 = (((size_t)A + 63) / 64 + (size_t)(2 * smsQ) - 1) / (size_t)(2 * smsQ);
  const size_t w80 = (((size_t)A + 79) / 80 + (size_t)smsQ - 1) / (size_t)smsQ;
  const bool qkv2WaveWin = (w64 < w80);
#else
  const bool qkv2WaveWin = (((size_t)A + 63) / 64 + smsQ - 1) / smsQ * 64 < (((size_t)A + 79) / 80 + smsQ - 1) / smsQ * 80;
#endif
  if (twoCtaEnv && tOn && qkvPre && haccEnvTop && !p.prevY && !p.prevAtt && A >= 64 &&
      (preNormed || (q1 > 0 && A == 5 * q1)) && (twoCtaEnv >= 2 || qkv2WaveWin)) {
    static const bool pdl = true;
    static const bool s5Env = true;
    constexpr int NA = Qkv2Lay64::NA;
    constexpr size_t SM = Qkv2Lay64::SMEM;
    static LF_TLS bool attr2 = false;
    if (!attr2) {
      CK(cudaFuncSetAttribute((atomQkv90Ln2K<true,  true,  false, false>), cudaFuncAttributeMaxDynamicSharedMemorySize, SM));
      CK(cudaFuncSetAttribute((atomQkv90Ln2K<true,  false, false, false>), cudaFuncAttributeMaxDynamicSharedMemorySize, SM));
      CK(cudaFuncSetAttribute((atomQkv90Ln2K<false, true,  true,  true>),  cudaFuncAttributeMaxDynamicSharedMemorySize, SM));
      CK(cudaFuncSetAttribute((atomQkv90Ln2K<false, true,  true,  false>), cudaFuncAttributeMaxDynamicSharedMemorySize, SM));
      CK(cudaFuncSetAttribute((atomQkv90Ln2K<false, false, true,  true>),  cudaFuncAttributeMaxDynamicSharedMemorySize, SM));
      CK(cudaFuncSetAttribute((atomQkv90Ln2K<false, false, true,  false>), cudaFuncAttributeMaxDynamicSharedMemorySize, SM));
      CK(cudaFuncSetAttribute((atomQkv90Ln2K<false, false, false, false>), cudaFuncAttributeMaxDynamicSharedMemorySize, SM));
      attr2 = true;
    }
    const unsigned grid = (unsigned)((A + NA - 1) / NA);
    const bool isS5 = s5Env && !preNormed && q1 > 0 && A == 5 * q1;
    const bool isFull = fullEnv && ((A % NA) == 0) && (q1 >= NA / 16) && (((uintptr_t)p.qg & 15) == 0) && (((uintptr_t)p.kv & 15) == 0);
    auto run2 = [&](auto k) {
      if (pdl && !fresh) pdlLaunch(k, dim3(grid), dim3(512), SM, p);
      else k<<<grid, 512, SM, STREAM>>>(p);
    };
    if (preNormed) {
      if (isFull) run2(atomQkv90Ln2K<true, true, false, false>);
      else        run2(atomQkv90Ln2K<true, false, false, false>);
    } else if (isS5) {
      if (isFull) run2(p.cond16 ? atomQkv90Ln2K<false, true, true, true>  : atomQkv90Ln2K<false, true, true, false>);
      else        run2(p.cond16 ? atomQkv90Ln2K<false, false, true, true> : atomQkv90Ln2K<false, false, true, false>);
    } else {
      run2(atomQkv90Ln2K<false, false, false, false>);
    }
    return;
  }
  if (tOn) {
    static const bool strict = false;
    const int na = (tOn == 80 || tOn == 96) ? tOn : atomsTileN((size_t)A, strict && p.prevAtt != nullptr);
    if (na == 80 || na == 96) {
      auto launchT = [&](auto tag) {
        constexpr int NA = decltype(tag)::value;
        static LF_TLS bool attrT = false;
        if (!attrT) {
          CK(cudaFuncSetAttribute((atomQkv90LnTK<false, NA, false, false>), cudaFuncAttributeMaxDynamicSharedMemorySize, Q4LNT_SMEM_V<NA>));
          CK(cudaFuncSetAttribute((atomQkv90LnTK<true,  NA, false, false>), cudaFuncAttributeMaxDynamicSharedMemorySize, Q4LNT_SMEM_V<NA>));
          CK(cudaFuncSetAttribute((atomQkv90LnTK<false, NA, true,  false>), cudaFuncAttributeMaxDynamicSharedMemorySize, Q4LNT_SMEM_V<NA>));
          CK(cudaFuncSetAttribute((atomQkv90LnTK<true,  NA, true,  false>), cudaFuncAttributeMaxDynamicSharedMemorySize, Q4LNT_SMEM_V<NA>));
          CK(cudaFuncSetAttribute((atomQkv90LnTK<false, NA, true, false, true>), cudaFuncAttributeMaxDynamicSharedMemorySize, Q4LNT_SMEM_V<NA>));
          CK(cudaFuncSetAttribute((atomQkv90LnTK<false, NA, true, false, true, true>), cudaFuncAttributeMaxDynamicSharedMemorySize, Q4LNT_SMEM_V<NA>));
          CK(cudaFuncSetAttribute((atomQkv90LnTK<true,  NA, true, false, false, false, true>), cudaFuncAttributeMaxDynamicSharedMemorySize, Q4LNT_SMEM_V<NA>));
          CK(cudaFuncSetAttribute((atomQkv90LnTK<false, NA, true, false, true,  false, true>), cudaFuncAttributeMaxDynamicSharedMemorySize, Q4LNT_SMEM_V<NA>));
          CK(cudaFuncSetAttribute((atomQkv90LnTK<false, NA, true, false, true,  true,  true>), cudaFuncAttributeMaxDynamicSharedMemorySize, Q4LNT_SMEM_V<NA>));
          if constexpr (NA == 80) {
            CK(cudaFuncSetAttribute((atomQkv90LnTK<false, NA, true,  true, false>), cudaFuncAttributeMaxDynamicSharedMemorySize, Q4LNT_SMEM_V<NA>));
            CK(cudaFuncSetAttribute((atomQkv90LnTK<true,  NA, true,  true, false>), cudaFuncAttributeMaxDynamicSharedMemorySize, Q4LNT_SMEM_V<NA>));
            CK(cudaFuncSetAttribute((atomQkv90LnTK<false, NA, true,  true, true>),  cudaFuncAttributeMaxDynamicSharedMemorySize, Q4LNT_SMEM_V<NA>));
            CK(cudaFuncSetAttribute((atomQkv90LnTK<false, NA, true,  true, true, true>), cudaFuncAttributeMaxDynamicSharedMemorySize, Q4LNT_SMEM_V<NA>));
            CK(cudaFuncSetAttribute((atomQkv90LnTK<true,  NA, true,  true, false, false, true>), cudaFuncAttributeMaxDynamicSharedMemorySize, Q4LNT_SMEM_V<NA>));
            CK(cudaFuncSetAttribute((atomQkv90LnTK<false, NA, true,  true, true,  false, true>), cudaFuncAttributeMaxDynamicSharedMemorySize, Q4LNT_SMEM_V<NA>));
            CK(cudaFuncSetAttribute((atomQkv90LnTK<false, NA, true,  true, true,  true,  true>), cudaFuncAttributeMaxDynamicSharedMemorySize, Q4LNT_SMEM_V<NA>));
          }
          attrT = true;
        }
        const unsigned gridT = (unsigned)((A + NA - 1) / NA);
        static const bool pdl = true;
        static const bool s5Env = true;
        const bool haccEnv = haccAllowed();
        const bool isS5 = s5Env && qkvPre && !preNormed && q1 > 0 && A == 5 * q1;
        if constexpr (NA == 80) {
          const bool useFull = fullEnv && qkvPre && ((A % NA) == 0) && (q1 >= NA / 16) && (((uintptr_t)p.qg & 15) == 0) && (((uintptr_t)p.kv & 15) == 0);
          if (useFull) {
            auto kf = isS5 ? (haccEnv ? (p.cond16 ? atomQkv90LnTK<false, NA, true, true, true, true, true>  : atomQkv90LnTK<false, NA, true, true, true, false, true>)
                                      : (p.cond16 ? atomQkv90LnTK<false, NA, true, true, true, true, false> : atomQkv90LnTK<false, NA, true, true, true, false, false>))
                           : (preNormed ? (haccEnv ? atomQkv90LnTK<true, NA, true, true, false, false, true> : atomQkv90LnTK<true, NA, true, true, false>)
                                        : atomQkv90LnTK<false, NA, true, true, false>);
            if (pdl && !fresh) pdlLaunch(kf, dim3(gridT), dim3(512), (size_t)Q4LNT_SMEM_V<NA>, p);
            else kf<<<gridT, 512, Q4LNT_SMEM_V<NA>, STREAM>>>(p);
            return;
          }
        }
        if (isS5) {
          auto ks = haccEnv ? (p.cond16 ? atomQkv90LnTK<false, NA, true, false, true, true, true>  : atomQkv90LnTK<false, NA, true, false, true, false, true>)
                            : (p.cond16 ? atomQkv90LnTK<false, NA, true, false, true, true, false> : atomQkv90LnTK<false, NA, true, false, true, false, false>);
          if (pdl && !fresh) pdlLaunch(ks, dim3(gridT), dim3(512), (size_t)Q4LNT_SMEM_V<NA>, p);
          else ks<<<gridT, 512, Q4LNT_SMEM_V<NA>, STREAM>>>(p);
          return;
        }
        auto k = qkvPre ? (preNormed ? (haccEnv ? atomQkv90LnTK<true, NA, true, false, false, false, true> : atomQkv90LnTK<true, NA, true, false>)
                                     : atomQkv90LnTK<false, NA, true, false>)
                        : (preNormed ? atomQkv90LnTK<true, NA, false, false> : atomQkv90LnTK<false, NA, false, false>);
        if (pdl && !fresh) pdlLaunch(k, dim3(gridT), dim3(512), (size_t)Q4LNT_SMEM_V<NA>, p);
        else k<<<gridT, 512, Q4LNT_SMEM_V<NA>, STREAM>>>(p);
      };
      if (na == 96) launchT(std::integral_constant<int, 96>{});
      else          launchT(std::integral_constant<int, 80>{});
      return;
    }
  }
  if (preNormed) atomQkv90LnK<true><<<(unsigned)((A + 63) / 64), 512, Q4LN_SMEM, STREAM>>>(p);
  else           atomQkv90LnK<false><<<(unsigned)((A + 63) / 64), 512, Q4LN_SMEM, STREAM>>>(p);
}

void tu_launchFfnLn(const LnParams& p, int A, int q1, bool up, bool hasTr2, bool noResidual, bool attOutNonNull, bool fresh, cudaStream_t stream, bool usePdl) {
  gStream = stream; gPdl = usePdl;
  constexpr int SM0_0 = SX_B + 4 * STG_B + 256, SM0_1 = SM0_0 + SX_B;
  constexpr int SM1_0 = SX_B + 3 * (STG_B + 16384) + 256, SM1_1 = SM1_0 + SX_B;
  static bool attr = false;
  if (!attr) {
    CK(cudaFuncSetAttribute((atomFfn90LnK<false, false, false>), cudaFuncAttributeMaxDynamicSharedMemorySize, SM0_0));
    CK(cudaFuncSetAttribute((atomFfn90LnK<false, true,  false>), cudaFuncAttributeMaxDynamicSharedMemorySize, SM0_1));
    CK(cudaFuncSetAttribute((atomFfn90LnK<false, false, true>),  cudaFuncAttributeMaxDynamicSharedMemorySize, SM0_0));
    CK(cudaFuncSetAttribute((atomFfn90LnK<false, true,  true>),  cudaFuncAttributeMaxDynamicSharedMemorySize, SM0_1));
    CK(cudaFuncSetAttribute((atomFfn90LnK<true,  false, false>), cudaFuncAttributeMaxDynamicSharedMemorySize, SM1_0));
    CK(cudaFuncSetAttribute((atomFfn90LnK<true,  true,  false>), cudaFuncAttributeMaxDynamicSharedMemorySize, SM1_1));
    attr = true;
  }
  static const int tOn = 1;
  static const int sactMode = 1;
  static const bool fullEnv = true;
  static const bool regActEnv = true;
  if (!up && !attOutNonNull && (!noResidual || !hasTr2) && tOn) {
    static const bool strict = false;
    const int na = (tOn == 80 || tOn == 96) ? tOn : atomsTileN((size_t)A, strict && noResidual);
    if (na == 80 || na == 96) {
      auto launchT = [&](auto tag) {
        constexpr int NA = decltype(tag)::value;
        using L0 = TLay<NA, false, false>; using L1 = TLay<NA, true, false>;
        using L0S = TLay<NA, false, true>; using L1S = TLay<NA, true, true>;
        using L0R = TLay<NA, false, true, true>; using L1R = TLay<NA, true, true, true>;
        static LF_TLS bool attrT = false;
        if (!attrT) {
          CK(cudaFuncSetAttribute((atomFfn90LnTK<false, NA, false, false, false>), cudaFuncAttributeMaxDynamicSharedMemorySize, L0::SMEM));
          CK(cudaFuncSetAttribute((atomFfn90LnTK<false, NA, true,  false, false>), cudaFuncAttributeMaxDynamicSharedMemorySize, L0::SMEM));
          CK(cudaFuncSetAttribute((atomFfn90LnTK<true,  NA, false, false, false>), cudaFuncAttributeMaxDynamicSharedMemorySize, L1::SMEM));
          CK(cudaFuncSetAttribute((atomFfn90LnTK<false, NA, false, true,  false>), cudaFuncAttributeMaxDynamicSharedMemorySize, L0S::SMEM));
          CK(cudaFuncSetAttribute((atomFfn90LnTK<true,  NA, false, true,  false>), cudaFuncAttributeMaxDynamicSharedMemorySize, L1S::SMEM));
          if constexpr (NA == 96) {
            CK(cudaFuncSetAttribute((atomFfn90LnTK<false, NA, false, true, false, false, true>), cudaFuncAttributeMaxDynamicSharedMemorySize, L0S::SMEM));
            CK(cudaFuncSetAttribute((atomFfn90LnTK<true,  NA, false, true, false, false, true>), cudaFuncAttributeMaxDynamicSharedMemorySize, L1S::SMEM));
            CK(cudaFuncSetAttribute((atomFfn90LnTK<false, NA, false, true, false, false, true, true>), cudaFuncAttributeMaxDynamicSharedMemorySize, L0S::SMEM));
            CK(cudaFuncSetAttribute((atomFfn90LnTK<true,  NA, false, true, false, false, true, true>), cudaFuncAttributeMaxDynamicSharedMemorySize, L1S::SMEM));
            CK(cudaFuncSetAttribute((atomFfn90LnTK<false, NA, false, true, false, false, true, false, true>), cudaFuncAttributeMaxDynamicSharedMemorySize, L0S::SMEM));
            CK(cudaFuncSetAttribute((atomFfn90LnTK<true,  NA, false, true, false, false, true, false, true>), cudaFuncAttributeMaxDynamicSharedMemorySize, L1S::SMEM));
            CK(cudaFuncSetAttribute((atomFfn90LnTK<false, NA, false, true, false, false, true, true,  true>), cudaFuncAttributeMaxDynamicSharedMemorySize, L0S::SMEM));
            CK(cudaFuncSetAttribute((atomFfn90LnTK<true,  NA, false, true, false, false, true, true,  true>), cudaFuncAttributeMaxDynamicSharedMemorySize, L1S::SMEM));
          } else {
            CK(cudaFuncSetAttribute((atomFfn90LnTK<false, NA, false, true, false, true, true>), cudaFuncAttributeMaxDynamicSharedMemorySize, L0R::SMEM));
            CK(cudaFuncSetAttribute((atomFfn90LnTK<true,  NA, false, true, false, true, true>), cudaFuncAttributeMaxDynamicSharedMemorySize, L1R::SMEM));
            CK(cudaFuncSetAttribute((atomFfn90LnTK<false, NA, false, true, false, true, true, true>), cudaFuncAttributeMaxDynamicSharedMemorySize, L0R::SMEM));
            CK(cudaFuncSetAttribute((atomFfn90LnTK<true,  NA, false, true, false, true, true, true>), cudaFuncAttributeMaxDynamicSharedMemorySize, L1R::SMEM));
            CK(cudaFuncSetAttribute((atomFfn90LnTK<false, NA, false, true, false, true, true, false, true>), cudaFuncAttributeMaxDynamicSharedMemorySize, L0R::SMEM));
            CK(cudaFuncSetAttribute((atomFfn90LnTK<true,  NA, false, true, false, true, true, false, true>), cudaFuncAttributeMaxDynamicSharedMemorySize, L1R::SMEM));
            CK(cudaFuncSetAttribute((atomFfn90LnTK<false, NA, false, true, false, true, true, true,  true>), cudaFuncAttributeMaxDynamicSharedMemorySize, L0R::SMEM));
            CK(cudaFuncSetAttribute((atomFfn90LnTK<true,  NA, false, true, false, true, true, true,  true>), cudaFuncAttributeMaxDynamicSharedMemorySize, L1R::SMEM));
          }
          if constexpr (NA == 80) {
            CK(cudaFuncSetAttribute((atomFfn90LnTK<false, NA, false, true,  true, false, false>), cudaFuncAttributeMaxDynamicSharedMemorySize, L0S::SMEM));
            CK(cudaFuncSetAttribute((atomFfn90LnTK<true,  NA, false, true,  true, false, false>), cudaFuncAttributeMaxDynamicSharedMemorySize, L1S::SMEM));
            CK(cudaFuncSetAttribute((atomFfn90LnTK<false, NA, false, true,  true, true,  false>), cudaFuncAttributeMaxDynamicSharedMemorySize, L0R::SMEM));
            CK(cudaFuncSetAttribute((atomFfn90LnTK<true,  NA, false, true,  true, true,  false>), cudaFuncAttributeMaxDynamicSharedMemorySize, L1R::SMEM));
            CK(cudaFuncSetAttribute((atomFfn90LnTK<false, NA, false, true,  true, true,  true>),  cudaFuncAttributeMaxDynamicSharedMemorySize, L0R::SMEM));
            CK(cudaFuncSetAttribute((atomFfn90LnTK<true,  NA, false, true,  true, true,  true>),  cudaFuncAttributeMaxDynamicSharedMemorySize, L1R::SMEM));
            CK(cudaFuncSetAttribute((atomFfn90LnTK<false, NA, false, true,  true, true,  true, true>), cudaFuncAttributeMaxDynamicSharedMemorySize, L0R::SMEM));
            CK(cudaFuncSetAttribute((atomFfn90LnTK<true,  NA, false, true,  true, true,  true, true>), cudaFuncAttributeMaxDynamicSharedMemorySize, L1R::SMEM));
            CK(cudaFuncSetAttribute((atomFfn90LnTK<false, NA, false, true,  true, true,  true, false, true>), cudaFuncAttributeMaxDynamicSharedMemorySize, L0R::SMEM));
            CK(cudaFuncSetAttribute((atomFfn90LnTK<true,  NA, false, true,  true, true,  true, false, true>), cudaFuncAttributeMaxDynamicSharedMemorySize, L1R::SMEM));
            CK(cudaFuncSetAttribute((atomFfn90LnTK<false, NA, false, true,  true, true,  true, true,  true>), cudaFuncAttributeMaxDynamicSharedMemorySize, L0R::SMEM));
            CK(cudaFuncSetAttribute((atomFfn90LnTK<true,  NA, false, true,  true, true,  true, true,  true>), cudaFuncAttributeMaxDynamicSharedMemorySize, L1R::SMEM));
          }
          attrT = true;
        }
        const unsigned gridT = (unsigned)((A + NA - 1) / NA);
        static const bool pdl = true;
        static const bool s5Env = true;
        const bool haccEnv = haccAllowed();
        const bool useSact = !noResidual && (sactMode == 1 || (sactMode == 2 && NA == 80));
        if (useSact) {
          const bool isS5 = s5Env && regActEnv && q1 > 0 && A == 5 * q1;
          if constexpr (NA == 80) {
            const bool useFull = fullEnv && ((A % NA) == 0) && (q1 >= NA / 8);
            if (useFull) {
              if (regActEnv) {
                const size_t smR = hasTr2 ? L1R::SMEM : L0R::SMEM;
                auto kr = isS5 ? (haccEnv ? (p.cond16 ? (hasTr2 ? atomFfn90LnTK<true, NA, false, true, true, true, true, true, true>  : atomFfn90LnTK<false, NA, false, true, true, true, true, true, true>)
                                                      : (hasTr2 ? atomFfn90LnTK<true, NA, false, true, true, true, true, false, true> : atomFfn90LnTK<false, NA, false, true, true, true, true, false, true>))
                                          : (p.cond16 ? (hasTr2 ? atomFfn90LnTK<true, NA, false, true, true, true, true, true>        : atomFfn90LnTK<false, NA, false, true, true, true, true, true>)
                                                      : (hasTr2 ? atomFfn90LnTK<true, NA, false, true, true, true, true>              : atomFfn90LnTK<false, NA, false, true, true, true, true>)))
                               : (hasTr2 ? atomFfn90LnTK<true, NA, false, true, true, true, false> : atomFfn90LnTK<false, NA, false, true, true, true, false>);
                if (pdl && !fresh) pdlLaunch(kr, dim3(gridT), dim3(384), smR, p);
                else kr<<<gridT, 384, smR, STREAM>>>(p);
                return;
              }
              const size_t sm = hasTr2 ? L1S::SMEM : L0S::SMEM;
              auto kf = hasTr2 ? atomFfn90LnTK<true, NA, false, true, true, false, false> : atomFfn90LnTK<false, NA, false, true, true, false, false>;
              if (pdl && !fresh) pdlLaunch(kf, dim3(gridT), dim3(384), sm, p);
              else kf<<<gridT, 384, sm, STREAM>>>(p);
              return;
            }
          }
          if (isS5) {
            if constexpr (NA == 96) {
              const size_t smS = hasTr2 ? L1S::SMEM : L0S::SMEM;
              auto ks = haccEnv ? (p.cond16 ? (hasTr2 ? atomFfn90LnTK<true, NA, false, true, false, false, true, true, true>  : atomFfn90LnTK<false, NA, false, true, false, false, true, true, true>)
                                            : (hasTr2 ? atomFfn90LnTK<true, NA, false, true, false, false, true, false, true> : atomFfn90LnTK<false, NA, false, true, false, false, true, false, true>))
                                : (p.cond16 ? (hasTr2 ? atomFfn90LnTK<true, NA, false, true, false, false, true, true>        : atomFfn90LnTK<false, NA, false, true, false, false, true, true>)
                                            : (hasTr2 ? atomFfn90LnTK<true, NA, false, true, false, false, true>              : atomFfn90LnTK<false, NA, false, true, false, false, true>));
              if (pdl && !fresh) pdlLaunch(ks, dim3(gridT), dim3(384), smS, p);
              else ks<<<gridT, 384, smS, STREAM>>>(p);
              return;
            } else {
              const size_t smR = hasTr2 ? L1R::SMEM : L0R::SMEM;
              auto ks = haccEnv ? (p.cond16 ? (hasTr2 ? atomFfn90LnTK<true, NA, false, true, false, true, true, true, true>  : atomFfn90LnTK<false, NA, false, true, false, true, true, true, true>)
                                            : (hasTr2 ? atomFfn90LnTK<true, NA, false, true, false, true, true, false, true> : atomFfn90LnTK<false, NA, false, true, false, true, true, false, true>))
                                : (p.cond16 ? (hasTr2 ? atomFfn90LnTK<true, NA, false, true, false, true, true, true>        : atomFfn90LnTK<false, NA, false, true, false, true, true, true>)
                                            : (hasTr2 ? atomFfn90LnTK<true, NA, false, true, false, true, true>              : atomFfn90LnTK<false, NA, false, true, false, true, true>));
              if (pdl && !fresh) pdlLaunch(ks, dim3(gridT), dim3(384), smR, p);
              else ks<<<gridT, 384, smR, STREAM>>>(p);
              return;
            }
          }
          const size_t sm = hasTr2 ? L1S::SMEM : L0S::SMEM;
          auto k = hasTr2 ? atomFfn90LnTK<true, NA, false, true, false> : atomFfn90LnTK<false, NA, false, true, false>;
          if (pdl && !fresh) pdlLaunch(k, dim3(gridT), dim3(384), sm, p);
          else k<<<gridT, 384, sm, STREAM>>>(p);
          return;
        }
        auto k = hasTr2 ? atomFfn90LnTK<true, NA, false, false, false>
               : (noResidual ? atomFfn90LnTK<false, NA, true, false, false> : atomFfn90LnTK<false, NA, false, false, false>);
        const size_t sm = hasTr2 ? L1::SMEM : L0::SMEM;
        if (pdl && !fresh) pdlLaunch(k, dim3(gridT), dim3(384), sm, p);
        else k<<<gridT, 384, sm, STREAM>>>(p);
      };
      if (na == 96) launchT(std::integral_constant<int, 96>{});
      else          launchT(std::integral_constant<int, 80>{});
      return;
    }
  }
#if LF_AFFNT_UP
  if (up && hasTr2 && !attOutNonNull && !noResidual && tOn && q1 > 0 && A == 5 * q1) {
    const int na = (tOn == 80 || tOn == 96) ? tOn : atomsTileN((size_t)A, false);
    if (na == 80 || na == 96) {
      auto launchUpT = [&](auto tag) {
        constexpr int NA = decltype(tag)::value;
        using L1S = TLay<NA, true, true, false, true>;
        using L1R = TLay<NA, true, true, true,  true>;
        static LF_TLS bool attrU = false;
        if (!attrU) {
          if constexpr (NA == 96) {
            CK(cudaFuncSetAttribute((atomFfn90LnTK<true, NA, false, true, false, false, true, false, false, true>), cudaFuncAttributeMaxDynamicSharedMemorySize, L1S::SMEM));
            CK(cudaFuncSetAttribute((atomFfn90LnTK<true, NA, false, true, false, false, true, true,  false, true>), cudaFuncAttributeMaxDynamicSharedMemorySize, L1S::SMEM));
            CK(cudaFuncSetAttribute((atomFfn90LnTK<true, NA, false, true, false, false, true, false, true,  true>), cudaFuncAttributeMaxDynamicSharedMemorySize, L1S::SMEM));
            CK(cudaFuncSetAttribute((atomFfn90LnTK<true, NA, false, true, false, false, true, true,  true,  true>), cudaFuncAttributeMaxDynamicSharedMemorySize, L1S::SMEM));
          } else {
            CK(cudaFuncSetAttribute((atomFfn90LnTK<true, NA, false, true, false, true,  true, false, false, true>), cudaFuncAttributeMaxDynamicSharedMemorySize, L1R::SMEM));
            CK(cudaFuncSetAttribute((atomFfn90LnTK<true, NA, false, true, false, true,  true, true,  false, true>), cudaFuncAttributeMaxDynamicSharedMemorySize, L1R::SMEM));
            CK(cudaFuncSetAttribute((atomFfn90LnTK<true, NA, false, true, false, true,  true, false, true,  true>), cudaFuncAttributeMaxDynamicSharedMemorySize, L1R::SMEM));
            CK(cudaFuncSetAttribute((atomFfn90LnTK<true, NA, false, true, false, true,  true, true,  true,  true>), cudaFuncAttributeMaxDynamicSharedMemorySize, L1R::SMEM));
            CK(cudaFuncSetAttribute((atomFfn90LnTK<true, NA, false, true, true,  true,  true, false, false, true>), cudaFuncAttributeMaxDynamicSharedMemorySize, L1R::SMEM));
            CK(cudaFuncSetAttribute((atomFfn90LnTK<true, NA, false, true, true,  true,  true, true,  false, true>), cudaFuncAttributeMaxDynamicSharedMemorySize, L1R::SMEM));
            CK(cudaFuncSetAttribute((atomFfn90LnTK<true, NA, false, true, true,  true,  true, false, true,  true>), cudaFuncAttributeMaxDynamicSharedMemorySize, L1R::SMEM));
            CK(cudaFuncSetAttribute((atomFfn90LnTK<true, NA, false, true, true,  true,  true, true,  true,  true>), cudaFuncAttributeMaxDynamicSharedMemorySize, L1R::SMEM));
          }
          attrU = true;
        }
        const unsigned gridT = (unsigned)((A + NA - 1) / NA);
        static const bool pdl = true;
        const bool haccEnv = haccAllowed();
        if constexpr (NA == 96) {
          auto ks = haccEnv ? (p.cond16 ? atomFfn90LnTK<true, NA, false, true, false, false, true, true,  true,  true>
                                        : atomFfn90LnTK<true, NA, false, true, false, false, true, false, true,  true>)
                            : (p.cond16 ? atomFfn90LnTK<true, NA, false, true, false, false, true, true,  false, true>
                                        : atomFfn90LnTK<true, NA, false, true, false, false, true, false, false, true>);
          if (pdl && !fresh) pdlLaunch(ks, dim3(gridT), dim3(384), L1S::SMEM, p);
          else ks<<<gridT, 384, L1S::SMEM, STREAM>>>(p);
        } else {
          const bool useFull = fullEnv && ((A % NA) == 0) && (q1 >= NA / 8);
          auto ks = useFull
            ? (haccEnv ? (p.cond16 ? atomFfn90LnTK<true, NA, false, true, true,  true, true, true,  true,  true>
                                   : atomFfn90LnTK<true, NA, false, true, true,  true, true, false, true,  true>)
                       : (p.cond16 ? atomFfn90LnTK<true, NA, false, true, true,  true, true, true,  false, true>
                                   : atomFfn90LnTK<true, NA, false, true, true,  true, true, false, false, true>))
            : (haccEnv ? (p.cond16 ? atomFfn90LnTK<true, NA, false, true, false, true, true, true,  true,  true>
                                   : atomFfn90LnTK<true, NA, false, true, false, true, true, false, true,  true>)
                       : (p.cond16 ? atomFfn90LnTK<true, NA, false, true, false, true, true, true,  false, true>
                                   : atomFfn90LnTK<true, NA, false, true, false, true, true, false, false, true>));
          if (pdl && !fresh) pdlLaunch(ks, dim3(gridT), dim3(384), L1R::SMEM, p);
          else ks<<<gridT, 384, L1R::SMEM, STREAM>>>(p);
        }
      };
      if (na == 96) launchUpT(std::integral_constant<int, 96>{});
      else          launchUpT(std::integral_constant<int, 80>{});
      return;
    }
  }
#endif
  const unsigned grid = (unsigned)((A + 63) / 64);
  if (up) {
    if (hasTr2) atomFfn90LnK<true, true, false><<<grid, 384, SM1_1, STREAM>>>(p);
    else        atomFfn90LnK<true, false, false><<<grid, 384, SM1_0, STREAM>>>(p);
  } else if (noResidual) {
    if (hasTr2) atomFfn90LnK<false, true, true><<<grid, 384, SM0_1, STREAM>>>(p);
    else        atomFfn90LnK<false, false, true><<<grid, 384, SM0_0, STREAM>>>(p);
  } else {
    if (hasTr2) atomFfn90LnK<false, true, false><<<grid, 384, SM0_1, STREAM>>>(p);
    else        atomFfn90LnK<false, false, false><<<grid, 384, SM0_0, STREAM>>>(p);
  }
}

void tu_launchQkvLnE8(const e8::QkvLnE8Params& p, int A, int q1, bool preNormed, bool fresh, cudaStream_t stream, bool usePdl) {
  gStream = stream; gPdl = usePdl;
  static const bool pdl = true;
  static const bool s5Env = true;
  static const bool fullEnv = true;
  constexpr int NA = e8::QkvE8Lay64::NA;
  constexpr size_t SM = e8::QkvE8Lay64::SMEM;
  static LF_TLS bool attr = false;
  if (!attr) {
    CK(cudaFuncSetAttribute((e8::atomQkv90LnE8K<true,  true,  false, false>), cudaFuncAttributeMaxDynamicSharedMemorySize, SM));
    CK(cudaFuncSetAttribute((e8::atomQkv90LnE8K<true,  false, false, false>), cudaFuncAttributeMaxDynamicSharedMemorySize, SM));
    CK(cudaFuncSetAttribute((e8::atomQkv90LnE8K<false, true,  true,  true>),  cudaFuncAttributeMaxDynamicSharedMemorySize, SM));
    CK(cudaFuncSetAttribute((e8::atomQkv90LnE8K<false, true,  true,  false>), cudaFuncAttributeMaxDynamicSharedMemorySize, SM));
    CK(cudaFuncSetAttribute((e8::atomQkv90LnE8K<false, false, true,  true>),  cudaFuncAttributeMaxDynamicSharedMemorySize, SM));
    CK(cudaFuncSetAttribute((e8::atomQkv90LnE8K<false, false, true,  false>), cudaFuncAttributeMaxDynamicSharedMemorySize, SM));
    CK(cudaFuncSetAttribute((e8::atomQkv90LnE8K<false, false, false, false>), cudaFuncAttributeMaxDynamicSharedMemorySize, SM));
    attr = true;
  }
  const unsigned grid = (unsigned)((A + NA - 1) / NA);
  const bool isS5 = s5Env && !preNormed && q1 > 0 && A == 5 * q1;
  const bool isFull = fullEnv && ((A % NA) == 0) && (q1 >= NA / 16) && (((uintptr_t)p.qg & 15) == 0) && (((uintptr_t)p.kv & 15) == 0);
  auto run = [&](auto k) {
    if (pdl && !fresh) pdlLaunch(k, dim3(grid), dim3(512), SM, p);
    else k<<<grid, 512, SM, STREAM>>>(p);
  };
  if (preNormed) {
    if (isFull) run(e8::atomQkv90LnE8K<true, true, false, false>);
    else        run(e8::atomQkv90LnE8K<true, false, false, false>);
  } else if (isS5) {
    if (isFull) run(p.cond16 ? e8::atomQkv90LnE8K<false, true, true, true>  : e8::atomQkv90LnE8K<false, true, true, false>);
    else        run(p.cond16 ? e8::atomQkv90LnE8K<false, false, true, true> : e8::atomQkv90LnE8K<false, false, true, false>);
  } else {
    run(e8::atomQkv90LnE8K<false, false, false, false>);
  }
}

void tu_launchFfnLnE8(const e8::LnE8Params& p, int A, int q1, bool hasTr2, bool fresh, cudaStream_t stream, bool usePdl) {
  gStream = stream; gPdl = usePdl;
  static const bool pdl = true;
  static const bool s5Env = true;
  static const bool fullEnv = true;
  constexpr int NA = 64;
  constexpr size_t SM0_0 = e8::FfnE8Lay64<false, false>::SMEM, SM0_1 = e8::FfnE8Lay64<false, true>::SMEM;
  constexpr size_t SM1_0 = e8::FfnE8Lay64<true,  false>::SMEM, SM1_1 = e8::FfnE8Lay64<true,  true>::SMEM;
  static LF_TLS bool attr = false;
  if (!attr) {
    CK(cudaFuncSetAttribute((e8::atomFfn90LnE8K<true,  true,  true,  true>),  cudaFuncAttributeMaxDynamicSharedMemorySize, SM1_1));
    CK(cudaFuncSetAttribute((e8::atomFfn90LnE8K<true,  true,  true,  false>), cudaFuncAttributeMaxDynamicSharedMemorySize, SM1_0));
    CK(cudaFuncSetAttribute((e8::atomFfn90LnE8K<true,  false, true,  true>),  cudaFuncAttributeMaxDynamicSharedMemorySize, SM1_1));
    CK(cudaFuncSetAttribute((e8::atomFfn90LnE8K<true,  false, true,  false>), cudaFuncAttributeMaxDynamicSharedMemorySize, SM1_0));
    CK(cudaFuncSetAttribute((e8::atomFfn90LnE8K<true,  false, false, false>), cudaFuncAttributeMaxDynamicSharedMemorySize, SM1_0));
    CK(cudaFuncSetAttribute((e8::atomFfn90LnE8K<false, true,  true,  true>),  cudaFuncAttributeMaxDynamicSharedMemorySize, SM0_1));
    CK(cudaFuncSetAttribute((e8::atomFfn90LnE8K<false, true,  true,  false>), cudaFuncAttributeMaxDynamicSharedMemorySize, SM0_0));
    CK(cudaFuncSetAttribute((e8::atomFfn90LnE8K<false, false, true,  true>),  cudaFuncAttributeMaxDynamicSharedMemorySize, SM0_1));
    CK(cudaFuncSetAttribute((e8::atomFfn90LnE8K<false, false, true,  false>), cudaFuncAttributeMaxDynamicSharedMemorySize, SM0_0));
    CK(cudaFuncSetAttribute((e8::atomFfn90LnE8K<false, false, false, false>), cudaFuncAttributeMaxDynamicSharedMemorySize, SM0_0));
    attr = true;
  }
  const unsigned grid = (unsigned)((A + NA - 1) / NA);
  const bool isS5 = s5Env && q1 > 0 && A == 5 * q1;
  const bool isFull = fullEnv && ((A % NA) == 0) && (q1 >= NA / 8);
  auto run = [&](auto k, size_t sm) {
    if (pdl && !fresh) pdlLaunch(k, dim3(grid), dim3(384), sm, p);
    else k<<<grid, 384, sm, STREAM>>>(p);
  };
  if (hasTr2) {
    if (isS5) {
      if (isFull) { if (p.cond16) run(e8::atomFfn90LnE8K<true, true, true, true>, SM1_1);  else run(e8::atomFfn90LnE8K<true, true, true, false>, SM1_0); }
      else        { if (p.cond16) run(e8::atomFfn90LnE8K<true, false, true, true>, SM1_1); else run(e8::atomFfn90LnE8K<true, false, true, false>, SM1_0); }
    } else {
      run(e8::atomFfn90LnE8K<true, false, false, false>, SM1_0);
    }
  } else {
    if (isS5) {
      if (isFull) { if (p.cond16) run(e8::atomFfn90LnE8K<false, true, true, true>, SM0_1);  else run(e8::atomFfn90LnE8K<false, true, true, false>, SM0_0); }
      else        { if (p.cond16) run(e8::atomFfn90LnE8K<false, false, true, true>, SM0_1); else run(e8::atomFfn90LnE8K<false, false, true, false>, SM0_0); }
    } else {
      run(e8::atomFfn90LnE8K<false, false, false, false>, SM0_0);
    }
  }
}

}  // namespace affn90

namespace atomatt90 {

void tu_launchAtomAtt2HDense(const half* qg, const float* qBias, const half* kvAtomAll,
                             const int* q2kIdx, const float* q2kMask, const int* consecBase,
                             size_t q1, const half* pairLogitsH, half* out,
                             int subsets, int heads, int ns, float scale, float outScale,
                             int ord, cudaStream_t stream, bool usePdl, bool hacc) {
  gStream = stream; gPdl = usePdl;
  struct Cache {
    const half* kv = nullptr;
    size_t q1 = 0;
    int ns = 0;
    CUtensorMap mk{};
  };
  static thread_local Cache cache{};
  if (cache.kv != kvAtomAll || cache.q1 != q1 || cache.ns != ns) {
    const int W2 = 2 * heads * 32;
    cuuint64_t dims[3] = { (cuuint64_t)W2, (cuuint64_t)q1, (cuuint64_t)ns };
    cuuint64_t strides[2] = { (cuuint64_t)W2 * 2ull, (cuuint64_t)q1 * (cuuint64_t)W2 * 2ull };
    cuuint32_t box[3] = { 64u, 128u, 1u }, elem[3] = { 1u, 1u, 1u };
    CUresult r = lf_tu::tmaEncoder()(&cache.mk, CU_TENSOR_MAP_DATA_TYPE_FLOAT16, 3, const_cast<half*>(kvAtomAll),
                                     dims, strides, box, elem, CU_TENSOR_MAP_INTERLEAVE_NONE,
                                     CU_TENSOR_MAP_SWIZZLE_128B, CU_TENSOR_MAP_L2_PROMOTION_L2_128B,
                                     CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
    if (r != CUDA_SUCCESS) { fprintf(stderr, "atomatt90: mk encode err %d\n", (int)r); exit(1); }
    cache.kv = kvAtomAll; cache.q1 = q1; cache.ns = ns;
  }
  Params p{};
  p.mk = cache.mk;
  p.qg = qg; p.qBias = qBias; p.kvAtomAll = kvAtomAll;
  p.q2kIdx = q2kIdx; p.q2kMask = q2kMask; p.consecBase = consecBase;
  p.pairLogitsH = pairLogitsH; p.out = out;
  p.q1 = q1; p.subsets = subsets; p.heads = heads;
  p.scale = scale; p.outScale = outScale;
  const int hp = heads >> 1;
  if (hacc) {
    static thread_local bool carved = false;
    if (!carved) {
      cudaFuncSetAttribute(atomAtt2HDenseRsHaccK<0>, cudaFuncAttributePreferredSharedMemoryCarveout, cudaSharedmemCarveoutMaxShared);
      cudaFuncSetAttribute(atomAtt2HDenseRsHaccK<1>, cudaFuncAttributePreferredSharedMemoryCarveout, cudaSharedmemCarveoutMaxShared);
      carved = true;
    }
    if (ord == 0) {
      const dim3 grid((unsigned)hp, (unsigned)ns, (unsigned)subsets);
      if (usePdl) pdlLaunch(atomAtt2HDenseRsHaccK<0>, grid, dim3(128), (size_t)0, p);
      else atomAtt2HDenseRsHaccK<0><<<grid, 128, 0, STREAM>>>(p);
    } else {
      const dim3 grid((unsigned)ns, (unsigned)subsets, (unsigned)hp);
      if (usePdl) pdlLaunch(atomAtt2HDenseRsHaccK<1>, grid, dim3(128), (size_t)0, p);
      else atomAtt2HDenseRsHaccK<1><<<grid, 128, 0, STREAM>>>(p);
    }
    return;
  }
  if (ord == 0) {
    const dim3 grid((unsigned)hp, (unsigned)ns, (unsigned)subsets);
    if (usePdl) pdlLaunch(atomAtt2HDenseRsK<0>, grid, dim3(128), (size_t)0, p);
    else atomAtt2HDenseRsK<0><<<grid, 128, 0, STREAM>>>(p);
  } else {
    const dim3 grid((unsigned)ns, (unsigned)subsets, (unsigned)hp);
    if (usePdl) pdlLaunch(atomAtt2HDenseRsK<1>, grid, dim3(128), (size_t)0, p);
    else atomAtt2HDenseRsK<1><<<grid, 128, 0, STREAM>>>(p);
  }
}

void tu_launchAtomWin6(const half* qg, const float* qBias, const half* kvAtomAll, size_t q1, const half* pairLogitsH, half* out,
                       int subsets, int ns, float scale, float outScale, const Windows& w, unsigned* ovf, cudaStream_t stream, bool usePdl) {
  gStream = stream; gPdl = usePdl;
  constexpr int SMEM = 32768 + 64;
  static thread_local bool attr = false;
  if (!attr) {
    CK(cudaFuncSetAttribute(atomAttWin6K, cudaFuncAttributeMaxDynamicSharedMemorySize, SMEM));
    CK(cudaFuncSetAttribute(atomAttWin6K, cudaFuncAttributePreferredSharedMemoryCarveout, cudaSharedmemCarveoutMaxShared));
    attr = true;
  }
  WinParams p{};
  cuuint64_t dims[3] = { 256u, (cuuint64_t)w.rows, (cuuint64_t)ns }, strides[2] = { 512u, (cuuint64_t)q1 * 512u };
  cuuint32_t box[3] = { 64u, 128u, 1u }, elem[3] = { 1u, 1u, 1u };
  const CUresult r = lf_tu::tmaEncoder()(&p.mKv, CU_TENSOR_MAP_DATA_TYPE_FLOAT16, 3, const_cast<half*>(kvAtomAll), dims, strides, box, elem,
                                         CU_TENSOR_MAP_INTERLEAVE_NONE, CU_TENSOR_MAP_SWIZZLE_128B, CU_TENSOR_MAP_L2_PROMOTION_L2_128B,
                                         CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
  if (r != CUDA_SUCCESS) { fprintf(stderr, "atomatt90: key and value map encode err %d\n", (int)r); exit(1); }
  p.qg = qg; p.qBias = qBias; p.plH = pairLogitsH; p.out = out; p.ovf = ovf;
  p.subsets = subsets; p.kBase = w.kBase; p.kLo = w.kLo; p.kHi = w.kHi; p.scale = scale; p.outScale = outScale;
  const dim3 grid(2u, (unsigned)ns, (unsigned)subsets);
  if (usePdl) pdlLaunch(atomAttWin6K, grid, dim3(128), (size_t)SMEM, p);
  else atomAttWin6K<<<grid, 128, SMEM, STREAM>>>(p);
}

}  // namespace atomatt90
#if LF_ATOM_ZQK90
namespace atomatt90 {
namespace zqk {

namespace {
struct TuCaptureRelaxed {
  cudaStreamCaptureMode mode = cudaStreamCaptureModeRelaxed;
  bool on = false;
  explicit TuCaptureRelaxed(cudaStream_t stream) {
    cudaStreamCaptureStatus st = cudaStreamCaptureStatusNone;
    if (cudaStreamIsCapturing(stream, &st) == cudaSuccess && st != cudaStreamCaptureStatusNone) {
      on = (cudaThreadExchangeStreamCaptureMode(&mode) == cudaSuccess);
    }
  }
  ~TuCaptureRelaxed() { if (on) (void)cudaThreadExchangeStreamCaptureMode(&mode); }
};
}  // namespace

void tu_launchAtomBuildMeta(const float* pl, const float* qMask, const float* kMask,
                            uint8_t* qMaskOut, half* pStaticOut, int subsets,
                            bool keyMasked, float deltaB, cudaStream_t stream) {
  const dim3 grid(2u, (unsigned)subsets);
  buildAtomZqkMetaK<<<grid, 128, 0, stream>>>(
      pl, qMask, kMask, qMaskOut, reinterpret_cast<uint2*>(pStaticOut), subsets, keyMasked, deltaB);
}

void tu_launchAtomWin6Zqk(const half* qg, const float* qBias, const half* kvAtomAll, size_t q1,
                          const half* plOrPStatic, const uint8_t* atomQMask, half* out,
                          int subsets, int ns, float scale, float outScale,
                          int kBase, int kLo, int kHi, int wRows, unsigned* ovf,
                          cudaStream_t stream, bool usePdl, bool useZqk) {
  gStream = stream; gPdl = usePdl;
  static LF_TLS bool attr = false;
  if (!attr) {
    TuCaptureRelaxed relax(stream);
    CK(cudaFuncSetAttribute(atomAttWin6ZeroQkQS90K, cudaFuncAttributeMaxDynamicSharedMemorySize, ATOM_ZQK_SMEM));
    CK(cudaFuncSetAttribute(atomAttWin6ZeroQkQS90K, cudaFuncAttributePreferredSharedMemoryCarveout, cudaSharedmemCarveoutMaxShared));
    CK(cudaFuncSetAttribute(atomAttWin6LateQS90K,   cudaFuncAttributeMaxDynamicSharedMemorySize, ATOM_LATEQS_SMEM));
    CK(cudaFuncSetAttribute(atomAttWin6LateQS90K,   cudaFuncAttributePreferredSharedMemoryCarveout, cudaSharedmemCarveoutMaxShared));
    attr = true;
  }
  ZqkParams p{};
  cuuint64_t dims[3] = { 256u, (cuuint64_t)wRows, (cuuint64_t)ns };
  cuuint64_t strides[2] = { 512u, (cuuint64_t)q1 * 512u };
  cuuint32_t box[3] = { 64u, 32u, 1u }, elem[3] = { 1u, 1u, 1u };
  const CUresult r = lf_tu::tmaEncoder()(&p.mKvQ, CU_TENSOR_MAP_DATA_TYPE_FLOAT16, 3, const_cast<half*>(kvAtomAll),
                                         dims, strides, box, elem, CU_TENSOR_MAP_INTERLEAVE_NONE,
                                         CU_TENSOR_MAP_SWIZZLE_128B, CU_TENSOR_MAP_L2_PROMOTION_L2_128B,
                                         CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
  if (r != CUDA_SUCCESS) { fprintf(stderr, "atomatt90: quarter map encode err %d\n", (int)r); exit(1); }
  p.qg = qg; p.qBias = qBias; p.plH = plOrPStatic; p.qMask = atomQMask; p.out = out; p.ovf = ovf;
  p.subsets = subsets; p.ns = ns; p.kBase = kBase; p.kLo = kLo; p.kHi = kHi;
  p.scale = scale; p.outScale = outScale;

  if (useZqk) {
    const dim3 grid(2u, (unsigned)subsets);
    if (usePdl) pdlLaunch(atomAttWin6ZeroQkQS90K, grid, dim3(128), (size_t)ATOM_ZQK_SMEM, p);
    else atomAttWin6ZeroQkQS90K<<<grid, 128, ATOM_ZQK_SMEM, STREAM>>>(p);
  } else {
    const dim3 grid(2u, (unsigned)ns, (unsigned)subsets);
    if (usePdl) pdlLaunch(atomAttWin6LateQS90K, grid, dim3(128), (size_t)ATOM_LATEQS_SMEM, p);
    else atomAttWin6LateQS90K<<<grid, 128, ATOM_LATEQS_SMEM, STREAM>>>(p);
  }
}

}  // namespace zqk
}  // namespace atomatt90
#endif  // LF_ATOM_ZQK90
