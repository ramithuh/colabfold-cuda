#pragma once
// Opt-in SE(3) frame-locked diffusion token-transformer residual caching (default OFF).
// Compile out completely with --define=LF_DIFF_SE3_CACHE=0 for bit-exact stock SASS.
//
// Runtime opt-in (CLI flag takes precedence over env var):
//   --frame-cache[=off|v115|k2|c1k2|dec100]   or   CF_DIFF_FRAME_CACHE=off|v115|k2|c1k2|dec100
//   - off    (default): stock dense diffusion (byte-identical)
//   - v115   (default when --frame-cache is passed with no value):
//            docking-window V-schedule (0..29% k=3, 30..54% k=1, 55..99% k=2; 115/200 token evals)
//   - k2     uniform k=2 token residual caching across all steps (100/200 token evals)
//   - c1k2   early token skip (0..14%) + uniform k=2 (85/200 token evals)
//   - dec100 uniform k=2 paired with 100 atom steps when --steps is unset (50/100 token evals)
#ifndef LF_DIFF_SE3_CACHE
#define LF_DIFF_SE3_CACHE 1
#endif

#if LF_DIFF_SE3_CACHE

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

namespace se3cache {

enum class Mode : int { Off = 0, V115 = 1, K2 = 2, C1K2 = 3, Dec100 = 4 };

inline Mode& modeHeld() { static Mode m = Mode::Off; return m; }
inline Mode mode() { return modeHeld(); }
inline bool configured() { return mode() != Mode::Off; }

inline const char* modeName(Mode m = mode()) {
  switch (m) {
    case Mode::V115:   return "v115";
    case Mode::K2:     return "k2";
    case Mode::C1K2:   return "c1k2";
    case Mode::Dec100: return "dec100";
    default:           return "off";
  }
}

inline bool parseMode(const char* s, Mode& out) {
  if (!s || !*s) return false;
  if (!strcmp(s, "off") || !strcmp(s, "0") || !strcmp(s, "none")) { out = Mode::Off; return true; }
  if (!strcmp(s, "v115") || !strcmp(s, "1") || !strcmp(s, "on"))  { out = Mode::V115; return true; }
  if (!strcmp(s, "k2"))     { out = Mode::K2; return true; }
  if (!strcmp(s, "c1k2"))   { out = Mode::C1K2; return true; }
  if (!strcmp(s, "dec100")) { out = Mode::Dec100; return true; }
  return false;
}

inline bool isFlag(const char* f) {
  return !strcmp(f, "--frame-cache") || !strncmp(f, "--frame-cache=", 14);
}

inline bool parseFlag(const char* f, Mode& out) {
  if (!strcmp(f, "--frame-cache")) { out = Mode::V115; return true; }
  if (!strncmp(f, "--frame-cache=", 14)) return parseMode(f + 14, out);
  return false;
}

// Parse CF_DIFF_FRAME_CACHE and --frame-cache[=...] out of argv (clients forward to server).
inline void parseArgs(int& argc, char** argv, bool f32) {
  Mode m = Mode::Off;
  if (const char* env = std::getenv("CF_DIFF_FRAME_CACHE")) {
    if (*env && !parseMode(env, m)) {
      fprintf(stderr, "CF_DIFF_FRAME_CACHE=%s: expected off|v115|k2|c1k2|dec100\n", env);
      exit(2);
    }
  }
  bool client = false;
  for (int i = 1; i < argc; ++i) client |= !strncmp(argv[i], "--server=", 9);
  int kept = 1;
  for (int i = 1; i < argc; ++i) {
    if (client && isFlag(argv[i])) { argv[kept++] = argv[i]; continue; }
    if (isFlag(argv[i])) {
      if (!parseFlag(argv[i], m)) {
        fprintf(stderr, "%s: expected --frame-cache[=off|v115|k2|c1k2|dec100]\n", argv[i]);
        exit(2);
      }
    } else {
      argv[kept++] = argv[i];
    }
  }
  modeHeld() = m;
  if (f32 && m != Mode::Off) {
    fprintf(stderr, "--frame-cache=%s with --f32: the float32 reference takes no frame caching\n", modeName(m));
    exit(2);
  }
  argc = kept;
  argv[argc] = nullptr;
}

// Validate a served job's --frame-cache flag against the server's mode: 0 not ours, 1 ok, -1 mismatch.
inline int jobFlag(const std::string& f) {
  if (!isFlag(f.c_str())) return 0;
  Mode req = Mode::Off;
  if (!parseFlag(f.c_str(), req)) {
    fprintf(stderr, "%s: expected --frame-cache[=off|v115|k2|c1k2|dec100]\n", f.c_str());
    return -1;
  }
  if (req != mode()) {
    fprintf(stderr, "%s: this server runs --frame-cache=%s - start one with %s for this fold\n",
            f.c_str(), modeName(), f.c_str());
    return -1;
  }
  return 1;
}

// Per-fold runtime state (strictly scoped to one sample() call via FoldGuard).
inline LF_TLS bool ACTIVE = false;
inline LF_TLS int CUR_STEP = 0;
inline LF_TLS int TOTAL_STEPS = 0;

struct FoldGuard {
  bool prevActive; int prevStep; int prevTotal;
  FoldGuard(bool enable, int totalSteps)
      : prevActive(ACTIVE), prevStep(CUR_STEP), prevTotal(TOTAL_STEPS) {
    ACTIVE = enable && configured();
    CUR_STEP = 0;
    TOTAL_STEPS = totalSteps;
  }
  ~FoldGuard() {
    ACTIVE = prevActive;
    CUR_STEP = prevStep;
    TOTAL_STEPS = prevTotal;
  }
};

inline bool active() { return ACTIVE; }

// Action for diffusion step s in [0, totalSteps): 0=SKIP, 1=WRITE, 2=HIT, 3=NORMAL.
inline int action(int step, int totalSteps = TOTAL_STEPS) {
  if (!ACTIVE) return 3;
  const int n = totalSteps > 0 ? totalSteps : 200;
  switch (mode()) {
    case Mode::V115: {
      const int s1 = (n * 30) / 100;   // 60 at 200 steps
      const int s2 = (n * 55) / 100;   // 110 at 200 steps
      if (step < s1) return (step % 3 == 0) ? 1 : 2;
      if (step < s2) return 3;
      return ((step - s2) % 2 == 0) ? 1 : 2;
    }
    case Mode::K2:
    case Mode::Dec100:
      return (step % 2 == 0) ? 1 : 2;
    case Mode::C1K2: {
      const int s0 = (n * 15) / 100;   // 30 at 200 steps
      if (step < s0) return 0;
      return ((step - s0) % 2 == 0) ? 1 : 2;
    }
    default:
      return 3;
  }
}

// Cache-hit steps lock the SO(3)/translation frame (identity augmentation) so cached token residuals stay aligned.
inline std::vector<uint8_t> buildFrameLock(int steps) {
  std::vector<uint8_t> lock((size_t)steps, 0);
  if (ACTIVE) {
    for (int s = 0; s < steps; ++s) lock[(size_t)s] = (action(s, steps) == 2) ? 1 : 0;
  }
  return lock;
}

__global__ void fastAddF32K(float* __restrict__ a, const float* __restrict__ d, size_t n4, size_t n) {
  size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n4) {
    float4 x = reinterpret_cast<float4*>(a)[i];
    const float4 y = reinterpret_cast<const float4*>(d)[i];
    x.x += y.x; x.y += y.y; x.z += y.z; x.w += y.w;
    reinterpret_cast<float4*>(a)[i] = x;
  } else if (i == n4) {
    for (size_t j = n4 << 2; j < n; ++j) a[j] += d[j];
  }
}

__global__ void fastSubF32K(const float* __restrict__ out, const float* __restrict__ in, float* __restrict__ delta,
                            size_t n4, size_t n) {
  size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n4) {
    const float4 o = reinterpret_cast<const float4*>(out)[i];
    const float4 x = reinterpret_cast<const float4*>(in)[i];
    reinterpret_cast<float4*>(delta)[i] = make_float4(o.x - x.x, o.y - x.y, o.z - x.z, o.w - x.w);
  } else if (i == n4) {
    for (size_t j = n4 << 2; j < n; ++j) delta[j] = out[j] - in[j];
  }
}

inline void launchFastAddF32(float* a, const float* d, size_t n, cudaStream_t stream) {
  const size_t n4 = n >> 2;
  const size_t work = n4 + ((n & 3) ? 1 : 0);
  if (work) fastAddF32K<<<(unsigned)((work + 255) / 256), 256, 0, stream>>>(a, d, n4, n);
}

inline void launchFastSubF32(const float* out, const float* in, float* delta, size_t n, cudaStream_t stream) {
  const size_t n4 = n >> 2;
  const size_t work = n4 + ((n & 3) ? 1 : 0);
  if (work) fastSubF32K<<<(unsigned)((work + 255) / 256), 256, 0, stream>>>(out, in, delta, n4, n);
}

} // namespace se3cache

#endif // LF_DIFF_SE3_CACHE
