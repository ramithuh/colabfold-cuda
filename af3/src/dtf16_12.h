// dtf16_12.h - Blackwell (sm_120a / sm_121a) exact FP16-input / FP32-accum TMA GEMM suite
// for diffusion token transformer projections (Q+K, QKVg, Out, W1, Down).
// Standalone translation unit (dtf16_12_tu.cu): -DLF_DT_F16_SM12=0 compiles out completely
// with zero SASS diff vs stock.
#pragma once
#ifndef LF_DT_F16_SM12
#define LF_DT_F16_SM12 1
#endif
#ifndef LF_DT_F16_WAVE12
#define LF_DT_F16_WAVE12 1   // 1: recalibrated ST=2 vs ST=3 sm_120a waveCost weights; 0: stock weights
#endif
#ifndef LF_DT_F16_FORK_SM12
#define LF_DT_F16_FORK_SM12 0 // 1: 2-CTA/SM CONCURRENT_FORK co-residency + 160x128 ST=2 tile + <150-SM (GB10) 0-ULP unlock
#endif
#if LF_DT_F16_SM12
#include <cuda_fp16.h>
#include <cuda_runtime.h>

namespace dtf16_12 {

// Returns true iff native sm_120a/sm_121a device code is present, TMA encoding is available
// (zero -lcuda link dependency), and dynamic SMEM attributes succeed for all tiles.
// Call once outside CUDA graph capture.
bool ready();

// One-time transpose of a column slice [0..K) x [colOff..colOff+N) from row-major W [K, ldw]
// into contiguous K-major Wt [N, K] for TMA loading.
void packWeightSlice(const half* wInOut, half* wtOut, int K, int N, int ldw, int colOff, cudaStream_t stream);

// Exact FP16-input / FP32-accum GEMM: Y[0..M, 0..N) = alpha * X[M, K] @ Wt[N, K]^T
// with row stride ldy on Y. Bit-exact to cublasGemmEx(CUBLAS_COMPUTE_32F).
#if LF_DT_F16_FORK_SM12
bool launchGemm(const half* X, const half* Wt, half* Y, int M, int N, int K, int ldy, float alpha, cudaStream_t stream,
                bool concurrentFork = false);
#else
bool launchGemm(const half* X, const half* Wt, half* Y, int M, int N, int K, int ldy, float alpha, cudaStream_t stream);
#endif

}  // namespace dtf16_12
#endif
