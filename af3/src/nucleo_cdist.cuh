#pragma once
#include <cuda_runtime.h>
#include <cublas_v2.h>

namespace nucleo {
constexpr int cdistThreshold = 25;

// The release calls cdist(x, x) in float32. Above 25 tokens it multiplies
// [-2*x, |x|^2, 1] by [x, 1, |x|^2]^T. Cancellation can move a pair across
// an open bin boundary, and leave a nonzero diagonal. Keep the reduction order
// for three coordinates and prevent --use_fast_math from fusing the squares.
__device__ float rnaNorm2(float x, float y, float z) {
  return __fadd_rn(__fadd_rn(__fmul_rn(x, x), __fmul_rn(z, z)), __fmul_rn(y, y));
}
__global__ void rnaCdistRowsK(float* a, float* b, const float* xyz, int n) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= n) return;
  const float* p = xyz + 3 * i;
  float norm = rnaNorm2(p[0], p[1], p[2]);
  for (int k = 0; k < 3; ++k) { a[5 * i + k] = -2.f * p[k]; b[5 * i + k] = p[k]; }
  a[5 * i + 3] = norm; a[5 * i + 4] = 1.f; b[5 * i + 3] = 1.f; b[5 * i + 4] = norm;
}
__global__ void rnaCdistBinsK(float* dist, float* bin, const float* xyz, const float* mask, int n, int bins) {
  size_t ij = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (ij >= (size_t)n * n) return;
  int i = (int)(ij / n), j = (int)(ij % n);
  float d = 0.f, code = 0.f;
  if (mask[i] > 0 && mask[j] > 0) {
    const float* a = xyz + 3 * i; const float* b = xyz + 3 * j;
    float d2 = n > cdistThreshold ? dist[ij] : rnaNorm2(a[0] - b[0], a[1] - b[1], a[2] - b[2]);
    d = __fsqrt_rn(fmaxf(0.f, d2));
    for (int k = 0; k < bins; ++k) {
      float lower = 3.25f + 1.25f * k;
      if (lower < d && d < lower + 1.25f) { code = (float)(k + 1); break; }
    }
  }
  dist[ij] = d; bin[ij] = code;
}

// One slot. The caller supplies 10*n floats for the two row matrices,
// two n*n outputs and a handle already bound to stream.
inline cublasStatus_t templateGeometry(cublasHandle_t handle, cudaStream_t stream, const float* xyz, const float* mask,
                                       int n, int bins, float* rows, float* dist, float* codes) {
  if (n > cdistThreshold) {
    float* a = rows; float* b = rows + 5 * n;
    rnaCdistRowsK<<<(n + 255) / 256, 256, 0, stream>>>(a, b, xyz, n);
    // Row-major A B^T stored as column-major B A^T.
    const float one = 1.f, zero = 0.f;
    cublasStatus_t rc = cublasSgemm(handle, CUBLAS_OP_T, CUBLAS_OP_N, n, n, 5, &one, b, 5, a, 5, &zero, dist, n);
    if (rc != CUBLAS_STATUS_SUCCESS) return rc;
  }
  rnaCdistBinsK<<<((size_t)n * n + 255) / 256, 256, 0, stream>>>(dist, codes, xyz, mask, n, bins);
  return CUBLAS_STATUS_SUCCESS;
}
}  // namespace nucleo
