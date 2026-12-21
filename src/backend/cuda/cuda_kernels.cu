// CUDA kernels for the Easy Mlearning CUDA backend.
//
// Compiled by nvcc only when EML_ENABLE_CUDA is ON. The host-side backend
// (src/backend/cuda/cuda_backend.cpp) manages devices and device memory and
// calls the launchers declared in cuda_detail.hpp.
#include <cuda_runtime.h>

#include <cstdint>

#include "eml/backend/cuda/cuda_detail.hpp"

namespace {

constexpr int kBlock = 256;
constexpr int kTile = 16;
constexpr int kMaxGrid = 4096;

__device__ __forceinline__ double warp_reduce_sum(double v) {
  for (int offset = 16; offset > 0; offset >>= 1) v += __shfl_down_sync(0xffffffffu, v, offset);
  return v;
}

// Block-wide sum; only valid in thread 0 after the call.
__device__ __forceinline__ double block_reduce_sum(double v, double* shared) {
  v = warp_reduce_sum(v);
  const int lane = threadIdx.x & 31;
  const int warp = threadIdx.x >> 5;
  if (lane == 0) shared[warp] = v;
  __syncthreads();
  const int n_warps = (blockDim.x + 31) / 32;
  double total = (threadIdx.x < n_warps) ? shared[threadIdx.x] : 0.0;
  if (warp == 0) total = warp_reduce_sum(total);
  return total;
}

// ---------------------------------------------------------------------------
// GEMM: C = alpha * op(A) * op(B) + beta * C  (all row-major)
// ---------------------------------------------------------------------------
__global__ void gemm_kernel(int trans_a, int trans_b, double alpha, const double* __restrict__ A,
                           int lda, const double* __restrict__ B, int ldb, double beta,
                           double* __restrict__ C, int M, int N, int K) {
  __shared__ double As[kTile][kTile];
  __shared__ double Bs[kTile][kTile];

  const int row = blockIdx.y * kTile + threadIdx.y;
  const int col = blockIdx.x * kTile + threadIdx.x;
  double acc = 0.0;

  for (int k0 = 0; k0 < K; k0 += kTile) {
    const int ak = k0 + threadIdx.x;
    As[threadIdx.y][threadIdx.x] =
        (row < M && ak < K)
            ? (trans_a ? A[static_cast<long long>(ak) * lda + row]
                       : A[static_cast<long long>(row) * lda + ak])
            : 0.0;
    const int bk = k0 + threadIdx.y;
    Bs[threadIdx.y][threadIdx.x] =
        (bk < K && col < N)
            ? (trans_b ? B[static_cast<long long>(col) * ldb + bk]
                       : B[static_cast<long long>(bk) * ldb + col])
            : 0.0;
    __syncthreads();
#pragma unroll
    for (int kk = 0; kk < kTile; ++kk) acc += As[threadIdx.y][kk] * Bs[kk][threadIdx.x];
    __syncthreads();
  }

  if (row < M && col < N) {
    double* c = C + static_cast<long long>(row) * N + col;
    *c = alpha * acc + (beta == 0.0 ? 0.0 : beta * *c);
  }
}

// ---------------------------------------------------------------------------
// GEMV: y = alpha * A * x + beta * y  (one block per output row)
// ---------------------------------------------------------------------------
__global__ void gemv_kernel(const double* __restrict__ A, int lda, const double* __restrict__ x,
                           double* __restrict__ y, double alpha, double beta, int M, int N) {
  __shared__ double shared[32];
  const int row = blockIdx.x;
  if (row >= M) return;
  const double* arow = A + static_cast<long long>(row) * lda;
  double s = 0.0;
  for (int j = threadIdx.x; j < N; j += blockDim.x) s += arow[j] * x[j];
  s = block_reduce_sum(s, shared);
  if (threadIdx.x == 0) y[row] = alpha * s + beta * y[row];
}

// ---------------------------------------------------------------------------
// GEMV^T: y = alpha * A^T * x + beta * y  (one thread per output column)
// ---------------------------------------------------------------------------
__global__ void gemv_transpose_kernel(const double* __restrict__ A, int lda,
                                     const double* __restrict__ x, double* __restrict__ y,
                                     double alpha, double beta, int M, int N) {
  const int j = blockIdx.x * blockDim.x + threadIdx.x;
  if (j >= N) return;
  double s = 0.0;
  for (int i = 0; i < M; ++i) s += A[static_cast<long long>(i) * lda + j] * x[i];
  y[j] = alpha * s + beta * y[j];
}

// ---------------------------------------------------------------------------
// Reductions
// ---------------------------------------------------------------------------
__global__ void dot_kernel(const double* __restrict__ a, const double* __restrict__ b,
                          double* __restrict__ out, long long n) {
  __shared__ double shared[32];
  double s = 0.0;
  for (long long i = blockIdx.x * blockDim.x + threadIdx.x; i < n;
       i += static_cast<long long>(gridDim.x) * blockDim.x)
    s += a[i] * b[i];
  s = block_reduce_sum(s, shared);
  if (threadIdx.x == 0) atomicAdd(out, s);
}

__global__ void sum_kernel(const double* __restrict__ x, double* __restrict__ out, long long n) {
  __shared__ double shared[32];
  double s = 0.0;
  for (long long i = blockIdx.x * blockDim.x + threadIdx.x; i < n;
       i += static_cast<long long>(gridDim.x) * blockDim.x)
    s += x[i];
  s = block_reduce_sum(s, shared);
  if (threadIdx.x == 0) atomicAdd(out, s);
}

__global__ void axpy_kernel(double alpha, const double* __restrict__ x, double* __restrict__ y,
                           long long n) {
  for (long long i = blockIdx.x * blockDim.x + threadIdx.x; i < n;
       i += static_cast<long long>(gridDim.x) * blockDim.x)
    y[i] += alpha * x[i];
}

// ---------------------------------------------------------------------------
// Pairwise squared euclidean distances
// ---------------------------------------------------------------------------
__global__ void pairwise_kernel(const double* __restrict__ A, const double* __restrict__ B,
                               double* __restrict__ out, long long na, long long nb,
                               long long dims) {
  const long long idx = static_cast<long long>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= na * nb) return;
  const long long i = idx / nb;
  const long long j = idx % nb;
  const double* ai = A + i * dims;
  const double* bj = B + j * dims;
  double s = 0.0;
  for (long long k = 0; k < dims; ++k) {
    const double diff = ai[k] - bj[k];
    s += diff * diff;
  }
  out[idx] = s;
}

int grid_for(long long n) {
  const long long blocks = (n + kBlock - 1) / kBlock;
  return static_cast<int>(blocks < kMaxGrid ? blocks : kMaxGrid);
}

}  // namespace

extern "C" {

int eml_cuda_gemm(int trans_a, int trans_b, double alpha, const double* dA, std::int64_t lda,
                  const double* dB, std::int64_t ldb, double beta, double* dC, std::int64_t M,
                  std::int64_t N, std::int64_t K) {
  if (M <= 0 || N <= 0) return 0;
  const dim3 block(kTile, kTile);
  const dim3 grid(static_cast<unsigned>((N + kTile - 1) / kTile),
                  static_cast<unsigned>((M + kTile - 1) / kTile));
  gemm_kernel<<<grid, block>>>(trans_a, trans_b, alpha, dA, static_cast<int>(lda), dB,
                              static_cast<int>(ldb), beta, dC, static_cast<int>(M),
                              static_cast<int>(N), static_cast<int>(K));
  return static_cast<int>(cudaGetLastError());
}

int eml_cuda_gemv(const double* dA, std::int64_t lda, const double* dx, double* dy, double alpha,
                  double beta, std::int64_t M, std::int64_t N) {
  if (M <= 0) return 0;
  gemv_kernel<<<static_cast<unsigned>(M), kBlock>>>(dA, static_cast<int>(lda), dx, dy, alpha, beta,
                                                   static_cast<int>(M), static_cast<int>(N));
  return static_cast<int>(cudaGetLastError());
}

int eml_cuda_gemv_transpose(const double* dA, std::int64_t lda, const double* dx, double* dy,
                           double alpha, double beta, std::int64_t M, std::int64_t N) {
  if (N <= 0) return 0;
  const int blocks = static_cast<int>((N + kBlock - 1) / kBlock);
  gemv_transpose_kernel<<<blocks, kBlock>>>(dA, static_cast<int>(lda), dx, dy, alpha, beta,
                                           static_cast<int>(M), static_cast<int>(N));
  return static_cast<int>(cudaGetLastError());
}

int eml_cuda_dot(const double* da, const double* db, std::int64_t n, double* dresult) {
  if (n <= 0) return 0;
  dot_kernel<<<grid_for(n), kBlock>>>(da, db, dresult, static_cast<long long>(n));
  return static_cast<int>(cudaGetLastError());
}

int eml_cuda_axpy(double alpha, const double* dx, double* dy, std::int64_t n) {
  if (n <= 0) return 0;
  axpy_kernel<<<grid_for(n), kBlock>>>(alpha, dx, dy, static_cast<long long>(n));
  return static_cast<int>(cudaGetLastError());
}

int eml_cuda_sum(const double* dx, std::int64_t n, double* dresult) {
  if (n <= 0) return 0;
  sum_kernel<<<grid_for(n), kBlock>>>(dx, dresult, static_cast<long long>(n));
  return static_cast<int>(cudaGetLastError());
}

int eml_cuda_pairwise_sq(const double* dA, std::int64_t na, const double* dB, std::int64_t nb,
                        std::int64_t dims, double* dout) {
  if (na <= 0 || nb <= 0) return 0;
  const long long total = static_cast<long long>(na) * static_cast<long long>(nb);
  const long long blocks = (total + kBlock - 1) / kBlock;
  if (blocks > 0x7fffffffLL) return static_cast<int>(cudaErrorInvalidValue);
  pairwise_kernel<<<static_cast<unsigned>(blocks), kBlock>>>(dA, dB, dout,
                                                             static_cast<long long>(na),
                                                             static_cast<long long>(nb),
                                                             static_cast<long long>(dims));
  return static_cast<int>(cudaGetLastError());
}

}  // extern "C"
