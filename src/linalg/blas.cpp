#include "eml/linalg/blas.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <type_traits>

#include "eml/backend/backend.hpp"
#include "eml/core/parallel.hpp"
#include "eml/core/simd.hpp"

#if defined(__x86_64__) || defined(__i386__)
#include <immintrin.h>
#endif

namespace eml {
namespace linalg {
namespace {

// Cache blocking sizes (tuned for a 256KB-2MB L2 and shared L3).
constexpr Index kMc = 96;
constexpr Index kKc = 256;
constexpr Index kNc = 1024;

// Register tile of the AVX2 microkernel.
constexpr Index kMr = 6;
constexpr Index kNr = 8;

Index round_up(Index value, Index multiple) { return (value + multiple - 1) / multiple * multiple; }

void pack_a(const Mat& A, Index ic, Index mc, Index pc, Index kc, Index lda, Real alpha,
            Real* ap) {
  // ap[p * lda + i] = alpha * A(ic + i, pc + p), zero padded to a multiple of
  // kMr. Rows are traversed in the outer loop so A is read sequentially
  // (column-major reads of a row-major matrix would miss the cache on every
  // element); the strided writes land in a small L1-resident panel.
  for (Index i = 0; i < mc; ++i) {
    const Real* src = A.data() + (ic + i) * A.cols() + pc;
    for (Index p = 0; p < kc; ++p) ap[p * lda + i] = alpha * src[p];
  }
  for (Index p = 0; p < kc; ++p)
    for (Index i = mc; i < lda; ++i) ap[p * lda + i] = 0;
}

void pack_b(const Mat& B, Index jc, Index nc, Index pc, Index kc, Index ldb, Real* bp) {
  for (Index p = 0; p < kc; ++p) {
    Real* dst = bp + p * ldb;
    const Real* src = B.data() + (pc + p) * B.cols() + jc;
    std::copy_n(src, static_cast<Size>(nc), dst);
    for (Index j = nc; j < ldb; ++j) dst[j] = 0;
  }
}

// Scalar fallback for the edge tiles (rows <= kMr, cols <= kNr).
void edge_kernel(Index k, const Real* a, Index lda, const Real* b, Index ldb, Real* c, Index ldc,
                 Index rows, Index cols) {
  for (Index i = 0; i < rows; ++i) {
    for (Index j = 0; j < cols; ++j) {
      Real acc = 0;
      for (Index p = 0; p < k; ++p) acc += a[p * lda + i] * b[p * ldb + j];
      c[i * ldc + j] += acc;
    }
  }
}

#if defined(__x86_64__) || defined(__i386__)

// 6 x 8 microkernel for double. Target attributes keep the AVX2 code in the
// binary even when compiling for a baseline CPU; it is selected at runtime.
// Panels are zero padded, so partial tiles can run the full kernel and mask
// the stores.
__attribute__((target("avx2,fma"))) void micro_kernel_d(Index k, const double* a, Index lda,
                                                       const double* b, Index ldb, double* c,
                                                       Index ldc, Index rows, Index cols) {
  __m256d c00 = _mm256_setzero_pd(), c01 = _mm256_setzero_pd();
  __m256d c10 = _mm256_setzero_pd(), c11 = _mm256_setzero_pd();
  __m256d c20 = _mm256_setzero_pd(), c21 = _mm256_setzero_pd();
  __m256d c30 = _mm256_setzero_pd(), c31 = _mm256_setzero_pd();
  __m256d c40 = _mm256_setzero_pd(), c41 = _mm256_setzero_pd();
  __m256d c50 = _mm256_setzero_pd(), c51 = _mm256_setzero_pd();

  for (Index p = 0; p < k; ++p) {
    const __m256d b0 = _mm256_loadu_pd(b + p * ldb);
    const __m256d b1 = _mm256_loadu_pd(b + p * ldb + 4);
    __m256d av;
    av = _mm256_broadcast_sd(a + p * lda + 0);
    c00 = _mm256_fmadd_pd(av, b0, c00);
    c01 = _mm256_fmadd_pd(av, b1, c01);
    av = _mm256_broadcast_sd(a + p * lda + 1);
    c10 = _mm256_fmadd_pd(av, b0, c10);
    c11 = _mm256_fmadd_pd(av, b1, c11);
    av = _mm256_broadcast_sd(a + p * lda + 2);
    c20 = _mm256_fmadd_pd(av, b0, c20);
    c21 = _mm256_fmadd_pd(av, b1, c21);
    av = _mm256_broadcast_sd(a + p * lda + 3);
    c30 = _mm256_fmadd_pd(av, b0, c30);
    c31 = _mm256_fmadd_pd(av, b1, c31);
    av = _mm256_broadcast_sd(a + p * lda + 4);
    c40 = _mm256_fmadd_pd(av, b0, c40);
    c41 = _mm256_fmadd_pd(av, b1, c41);
    av = _mm256_broadcast_sd(a + p * lda + 5);
    c50 = _mm256_fmadd_pd(av, b0, c50);
    c51 = _mm256_fmadd_pd(av, b1, c51);
  }

  _mm256_storeu_pd(c + 0 * ldc, _mm256_add_pd(c00, _mm256_loadu_pd(c + 0 * ldc)));
  _mm256_storeu_pd(c + 0 * ldc + 4, _mm256_add_pd(c01, _mm256_loadu_pd(c + 0 * ldc + 4)));
  _mm256_storeu_pd(c + 1 * ldc, _mm256_add_pd(c10, _mm256_loadu_pd(c + 1 * ldc)));
  _mm256_storeu_pd(c + 1 * ldc + 4, _mm256_add_pd(c11, _mm256_loadu_pd(c + 1 * ldc + 4)));
  _mm256_storeu_pd(c + 2 * ldc, _mm256_add_pd(c20, _mm256_loadu_pd(c + 2 * ldc)));
  _mm256_storeu_pd(c + 2 * ldc + 4, _mm256_add_pd(c21, _mm256_loadu_pd(c + 2 * ldc + 4)));
  _mm256_storeu_pd(c + 3 * ldc, _mm256_add_pd(c30, _mm256_loadu_pd(c + 3 * ldc)));
  _mm256_storeu_pd(c + 3 * ldc + 4, _mm256_add_pd(c31, _mm256_loadu_pd(c + 3 * ldc + 4)));
  _mm256_storeu_pd(c + 4 * ldc, _mm256_add_pd(c40, _mm256_loadu_pd(c + 4 * ldc)));
  _mm256_storeu_pd(c + 4 * ldc + 4, _mm256_add_pd(c41, _mm256_loadu_pd(c + 4 * ldc + 4)));
  _mm256_storeu_pd(c + 5 * ldc, _mm256_add_pd(c50, _mm256_loadu_pd(c + 5 * ldc)));
  _mm256_storeu_pd(c + 5 * ldc + 4, _mm256_add_pd(c51, _mm256_loadu_pd(c + 5 * ldc + 4)));
}

// Masked-store variant used for partial tiles (rows < 6 or cols < 8).
__attribute__((target("avx2,fma"))) void micro_kernel_d_masked(
    Index k, const double* a, Index lda, const double* b, Index ldb, double* c, Index ldc,
    Index rows, Index cols) {
  __m256d acc[6][2];
  for (auto& row : acc) {
    row[0] = _mm256_setzero_pd();
    row[1] = _mm256_setzero_pd();
  }
  for (Index p = 0; p < k; ++p) {
    const __m256d b0 = _mm256_loadu_pd(b + p * ldb);
    const __m256d b1 = _mm256_loadu_pd(b + p * ldb + 4);
    for (int i = 0; i < 6; ++i) {
      const __m256d av = _mm256_broadcast_sd(a + p * lda + i);
      acc[i][0] = _mm256_fmadd_pd(av, b0, acc[i][0]);
      acc[i][1] = _mm256_fmadd_pd(av, b1, acc[i][1]);
    }
  }
  alignas(32) double tmp[8];
  for (Index i = 0; i < rows; ++i) {
    _mm256_store_pd(tmp, acc[i][0]);
    _mm256_store_pd(tmp + 4, acc[i][1]);
    for (Index j = 0; j < cols; ++j) c[i * ldc + j] += tmp[j];
  }
}

// 6 x 8 microkernel for float.
[[maybe_unused]] __attribute__((target("avx2,fma"))) void micro_kernel_f(
    Index k, const float* a, Index lda, const float* b, Index ldb, float* c, Index ldc,
    Index rows, Index cols) {
  __m256 acc[6];
  for (auto& value : acc) value = _mm256_setzero_ps();
  for (Index p = 0; p < k; ++p) {
    const __m256 bv = _mm256_loadu_ps(b + p * ldb);
    for (int i = 0; i < 6; ++i)
      acc[i] = _mm256_fmadd_ps(_mm256_broadcast_ss(a + p * lda + i), bv, acc[i]);
  }
  if (rows == kMr && cols == kNr) {
    for (int i = 0; i < 6; ++i)
      _mm256_storeu_ps(c + i * ldc, _mm256_add_ps(acc[i], _mm256_loadu_ps(c + i * ldc)));
  } else {
    alignas(32) float tmp[8];
    for (Index i = 0; i < rows; ++i) {
      _mm256_store_ps(tmp, acc[i]);
      for (Index j = 0; j < cols; ++j) c[i * ldc + j] += tmp[j];
    }
  }
}

#endif

template <class T>
void micro_kernel_full(Index k, const T* a, Index lda, const T* b, Index ldb, T* c, Index ldc,
                       Index rows, Index cols) {
#if defined(__x86_64__) || defined(__i386__)
  static const bool use_avx2 = cpu::has_avx2() && cpu::has_fma();
  if (use_avx2) {
    if constexpr (std::is_same_v<T, double>) {
      if (rows == kMr && cols == kNr)
        micro_kernel_d(k, a, lda, b, ldb, c, ldc, rows, cols);
      else
        micro_kernel_d_masked(k, a, lda, b, ldb, c, ldc, rows, cols);
    } else {
      micro_kernel_f(k, a, lda, b, ldb, c, ldc, rows, cols);
    }
    return;
  }
#endif
  edge_kernel(k, a, lda, b, ldb, c, ldc, rows, cols);
}

void gemm_nt_packed(const Mat& A, const Mat& B, Mat& C, Real alpha, Real beta) {
  const Index M = A.rows();
  const Index K = A.cols();
  const Index N = B.cols();
  if (M == 0 || N == 0) return;

  if (K == 0 || alpha == 0) {
    if (beta == 0)
      C.fill(0);
    else
      for (Index i = 0; i < C.size(); ++i) C[i] *= beta;
    return;
  }

  if (beta == 0)
    C.fill(0);
  else if (beta != 1)
    for (Index i = 0; i < C.size(); ++i) C[i] *= beta;

  const Index lda_pad = round_up(kMc, kMr);
  const Index ldb_pad = round_up(kNc, kNr);
  std::vector<Real> bp(static_cast<Size>((kKc + 1) * ldb_pad));

  for (Index jc = 0; jc < N; jc += kNc) {
    const Index nc = std::min(kNc, N - jc);
    const Index ldb = round_up(nc, kNr);
    for (Index pc = 0; pc < K; pc += kKc) {
      const Index kc = std::min(kKc, K - pc);
      pack_b(B, jc, nc, pc, kc, ldb, bp.data());

      const Index n_ic = (M + kMc - 1) / kMc;
      auto process_ic = [&](Index ib_begin, Index ib_end) {
        std::vector<Real> ap(static_cast<Size>(kKc * lda_pad));
        for (Index ib = ib_begin; ib < ib_end; ++ib) {
          const Index ic = ib * kMc;
          const Index mc = std::min(kMc, M - ic);
          const Index lda = round_up(mc, kMr);
          pack_a(A, ic, mc, pc, kc, lda, alpha, ap.data());
          for (Index jr = 0; jr < nc; jr += kNr) {
            const Index cols = std::min(kNr, nc - jr);
            for (Index ir = 0; ir < mc; ir += kMr) {
              const Index rows = std::min(kMr, mc - ir);
              Real* c = C.data() + (ic + ir) * N + (jc + jr);
              micro_kernel_full(kc, ap.data() + ir, lda, bp.data() + jr, ldb, c, N, rows, cols);
            }
          }
        }
      };
      // Parallelizing tiny products costs more (thread wake-up) than it saves.
      if (M * N * K >= (1 << 21))
        parallel_for(n_ic, process_ic, static_cast<int>(std::min<Index>(n_ic, num_threads())));
      else
        process_ic(0, n_ic);
    }
  }
}

// Portable blocked fallback (well vectorized by the compiler).
void gemm_nt_blocked(const Mat& A, const Mat& B, Mat& C, Real alpha, Real beta) {
  const Index M = A.rows();
  const Index K = A.cols();
  const Index N = B.cols();

  if (M == 0 || N == 0) return;
  if (K == 0) {
    if (beta == 0)
      C.fill(0);
    else
      for (Index i = 0; i < M; ++i)
        for (Index j = 0; j < N; ++j) C(i, j) *= beta;
    return;
  }

  const Index m_blocks = (M + kMc - 1) / kMc;
  const Index n_blocks = (N + kNc - 1) / kNc;

  auto compute_tile = [&](Index ib, Index jb) {
    const Index i0 = ib * kMc, i1 = std::min(i0 + kMc, M);
    const Index j0 = jb * kNc, j1 = std::min(j0 + kNc, N);

    if (beta == 0) {
      for (Index i = i0; i < i1; ++i)
        std::fill(C.row(i).begin() + j0, C.row(i).begin() + j1, Real(0));
    } else if (beta != 1) {
      for (Index i = i0; i < i1; ++i)
        for (Index j = j0; j < j1; ++j) C(i, j) *= beta;
    }

    for (Index kb = 0; kb < K; kb += kKc) {
      const Index k1 = std::min(kb + kKc, K);
      for (Index i = i0; i < i1; ++i) {
        const Real* arow = A.data() + i * K;
        for (Index k = kb; k < k1; ++k) {
          const Real a = arow[k];
          if (a != 0) simd::axpy(a * alpha, B.data() + k * N + j0, C.data() + i * N + j0,
                                static_cast<Size>(j1 - j0));
        }
      }
    }
  };

  if (m_blocks * n_blocks <= 1 / 4 * num_threads() || M * N * K < (1 << 20)) {
    for (Index ib = 0; ib < m_blocks; ++ib)
      for (Index jb = 0; jb < n_blocks; ++jb) compute_tile(ib, jb);
    return;
  }

  const Index tiles = m_blocks * n_blocks;
  parallel_for(tiles, [&](Index begin, Index end) {
    for (Index t = begin; t < end; ++t) compute_tile(t / n_blocks, t % n_blocks);
  });
}

void gemm_nt(const Mat& A, const Mat& B, Mat& C, Real alpha, Real beta) {
#if defined(__x86_64__) || defined(__i386__)
  // The packed microkernel wins for GEMM-shaped problems with enough rows to
  // fill 6-row microtiles; tall-skinny products are faster with the blocked
  // axpy kernel (which also vectorizes over columns).
  if (cpu::has_avx2() && cpu::has_fma() && A.rows() >= 2 * kMr && B.cols() >= kNr) {
    gemm_nt_packed(A, B, C, alpha, beta);
    return;
  }
#endif
  gemm_nt_blocked(A, B, C, alpha, beta);
}

}  // namespace

namespace detail {

void gemm_cpu(bool trans_a, bool trans_b, Real alpha, const Mat& A, const Mat& B, Real beta,
              Mat& C) {
  const Index M = trans_a ? A.cols() : A.rows();
  const Index Ka = trans_a ? A.rows() : A.cols();
  const Index Kb = trans_b ? B.cols() : B.rows();
  const Index N = trans_b ? B.rows() : B.cols();
  if (Ka != Kb) throw ShapeError("gemm: inner dimensions mismatch");
  if (C.rows() != M || C.cols() != N) throw ShapeError("gemm: C has wrong shape");

  if (!trans_a && !trans_b) {
    gemm_nt(A, B, C, alpha, beta);
    return;
  }

  const Index K = Ka;
  // Generic path: block over k so the (possibly strided) accesses stay cached.
  if (beta == 0)
    C.fill(0);
  else if (beta != 1)
    for (Index i = 0; i < M; ++i)
      for (Index j = 0; j < N; ++j) C(i, j) *= beta;

  auto a_at = [&](Index i, Index k) -> Real { return trans_a ? A(k, i) : A(i, k); };
  auto b_at = [&](Index k, Index j) -> Real { return trans_b ? B(j, k) : B(k, j); };

  constexpr Index block = 128;
  for (Index i0 = 0; i0 < M; i0 += block) {
    const Index i1 = std::min(i0 + block, M);
    for (Index j0 = 0; j0 < N; j0 += block) {
      const Index j1 = std::min(j0 + block, N);
      for (Index k0 = 0; k0 < K; k0 += block) {
        const Index k1 = std::min(k0 + block, K);
        for (Index i = i0; i < i1; ++i) {
          for (Index k = k0; k < k1; ++k) {
            const Real a = alpha * a_at(i, k);
            if (a == 0) continue;
            Real* crow = C.data() + i * N;
            for (Index j = j0; j < j1; ++j) crow[j] += a * b_at(k, j);
          }
        }
      }
    }
  }
}

void gemv_cpu(const Mat& A, const Vec& x, Vec& y, Real alpha, Real beta) {
  if (A.cols() != static_cast<Index>(x.size())) throw ShapeError("gemv: shape mismatch");
  if (y.size() != static_cast<Size>(A.rows())) {
    if (beta != 0) throw ShapeError("gemv: y size mismatch");
    y.assign(static_cast<Size>(A.rows()), 0);
  }
  const Index M = A.rows();
  const Index K = A.cols();
  for (Index i = 0; i < M; ++i) {
    const Real d = simd::dot(A.data() + i * K, x.data(), static_cast<Size>(K));
    y[static_cast<Size>(i)] = alpha * d + beta * y[static_cast<Size>(i)];
  }
}

void gemv_transpose_cpu(const Mat& A, const Vec& x, Vec& y, Real alpha, Real beta) {
  if (A.rows() != static_cast<Index>(x.size())) throw ShapeError("gemv_transpose: shape mismatch");
  if (y.size() != static_cast<Size>(A.cols())) {
    if (beta != 0) throw ShapeError("gemv_transpose: y size mismatch");
    y.assign(static_cast<Size>(A.cols()), 0);
  }
  const Index M = A.rows();
  const Index N = A.cols();
  if (beta == 0)
    std::fill(y.begin(), y.end(), Real(0));
  else if (beta != 1)
    for (auto& v : y) v *= beta;
  for (Index i = 0; i < M; ++i)
    simd::axpy(alpha * x[static_cast<Size>(i)], A.data() + i * N, y.data(), static_cast<Size>(N));
}

}  // namespace detail

void gemm(const Mat& A, const Mat& B, Mat& C) {
  if (A.cols() != B.rows()) throw ShapeError("gemm: A.cols() != B.rows()");
  C = Mat(A.rows(), B.cols());
  active_backend().gemm(false, false, 1.0, A, B, 0.0, C);
}

void gemm(bool trans_a, bool trans_b, Real alpha, const Mat& A, const Mat& B, Real beta, Mat& C) {
  const Index M = trans_a ? A.cols() : A.rows();
  const Index Ka = trans_a ? A.rows() : A.cols();
  const Index Kb = trans_b ? B.cols() : B.rows();
  const Index N = trans_b ? B.rows() : B.cols();
  if (Ka != Kb) throw ShapeError("gemm: inner dimensions mismatch");
  if (C.rows() != M || C.cols() != N) throw ShapeError("gemm: C has wrong shape");
  active_backend().gemm(trans_a, trans_b, alpha, A, B, beta, C);
}

Vec gemv(const Mat& A, const Vec& x) {
  if (A.cols() != static_cast<Index>(x.size())) throw ShapeError("gemv: shape mismatch");
  Vec y(static_cast<Size>(A.rows()));
  active_backend().gemv(A, x, y, 1.0, 0.0);
  return y;
}

void gemv(const Mat& A, const Vec& x, Vec& y, Real alpha, Real beta) {
  if (A.cols() != static_cast<Index>(x.size())) throw ShapeError("gemv: shape mismatch");
  if (y.size() != static_cast<Size>(A.rows())) {
    if (beta != 0) throw ShapeError("gemv: y size mismatch");
    y.assign(static_cast<Size>(A.rows()), 0);
  }
  active_backend().gemv(A, x, y, alpha, beta);
}

void gemv_transpose(const Mat& A, const Vec& x, Vec& y, Real alpha, Real beta) {
  if (A.rows() != static_cast<Index>(x.size())) throw ShapeError("gemv_transpose: shape mismatch");
  if (y.size() != static_cast<Size>(A.cols())) {
    if (beta != 0) throw ShapeError("gemv_transpose: y size mismatch");
    y.assign(static_cast<Size>(A.cols()), 0);
  }
  active_backend().gemv_transpose(A, x, y, alpha, beta);
}

Real dot(const Vec& a, const Vec& b) {
  if (a.size() != b.size()) throw ShapeError("dot: size mismatch");
  return active_backend().dot(a.data(), b.data(), a.size());
}

void axpy(Real alpha, const Vec& x, Vec& y) {
  if (x.size() != y.size()) throw ShapeError("axpy: size mismatch");
  active_backend().axpy(alpha, x.data(), y.data(), x.size());
}

void scale(Real alpha, Vec& x) { simd::scale(alpha, x.data(), x.size()); }

Real norm(const Vec& v) { return std::sqrt(active_backend().dot(v.data(), v.data(), v.size())); }

Real norm1(const Vec& v) {
  Real s = 0;
  for (Real x : v) s += std::abs(x);
  return s;
}

Real norm_inf(const Vec& v) {
  Real s = 0;
  for (Real x : v) s = std::max(s, std::abs(x));
  return s;
}

Mat outer(const Vec& a, const Vec& b) {
  Mat out(static_cast<Index>(a.size()), static_cast<Index>(b.size()));
  for (Index i = 0; i < out.rows(); ++i)
    for (Index j = 0; j < out.cols(); ++j) out(i, j) = a[static_cast<Size>(i)] * b[static_cast<Size>(j)];
  return out;
}

Vec add(const Vec& a, const Vec& b) {
  Vec out = a;
  for (Size i = 0; i < out.size(); ++i) out[i] += b[i];
  return out;
}

Vec sub(const Vec& a, const Vec& b) {
  Vec out = a;
  for (Size i = 0; i < out.size(); ++i) out[i] -= b[i];
  return out;
}

Vec mul(const Vec& a, const Vec& b) {
  Vec out = a;
  for (Size i = 0; i < out.size(); ++i) out[i] *= b[i];
  return out;
}

Real sum(const Vec& a) { return active_backend().sum(a.data(), a.size()); }

Real mean(const Vec& a) {
  return a.empty() ? 0 : sum(a) / static_cast<Real>(a.size());
}

}  // namespace linalg
}  // namespace eml
