#include "eml/core/simd.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <type_traits>

#if defined(__x86_64__) || defined(__i386__)
#include <immintrin.h>
#define EML_X86_INTRINSICS 1
#else
#define EML_X86_INTRINSICS 0
#endif

namespace eml {
namespace simd {
namespace {

// ---------------------------------------------------------------------------
// Portable reference kernels
// ---------------------------------------------------------------------------

template <class R>
R dot_scalar(const R* a, const R* b, Size n) {
  R s0 = 0, s1 = 0, s2 = 0, s3 = 0;
  Size i = 0;
  for (; i + 4 <= n; i += 4) {
    s0 += a[i] * b[i];
    s1 += a[i + 1] * b[i + 1];
    s2 += a[i + 2] * b[i + 2];
    s3 += a[i + 3] * b[i + 3];
  }
  R s = (s0 + s1) + (s2 + s3);
  for (; i < n; ++i) s += a[i] * b[i];
  return s;
}

template <class R>
void axpy_scalar(R alpha, const R* x, R* y, Size n) {
  for (Size i = 0; i < n; ++i) y[i] += alpha * x[i];
}

template <class R>
R sum_scalar(const R* x, Size n) {
  R s = 0;
  for (Size i = 0; i < n; ++i) s += x[i];
  return s;
}

// ---------------------------------------------------------------------------
// x86 ISA-specific kernels
//
// They carry target attributes, so a single binary built for a baseline CPU
// still contains AVX2/AVX-512 code paths that are selected at runtime. When
// the compiler already targets the ISA (e.g. -march=native) the attributes
// are harmless.
// ---------------------------------------------------------------------------

#if EML_X86_INTRINSICS && (defined(__GNUC__) || defined(__clang__))

template <class R>
__attribute__((target("avx2,fma"))) R dot_avx2(const R* a, const R* b, Size n) {
  if constexpr (std::is_same_v<R, double>) {
    __m256d acc0 = _mm256_setzero_pd();
    __m256d acc1 = _mm256_setzero_pd();
    Size i = 0;
    for (; i + 8 <= n; i += 8) {
      acc0 = _mm256_fmadd_pd(_mm256_loadu_pd(a + i), _mm256_loadu_pd(b + i), acc0);
      acc1 = _mm256_fmadd_pd(_mm256_loadu_pd(a + i + 4), _mm256_loadu_pd(b + i + 4), acc1);
    }
    acc0 = _mm256_add_pd(acc0, acc1);
    for (; i + 4 <= n; i += 4)
      acc0 = _mm256_fmadd_pd(_mm256_loadu_pd(a + i), _mm256_loadu_pd(b + i), acc0);
    __m128d lo = _mm256_castpd256_pd128(acc0);
    __m128d hi = _mm256_extractf128_pd(acc0, 1);
    lo = _mm_add_pd(lo, hi);
    lo = _mm_hadd_pd(lo, lo);
    R s = _mm_cvtsd_f64(lo);
    for (; i < n; ++i) s += a[i] * b[i];
    return s;
  } else {
    __m256 acc0 = _mm256_setzero_ps();
    __m256 acc1 = _mm256_setzero_ps();
    Size i = 0;
    for (; i + 16 <= n; i += 16) {
      acc0 = _mm256_fmadd_ps(_mm256_loadu_ps(a + i), _mm256_loadu_ps(b + i), acc0);
      acc1 = _mm256_fmadd_ps(_mm256_loadu_ps(a + i + 8), _mm256_loadu_ps(b + i + 8), acc1);
    }
    acc0 = _mm256_add_ps(acc0, acc1);
    for (; i + 8 <= n; i += 8)
      acc0 = _mm256_fmadd_ps(_mm256_loadu_ps(a + i), _mm256_loadu_ps(b + i), acc0);
    __m128 lo = _mm256_castps256_ps128(acc0);
    __m128 hi = _mm256_extractf128_ps(acc0, 1);
    lo = _mm_add_ps(lo, hi);
    __m128 shuf = _mm_movehdup_ps(lo);
    __m128 sums = _mm_add_ps(lo, shuf);
    shuf = _mm_movehl_ps(shuf, sums);
    sums = _mm_add_ss(sums, shuf);
    R s = _mm_cvtss_f32(sums);
    for (; i < n; ++i) s += a[i] * b[i];
    return s;
  }
}

template <class R>
__attribute__((target("avx512f"))) R dot_avx512(const R* a, const R* b, Size n) {
  if constexpr (std::is_same_v<R, double>) {
    __m512d acc0 = _mm512_setzero_pd();
    __m512d acc1 = _mm512_setzero_pd();
    Size i = 0;
    for (; i + 16 <= n; i += 16) {
      acc0 = _mm512_fmadd_pd(_mm512_loadu_pd(a + i), _mm512_loadu_pd(b + i), acc0);
      acc1 = _mm512_fmadd_pd(_mm512_loadu_pd(a + i + 8), _mm512_loadu_pd(b + i + 8), acc1);
    }
    acc0 = _mm512_add_pd(acc0, acc1);
    for (; i + 8 <= n; i += 8)
      acc0 = _mm512_fmadd_pd(_mm512_loadu_pd(a + i), _mm512_loadu_pd(b + i), acc0);
    R s = _mm512_reduce_add_pd(acc0);
    for (; i < n; ++i) s += a[i] * b[i];
    return s;
  } else {
    __m512 acc0 = _mm512_setzero_ps();
    __m512 acc1 = _mm512_setzero_ps();
    Size i = 0;
    for (; i + 32 <= n; i += 32) {
      acc0 = _mm512_fmadd_ps(_mm512_loadu_ps(a + i), _mm512_loadu_ps(b + i), acc0);
      acc1 = _mm512_fmadd_ps(_mm512_loadu_ps(a + i + 16), _mm512_loadu_ps(b + i + 16), acc1);
    }
    acc0 = _mm512_add_ps(acc0, acc1);
    for (; i + 16 <= n; i += 16)
      acc0 = _mm512_fmadd_ps(_mm512_loadu_ps(a + i), _mm512_loadu_ps(b + i), acc0);
    R s = _mm512_reduce_add_ps(acc0);
    for (; i < n; ++i) s += a[i] * b[i];
    return s;
  }
}

template <class R>
__attribute__((target("avx2,fma"))) void axpy_avx2(R alpha, const R* x, R* y, Size n) {
  if constexpr (std::is_same_v<R, double>) {
    const __m256d va = _mm256_set1_pd(alpha);
    Size i = 0;
    for (; i + 4 <= n; i += 4)
      _mm256_storeu_pd(y + i, _mm256_fmadd_pd(va, _mm256_loadu_pd(x + i), _mm256_loadu_pd(y + i)));
    for (; i < n; ++i) y[i] += alpha * x[i];
  } else {
    const __m256 va = _mm256_set1_ps(alpha);
    Size i = 0;
    for (; i + 8 <= n; i += 8)
      _mm256_storeu_ps(y + i, _mm256_fmadd_ps(va, _mm256_loadu_ps(x + i), _mm256_loadu_ps(y + i)));
    for (; i < n; ++i) y[i] += alpha * x[i];
  }
}

template <class R>
__attribute__((target("avx512f"))) void axpy_avx512(R alpha, const R* x, R* y, Size n) {
  if constexpr (std::is_same_v<R, double>) {
    const __m512d va = _mm512_set1_pd(alpha);
    Size i = 0;
    for (; i + 8 <= n; i += 8)
      _mm512_storeu_pd(y + i, _mm512_fmadd_pd(va, _mm512_loadu_pd(x + i), _mm512_loadu_pd(y + i)));
    for (; i < n; ++i) y[i] += alpha * x[i];
  } else {
    const __m512 va = _mm512_set1_ps(alpha);
    Size i = 0;
    for (; i + 16 <= n; i += 16)
      _mm512_storeu_ps(y + i, _mm512_fmadd_ps(va, _mm512_loadu_ps(x + i), _mm512_loadu_ps(y + i)));
    for (; i < n; ++i) y[i] += alpha * x[i];
  }
}

template <class R>
__attribute__((target("avx2"))) R sum_avx2(const R* x, Size n) {
  if constexpr (std::is_same_v<R, double>) {
    __m256d acc = _mm256_setzero_pd();
    Size i = 0;
    for (; i + 4 <= n; i += 4) acc = _mm256_add_pd(acc, _mm256_loadu_pd(x + i));
    __m128d lo = _mm256_castpd256_pd128(acc);
    __m128d hi = _mm256_extractf128_pd(acc, 1);
    lo = _mm_add_pd(lo, hi);
    lo = _mm_hadd_pd(lo, lo);
    R s = _mm_cvtsd_f64(lo);
    for (; i < n; ++i) s += x[i];
    return s;
  } else {
    __m256 acc = _mm256_setzero_ps();
    Size i = 0;
    for (; i + 8 <= n; i += 8) acc = _mm256_add_ps(acc, _mm256_loadu_ps(x + i));
    __m128 lo = _mm256_castps256_ps128(acc);
    __m128 hi = _mm256_extractf128_ps(acc, 1);
    lo = _mm_add_ps(lo, hi);
    __m128 shuf = _mm_movehdup_ps(lo);
    __m128 sums = _mm_add_ps(lo, shuf);
    shuf = _mm_movehl_ps(shuf, sums);
    sums = _mm_add_ss(sums, shuf);
    R s = _mm_cvtss_f32(sums);
    for (; i < n; ++i) s += x[i];
    return s;
  }
}

#endif  // x86 + GNUC/Clang

// ---------------------------------------------------------------------------
// Runtime dispatch
// ---------------------------------------------------------------------------

#if EML_X86_INTRINSICS && (defined(__GNUC__) || defined(__clang__))
bool has_avx2_fma() {
  static const bool value = cpu::has_avx2() && cpu::has_fma();
  return value;
}
bool has_avx512() {
  static const bool value = cpu::has_avx512f();
  return value;
}
#endif

using BinaryFn = Real (*)(const Real*, const Real*, Size);
using AxpyFn = void (*)(Real, const Real*, Real*, Size);
using SumFn = Real (*)(const Real*, Size);

BinaryFn select_dot() {
#if EML_X86_INTRINSICS && (defined(__GNUC__) || defined(__clang__))
  if (has_avx512()) return &dot_avx512<Real>;
  if (has_avx2_fma()) return &dot_avx2<Real>;
#endif
  return &dot_scalar<Real>;
}

AxpyFn select_axpy() {
#if EML_X86_INTRINSICS && (defined(__GNUC__) || defined(__clang__))
  if (has_avx512()) return &axpy_avx512<Real>;
  if (has_avx2_fma()) return &axpy_avx2<Real>;
#endif
  return &axpy_scalar<Real>;
}

SumFn select_sum() {
#if EML_X86_INTRINSICS && (defined(__GNUC__) || defined(__clang__))
  if (has_avx2_fma()) return &sum_avx2<Real>;
#endif
  return &sum_scalar<Real>;
}

}  // namespace

Real dot(const Real* a, const Real* b, Size n) {
  static const BinaryFn fn = select_dot();
  return fn(a, b, n);
}

void axpy(Real alpha, const Real* x, Real* y, Size n) {
  static const AxpyFn fn = select_axpy();
  fn(alpha, x, y, n);
}

Real sum(const Real* x, Size n) {
  static const SumFn fn = select_sum();
  return fn(x, n);
}

void scale(Real alpha, Real* x, Size n) {
  for (Size i = 0; i < n; ++i) x[i] *= alpha;
}

Real max(const Real* x, Size n) {
  if (n == 0) throw ValueError("simd::max: empty range");
  Real m = -std::numeric_limits<Real>::infinity();
  for (Size i = 0; i < n; ++i) m = std::max(m, x[i]);
  return m;
}

Real min(const Real* x, Size n) {
  if (n == 0) throw ValueError("simd::min: empty range");
  Real m = std::numeric_limits<Real>::infinity();
  for (Size i = 0; i < n; ++i) m = std::min(m, x[i]);
  return m;
}

Real squared_distance(const Real* a, const Real* b, Size n) {
  Real s = 0;
  for (Size i = 0; i < n; ++i) {
    const Real d = a[i] - b[i];
    s += d * d;
  }
  return s;
}

}  // namespace simd

namespace cpu {

bool has_avx2() {
#if defined(__x86_64__) || defined(__i386__)
  __builtin_cpu_init();
  return __builtin_cpu_supports("avx2") != 0;
#else
  return false;
#endif
}

bool has_fma() {
#if defined(__x86_64__) || defined(__i386__)
  __builtin_cpu_init();
  return __builtin_cpu_supports("fma") != 0;
#else
  return false;
#endif
}

bool has_avx512f() {
#if defined(__x86_64__) || defined(__i386__)
  __builtin_cpu_init();
  return __builtin_cpu_supports("avx512f") != 0;
#else
  return false;
#endif
}

std::string model_name() {
#if defined(__x86_64__) || defined(__i386__)
  __builtin_cpu_init();
  if (__builtin_cpu_is("intel")) return "Intel x86-64";
  if (__builtin_cpu_is("amd")) return "AMD x86-64";
  return "x86-64";
#elif defined(__aarch64__)
  return "ARM64";
#else
  return "unknown";
#endif
}

}  // namespace cpu
}  // namespace eml
