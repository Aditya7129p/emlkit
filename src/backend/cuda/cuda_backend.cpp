#include "eml/backend/cuda/cuda_backend.hpp"

#include <cstring>
#include <thread>
#include <type_traits>
#include <vector>

#if defined(EML_ENABLE_CUDA)
#include <cuda_runtime.h>

#include "eml/backend/cuda/cuda_detail.hpp"
#endif

namespace eml {
namespace {

[[noreturn]] void unavailable() {
  throw NotSupportedError(
      "CUDA backend is not available (no CUDA toolkit/GPU was present at build time)");
}

#if defined(EML_ENABLE_CUDA)

void check_cuda(cudaError_t status, const char* what) {
  if (status != cudaSuccess)
    throw Error(std::string("CUDA ") + what + " failed: " + cudaGetErrorString(status));
}

/// RAII device buffer.
class DeviceBuffer {
 public:
  explicit DeviceBuffer(std::size_t bytes) : bytes_(bytes) {
    if (bytes_ > 0) check_cuda(cudaMalloc(&ptr_, bytes_), "cudaMalloc");
  }
  ~DeviceBuffer() {
    if (ptr_) cudaFree(ptr_);
  }
  DeviceBuffer(const DeviceBuffer&) = delete;
  DeviceBuffer& operator=(const DeviceBuffer&) = delete;

  void upload(const void* host, std::size_t bytes) {
    check_cuda(cudaMemcpy(ptr_, host, bytes, cudaMemcpyHostToDevice), "memcpy H2D");
  }
  void download(void* host, std::size_t bytes) const {
    check_cuda(cudaMemcpy(host, ptr_, bytes, cudaMemcpyDeviceToHost), "memcpy D2H");
  }
  double* real() { return static_cast<double*>(ptr_); }
  const double* real() const { return static_cast<const double*>(ptr_); }
  void* raw() { return ptr_; }

 private:
  void* ptr_ = nullptr;
  std::size_t bytes_ = 0;
};

void require_double() {
  if constexpr (!std::is_same_v<Real, double>)
    throw NotSupportedError(
        "CUDA backend currently requires double precision (do not build with EML_SINGLE_PRECISION)");
}

#endif  // EML_ENABLE_CUDA

}  // namespace

BackendInfo CudaBackend::info() const {
  BackendInfo info;
  info.type = BackendType::CUDA;
  info.name = "cuda";
  info.device_name = "no CUDA device";
  info.isa = "n/a";
  info.device_count = 0;
  info.available = false;
#if defined(EML_ENABLE_CUDA)
  int count = 0;
  if (cudaGetDeviceCount(&count) == cudaSuccess && count > 0) {
    cudaDeviceProp prop{};
    if (cudaGetDeviceProperties(&prop, 0) == cudaSuccess) {
      info.device_count = count;
      info.device_name = std::string(prop.name) +
                         (count > 1 ? " (+" + std::to_string(count - 1) + " more)" : "");
      info.isa = "sm_" + std::to_string(prop.major * 10 + prop.minor);
      info.available = true;
    }
  }
#endif
  return info;
}

bool CudaBackend::available() const { return info().available; }

int cuda_device_count() { return CudaBackend().available() ? CudaBackend().info().device_count : 0; }

std::string cuda_device_name(int index) {
#if defined(EML_ENABLE_CUDA)
  int count = 0;
  if (cudaGetDeviceCount(&count) != cudaSuccess || index < 0 || index >= count)
    throw ValueError("cuda_device_name: invalid device index " + std::to_string(index));
  cudaDeviceProp prop{};
  check_cuda(cudaGetDeviceProperties(&prop, index), "cudaGetDeviceProperties");
  return std::string(prop.name);
#else
  (void)index;
  throw NotSupportedError("CUDA backend is not compiled in");
#endif
}

CudaDeviceGuard::CudaDeviceGuard(int device) {
#if defined(EML_ENABLE_CUDA)
  check_cuda(cudaGetDevice(&previous_), "cudaGetDevice");
  check_cuda(cudaSetDevice(device), "cudaSetDevice");
#else
  (void)device;
#endif
}

CudaDeviceGuard::~CudaDeviceGuard() {
#if defined(EML_ENABLE_CUDA)
  cudaSetDevice(previous_);
#endif
}

void multi_gpu_parallel(Index n_tasks,
                        const std::function<void(int, Index, Index)>& body) {
#if defined(EML_ENABLE_CUDA)
  if (n_tasks <= 0) return;
  const int devices = cuda_device_count();
  if (devices <= 1) {
    body(0, 0, n_tasks);
    return;
  }
  std::vector<std::thread> threads;
  threads.reserve(static_cast<Size>(devices));
  for (int d = 0; d < devices; ++d) {
    threads.emplace_back([&, d] {
      cudaSetDevice(d);
      const Index begin = static_cast<Index>(d) * n_tasks / devices;
      const Index end = static_cast<Index>(d + 1) * n_tasks / devices;
      if (begin < end) body(d, begin, end);
    });
  }
  for (auto& t : threads) t.join();
#else
  (void)n_tasks;
  (void)body;
  throw NotSupportedError("multi_gpu_parallel: CUDA backend is not compiled in");
#endif
}

// --- kernels ----------------------------------------------------------------

void CudaBackend::gemm(bool trans_a, bool trans_b, Real alpha, const Mat& A, const Mat& B,
                       Real beta, Mat& C) {
#if defined(EML_ENABLE_CUDA)
  require_double();
  if (!available()) unavailable();
  const Index M = trans_a ? A.cols() : A.rows();
  const Index N = trans_b ? B.rows() : B.cols();
  const Index K = trans_a ? A.rows() : A.cols();
  DeviceBuffer dA(A.size() * sizeof(double));
  DeviceBuffer dB(B.size() * sizeof(double));
  DeviceBuffer dC(C.size() * sizeof(double));
  dA.upload(A.data(), A.size() * sizeof(double));
  dB.upload(B.data(), B.size() * sizeof(double));
  dC.upload(C.data(), C.size() * sizeof(double));
  const int status = eml_cuda_gemm(trans_a ? 1 : 0, trans_b ? 1 : 0, alpha, dA.real(), A.cols(),
                                  dB.real(), B.cols(), beta, dC.real(), M, N, K);
  if (status != 0) check_cuda(static_cast<cudaError_t>(status), "gemm kernel");
  dC.download(C.data(), C.size() * sizeof(double));
#else
  (void)trans_a; (void)trans_b; (void)alpha; (void)A; (void)B; (void)beta; (void)C;
  unavailable();
#endif
}

void CudaBackend::gemv(const Mat& A, const Vec& x, Vec& y, Real alpha, Real beta) {
#if defined(EML_ENABLE_CUDA)
  require_double();
  if (!available()) unavailable();
  DeviceBuffer dA(A.size() * sizeof(double));
  DeviceBuffer dx(x.size() * sizeof(double));
  DeviceBuffer dy(y.size() * sizeof(double));
  dA.upload(A.data(), A.size() * sizeof(double));
  dx.upload(x.data(), x.size() * sizeof(double));
  dy.upload(y.data(), y.size() * sizeof(double));
  const int status = eml_cuda_gemv(dA.real(), A.cols(), dx.real(), dy.real(), alpha, beta,
                                   A.rows(), A.cols());
  if (status != 0) check_cuda(static_cast<cudaError_t>(status), "gemv kernel");
  dy.download(y.data(), y.size() * sizeof(double));
#else
  (void)A; (void)x; (void)y; (void)alpha; (void)beta;
  unavailable();
#endif
}

void CudaBackend::gemv_transpose(const Mat& A, const Vec& x, Vec& y, Real alpha, Real beta) {
#if defined(EML_ENABLE_CUDA)
  require_double();
  if (!available()) unavailable();
  DeviceBuffer dA(A.size() * sizeof(double));
  DeviceBuffer dx(x.size() * sizeof(double));
  DeviceBuffer dy(y.size() * sizeof(double));
  dA.upload(A.data(), A.size() * sizeof(double));
  dx.upload(x.data(), x.size() * sizeof(double));
  dy.upload(y.data(), y.size() * sizeof(double));
  const int status = eml_cuda_gemv_transpose(dA.real(), A.cols(), dx.real(), dy.real(), alpha, beta,
                                             A.rows(), A.cols());
  if (status != 0) check_cuda(static_cast<cudaError_t>(status), "gemv_transpose kernel");
  dy.download(y.data(), y.size() * sizeof(double));
#else
  (void)A; (void)x; (void)y; (void)alpha; (void)beta;
  unavailable();
#endif
}

Real CudaBackend::dot(const Real* a, const Real* b, Size n) {
#if defined(EML_ENABLE_CUDA)
  require_double();
  if (!available()) unavailable();
  if (n == 0) return 0;
  DeviceBuffer da(n * sizeof(double));
  DeviceBuffer db(n * sizeof(double));
  DeviceBuffer dresult(sizeof(double));
  da.upload(a, n * sizeof(double));
  db.upload(b, n * sizeof(double));
  const int status = eml_cuda_dot(da.real(), db.real(), static_cast<std::int64_t>(n), dresult.real());
  if (status != 0) check_cuda(static_cast<cudaError_t>(status), "dot kernel");
  double result = 0;
  dresult.download(&result, sizeof(double));
  return result;
#else
  (void)a; (void)b; (void)n;
  unavailable();
#endif
}

void CudaBackend::axpy(Real alpha, const Real* x, Real* y, Size n) {
#if defined(EML_ENABLE_CUDA)
  require_double();
  if (!available()) unavailable();
  if (n == 0) return;
  DeviceBuffer dx(n * sizeof(double));
  DeviceBuffer dy(n * sizeof(double));
  dx.upload(x, n * sizeof(double));
  dy.upload(y, n * sizeof(double));
  const int status = eml_cuda_axpy(alpha, dx.real(), dy.real(), static_cast<std::int64_t>(n));
  if (status != 0) check_cuda(static_cast<cudaError_t>(status), "axpy kernel");
  dy.download(y, n * sizeof(double));
#else
  (void)alpha; (void)x; (void)y; (void)n;
  unavailable();
#endif
}

Real CudaBackend::sum(const Real* x, Size n) {
#if defined(EML_ENABLE_CUDA)
  require_double();
  if (!available()) unavailable();
  if (n == 0) return 0;
  DeviceBuffer dx(n * sizeof(double));
  DeviceBuffer dresult(sizeof(double));
  dx.upload(x, n * sizeof(double));
  const int status = eml_cuda_sum(dx.real(), static_cast<std::int64_t>(n), dresult.real());
  if (status != 0) check_cuda(static_cast<cudaError_t>(status), "sum kernel");
  double result = 0;
  dresult.download(&result, sizeof(double));
  return result;
#else
  (void)x; (void)n;
  unavailable();
#endif
}

void CudaBackend::pairwise_squared_euclidean(const Mat& A, const Mat& B, Mat& out) {
#if defined(EML_ENABLE_CUDA)
  require_double();
  if (!available()) unavailable();
  DeviceBuffer dA(A.size() * sizeof(double));
  DeviceBuffer dB(B.size() * sizeof(double));
  DeviceBuffer dOut(out.size() * sizeof(double));
  dA.upload(A.data(), A.size() * sizeof(double));
  dB.upload(B.data(), B.size() * sizeof(double));
  const int status = eml_cuda_pairwise_sq(dA.real(), A.rows(), dB.real(), B.rows(), A.cols(),
                                          dOut.real());
  if (status != 0) check_cuda(static_cast<cudaError_t>(status), "pairwise kernel");
  dOut.download(out.data(), out.size() * sizeof(double));
#else
  (void)A; (void)B; (void)out;
  unavailable();
#endif
}

}  // namespace eml
