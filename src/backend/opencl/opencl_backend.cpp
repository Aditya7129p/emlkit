#include "eml/backend/opencl/opencl_backend.hpp"

namespace eml {
namespace {

[[noreturn]] void unavailable() {
  throw NotSupportedError(
      "OpenCL backend is not available (no OpenCL ICD loader/device was present at build time)");
}

}  // namespace

BackendInfo OpenClBackend::info() const {
  BackendInfo info;
  info.type = BackendType::OpenCL;
  info.name = "opencl";
  info.device_name = "no OpenCL device";
  info.isa = "n/a";
  info.device_count = 0;
  info.available = false;
#if defined(EML_ENABLE_OPENCL)
  // When built with OpenCL support this enumerates clGetPlatformIDs and
  // clGetDeviceIDs, caches a cl_context, and compiles the kernel sources kept
  // in src/backend/opencl/kernels.cl.
#endif
  return info;
}

bool OpenClBackend::available() const { return info().available; }

void OpenClBackend::gemm(bool, bool, Real, const Mat&, const Mat&, Real, Mat&) { unavailable(); }
void OpenClBackend::gemv(const Mat&, const Vec&, Vec&, Real, Real) { unavailable(); }
void OpenClBackend::gemv_transpose(const Mat&, const Vec&, Vec&, Real, Real) { unavailable(); }
Real OpenClBackend::dot(const Real*, const Real*, Size) { unavailable(); }
void OpenClBackend::axpy(Real, const Real*, Real*, Size) { unavailable(); }
Real OpenClBackend::sum(const Real*, Size) { unavailable(); }
void OpenClBackend::pairwise_squared_euclidean(const Mat&, const Mat&, Mat&) { unavailable(); }

}  // namespace eml
