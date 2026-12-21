#include "eml/core/device.hpp"

namespace eml {
namespace {

// A GPU backend (CUDA, HIP, SYCL, ...) installs itself here at startup.
// Until then everything falls back to the CPU implementation.
GpuBackend& backend_slot() {
  static GpuBackend backend;
  return backend;
}

}  // namespace

bool gpu_available() { return backend_slot().device_count > 0; }

int gpu_count() { return backend_slot().device_count; }

std::string device_name(const Device& device) {
  if (!device.is_gpu()) return "cpu";
  const auto& backend = backend_slot();
  if (device.index >= backend.device_count || backend.device_name == nullptr)
    return "gpu:" + std::to_string(device.index) + " (unavailable)";
  return std::string(backend.name) + ":" + std::to_string(device.index) + " (" +
         backend.device_name(device.index) + ")";
}

const GpuBackend& gpu_backend() { return backend_slot(); }

}  // namespace eml
