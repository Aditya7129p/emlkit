#pragma once

#include <string>

#include "eml/core/types.hpp"

namespace eml {

/// Execution target for kernels. The CPU device is always available; GPU
/// devices are only usable when a GPU backend has been compiled in and the
/// machine has a suitable accelerator.
enum class DeviceKind { CPU, GPU };

struct Device {
  DeviceKind kind = DeviceKind::CPU;
  int index = 0;

  static Device cpu() { return {}; }
  static Device gpu(int index = 0) { return {DeviceKind::GPU, index}; }

  bool is_gpu() const { return kind == DeviceKind::GPU; }
  bool operator==(const Device&) const = default;
};

/// True when a GPU backend is compiled in and an accelerator is present.
bool gpu_available();

/// Number of usable GPU devices (0 when gpu_available() is false).
int gpu_count();

/// Human readable device name, e.g. "cpu" or "cuda:0 (RTX 4090)".
std::string device_name(const Device& device);

/// Backend extension point. A GPU backend registers itself here at startup;
/// kernels query `gpu_available()` and dispatch accordingly. Keeping the seam
/// this narrow means the CPU code carries no GPU dependency while a CUDA/HIP
/// backend can be added without touching public APIs.
struct GpuBackend {
  const char* name = "none";
  int device_count = 0;
  std::string (*device_name)(int index) = nullptr;
  // Future fields: allocator, kernel launchers, stream handle ...
};

const GpuBackend& gpu_backend();

}  // namespace eml
