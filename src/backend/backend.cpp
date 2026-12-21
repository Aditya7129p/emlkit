#include "eml/backend/backend.hpp"

#include <atomic>

#include "eml/backend/cpu/cpu_backend.hpp"
#include "eml/backend/cuda/cuda_backend.hpp"
#include "eml/backend/opencl/opencl_backend.hpp"

namespace eml {

std::string to_string(BackendType type) {
  switch (type) {
    case BackendType::CPU: return "cpu";
    case BackendType::CUDA: return "cuda";
    case BackendType::OpenCL: return "opencl";
  }
  return "cpu";
}

BackendType parse_backend(const std::string& name) {
  if (name == "cpu") return BackendType::CPU;
  if (name == "cuda" || name == "gpu") return BackendType::CUDA;
  if (name == "opencl") return BackendType::OpenCL;
  throw ValueError("unknown backend '" + name + "' (available: cpu, cuda, opencl)");
}

Backend& cpu_backend() {
  static CpuBackend backend;
  return backend;
}
Backend& cuda_backend() {
  static CudaBackend backend;
  return backend;
}
Backend& opencl_backend() {
  static OpenClBackend backend;
  return backend;
}

std::vector<Backend*> all_backends() {
  return {&cuda_backend(), &opencl_backend(), &cpu_backend()};
}

std::vector<Backend*> available_backends() {
  std::vector<Backend*> out;
  for (Backend* b : all_backends())
    if (b->available()) out.push_back(b);
  return out;
}

namespace {

std::atomic<Backend*>& active_slot() {
  static std::atomic<Backend*> slot{nullptr};
  return slot;
}

Backend* default_backend() {
  for (Backend* b : all_backends())
    if (b->available()) return b;
  return &cpu_backend();
}

}  // namespace

Backend& active_backend() {
  Backend* current = active_slot().load(std::memory_order_acquire);
  if (!current) {
    current = default_backend();
    active_slot().store(current, std::memory_order_release);
  }
  return *current;
}

void set_active_backend(BackendType type) {
  for (Backend* b : all_backends()) {
    if (b->type() != type) continue;
    if (!b->available())
      throw NotSupportedError(to_string(type) + " backend is not available on this machine");
    active_slot().store(b, std::memory_order_release);
    return;
  }
  throw ValueError("unknown backend '" + to_string(type) + "'");
}

void set_active_backend(Backend& backend) { active_slot().store(&backend, std::memory_order_release); }

BackendGuard::BackendGuard(BackendType type) : previous_(&active_backend()) { set_active_backend(type); }

BackendGuard::BackendGuard(Backend& backend) : previous_(&active_backend()) {
  set_active_backend(backend);
}

BackendGuard::~BackendGuard() {
  if (previous_) set_active_backend(*previous_);
}

}  // namespace eml
