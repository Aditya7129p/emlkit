#pragma once

#include <cstddef>
#include <memory>
#include <new>
#include <type_traits>

#include "eml/core/types.hpp"

namespace eml {

/// STL allocator that returns cache-line aligned memory. Alignment matters for
/// SIMD kernels (aligned loads/stores) and avoids false sharing between
/// threads.
template <class T, Size Alignment = 64>
struct AlignedAllocator {
  using value_type = T;
  using size_type = Size;
  using difference_type = std::ptrdiff_t;
  using propagate_on_container_move_assignment = std::true_type;
  using is_always_equal = std::true_type;

  static_assert(Alignment >= alignof(T), "alignment must satisfy the type's alignment");

  template <class U>
  struct rebind {
    using other = AlignedAllocator<U, Alignment>;
  };

  AlignedAllocator() noexcept = default;
  template <class U>
  AlignedAllocator(const AlignedAllocator<U, Alignment>&) noexcept {}

  T* allocate(Size n) {
    if (n == 0) return nullptr;
    if (n > max_size()) throw std::bad_array_new_length();
    void* p = ::operator new(n * sizeof(T), std::align_val_t(Alignment));
    return static_cast<T*>(p);
  }

  void deallocate(T* p, Size) noexcept {
    if (p) ::operator delete(p, std::align_val_t(Alignment));
  }

  static constexpr Size max_size() noexcept {
    return static_cast<Size>(-1) / sizeof(T);
  }

  template <class U>
  bool operator==(const AlignedAllocator<U, Alignment>&) const noexcept {
    return true;
  }
  template <class U>
  bool operator!=(const AlignedAllocator<U, Alignment>&) const noexcept {
    return false;
  }
};

}  // namespace eml
