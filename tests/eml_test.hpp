#pragma once

// Test suite entry point.
//
// By default the library uses a tiny self-contained test framework (no
// dependencies). When the build is configured with EML_WITH_GTEST and
// GoogleTest is available, the same EML_TEST/EML_CHECK macros map onto
// GoogleTest so every test file works with both stacks.

#if defined(EML_WITH_GTEST)

#include <gtest/gtest.h>

#include <stdexcept>
#include <string>

// Some tests throw emltest::Failure directly; keep the type available so the
// same test code compiles under GoogleTest (which reports it as a failure).
namespace emltest {
class Failure : public std::runtime_error {
 public:
  using std::runtime_error::runtime_error;
};
}  // namespace emltest

#define EML_TEST(name) TEST(EmlSuite, name)
#define EML_CHECK(cond) ASSERT_TRUE(cond)
#define EML_CHECK_NEAR(a, b, tol) ASSERT_NEAR(a, b, tol)
#define EML_CHECK_THROWS(expr, ExceptionType) ASSERT_THROW(expr, ExceptionType)

#else

#include <cmath>
#include <functional>
#include <iostream>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace emltest {

struct TestCase {
  std::string name;
  std::function<void()> fn;
};

inline std::vector<TestCase>& registry() {
  static std::vector<TestCase> r;
  return r;
}

struct Registrar {
  Registrar(const char* name, std::function<void()> fn) { registry().push_back({name, std::move(fn)}); }
};

class Failure : public std::runtime_error {
 public:
  using std::runtime_error::runtime_error;
};

inline int run_all() {
  int failed = 0;
  int passed = 0;
  for (auto& test : registry()) {
    try {
      test.fn();
      ++passed;
      std::cout << "[ OK ] " << test.name << "\n";
    } catch (const std::exception& e) {
      ++failed;
      std::cout << "[FAIL] " << test.name << ": " << e.what() << "\n";
    } catch (...) {
      ++failed;
      std::cout << "[FAIL] " << test.name << ": unknown exception\n";
    }
  }
  std::cout << "\n" << passed << " passed, " << failed << " failed\n";
  return failed == 0 ? 0 : 1;
}

}  // namespace emltest

#define EML_TEST(name)                                                              \
  static void eml_test_##name();                                                     \
  static ::emltest::Registrar eml_test_registrar_##name(#name, eml_test_##name);      \
  static void eml_test_##name()

#define EML_CHECK(cond)                                                             \
  do {                                                                              \
    if (!(cond))                                                                    \
      throw ::emltest::Failure(std::string("check failed: ") + #cond + " at " +       \
                               __FILE__ + ":" + std::to_string(__LINE__));            \
  } while (0)

#define EML_CHECK_NEAR(a, b, tol)                                                    \
  do {                                                                              \
    const double va_ = static_cast<double>(a);                                       \
    const double vb_ = static_cast<double>(b);                                       \
    if (!(std::abs(va_ - vb_) <= (tol)))                                             \
      throw ::emltest::Failure(std::string("expected ") + #a + " ~= " + #b + " (got " + \
                               std::to_string(va_) + " vs " + std::to_string(vb_) +     \
                               ") at " + __FILE__ + ":" + std::to_string(__LINE__));    \
  } while (0)

#define EML_CHECK_THROWS(expr, ExceptionType)                                        \
  do {                                                                              \
    bool threw_ = false;                                                            \
    try {                                                                           \
      (void)(expr);                                                                 \
    } catch (const ExceptionType&) {                                                 \
      threw_ = true;                                                                \
    }                                                                               \
    if (!threw_)                                                                    \
      throw ::emltest::Failure(std::string("expected ") + #expr + " to throw " +     \
                               #ExceptionType + " at " + __FILE__ + ":" +             \
                               std::to_string(__LINE__));                            \
  } while (0)

#endif  // EML_WITH_GTEST
