cmake_minimum_required(VERSION 3.20)
project(EasyMlearning VERSION 0.1.0 LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
set(CMAKE_POSITION_INDEPENDENT_CODE ON)
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)

if(NOT CMAKE_BUILD_TYPE AND NOT CMAKE_CONFIGURATION_TYPES)
  set(CMAKE_BUILD_TYPE Release CACHE STRING "Build type" FORCE)
endif()

option(EML_NATIVE_OPT "Optimize for the host CPU (-march=native)" OFF)
option(EML_BUILD_TESTS "Build unit tests" ON)
option(EML_BUILD_BENCHMARKS "Build benchmarks" ON)
option(EML_BUILD_EXAMPLES "Build examples" ON)
option(EML_BUILD_CLI "Build the eml command line tool" ON)
option(EML_WERROR "Treat warnings as errors" OFF)
option(EML_USE_OPENMP "Use OpenMP for parallel kernels when available" ON)
option(EML_WITH_GTEST "Use GoogleTest for the test suite when available" ON)
option(EML_WITH_GBENCH "Use Google Benchmark for micro benchmarks when available" ON)
option(EML_ENABLE_CUDA "Enable the CUDA backend (requires the CUDA toolkit)" OFF)
option(EML_ENABLE_OPENCL "Enable the OpenCL backend (requires an OpenCL ICD loader)" OFF)
option(EML_SINGLE_PRECISION "Use float (single precision) instead of double" OFF)
option(EML_BUILD_C_API "Build the C API shared library for language bindings" ON)

if(EML_NATIVE_OPT AND (CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang"))
  add_compile_options(-march=native)
endif()

file(GLOB_RECURSE EML_SOURCES CONFIGURE_DEPENDS "${CMAKE_CURRENT_SOURCE_DIR}/src/*.cpp")
# The C API is compiled into its own shared library (eml_c) so bindings can
# dlopen it; keep it out of the static core library.
list(FILTER EML_SOURCES EXCLUDE REGEX "/src/c_api\\.cpp$")

add_library(eml ${EML_SOURCES})
add_library(eml::eml ALIAS eml)
target_include_directories(eml PUBLIC
  $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
  $<INSTALL_INTERFACE:include>)
target_compile_features(eml PUBLIC cxx_std_20)

find_package(Threads REQUIRED)
target_link_libraries(eml PUBLIC Threads::Threads)

if(EML_SINGLE_PRECISION)
  target_compile_definitions(eml PUBLIC EML_SINGLE_PRECISION)
endif()

if(EML_ENABLE_CUDA)
  enable_language(CUDA)
  find_package(CUDAToolkit REQUIRED)
  target_compile_definitions(eml PUBLIC EML_ENABLE_CUDA)
  target_link_libraries(eml PUBLIC CUDA::cudart)
  set(EML_CONFIG_NEEDS_CUDA ON)
  file(GLOB EML_CUDA_SOURCES CONFIGURE_DEPENDS
    "${CMAKE_CURRENT_SOURCE_DIR}/src/backend/cuda/*.cu")
  target_sources(eml PRIVATE ${EML_CUDA_SOURCES})
  set_target_properties(eml PROPERTIES
    CUDA_STANDARD 17
    CUDA_STANDARD_REQUIRED ON)
  message(STATUS "EasyMlearning: CUDA backend enabled (${EML_CUDA_SOURCES})")
endif()

if(EML_ENABLE_OPENCL)
  find_package(OpenCL REQUIRED)
  target_compile_definitions(eml PUBLIC EML_ENABLE_OPENCL)
  target_link_libraries(eml PUBLIC OpenCL::OpenCL)
  set(EML_CONFIG_NEEDS_OPENCL ON)
endif()

if(EML_USE_OPENMP)
  find_package(OpenMP QUIET)
  if(OpenMP_CXX_FOUND)
    target_link_libraries(eml PUBLIC OpenMP::OpenMP_CXX)
    set(EML_CONFIG_NEEDS_OPENMP ON)
    message(STATUS "EasyMlearning: OpenMP enabled")
  endif()
endif()

if(CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang")
  target_compile_options(eml PRIVATE -Wall -Wextra -Wno-unused-parameter)
  if(EML_WERROR)
    target_compile_options(eml PRIVATE -Werror)
  endif()
endif()

if(EML_BUILD_CLI)
  add_executable(eml_cli cli/main.cpp)
  set_target_properties(eml_cli PROPERTIES OUTPUT_NAME eml)
  target_link_libraries(eml_cli PRIVATE eml)
endif()

if(EML_BUILD_C_API)
  add_library(eml_c SHARED src/c_api.cpp)
  set_target_properties(eml_c PROPERTIES OUTPUT_NAME eml_c)
  target_include_directories(eml_c PUBLIC
    $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>)
  target_link_libraries(eml_c PRIVATE eml)
endif()

if(EML_BUILD_TESTS)
  enable_testing()
  file(GLOB EML_TEST_SOURCES CONFIGURE_DEPENDS "${CMAKE_CURRENT_SOURCE_DIR}/tests/*.cpp")
  add_executable(eml_tests ${EML_TEST_SOURCES})
  target_link_libraries(eml_tests PRIVATE eml)
  target_include_directories(eml_tests PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}/tests")

  if(EML_WITH_GTEST)
    find_package(GTest QUIET)
    if(NOT GTest_FOUND)
      include(FetchContent)
      FetchContent_Declare(googletest
        URL https://github.com/google/googletest/archive/refs/tags/v1.15.2.tar.gz
        DOWNLOAD_EXTRACT_TIMESTAMP TRUE)
      set(INSTALL_GTEST OFF CACHE BOOL "" FORCE)
      set(BUILD_GMOCK OFF CACHE BOOL "" FORCE)
      FetchContent_MakeAvailable(googletest)
    endif()
    target_link_libraries(eml_tests PRIVATE GTest::gtest_main)
    target_compile_definitions(eml_tests PRIVATE EML_WITH_GTEST)
  endif()

  add_test(NAME eml_tests COMMAND eml_tests)

  find_package(Python3 COMPONENTS Interpreter QUIET)
  if(EML_BUILD_C_API AND Python3_Interpreter_FOUND)
    add_test(NAME eml_python_bindings
      COMMAND ${Python3_EXECUTABLE} ${CMAKE_CURRENT_SOURCE_DIR}/python/tests/test_eml.py)
    set_tests_properties(eml_python_bindings PROPERTIES
      ENVIRONMENT "EML_LIBRARY=$<TARGET_FILE:eml_c>")
  endif()
endif()

if(EML_BUILD_BENCHMARKS)
  file(GLOB EML_BENCH_SOURCES CONFIGURE_DEPENDS "${CMAKE_CURRENT_SOURCE_DIR}/benchmarks/bench_core.cpp")
  if(EML_BENCH_SOURCES)
    add_executable(eml_benchmarks ${EML_BENCH_SOURCES})
    target_link_libraries(eml_benchmarks PRIVATE eml)
  endif()

  if(EML_WITH_GBENCH AND EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/benchmarks/bench_gbench.cpp")
    find_package(benchmark QUIET)
    if(NOT benchmark_FOUND)
      include(FetchContent)
      FetchContent_Declare(googlebenchmark
        URL https://github.com/google/benchmark/archive/refs/tags/v1.9.1.tar.gz
        DOWNLOAD_EXTRACT_TIMESTAMP TRUE)
      set(BENCHMARK_ENABLE_TESTING OFF CACHE BOOL "" FORCE)
      set(BENCHMARK_ENABLE_GTEST_TESTS OFF CACHE BOOL "" FORCE)
      FetchContent_MakeAvailable(googlebenchmark)
    endif()
    add_executable(eml_gbenchmarks benchmarks/bench_gbench.cpp)
    target_link_libraries(eml_gbenchmarks PRIVATE eml benchmark::benchmark)
    target_compile_definitions(eml_gbenchmarks PRIVATE EML_WITH_GBENCH)
  endif()
endif()

if(EML_BUILD_EXAMPLES)
  file(GLOB EML_EXAMPLE_SOURCES CONFIGURE_DEPENDS "${CMAKE_CURRENT_SOURCE_DIR}/examples/*.cpp")
  foreach(example_source ${EML_EXAMPLE_SOURCES})
    get_filename_component(example_name ${example_source} NAME_WE)
    add_executable(eml_example_${example_name} ${example_source})
    target_link_libraries(eml_example_${example_name} PRIVATE eml)
  endforeach()
endif()

# --- installable CMake package (find_package(eml CONFIG)) --------------------
include(GNUInstallDirs)
include(CMakePackageConfigHelpers)

set(EML_INSTALL_TARGETS eml)
if(TARGET eml_c)
  list(APPEND EML_INSTALL_TARGETS eml_c)
endif()

install(TARGETS ${EML_INSTALL_TARGETS}
  EXPORT emlTargets
  ARCHIVE DESTINATION ${CMAKE_INSTALL_LIBDIR}
  LIBRARY DESTINATION ${CMAKE_INSTALL_LIBDIR}
  RUNTIME DESTINATION ${CMAKE_INSTALL_BINDIR}
  INCLUDES DESTINATION ${CMAKE_INSTALL_INCLUDEDIR})

install(DIRECTORY include/ DESTINATION ${CMAKE_INSTALL_INCLUDEDIR})

if(TARGET eml_cli)
  install(TARGETS eml_cli RUNTIME DESTINATION ${CMAKE_INSTALL_BINDIR})
endif()

install(EXPORT emlTargets
  FILE emlTargets.cmake
  NAMESPACE eml::
  DESTINATION ${CMAKE_INSTALL_LIBDIR}/cmake/eml)

configure_package_config_file(
  ${CMAKE_CURRENT_SOURCE_DIR}/cmake/emlConfig.cmake.in
  ${CMAKE_CURRENT_BINARY_DIR}/emlConfig.cmake
  INSTALL_DESTINATION ${CMAKE_INSTALL_LIBDIR}/cmake/eml)

write_basic_package_version_file(
  ${CMAKE_CURRENT_BINARY_DIR}/emlConfigVersion.cmake
  VERSION ${PROJECT_VERSION}
  COMPATIBILITY SameMajorVersion)

install(FILES
  ${CMAKE_CURRENT_BINARY_DIR}/emlConfig.cmake
  ${CMAKE_CURRENT_BINARY_DIR}/emlConfigVersion.cmake
  DESTINATION ${CMAKE_INSTALL_LIBDIR}/cmake/eml)
