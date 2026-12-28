cmake_minimum_required(VERSION 3.22)
project(dts_arena VERSION 0.1.0 LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
set(CMAKE_POSITION_INDEPENDENT_CODE ON)

list(APPEND CMAKE_MODULE_PATH "${CMAKE_CURRENT_SOURCE_DIR}/cmake")

# ---------------------------------------------------------------------------
# User options
# ---------------------------------------------------------------------------
set(DTS_CUDA "AUTO" CACHE STRING "CUDA backend: AUTO, ON, or OFF")
set_property(CACHE DTS_CUDA PROPERTY STRINGS "AUTO" "ON" "OFF")
if(NOT DTS_CUDA MATCHES "^(AUTO|ON|OFF)$")
  message(FATAL_ERROR "DTS_CUDA must be AUTO, ON, or OFF. Got: '${DTS_CUDA}'.")
endif()

set(DTS_CUDA_ARCHITECTURES "native" CACHE STRING "CUDA architectures (native, all-major, or e.g. 80;89)")
option(DTS_FAST_MATH "Enable -ffast-math / -use_fast_math in Release builds" ON)
option(DTS_ENABLE_NATIVE_ARCH "Use -march=native in Release builds (AVX2 / AVX-512 paths)" ON)
option(DTS_BUILD_PYTHON "Build pybind11 Python bindings (_dts)" ON)
option(DTS_BUILD_TESTS "Build C++ Catch2 unit tests" ON)
option(DTS_ENABLE_OPENMP "Enable OpenMP multithreading on CPU" ON)

# ---------------------------------------------------------------------------
# Compiler flags
# ---------------------------------------------------------------------------
add_library(dts_compile_options INTERFACE)
target_compile_options(
  dts_compile_options
  INTERFACE
    $<$<COMPILE_LANGUAGE:CXX>:-Wall -Wextra -Wpedantic>
    $<$<AND:$<COMPILE_LANGUAGE:CXX>,$<CONFIG:Release>>:-O3 -DNDEBUG>
)
if(DTS_FAST_MATH)
  target_compile_options(
    dts_compile_options
    INTERFACE $<$<AND:$<COMPILE_LANGUAGE:CXX>,$<CONFIG:Release>>:-ffast-math>
  )
endif()
if(DTS_ENABLE_NATIVE_ARCH)
  target_compile_options(
    dts_compile_options
    INTERFACE $<$<AND:$<COMPILE_LANGUAGE:CXX>,$<CONFIG:Release>>:-march=native>
  )
endif()

# OpenMP (Mac Homebrew LLVM / GCC / Linux GCC)
if(DTS_ENABLE_OPENMP)
  if(APPLE)
    find_program(BREW_EXE brew)
    if(BREW_EXE)
      execute_process(
        COMMAND ${BREW_EXE} --prefix libomp
        OUTPUT_VARIABLE HOMEBREW_LIBOMP_PREFIX
        OUTPUT_STRIP_TRAILING_WHITESPACE
        ERROR_QUIET
      )
      if(HOMEBREW_LIBOMP_PREFIX AND EXISTS "${HOMEBREW_LIBOMP_PREFIX}")
        list(PREPEND CMAKE_PREFIX_PATH "${HOMEBREW_LIBOMP_PREFIX}")
      endif()
    endif()
  endif()
  find_package(OpenMP COMPONENTS CXX)
  if(OpenMP_CXX_FOUND)
    message(STATUS "OpenMP CXX found: ${OpenMP_CXX_FLAGS}")
  else()
    message(STATUS "OpenMP CXX not found; building single-threaded CPU backend.")
  endif()
endif()

# ---------------------------------------------------------------------------
# CUDA detection (AUTO | ON | OFF)
# ---------------------------------------------------------------------------
set(DTS_ENABLE_CUDA OFF)
if(DTS_CUDA STREQUAL "ON" OR DTS_CUDA STREQUAL "AUTO")
  include(CheckLanguage)
  check_language(CUDA)
  if(CMAKE_CUDA_COMPILER)
    enable_language(CUDA)
    set(CMAKE_CUDA_STANDARD 20)
    set(CMAKE_CUDA_STANDARD_REQUIRED ON)
    set(CMAKE_CUDA_EXTENSIONS OFF)
    include(DtsCUDAArch)
    dts_validate_cuda_architectures()
    set(CMAKE_CUDA_ARCHITECTURES "${DTS_CUDA_ARCHITECTURES}")
    find_package(CUDAToolkit REQUIRED)
    set(DTS_ENABLE_CUDA ON)
  elseif(DTS_CUDA STREQUAL "ON")
    message(FATAL_ERROR "DTS_CUDA=ON but no CUDA compiler (nvcc) was found.")
  else()
    message(STATUS "CUDA compiler not found. Building CPU-only (DTS_CUDA=AUTO).")
  endif()
else()
  message(STATUS "CUDA disabled by user (DTS_CUDA=OFF). Building CPU-only.")
endif()

# ---------------------------------------------------------------------------
# Core static library: dts_core
# ---------------------------------------------------------------------------
set(DTS_CORE_SOURCES
  src/core/widths_profiles.cpp
  src/core/scorers_cpu.cpp
  src/core/normal_sampler.cpp
  src/core/cpu_trials.cpp
  src/core/paired_audit.cpp
  src/core/bank_cpu.cpp
  src/core/evaluator.cpp
  src/solvers/grid_common.cpp
  src/solvers/solver_legacy.cpp
  src/solvers/solver_improved.cpp
  src/solvers/solver_shared.cpp
  src/solvers/solver_robust.cpp
  src/solvers/solver_determine.cpp
  src/solvers/descent_samples.cpp
  src/solvers/descent_starts.cpp
  src/solvers/solver_descent.cpp
  src/solvers/solver_dp1d.cpp
  src/solvers/solver_dp_fstat.cpp
)

if(DTS_ENABLE_CUDA)
  list(APPEND DTS_CORE_SOURCES
    src/cuda/scorers_reg.cu
    src/cuda/scorers_generic.cu
    src/cuda/bank_cuda.cu
  )
endif()

add_library(dts_core STATIC ${DTS_CORE_SOURCES})
target_include_directories(
  dts_core
  PUBLIC
    $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
  PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/src
)
target_link_libraries(dts_core PUBLIC dts_compile_options)

if(OpenMP_CXX_FOUND)
  target_link_libraries(dts_core PUBLIC OpenMP::OpenMP_CXX)
  target_compile_definitions(dts_core PUBLIC DTS_HAS_OPENMP=1)
else()
  target_compile_definitions(dts_core PUBLIC DTS_HAS_OPENMP=0)
endif()

if(DTS_ENABLE_CUDA)
  target_compile_definitions(dts_core PUBLIC DTS_ENABLE_CUDA=1)
  target_link_libraries(dts_core PUBLIC CUDA::cudart CUDA::curand)
  target_compile_options(
    dts_core
    PRIVATE
      $<$<COMPILE_LANGUAGE:CUDA>:--expt-relaxed-constexpr;--expt-extended-lambda>
      $<$<AND:$<COMPILE_LANGUAGE:CUDA>,$<CONFIG:Release>>:-O3;-DNDEBUG>
      $<$<AND:$<COMPILE_LANGUAGE:CUDA>,$<CONFIG:Release>,$<BOOL:${DTS_FAST_MATH}>>:--use_fast_math>
      $<$<AND:$<COMPILE_LANGUAGE:CUDA>,$<CONFIG:Release>>:-Xptxas=-v>
  )
  message(STATUS "dts_arena build mode: CPU + CUDA (DTS_CUDA=${DTS_CUDA})")
else()
  target_compile_definitions(dts_core PUBLIC DTS_ENABLE_CUDA=0)
  message(STATUS "dts_arena build mode: CPU-only (DTS_CUDA=${DTS_CUDA})")
endif()

# ---------------------------------------------------------------------------
# Python bindings (_dts)
# ---------------------------------------------------------------------------
if(DTS_BUILD_PYTHON)
  find_package(Python3 COMPONENTS Interpreter Development.Module REQUIRED)
  execute_process(
    COMMAND "${Python3_EXECUTABLE}" -m pybind11 --cmakedir
    OUTPUT_VARIABLE PYBIND11_CMAKE_DIR
    OUTPUT_STRIP_TRAILING_WHITESPACE
    RESULT_VARIABLE PYBIND11_CMD_RES
  )
  if(PYBIND11_CMD_RES EQUAL 0 AND EXISTS "${PYBIND11_CMAKE_DIR}")
    list(PREPEND CMAKE_PREFIX_PATH "${PYBIND11_CMAKE_DIR}")
  endif()
  find_package(pybind11 CONFIG REQUIRED)

  pybind11_add_module(_dts MODULE python/bindings/bind_dts.cpp)
  target_link_libraries(_dts PRIVATE dts_core)
  if(CMAKE_CXX_COMPILER_ID STREQUAL "GNU")
    # GCC 12 false positive inside pybind11's own type registration.
    target_compile_options(_dts PRIVATE -Wno-stringop-overread)
    target_link_options(_dts PRIVATE -Wno-stringop-overread)
  endif()
  set_target_properties(
    _dts
    PROPERTIES
      LIBRARY_OUTPUT_DIRECTORY "${CMAKE_CURRENT_SOURCE_DIR}/python/dts"
      RUNTIME_OUTPUT_DIRECTORY "${CMAKE_CURRENT_SOURCE_DIR}/python/dts"
  )
endif()

# ---------------------------------------------------------------------------
# C++ Catch2 tests
# ---------------------------------------------------------------------------
if(DTS_BUILD_TESTS)
  enable_testing()
  find_package(Catch2 3 QUIET)
  if(Catch2_FOUND)
    set(DTS_TEST_SOURCES
      tests/cpp/test_rng_and_widths.cpp
      tests/cpp/test_scorers_and_bank.cpp
      tests/cpp/test_solvers_and_dp1d.cpp
    )
    if(DTS_ENABLE_CUDA)
      list(APPEND DTS_TEST_SOURCES tests/cpp/test_cuda_parity.cu)
    endif()
    add_executable(dts_tests ${DTS_TEST_SOURCES})
    target_link_libraries(dts_tests PRIVATE dts_core Catch2::Catch2WithMain)
    target_include_directories(dts_tests PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src)
    include(Catch)
    catch_discover_tests(dts_tests)
  else()
    message(FATAL_ERROR
      "Catch2 v3 not found, but DTS_BUILD_TESTS is ON. Install Catch2 v3 and add its prefix to "
      "CMAKE_PREFIX_PATH, or pass -DDTS_BUILD_TESTS=OFF to build without the C++ tests.")
  endif()
endif()
