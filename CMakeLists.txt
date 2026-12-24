cmake_minimum_required(VERSION 3.20)
project(tinynpu LANGUAGES C CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
if(NOT CMAKE_BUILD_TYPE)
  set(CMAKE_BUILD_TYPE Debug)          # debug info for gdb by default
endif()

# Download GoogleTest once, at configure time
include(FetchContent)
FetchContent_Declare(googletest
  URL https://github.com/google/googletest/archive/refs/tags/v1.15.2.zip
  DOWNLOAD_EXTRACT_TIMESTAMP TRUE)
FetchContent_MakeAvailable(googletest)

# Our code: one library for now
add_library(tinynpu_core
  src/common/tensor.cpp
  src/golden/matvec.cpp
  src/golden/dense.cpp
  src/golden/mnist.cpp
  src/io/load.cpp)
target_include_directories(tinynpu_core PUBLIC src)
target_compile_options(tinynpu_core PRIVATE -Wall -Wextra -Wpedantic)

# All unit tests in one executable
enable_testing()
add_executable(unit_tests
  tests/test_smoke.cpp
  tests/test_tensor.cpp
  tests/test_matvec.cpp
  tests/test_dense.cpp
  tests/test_load.cpp
  tests/test_mnist.cpp)
target_link_libraries(unit_tests PRIVATE tinynpu_core GTest::gtest_main)
target_compile_options(unit_tests PRIVATE -Wall -Wextra)
# so tests can find data/weights and data/sample from any folder
target_compile_definitions(unit_tests PRIVATE TNPU_DATA_DIR="${CMAKE_SOURCE_DIR}/data")
include(GoogleTest)
gtest_discover_tests(unit_tests)