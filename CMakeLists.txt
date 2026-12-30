cmake_minimum_required(VERSION 3.21)
project(multicam_frame_scheduler LANGUAGES CXX)

option(MFS_ENABLE_CUDA "Build the CUDA version (needs the NVIDIA CUDA toolkit)" OFF)
option(MFS_SANITIZE "Stop on memory errors and undefined behavior (slower)" OFF)
option(MFS_SANITIZE_THREADS "Stop on data races (slower, not with MFS_SANITIZE)" OFF)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

if(MFS_SANITIZE)
  add_compile_options($<$<COMPILE_LANGUAGE:CXX>:-fsanitize=address,undefined>
                      $<$<COMPILE_LANGUAGE:CXX>:-fno-omit-frame-pointer>)
  add_link_options(-fsanitize=address,undefined)
endif()

if(MFS_SANITIZE_THREADS)
  add_compile_options($<$<COMPILE_LANGUAGE:CXX>:-fsanitize=thread>)
  add_link_options(-fsanitize=thread)
endif()

find_package(Threads REQUIRED)
add_library(mfs src/cpu/block_matching.cpp src/cpu/shrink.cpp src/runtime/runtime.cpp
                src/runtime/scheduler.cpp src/runtime/trace.cpp)
target_link_libraries(mfs PUBLIC Threads::Threads)
target_include_directories(mfs PUBLIC include)
target_compile_options(mfs PRIVATE $<$<COMPILE_LANGUAGE:CXX>:-Wall -Wextra>)

if(MFS_ENABLE_CUDA)
  set(CMAKE_CUDA_STANDARD 17)
  set(CMAKE_CUDA_STANDARD_REQUIRED ON)
  enable_language(CUDA)
  target_sources(mfs PRIVATE src/cuda/block_matching.cu)
  target_compile_definitions(mfs PUBLIC MFS_ENABLE_CUDA)
endif()

include(FetchContent)
FetchContent_Declare(
  googletest
  GIT_REPOSITORY https://github.com/google/googletest.git
  GIT_TAG 52eb8108c5bdec04579160ae17225d66034bd723 # v1.17.0
)
set(INSTALL_GTEST OFF CACHE BOOL "" FORCE)
FetchContent_MakeAvailable(googletest)

enable_testing()
include(GoogleTest)
add_executable(mfs_tests tests/block_matching_test.cpp tests/runtime_test.cpp
                         tests/shrink_test.cpp)
target_compile_definitions(mfs_tests PRIVATE MFS_TEST_DATA="${CMAKE_SOURCE_DIR}/tests/data")
target_link_libraries(mfs_tests PRIVATE mfs GTest::gtest_main)
target_compile_options(mfs_tests PRIVATE -Wall -Wextra)
gtest_discover_tests(mfs_tests DISCOVERY_MODE PRE_TEST)

add_executable(mfs_bench bench/block_matching_bench.cpp)
add_executable(mfs_shrink_bench bench/shrink_bench.cpp)
add_executable(mfs_live apps/live.cpp)
foreach(program mfs_bench mfs_shrink_bench mfs_live)
  target_link_libraries(${program} PRIVATE mfs)
  target_compile_options(${program} PRIVATE -Wall -Wextra)
endforeach()
