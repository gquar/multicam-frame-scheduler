cmake_minimum_required(VERSION 3.21)
project(multicam_frame_scheduler LANGUAGES CXX)

option(MFS_ENABLE_CUDA "Build the CUDA version (needs the NVIDIA CUDA toolkit)" OFF)
option(MFS_SANITIZE "Stop on memory errors and undefined behavior (slower)" OFF)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

if(MFS_SANITIZE)
  add_compile_options($<$<COMPILE_LANGUAGE:CXX>:-fsanitize=address,undefined>
                      $<$<COMPILE_LANGUAGE:CXX>:-fno-omit-frame-pointer>)
  add_link_options(-fsanitize=address,undefined)
endif()

add_library(mfs src/cpu/block_matching.cpp src/cpu/shrink.cpp)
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
add_executable(mfs_tests tests/block_matching_test.cpp tests/shrink_test.cpp)
target_link_libraries(mfs_tests PRIVATE mfs GTest::gtest_main)
target_compile_options(mfs_tests PRIVATE -Wall -Wextra)
gtest_discover_tests(mfs_tests DISCOVERY_MODE PRE_TEST)

add_executable(mfs_bench bench/block_matching_bench.cpp)
add_executable(mfs_shrink_bench bench/shrink_bench.cpp)
foreach(bench mfs_bench mfs_shrink_bench)
  target_link_libraries(${bench} PRIVATE mfs)
  target_compile_options(${bench} PRIVATE -Wall -Wextra)
endforeach()
