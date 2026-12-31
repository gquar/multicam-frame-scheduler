cmake_minimum_required(VERSION 3.21)
project(multicam_frame_scheduler LANGUAGES CXX)

option(MFS_ENABLE_CUDA "Build the CUDA version (needs the NVIDIA CUDA toolkit)" OFF)
option(MFS_ENABLE_TORCH "Build the live program with the real detector" OFF)
file(GLOB MFS_FOUND_TORCH "${CMAKE_SOURCE_DIR}/.venv/lib/python3*/site-packages/torch")
set(MFS_TORCH_DIR "${MFS_FOUND_TORCH}" CACHE PATH "The torch folder inside a Python environment")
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
add_library(mfs src/cpu/block_matching.cpp src/cpu/shrink.cpp src/net/net.cpp
                src/net/shared_memory.cpp src/net/tcp_feed.cpp src/runtime/motion.cpp
                src/runtime/runtime.cpp src/runtime/scheduler.cpp src/runtime/trace.cpp)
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

if(MFS_ENABLE_TORCH)
  # PyTorch's own CMake files want the CUDA toolkit that it was built with. Linking its
  # libraries directly avoids that, since only their C++ interface is used here.
  find_library(MFS_TORCH_CPU torch_cpu PATHS ${MFS_TORCH_DIR}/lib NO_DEFAULT_PATH REQUIRED)
  find_library(MFS_C10 c10 PATHS ${MFS_TORCH_DIR}/lib NO_DEFAULT_PATH REQUIRED)
  find_library(MFS_TORCH_CUDA torch_cuda PATHS ${MFS_TORCH_DIR}/lib NO_DEFAULT_PATH)
  add_library(mfs_torch src/torch/detector.cpp)
  target_compile_features(mfs_torch PUBLIC cxx_std_20) # PyTorch's headers need it
  target_include_directories(mfs_torch SYSTEM PRIVATE ${MFS_TORCH_DIR}/include)
  target_link_libraries(mfs_torch PUBLIC mfs ${MFS_TORCH_CPU} ${MFS_C10})
  if(MFS_TORCH_CUDA)
    # Nothing here calls it by name, so the linker would leave it out. PyTorch also
    # brings its own CUDA runtime, which must not mix with the one inside mfs, so the
    # symbols from static libraries stay hidden.
    target_link_options(mfs_torch PUBLIC "LINKER:--allow-shlib-undefined"
      "LINKER:--no-as-needed" "LINKER:--exclude-libs,ALL")
    target_link_libraries(mfs_torch PUBLIC ${MFS_TORCH_CUDA})
  endif()
  add_executable(mfs_live_gpu apps/live_gpu.cpp)
  target_link_libraries(mfs_live_gpu PRIVATE mfs_torch)
  target_compile_options(mfs_live_gpu PRIVATE -Wall -Wextra)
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
add_executable(mfs_tests tests/block_matching_test.cpp tests/net_test.cpp
                         tests/runtime_test.cpp tests/shared_memory_test.cpp tests/shrink_test.cpp)
target_compile_definitions(mfs_tests PRIVATE MFS_TEST_DATA="${CMAKE_SOURCE_DIR}/tests/data")
target_link_libraries(mfs_tests PRIVATE mfs GTest::gtest_main)
target_compile_options(mfs_tests PRIVATE -Wall -Wextra)
gtest_discover_tests(mfs_tests DISCOVERY_MODE PRE_TEST)

add_executable(mfs_bench bench/block_matching_bench.cpp)
add_executable(mfs_shrink_bench bench/shrink_bench.cpp)
add_executable(mfs_ipc_bench bench/ipc_bench.cpp)
add_executable(mfs_live apps/live.cpp)
set(programs mfs_bench mfs_ipc_bench mfs_shrink_bench mfs_live)

# Cameras send JPEGs, so the programs that receive them need libjpeg.
find_package(JPEG)
if(JPEG_FOUND)
  add_library(mfs_jpeg src/net/jpeg.cpp)
  target_include_directories(mfs_jpeg PUBLIC include)
  target_link_libraries(mfs_jpeg PRIVATE JPEG::JPEG)
  target_compile_options(mfs_jpeg PRIVATE -Wall -Wextra)
  add_executable(mfs_live_tcp apps/live_tcp.cpp)
  target_link_libraries(mfs_live_tcp PRIVATE mfs_jpeg)
  list(APPEND programs mfs_live_tcp)
  target_sources(mfs_tests PRIVATE tests/jpeg_test.cpp)
  target_link_libraries(mfs_tests PRIVATE mfs_jpeg JPEG::JPEG)
  if(MFS_ENABLE_TORCH)
    add_executable(mfs_live_system apps/live_system.cpp)
    target_link_libraries(mfs_live_system PRIVATE mfs_jpeg mfs_torch)
    list(APPEND programs mfs_live_system)
  endif()
else()
  message(STATUS "libjpeg not found, so the programs for cameras over TCP are left out")
endif()

foreach(program ${programs})
  target_link_libraries(${program} PRIVATE mfs)
  target_compile_options(${program} PRIVATE -Wall -Wextra)
endforeach()
