#pragma once

#include <cstdint>

// Lets one function compile for both the CPU and the GPU.
#if defined(__CUDACC__)
#define MFS_HOST_DEVICE __host__ __device__
#else
#define MFS_HOST_DEVICE
#endif

namespace mfs {

// Distance between two brightness values: |a - b|.
MFS_HOST_DEVICE inline std::uint32_t absolute_difference(std::uint8_t a, std::uint8_t b) {
    return (a > b) ? a - b : b - a;
}

}  // namespace mfs
