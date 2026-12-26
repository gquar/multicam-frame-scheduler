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
//
// STUB: not implemented. Always returns 0 for now.
MFS_HOST_DEVICE inline std::uint32_t absolute_difference([[maybe_unused]] std::uint8_t a,
                                                         [[maybe_unused]] std::uint8_t b) {
    return 0;
}

}  // namespace mfs
