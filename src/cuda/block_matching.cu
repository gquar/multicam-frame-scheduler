#include <algorithm>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <numeric>
#include <optional>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "../validate.hpp"
#include "mfs/block_matching.hpp"
#include "mfs/sad.hpp"

namespace mfs {

// Motions are numbered row by row: every dx for the smallest dy, then the next dy.
constexpr int kMotionsPerRow = kMotionMax - kMotionMin + 1;
constexpr int kMotionCount = kMotionsPerRow * kMotionsPerRow;

// Each thread tests 4 motions, so 256 threads cover all 1,024.
constexpr int kThreadsPerBlock = 256;

__device__ std::uint32_t block_score(const std::uint8_t* current, int current_x, int current_y,
                                     const std::uint8_t* previous, int previous_x, int previous_y,
                                     int width) {
    std::uint32_t total = 0;
    for (int y = 0; y < kBlockSize; y++) {
        for (int x = 0; x < kBlockSize; x++) {
            int iprev = (previous_y + y) * width + (previous_x + x);
            int icurr = (current_y + y) * width + (current_x + x);
            std::uint8_t prev_p = previous[iprev];
            std::uint8_t curr_p = current[icurr];

            total += absolute_difference(prev_p, curr_p);
        }
    }
    return total;
}

// Finds the best motion for one image block. Each thread block handles one image
// block, and its 256 threads test 4 motions each.
//
// positions[m] is the rank of motion m under the tie rule. results gets one
// packed winner per image block: (score << 16) | position.
__global__ void match_blocks_kernel(const std::uint8_t* previous, const std::uint8_t* current,
                                    int width, int height, const std::uint16_t* positions,
                                    std::uint32_t* results) {
    // the champion, shared by this thread block
    __shared__ std::uint32_t best;
    if (threadIdx.x == 0) {
        best = 0xFFFFFFFF;
    }
    __syncthreads();

    // the pixel corner of this thread block's image block
    int blocks_x = width / kBlockSize;
    int col = blockIdx.x % blocks_x;
    int row = blockIdx.x / blocks_x;
    int block_x = col * kBlockSize;
    int block_y = row * kBlockSize;

    // this thread's best so far, not shared
    std::uint32_t mine = 0xFFFFFFFF;

    for (int k = 0; k < 4; k++) {
        // neighboring threads test neighboring motions
        int m = threadIdx.x + blockDim.x * k;

        int dx = kMotionMin + m % kMotionsPerRow;
        int dy = kMotionMin + m / kMotionsPerRow;

        // where the block was before it moved; skip it if outside the previous frame
        int previous_x = block_x - dx;
        int previous_y = block_y - dy;

        if ((previous_x < 0 || previous_x + kBlockSize > width) ||
            (previous_y < 0 || previous_y + kBlockSize > height)) {
            continue;
        }

        std::uint32_t score =
            block_score(current, block_x, block_y, previous, previous_x, previous_y, width);

        std::uint32_t packed = (score << 16) | positions[m];
        if (packed < mine) {
            mine = packed;
        }
    }

    // offer this thread's best to the shared champion
    atomicMin(&best, mine);

    __syncthreads();
    if (threadIdx.x == 0) {
        results[blockIdx.x] = best;
    }
}

// Pixels per side of the search area: everything the motions of one image block
// can reach in the previous frame.
constexpr int kSearchSize = kBlockSize + kMotionsPerRow - 1;

// Like block_score, but reads the copies in shared memory. (match_col, match_row)
// is the top-left corner of the match inside the search area.
__device__ std::uint32_t shared_block_score(const std::uint8_t* block, const std::uint8_t* search,
                                            int match_col, int match_row) {
    std::uint32_t total = 0;
    for (int y = 0; y < kBlockSize; y++) {
        for (int x = 0; x < kBlockSize; x++) {
            int iprev = (match_row + y) * kSearchSize + (match_col + x);
            int icurr = y * kBlockSize + x;

            total += absolute_difference(search[iprev], block[icurr]);
        }
    }
    return total;
}

// The same search as match_blocks_kernel, but each thread block first copies the
// pixels it needs into shared memory.
__global__ void match_blocks_shared_kernel(const std::uint8_t* previous,
                                           const std::uint8_t* current, int width, int height,
                                           const std::uint16_t* positions, std::uint32_t* results) {
    // one copy of each for the whole thread block
    __shared__ std::uint32_t best;
    __shared__ std::uint8_t block[kBlockSize * kBlockSize];
    __shared__ std::uint8_t search[kSearchSize * kSearchSize];

    if (threadIdx.x == 0) {
        best = 0xFFFFFFFF;
    }

    // the pixel corner of this thread block's image block
    int blocks_x = width / kBlockSize;
    int block_x = (blockIdx.x % blocks_x) * kBlockSize;
    int block_y = (blockIdx.x / blocks_x) * kBlockSize;

    // the frame pixel that goes in search[0]; can be outside the frame
    int search_left = block_x - kMotionMax;
    int search_top = block_y - kMotionMax;

    // copy the current block, one pixel per thread
    static_assert(kThreadsPerBlock == kBlockSize * kBlockSize);
    int t = threadIdx.x;
    int block_col = t % kBlockSize;
    int block_row = t / kBlockSize;
    block[t] = current[(block_y + block_row) * width + (block_x + block_col)];

    // copy the search area, every 256th pixel per thread
    for (int i = t; i < kSearchSize * kSearchSize; i += blockDim.x) {
        int frame_x = search_left + i % kSearchSize;
        int frame_y = search_top + i / kSearchSize;

        // no motion tested below uses a pixel outside the frame
        if (frame_x < 0 || frame_x >= width || frame_y < 0 || frame_y >= height) {
            continue;
        }
        search[i] = previous[frame_y * width + frame_x];
    }

    // a thread's motions use pixels that other threads copied
    __syncthreads();

    // this thread's best so far, not shared
    std::uint32_t mine = 0xFFFFFFFF;

    for (int k = 0; k < 4; k++) {
        int m = threadIdx.x + blockDim.x * k;

        int dx = kMotionMin + m % kMotionsPerRow;
        int dy = kMotionMin + m / kMotionsPerRow;

        int previous_x = block_x - dx;
        int previous_y = block_y - dy;

        if ((previous_x < 0 || previous_x + kBlockSize > width) ||
            (previous_y < 0 || previous_y + kBlockSize > height)) {
            continue;
        }

        // where the match starts inside the search area
        int match_col = previous_x - search_left;
        int match_row = previous_y - search_top;

        std::uint32_t score = shared_block_score(block, search, match_col, match_row);

        std::uint32_t packed = (score << 16) | positions[m];
        if (packed < mine) {
            mine = packed;
        }
    }

    atomicMin(&best, mine);

    __syncthreads();
    if (threadIdx.x == 0) {
        results[blockIdx.x] = best;
    }
}

// The packed kernel reads four pixels at a time, as one 32-bit word. Rows of its
// search area are padded from 47 to 48 pixels so that each starts on a new word.
constexpr int kPixelsPerWord = 4;
constexpr int kBlockWords = kBlockSize / kPixelsPerWord;
constexpr int kSearchWords = (kSearchSize + kPixelsPerWord - 1) / kPixelsPerWord;

// Like shared_block_score, but compares four pixels at a time.
__device__ std::uint32_t packed_block_score(const std::uint32_t* block, const std::uint32_t* search,
                                            int match_col, int match_row) {
    // a match can start partway through a word
    int first_word = match_col / kPixelsPerWord;
    int shift_bits = 8 * (match_col % kPixelsPerWord);

    std::uint32_t total = 0;
    for (int y = 0; y < kBlockSize; y++) {
        const std::uint32_t* row = search + (match_row + y) * kSearchWords + first_word;
        std::uint32_t left = row[0];
        for (int w = 0; w < kBlockWords; w++) {
            // the four pixels we need are split between two neighboring words
            std::uint32_t right = row[w + 1];
            std::uint32_t four = __funnelshift_r(left, right, shift_bits);

            total += __vsadu4(four, block[y * kBlockWords + w]);
            left = right;
        }
    }
    return total;
}

// The same search as match_blocks_shared_kernel, with four pixels per comparison.
__global__ void match_blocks_packed_kernel(const std::uint8_t* previous,
                                           const std::uint8_t* current, int width, int height,
                                           const std::uint16_t* positions, std::uint32_t* results) {
    // one copy of each for the whole thread block
    __shared__ std::uint32_t best;
    __shared__ std::uint32_t block[kBlockSize * kBlockWords];
    __shared__ std::uint32_t search[kSearchSize * kSearchWords];

    if (threadIdx.x == 0) {
        best = 0xFFFFFFFF;
    }

    // the pixel corner of this thread block's image block
    int blocks_x = width / kBlockSize;
    int block_x = (blockIdx.x % blocks_x) * kBlockSize;
    int block_y = (blockIdx.x / blocks_x) * kBlockSize;

    // the frame pixel that goes first in the search area; can be outside the frame
    int search_left = block_x - kMotionMax;
    int search_top = block_y - kMotionMax;

    // fill the words one pixel at a time
    auto* block_pixels = reinterpret_cast<std::uint8_t*>(block);
    auto* search_pixels = reinterpret_cast<std::uint8_t*>(search);

    static_assert(kThreadsPerBlock == kBlockSize * kBlockSize);
    int t = threadIdx.x;
    int block_col = t % kBlockSize;
    int block_row = t / kBlockSize;
    block_pixels[t] = current[(block_y + block_row) * width + (block_x + block_col)];

    for (int i = t; i < kSearchSize * kSearchSize; i += blockDim.x) {
        int col = i % kSearchSize;
        int row = i / kSearchSize;
        int frame_x = search_left + col;
        int frame_y = search_top + row;

        // no motion tested below uses a pixel outside the frame
        if (frame_x < 0 || frame_x >= width || frame_y < 0 || frame_y >= height) {
            continue;
        }
        search_pixels[row * kSearchWords * kPixelsPerWord + col] =
            previous[frame_y * width + frame_x];
    }

    // a thread's motions use pixels that other threads copied
    __syncthreads();

    // this thread's best so far, not shared
    std::uint32_t mine = 0xFFFFFFFF;

    for (int k = 0; k < 4; k++) {
        int m = threadIdx.x + blockDim.x * k;

        int dx = kMotionMin + m % kMotionsPerRow;
        int dy = kMotionMin + m / kMotionsPerRow;

        int previous_x = block_x - dx;
        int previous_y = block_y - dy;

        if ((previous_x < 0 || previous_x + kBlockSize > width) ||
            (previous_y < 0 || previous_y + kBlockSize > height)) {
            continue;
        }

        // where the match starts inside the search area
        int match_col = previous_x - search_left;
        int match_row = previous_y - search_top;

        std::uint32_t score = packed_block_score(block, search, match_col, match_row);

        std::uint32_t packed = (score << 16) | positions[m];
        if (packed < mine) {
            mine = packed;
        }
    }

    atomicMin(&best, mine);

    __syncthreads();
    if (threadIdx.x == 0) {
        results[blockIdx.x] = best;
    }
}

// Lists the motion numbers in tie-rule order: shortest motion first, then
// smallest dy, then smallest dx.
std::vector<int> motions_in_tie_order() {
    std::vector<int> order(kMotionCount);
    std::iota(order.begin(), order.end(), 0);  // 0, 1, 2, ...

    const auto squared_length = [](int m) {
        const int dx = kMotionMin + m % kMotionsPerRow;
        const int dy = kMotionMin + m / kMotionsPerRow;
        return dx * dx + dy * dy;
    };
    // A stable sort keeps equal lengths in their original order, which is already
    // by dy and then dx.
    std::stable_sort(order.begin(), order.end(),
                     [&](int a, int b) { return squared_length(a) < squared_length(b); });
    return order;
}

// Turns that list around: positions[m] is the place of motion m in the order.
std::vector<std::uint16_t> tie_positions(const std::vector<int>& order) {
    std::vector<std::uint16_t> positions(order.size());
    for (int i = 0; i < kMotionCount; i++) {
        positions[order[i]] = static_cast<std::uint16_t>(i);
    }
    return positions;
}

// CUDA calls report problems only through the code they return. This turns a
// failure into an exception that says which step went wrong.
void check(cudaError_t error, const char* step) {
    if (error != cudaSuccess) {
        throw std::runtime_error(std::string("CUDA failed to ") + step + ": " +
                                 cudaGetErrorString(error));
    }
}

// Times each step of a call, or does nothing if timings is null.
class StepTimer {
public:
    explicit StepTimer(CudaTimings* timings) : timings_(timings) {
        if (timings_ != nullptr) {
            *timings_ = {};
        }
    }

    // Adds the time since the last call to `step`.
    void end_step(double CudaTimings::* step) {
        if (timings_ == nullptr) {
            return;
        }
        // GPU work can still be running after the call that started it returns
        check(cudaDeviceSynchronize(), "wait for the GPU");
        const auto now = std::chrono::steady_clock::now();
        timings_->*step += std::chrono::duration<double, std::milli>(now - start_).count();
        start_ = now;
    }

private:
    CudaTimings* timings_;
    std::chrono::steady_clock::time_point start_ = std::chrono::steady_clock::now();
};

// An array in GPU memory that is freed when this object is destroyed, including
// when an exception is thrown.
template <typename T>
class GpuArray {
public:
    GpuArray() = default;
    GpuArray(const GpuArray&) = delete;
    GpuArray& operator=(const GpuArray&) = delete;

    ~GpuArray() {
        if (data_ != nullptr) {
            cudaFree(data_);  // a destructor must not throw, so a failure is ignored
        }
    }

    // Call once. `step` says what the memory is for, in case this fails.
    void reserve(std::size_t count, const char* step) {
        check(cudaMalloc(&data_, count * sizeof(T)), step);
    }

    // Frees the memory early, so that a failure can be reported.
    void release(const char* step) { check(cudaFree(std::exchange(data_, nullptr)), step); }

    T* get() const { return data_; }

    void swap(GpuArray& other) noexcept { std::swap(data_, other.data_); }

private:
    T* data_ = nullptr;
};

// Everything needed to match frames of one size: the GPU memory and the tie-rule
// tables. Both the one-call functions and CudaMotionEstimator use it.
class BlockMatcher {
public:
    BlockMatcher(int width, int height, CudaVersion version, StepTimer& timer)
        : width_(width),
          height_(height),
          version_(version),
          order_(motions_in_tie_order()),
          results_(static_cast<std::size_t>(width / kBlockSize) * (height / kBlockSize)) {
        const std::vector<std::uint16_t> positions = tie_positions(order_);
        timer.end_step(&CudaTimings::prepare_ms);

        const std::size_t pixels = static_cast<std::size_t>(width) * height;
        gpu_previous_.reserve(pixels, "reserve memory for the previous frame");
        gpu_current_.reserve(pixels, "reserve memory for the current frame");
        gpu_positions_.reserve(positions.size(), "reserve memory for the positions table");
        gpu_results_.reserve(results_.size(), "reserve memory for the results");
        timer.end_step(&CudaTimings::reserve_ms);

        check(cudaMemcpy(gpu_positions_.get(), positions.data(),
                         positions.size() * sizeof(std::uint16_t), cudaMemcpyHostToDevice),
              "copy the positions table");
        timer.end_step(&CudaTimings::copy_in_ms);
    }

    int width() const { return width_; }
    int height() const { return height_; }

    // Copies a frame into the current slot.
    void copy_in(const Frame& frame, StepTimer& timer) {
        check(cudaMemcpy(gpu_current_.get(), frame.pixels.data(), frame.pixels.size(),
                         cudaMemcpyHostToDevice),
              "copy a frame");
        timer.end_step(&CudaTimings::copy_in_ms);
    }

    // Makes the current frame the previous one. Only the pointers change places, so
    // no pixels are copied. The next copy_in overwrites the older frame.
    void keep_as_previous() noexcept { gpu_previous_.swap(gpu_current_); }

    // Compares the current slot with the previous one.
    MotionField match(StepTimer& timer) {
        start_kernel();
        timer.end_step(&CudaTimings::kernel_ms);

        // copy the answers back; this waits for the kernel to finish
        check(cudaMemcpy(results_.data(), gpu_results_.get(),
                         results_.size() * sizeof(std::uint32_t), cudaMemcpyDeviceToHost),
              "copy the results back");
        timer.end_step(&CudaTimings::copy_out_ms);

        MotionField field = unpack_results();
        timer.end_step(&CudaTimings::unpack_ms);
        return field;
    }

    // Frees the GPU memory now, reporting any failure. The object can't be used after.
    void release(StepTimer& timer) {
        gpu_previous_.release("free the previous frame");
        gpu_current_.release("free the current frame");
        gpu_positions_.release("free the positions table");
        gpu_results_.release("free the results");
        timer.end_step(&CudaTimings::release_ms);
    }

private:
    void start_kernel() {
        // one thread block per image block
        const int block_count = static_cast<int>(results_.size());
        const std::uint8_t* previous = gpu_previous_.get();
        const std::uint8_t* current = gpu_current_.get();
        const std::uint16_t* positions = gpu_positions_.get();
        std::uint32_t* results = gpu_results_.get();
        switch (version_) {
            case CudaVersion::kGlobalMemory:
                match_blocks_kernel<<<block_count, kThreadsPerBlock>>>(previous, current, width_,
                                                                       height_, positions, results);
                break;
            case CudaVersion::kSharedMemory:
                match_blocks_shared_kernel<<<block_count, kThreadsPerBlock>>>(
                    previous, current, width_, height_, positions, results);
                break;
            case CudaVersion::kPackedPixels:
                match_blocks_packed_kernel<<<block_count, kThreadsPerBlock>>>(
                    previous, current, width_, height_, positions, results);
                break;
        }
        check(cudaGetLastError(), "start the kernel");
    }

    MotionField unpack_results() const {
        MotionField field;
        field.blocks_x = width_ / kBlockSize;
        field.blocks_y = height_ / kBlockSize;
        for (std::uint32_t packed : results_) {
            const std::uint32_t position = packed & 0xFFFF;
            const int m = order_[position];

            MotionVector motion;
            motion.dx = static_cast<std::int16_t>(kMotionMin + m % kMotionsPerRow);
            motion.dy = static_cast<std::int16_t>(kMotionMin + m / kMotionsPerRow);
            motion.score = packed >> 16;
            field.vectors.push_back(motion);
        }
        return field;
    }

    int width_;
    int height_;
    CudaVersion version_;
    std::vector<int> order_;              // motion numbers in tie-rule order
    std::vector<std::uint32_t> results_;  // packed winners, copied back from the GPU
    GpuArray<std::uint8_t> gpu_previous_;
    GpuArray<std::uint8_t> gpu_current_;
    GpuArray<std::uint16_t> gpu_positions_;
    GpuArray<std::uint32_t> gpu_results_;
};

// Does the work for both one-call functions.
MotionField run_block_matching(const Frame& previous, const Frame& current, CudaVersion version,
                               CudaTimings* timings) {
    StepTimer timer(timings);
    validate_frames(previous, current);

    BlockMatcher matcher(current.width, current.height, version, timer);
    matcher.copy_in(previous, timer);
    matcher.keep_as_previous();
    matcher.copy_in(current, timer);
    MotionField field = matcher.match(timer);
    matcher.release(timer);
    return field;
}

MotionField match_blocks_cuda(const Frame& previous, const Frame& current, CudaVersion version) {
    return run_block_matching(previous, current, version, nullptr);
}

MotionField match_blocks_cuda_timed(const Frame& previous, const Frame& current,
                                    CudaTimings& timings, CudaVersion version) {
    return run_block_matching(previous, current, version, &timings);
}

class CudaMotionEstimator::State {
public:
    State(int width, int height, CudaVersion version, StepTimer timer)
        : matcher_(width, height, version, timer) {}

    std::optional<MotionField> add_frame(const Frame& frame, CudaTimings* timings) {
        StepTimer timer(timings);
        validate_frame(frame, matcher_.width(), matcher_.height());
        matcher_.copy_in(frame, timer);

        std::optional<MotionField> field;
        if (has_previous_) {
            field = matcher_.match(timer);
        }
        // Last, so that a failure above leaves the previous frame in place.
        matcher_.keep_as_previous();
        has_previous_ = true;
        return field;
    }

private:
    BlockMatcher matcher_;
    bool has_previous_ = false;
};

CudaMotionEstimator::CudaMotionEstimator(int width, int height, CudaVersion version) {
    validate_size(width, height);
    state_ = std::make_unique<State>(width, height, version, StepTimer(nullptr));
}

// These are here because only this file knows how to destroy a State.
CudaMotionEstimator::~CudaMotionEstimator() = default;
CudaMotionEstimator::CudaMotionEstimator(CudaMotionEstimator&& other) noexcept = default;
CudaMotionEstimator& CudaMotionEstimator::operator=(CudaMotionEstimator&& other) noexcept = default;

std::optional<MotionField> CudaMotionEstimator::add_frame(const Frame& frame) {
    return state_->add_frame(frame, nullptr);
}

std::optional<MotionField> CudaMotionEstimator::add_frame_timed(const Frame& frame,
                                                                CudaTimings& timings) {
    return state_->add_frame(frame, &timings);
}

}  // namespace mfs
