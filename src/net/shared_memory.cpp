#include "mfs/shared_memory.hpp"

#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

#include <array>
#include <cerrno>
#include <cstring>
#include <random>
#include <stdexcept>
#include <system_error>
#include <utility>

namespace mfs {

namespace {

// Both processes run on one computer, so the numbers need no agreed byte order.
struct Ready {
    double captured_ms;
    std::uint64_t size;  // 0 means that the camera is done
    std::int32_t slot;
    std::int32_t camera;
};

[[noreturn]] void fail(const std::string& what) {
    throw std::system_error(errno, std::generic_category(), what);
}

std::string random_name() {
    std::random_device random;
    return "/mfs-" + std::to_string(random()) + "-" + std::to_string(getpid());  // 31 at most
}

}  // namespace

SharedSlots::SharedSlots(std::string name, int count, std::size_t slot_size, bool created)
    : name_(std::move(name)), count_(count), slot_size_(slot_size) {
    if (count < 1 || slot_size < 1) {
        throw std::invalid_argument("shared memory needs at least one slot");
    }
    const std::size_t total = slot_size * static_cast<std::size_t>(count);
    // Only this user may open it, and creating fails if the name is taken.
    const int flags = created ? O_CREAT | O_EXCL | O_RDWR : O_RDWR;
    const int descriptor = shm_open(name_.c_str(), flags, S_IRUSR | S_IWUSR);
    if (descriptor < 0) {
        fail("can't open shared memory");
    }
    has_name_ = created;
    struct stat info{};
    const bool sized = created ? ftruncate(descriptor, static_cast<off_t>(total)) == 0
                               : fstat(descriptor, &info) == 0;
    // Using memory past the end would crash, so check that there is enough.
    if (!sized || (!created && static_cast<std::size_t>(info.st_size) < total)) {
        close(descriptor);
        remove_name();
        throw std::runtime_error("the shared memory has the wrong size");
    }
    void* memory = mmap(nullptr, total, PROT_READ | PROT_WRITE, MAP_SHARED, descriptor, 0);
    close(descriptor);  // the memory stays
    if (memory == MAP_FAILED) {
        remove_name();
        throw std::runtime_error("can't use the shared memory");
    }
    memory_ = static_cast<std::uint8_t*>(memory);
}

SharedSlots SharedSlots::create(int count, std::size_t slot_size) {
    return SharedSlots(random_name(), count, slot_size, true);
}

SharedSlots SharedSlots::open(const std::string& name, int count, std::size_t slot_size) {
    return SharedSlots(name, count, slot_size, false);
}

SharedSlots::SharedSlots(SharedSlots&& other) noexcept
    : name_(other.name_),
      count_(other.count_),
      slot_size_(other.slot_size_),
      memory_(std::exchange(other.memory_, nullptr)),
      has_name_(std::exchange(other.has_name_, false)) {}

SharedSlots::~SharedSlots() {
    if (memory_ != nullptr) {
        munmap(memory_, slot_size_ * static_cast<std::size_t>(count_));
    }
    remove_name();
}

void SharedSlots::remove_name() {
    if (std::exchange(has_name_, false)) {
        shm_unlink(name_.c_str());
    }
}

SharedSender::SharedSender(const Socket& socket, const SharedSlots& slots)
    : socket_(socket), slots_(slots) {
    for (int i = slots.count() - 1; i >= 0; i--) {
        free_.push_back(i);
    }
}

int SharedSender::free_slot() {
    if (free_.empty()) {
        std::int32_t slot = 0;
        if (!receive_all(socket_, &slot, sizeof(slot))) {
            throw std::runtime_error("the receiver closed the connection");
        }
        if (slot < 0 || slot >= slots_.count()) {
            throw std::runtime_error("the receiver released a slot that doesn't exist");
        }
        free_.push_back(slot);
    }
    const int slot = free_.back();
    free_.pop_back();
    return slot;
}

void SharedSender::send(int slot, int camera, double captured_ms, std::size_t size) {
    if (size == 0 || size > slots_.slot_size()) {
        throw std::runtime_error("a picture can't have this size");
    }
    const Ready message{captured_ms, size, slot, camera};
    send_all(socket_, &message, sizeof(message));
}

void SharedSender::send_end(int camera) {
    const Ready message{0, 0, 0, camera};
    send_all(socket_, &message, sizeof(message));
}

SharedReceiver::SharedReceiver(const Socket& socket, const SharedSlots& slots)
    : socket_(socket), slots_(slots), in_use_(slots.count(), false) {}

std::optional<SharedPicture> SharedReceiver::receive() {
    Ready message{};
    if (!receive_all(socket_, &message, sizeof(message))) {
        throw std::runtime_error("the connection closed before the camera was done");
    }
    if (message.size == 0) {
        return std::nullopt;
    }
    // Reading outside the slot could crash this process, so never trust these.
    if (message.slot < 0 || message.slot >= slots_.count() || in_use_[message.slot] ||
        message.size > slots_.slot_size()) {
        throw std::runtime_error("the camera sent a slot or size that can't be right");
    }
    in_use_[message.slot] = true;
    return SharedPicture{message.slot, message.camera, message.captured_ms,
                         slots_.slot(message.slot), message.size};
}

void SharedReceiver::release(const SharedPicture& picture) {
    in_use_.at(picture.slot) = false;
    const std::int32_t slot = picture.slot;
    send_all(socket_, &slot, sizeof(slot));
}

}  // namespace mfs
