#pragma once

#include <cstddef>
#include <cstdint>
#include <optional>
#include <string>
#include <vector>

#include "mfs/net.hpp"

// Pictures through memory that two processes on one computer share, so they are not
// copied through the operating system.
//
// The memory is split into slots with one picture each. A socket between the two carries
// only small messages: "there is a picture in slot 2" one way, and "slot 2 is free again"
// the other way. That does three jobs at once. It wakes the receiver, it makes sure that
// a slot is only read after it was written, and it closes when either process dies.
namespace mfs {

// A piece of shared memory. The receiver creates it and tells the sender its name.
class SharedSlots {
public:
    static SharedSlots create(int count, std::size_t slot_size);
    static SharedSlots open(const std::string& name, int count, std::size_t slot_size);
    ~SharedSlots();
    SharedSlots(SharedSlots&& other) noexcept;
    SharedSlots& operator=(SharedSlots&&) = delete;

    // Takes the name away, so that the system frees the memory once both processes have
    // ended, even if they crash. Call it when the sender has opened it. The memory itself
    // stays usable. Also done by the destructor of the one that created it.
    void remove_name();

    const std::string& name() const { return name_; }
    int count() const { return count_; }
    std::size_t slot_size() const { return slot_size_; }
    std::uint8_t* slot(int index) const { return memory_ + slot_size_ * index; }

private:
    SharedSlots(std::string name, int count, std::size_t slot_size, bool created);

    std::string name_;
    int count_;
    std::size_t slot_size_;
    std::uint8_t* memory_ = nullptr;
    bool has_name_ = false;  // and must remove it
};

// Every function below throws std::runtime_error if the connection fails or the other
// side breaks the rules.

class SharedSender {
public:
    SharedSender(const Socket& socket, const SharedSlots& slots);

    // A slot that the receiver doesn't use. Waits if there is none.
    int free_slot();
    // Hands over a slot from free_slot after the picture was written into it.
    void send(int slot, int camera, double captured_ms, std::size_t size);
    void send_end(int camera);

private:
    const Socket& socket_;
    const SharedSlots& slots_;
    std::vector<int> free_;
};

struct SharedPicture {
    int slot = 0;
    int camera = 0;
    double captured_ms = 0;
    const std::uint8_t* data = nullptr;  // valid until the slot is released
    std::size_t size = 0;
};

class SharedReceiver {
public:
    SharedReceiver(const Socket& socket, const SharedSlots& slots);

    // Waits for the next picture. Returns nothing if the camera says that it is done.
    std::optional<SharedPicture> receive();
    // Lets the sender use the slot again.
    void release(const SharedPicture& picture);

private:
    const Socket& socket_;
    const SharedSlots& slots_;
    std::vector<bool> in_use_;  // by the receiver
};

}  // namespace mfs
