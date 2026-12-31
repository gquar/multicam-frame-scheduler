#pragma once

#include <chrono>
#include <cstddef>
#include <cstdint>
#include <optional>
#include <string>
#include <utility>
#include <vector>

// Pictures over TCP. TCP carries a stream of bytes with no marks between messages, so
// each picture is sent as a header of fixed size, followed by as many bytes as the
// header says. All numbers are sent with the highest byte first:
//
//   4 bytes  "MFS1"
//   4 bytes  camera
//   8 bytes  capture time in microseconds since the start
//   4 bytes  size of the picture in bytes
//   ...      the picture, as a JPEG
//
// A size of 0 means that the camera is done. Without this, a camera that crashes between
// two pictures would look the same as one that finished: both close the connection.
//
// Nothing is encrypted and nobody is asked who they are, so listeners only accept
// connections from the same computer.
//
// Every function here throws std::runtime_error if the connection fails.
namespace mfs {

inline constexpr std::size_t kHeaderSize = 20;
inline constexpr std::size_t kMaxPictureSize = 32 * 1024 * 1024;

// Owns one connection and closes it when destroyed.
class Socket {
public:
    explicit Socket(int descriptor) : descriptor_(descriptor) {}
    ~Socket();
    Socket(Socket&& other) noexcept : descriptor_(std::exchange(other.descriptor_, -1)) {}
    Socket& operator=(Socket&& other) noexcept {
        std::swap(descriptor_, other.descriptor_);
        return *this;
    }

    int descriptor() const { return descriptor_; }

    // Receiving fails if nothing arrives for this long. 0 waits forever.
    void set_timeout(std::chrono::milliseconds limit);
    // Ends the connection in both directions, which also wakes a thread that is waiting
    // to receive. Can be called from any thread.
    void shut_down();

private:
    int descriptor_;
};

class Listener {
public:
    explicit Listener(int port = 0);  // 0 picks a free port
    int port() const { return port_; }
    Socket accept(std::chrono::milliseconds limit);

private:
    Socket socket_;
    int port_ = 0;
};

Socket connect_to_this_computer(int port);

void send_all(const Socket& socket, const void* data, std::size_t size);

// Fills all of data. Returns false if the other side closed the connection before the
// first byte, and throws if it closed partway.
bool receive_all(const Socket& socket, void* data, std::size_t size);

struct PictureMessage {
    int camera = 0;
    double captured_ms = 0;
    std::vector<std::uint8_t> jpeg;
};

void send_picture(const Socket& socket, const PictureMessage& message);

void send_end(const Socket& socket, int camera);

// Waits for one whole picture. Returns nothing if the camera says that it is done, and
// throws if the connection closes before that or something else arrives.
std::optional<PictureMessage> receive_picture(const Socket& socket);

}  // namespace mfs
