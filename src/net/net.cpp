#include "mfs/net.hpp"

#include <arpa/inet.h>
#include <netinet/in.h>
#include <netinet/tcp.h>
#include <poll.h>
#include <sys/socket.h>
#include <sys/time.h>
#include <unistd.h>

#include <algorithm>
#include <array>
#include <cerrno>
#include <cmath>
#include <stdexcept>
#include <system_error>

namespace mfs {

namespace {

constexpr std::uint32_t kMagic = 0x4D465331;  // "MFS1"

[[noreturn]] void fail(const std::string& what) {
    throw std::system_error(errno, std::generic_category(), what);  // adds the reason
}

void set_option(int descriptor, int level, int name, int value) {
    if (setsockopt(descriptor, level, name, &value, sizeof(value)) != 0) {
        fail("can't set up a connection");
    }
}

// Sending to a closed connection should be an error, not a signal that ends the program.
#if defined(MSG_NOSIGNAL)
constexpr int kSendFlags = MSG_NOSIGNAL;
void avoid_signals(int) {}
#else
constexpr int kSendFlags = 0;
void avoid_signals(int descriptor) { set_option(descriptor, SOL_SOCKET, SO_NOSIGPIPE, 1); }
#endif

Socket open_socket() {
    const int descriptor = socket(AF_INET, SOCK_STREAM, 0);
    if (descriptor < 0) {
        fail("can't open a socket");
    }
    return Socket(descriptor);
}

sockaddr_in this_computer(int port) {
    sockaddr_in address{};
    address.sin_family = AF_INET;
    address.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
    address.sin_port = htons(static_cast<std::uint16_t>(port));
    return address;
}

void write_number(std::uint8_t* to, std::uint64_t value, int bytes) {
    for (int i = bytes - 1; i >= 0; i--) {
        to[i] = static_cast<std::uint8_t>(value);  // the lowest byte that is left
        value >>= 8;
    }
}

std::uint64_t read_number(const std::uint8_t* from, int bytes) {
    std::uint64_t value = 0;
    for (int i = 0; i < bytes; i++) {
        value = value << 8 | from[i];
    }
    return value;
}

}  // namespace

Socket::~Socket() {
    if (descriptor_ >= 0) {
        close(descriptor_);
    }
}

void Socket::set_timeout(std::chrono::milliseconds limit) {
    timeval time{};
    time.tv_sec = static_cast<decltype(time.tv_sec)>(limit.count() / 1000);
    time.tv_usec = static_cast<decltype(time.tv_usec)>(limit.count() % 1000 * 1000);
    if (setsockopt(descriptor_, SOL_SOCKET, SO_RCVTIMEO, &time, sizeof(time)) != 0) {
        fail("can't set a time limit");
    }
}

void Socket::shut_down() { shutdown(descriptor_, SHUT_RDWR); }

Listener::Listener(int port) : socket_(open_socket()) {
    const int descriptor = socket_.descriptor();
    set_option(descriptor, SOL_SOCKET, SO_REUSEADDR, 1);  // so a restart can use the port again
    sockaddr_in address = this_computer(port);
    socklen_t size = sizeof(address);
    if (bind(descriptor, reinterpret_cast<const sockaddr*>(&address), size) != 0 ||
        listen(descriptor, SOMAXCONN) != 0 ||
        getsockname(descriptor, reinterpret_cast<sockaddr*>(&address), &size) != 0) {
        fail("can't listen");
    }
    port_ = ntohs(address.sin_port);
}

Socket Listener::accept(std::chrono::milliseconds limit) {
    const auto end = std::chrono::steady_clock::now() + limit;
    pollfd waiting{socket_.descriptor(), POLLIN, 0};
    while (true) {
        const auto left = std::chrono::duration_cast<std::chrono::milliseconds>(
            end - std::chrono::steady_clock::now());
        const int ready = poll(&waiting, 1, static_cast<int>(std::max<long long>(left.count(), 0)));
        if (ready > 0) {
            break;
        }
        if (ready == 0) {
            throw std::runtime_error("nobody connected in time");
        }
        if (errno != EINTR) {
            fail("can't wait for a connection");
        }
    }
    Socket connection(::accept(socket_.descriptor(), nullptr, nullptr));
    if (connection.descriptor() < 0) {
        fail("can't accept a connection");
    }
    avoid_signals(connection.descriptor());
    return connection;
}

Socket connect_to_this_computer(int port) {
    Socket connection = open_socket();
    avoid_signals(connection.descriptor());
    set_option(connection.descriptor(), IPPROTO_TCP, TCP_NODELAY, 1);  // don't wait to send more
    const sockaddr_in address = this_computer(port);
    if (connect(connection.descriptor(), reinterpret_cast<const sockaddr*>(&address),
                sizeof(address)) != 0) {
        fail("can't connect");
    }
    return connection;
}

void send_all(const Socket& socket, const void* data, std::size_t size) {
    const auto* next = static_cast<const std::uint8_t*>(data);
    while (size > 0) {
        const ssize_t sent = send(socket.descriptor(), next, size, kSendFlags);
        if (sent < 0) {
            if (errno == EINTR) {
                continue;
            }
            fail("can't send");
        }
        next += sent;  // the system may take only a part
        size -= static_cast<std::size_t>(sent);
    }
}

namespace {

void send_header(const Socket& socket, int camera, double captured_ms, std::size_t size) {
    std::array<std::uint8_t, kHeaderSize> header;
    write_number(&header[0], kMagic, 4);
    write_number(&header[4], static_cast<std::uint64_t>(camera), 4);
    write_number(&header[8], static_cast<std::uint64_t>(std::llround(captured_ms * 1000)), 8);
    write_number(&header[16], size, 4);
    send_all(socket, header.data(), header.size());
}

}  // namespace

bool receive_all(const Socket& socket, void* data, std::size_t size) {
    auto* next = static_cast<std::uint8_t*>(data);
    std::size_t left = size;
    while (left > 0) {
        // Gives whatever has arrived, which may be a single byte, but never more than left.
        const ssize_t received = recv(socket.descriptor(), next, left, 0);
        if (received < 0) {
            if (errno == EINTR) {
                continue;  // a signal interrupted the wait, so nothing is wrong
            }
            if (errno == EAGAIN || errno == EWOULDBLOCK) {
                throw std::runtime_error("nothing arrived in time");
            }
            fail("can't receive");
        }
        if (received == 0) {  // the other side closed the connection
            if (left == size) {
                return false;
            }
            throw std::runtime_error("the connection closed in the middle of a message");
        }
        next += received;
        left -= static_cast<std::size_t>(received);
    }
    return true;
}

void send_picture(const Socket& socket, const PictureMessage& message) {
    if (message.jpeg.empty() || message.jpeg.size() > kMaxPictureSize) {
        throw std::runtime_error("a picture can't have this size");
    }
    send_header(socket, message.camera, message.captured_ms, message.jpeg.size());
    send_all(socket, message.jpeg.data(), message.jpeg.size());
}

void send_end(const Socket& socket, int camera) { send_header(socket, camera, 0, 0); }

std::optional<PictureMessage> receive_picture(const Socket& socket) {
    std::array<std::uint8_t, kHeaderSize> header;
    if (!receive_all(socket, header.data(), header.size())) {
        throw std::runtime_error("the connection closed before the camera was done");
    }
    if (read_number(&header[0], 4) != kMagic) {
        throw std::runtime_error("this is not a picture message");
    }
    // Check the size before reserving memory for it: it could be anything.
    const std::uint64_t size = read_number(&header[16], 4);
    if (size == 0) {
        return std::nullopt;
    }
    if (size > kMaxPictureSize) {
        throw std::runtime_error("a picture can't have this size");
    }
    PictureMessage message;
    message.camera = static_cast<int>(read_number(&header[4], 4));
    message.captured_ms = static_cast<double>(read_number(&header[8], 8)) / 1000;
    message.jpeg.resize(size);
    if (!receive_all(socket, message.jpeg.data(), message.jpeg.size())) {
        throw std::runtime_error("the connection closed in the middle of a message");
    }
    return message;
}

}  // namespace mfs
