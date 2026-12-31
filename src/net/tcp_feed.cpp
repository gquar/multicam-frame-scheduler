#include "mfs/tcp_feed.hpp"

#include <cstdint>
#include <stdexcept>
#include <utility>

namespace mfs {

TcpFeed::TcpFeed(Listener& listener, int cameras, Handler handler,
                 std::chrono::milliseconds connect_limit, std::chrono::milliseconds silence_limit)
    : handler_(std::move(handler)) {
    for (int i = 0; i < cameras; i++) {
        connections_.emplace_back(-1);
    }
    // They can connect in any order.
    for (int i = 0; i < cameras; i++) {
        Socket connection = listener.accept(connect_limit);
        connection.set_timeout(silence_limit);
        std::uint8_t camera = 0;
        if (!receive_all(connection, &camera, 1) || camera >= cameras ||
            connections_[camera].descriptor() >= 0) {
            throw std::runtime_error("a camera has the wrong number");
        }
        connections_[camera] = std::move(connection);
    }
}

void TcpFeed::start(std::chrono::steady_clock::time_point) {
    for (const Socket& connection : connections_) {
        const std::uint8_t go = 1;
        try {
            send_all(connection, &go, 1);
        } catch (const std::runtime_error&) {
            // This camera is gone. Its own thread finds out and reports it.
        }
    }
}

std::optional<double> TcpFeed::next(int camera) {
    std::optional<PictureMessage> message = receive_picture(connections_[camera]);
    if (!message.has_value()) {
        return std::nullopt;
    }
    if (message->camera != camera) {
        throw std::runtime_error("this picture is from another camera");
    }
    const double captured_ms = message->captured_ms;
    handler_(std::move(*message));
    return captured_ms;
}

void TcpFeed::stop() {
    for (Socket& connection : connections_) {
        connection.shut_down();
    }
}

}  // namespace mfs
