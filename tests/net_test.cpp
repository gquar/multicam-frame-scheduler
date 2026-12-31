#include "mfs/net.hpp"

#include <gtest/gtest.h>
#include <sys/socket.h>

#include <algorithm>
#include <chrono>
#include <cstring>
#include <stdexcept>
#include <thread>
#include <utility>
#include <vector>

#include "mfs/tcp_feed.hpp"

namespace mfs {
namespace {

using std::chrono::milliseconds;
using Bytes = std::vector<std::uint8_t>;

std::pair<Socket, Socket> connected_pair() {
    Listener listener;
    Socket sender = connect_to_this_computer(listener.port());
    Socket receiver = listener.accept(milliseconds(5000));
    receiver.set_timeout(milliseconds(5000));  // so a broken test ends
    return {std::move(sender), std::move(receiver)};
}

Bytes make_jpeg(std::size_t size, int seed) {
    Bytes bytes(size);
    for (std::size_t i = 0; i < size; ++i) {
        bytes[i] = static_cast<std::uint8_t>(i * 7 + seed);
    }
    return bytes;
}

// What send_picture puts on the connection.
Bytes as_sent(const PictureMessage& message) {
    auto [sender, receiver] = connected_pair();
    send_picture(sender, message);
    Bytes bytes(kHeaderSize + message.jpeg.size());
    EXPECT_TRUE(receive_all(receiver, bytes.data(), bytes.size()));
    return bytes;
}

TEST(Net, TheHeaderIsAsDocumented) {
    const Bytes bytes = as_sent({3, 1.5, {0xAA}});
    EXPECT_EQ(bytes, (Bytes{'M', 'F', 'S', '1', 0,   0, 0, 3, 0, 0, 0, 0, 0, 0, 0x05, 0xDC,  // 1500
                            0,   0,   0,   1,   0xAA}));
}

TEST(Net, PutsMessagesTogetherFromAnyPieces) {
    const PictureMessage first{0, 50, make_jpeg(1000, 1)};
    const PictureMessage second{5, 100.25, make_jpeg(300, 2)};
    Bytes both = as_sent(first);
    const Bytes more = as_sent(second);
    both.insert(both.end(), more.begin(), more.end());

    // All at once, one byte at a time, and pieces that end in the middle of both a header
    // and a picture.
    for (const std::size_t piece : {both.size(), std::size_t{1}, std::size_t{7}}) {
        SCOPED_TRACE(piece);
        auto [sender, receiver] = connected_pair();
        std::thread sending([&, &connection = sender] {
            for (std::size_t i = 0; i < both.size(); i += piece) {
                send_all(connection, &both[i], std::min(piece, both.size() - i));
            }
            send_end(connection, 0);
        });
        for (const PictureMessage& expected : {first, second}) {
            const std::optional<PictureMessage> message = receive_picture(receiver);
            ASSERT_TRUE(message.has_value());
            EXPECT_EQ(message->camera, expected.camera);
            EXPECT_EQ(message->captured_ms, expected.captured_ms);
            EXPECT_EQ(message->jpeg, expected.jpeg);
        }
        EXPECT_FALSE(receive_picture(receiver).has_value());
        sending.join();
    }
}

TEST(Net, APictureLargerThanTheSystemsBuffersArrivesWhole) {
    auto [sender, receiver] = connected_pair();
    const PictureMessage large{1, 0, make_jpeg(kMaxPictureSize, 3)};
    std::thread sending([&, &connection = sender] { send_picture(connection, large); });
    const std::optional<PictureMessage> message = receive_picture(receiver);
    sending.join();
    ASSERT_TRUE(message.has_value());
    EXPECT_TRUE(message->jpeg == large.jpeg);
}

TEST(Net, RejectsWhatIsNotAWholePicture) {
    const Bytes good = as_sent({0, 0, make_jpeg(100, 1)});
    const auto receive = [](const Bytes& bytes) {
        auto [sender, receiver] = connected_pair();
        send_all(sender, bytes.data(), bytes.size());
        sender.shut_down();
        receive_picture(receiver);
    };
    EXPECT_NO_THROW(receive(good));
    EXPECT_THROW(receive({}), std::runtime_error);  // it closed without saying it was done
    EXPECT_THROW(receive(Bytes(good.begin(), good.begin() + 10)), std::runtime_error);
    EXPECT_THROW(receive(Bytes(good.begin(), good.begin() + kHeaderSize)), std::runtime_error);
    EXPECT_THROW(receive(Bytes(good.begin(), good.end() - 1)), std::runtime_error);
    Bytes wrong_start = good;
    wrong_start[0] = 'X';
    EXPECT_THROW(receive(wrong_start), std::runtime_error);
    Bytes huge = good;
    std::fill(huge.begin() + 16, huge.begin() + 20, 0xFF);  // says it has 4 GB
    EXPECT_THROW(receive(huge), std::runtime_error);
}

TEST(Net, GivesUpAfterTheTimeLimit) {
    auto [sender, receiver] = connected_pair();
    receiver.set_timeout(milliseconds(50));
    EXPECT_THROW(receive_picture(receiver), std::runtime_error);
    Listener listener;
    EXPECT_THROW(listener.accept(milliseconds(50)), std::runtime_error);
}

// A camera on its own thread, as runtime/camera.py is in its own process.
std::thread start_camera(int port, int camera, std::function<void(const Socket&)> work) {
    return std::thread([=] {
        const Socket connection = connect_to_this_computer(port);
        const auto number = static_cast<std::uint8_t>(camera);
        send_all(connection, &number, 1);
        std::uint8_t go = 0;
        try {
            if (receive_all(connection, &go, 1)) {
                work(connection);
            }
        } catch (const std::runtime_error&) {
            // The other side closed the connection, as some tests do on purpose.
        }
    });
}

std::vector<CameraState> two_cameras() {
    std::vector<CameraState> cameras(2);
    cameras[0].limit_ms = cameras[1].limit_ms = 100;
    return cameras;
}

std::vector<double> no_motion(const FrameInfo&, const std::vector<FrameInfo>&) { return {}; }

TEST(TcpFeed, OneBrokenCameraDoesNotStopTheOther) {
    Listener listener;
    std::thread good = start_camera(listener.port(), 0, [](const Socket& connection) {
        for (int i = 0; i < 20; ++i) {
            send_picture(connection, {0, i * 1.0, make_jpeg(5000, i)});
        }
        send_end(connection, 0);
    });
    std::thread broken = start_camera(listener.port(), 1, [](const Socket& connection) {
        send_picture(connection, {1, 0, make_jpeg(100, 0)});
        // and then it dies between two pictures, which is the hardest place to notice
    });
    std::vector<int> received(2);  // each camera's thread only changes its own count
    TcpFeed feed(listener, 2, [&](PictureMessage&& message) { received[message.camera]++; });
    const LiveReport report = run_live(feed, two_cameras(), std::nullopt, no_motion);
    good.join();
    broken.join();
    EXPECT_EQ(received, (std::vector<int>{20, 1}));
    EXPECT_EQ(report.produced, 21);
    EXPECT_EQ(static_cast<int>(report.results.size()) + report.skipped, 21);
    ASSERT_EQ(report.failures.size(), 1U);
    EXPECT_NE(report.failures[0].find("camera 1"), std::string::npos);
}

TEST(TcpFeed, NoticesACameraThatGoesSilent) {
    Listener listener;
    const auto wait_for_the_end = [](const Socket& connection) {
        std::uint8_t byte = 0;
        receive_all(connection, &byte, 1);
    };
    std::thread first = start_camera(listener.port(), 0, wait_for_the_end);
    std::thread second =
        start_camera(listener.port(), 1, [](const Socket& connection) { send_end(connection, 1); });
    {
        TcpFeed feed(listener, 2, [](PictureMessage&&) {}, milliseconds(5000), milliseconds(100));
        const LiveReport report = run_live(feed, two_cameras(), std::nullopt, no_motion);
        ASSERT_EQ(report.failures.size(), 1U);
        EXPECT_NE(report.failures[0].find("camera 0"), std::string::npos);
    }
    first.join();
    second.join();
}

// Both cameras stay connected and send nothing more, so this only ends soon if their
// threads are woken.
TEST(TcpFeed, StopsWaitingWhenTheDetectorFails) {
    Listener listener;
    const auto send_one_and_wait = [](int camera) {
        return [camera](const Socket& connection) {
            send_picture(connection, {camera, 0, make_jpeg(10, 0)});
            std::uint8_t byte = 0;
            receive_all(connection, &byte, 1);
        };
    };
    std::thread first = start_camera(listener.port(), 0, send_one_and_wait(0));
    std::thread second = start_camera(listener.port(), 1, send_one_and_wait(1));
    const auto start = std::chrono::steady_clock::now();
    {
        TcpFeed feed(listener, 2, [](PictureMessage&&) {}, milliseconds(5000), milliseconds(60000));
        EXPECT_THROW(run_live(feed, two_cameras(), std::nullopt,
                              [](auto&&...) -> std::vector<double> {
                                  throw std::runtime_error("the GPU failed");
                              }),
                     std::runtime_error);
    }
    EXPECT_LT(std::chrono::steady_clock::now() - start, std::chrono::seconds(10));
    first.join();
    second.join();
}

}  // namespace
}  // namespace mfs
