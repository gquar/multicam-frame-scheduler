#include "mfs/shared_memory.hpp"

#include <gtest/gtest.h>
#include <signal.h>
#include <sys/wait.h>
#include <unistd.h>

#include <algorithm>
#include <chrono>
#include <functional>
#include <stdexcept>
#include <thread>
#include <utility>

namespace mfs {
namespace {

using std::chrono::milliseconds;

std::pair<Socket, Socket> connected_pair() {
    Listener listener;
    Socket sender = connect_to_this_computer(listener.port());
    Socket receiver = listener.accept(milliseconds(5000));
    for (Socket* each : {&sender, &receiver}) {
        each->set_timeout(milliseconds(5000));  // so a broken test ends
    }
    return {std::move(sender), std::move(receiver)};
}

bool all_are(const SharedPicture& picture, std::uint8_t value) {
    return std::all_of(picture.data, picture.data + picture.size,
                       [&](std::uint8_t byte) { return byte == value; });
}

// More pictures than slots, so every slot is used again many times.
TEST(SharedMemory, PicturesArriveInOrderAndWhole) {
    auto [sender_socket, receiver_socket] = connected_pair();
    const SharedSlots slots = SharedSlots::create(3, 100000);
    std::thread sending([&, &socket = sender_socket] {
        const SharedSlots opened = SharedSlots::open(slots.name(), 3, 100000);
        SharedSender sender(socket, opened);
        for (int i = 0; i < 200; ++i) {
            const int slot = sender.free_slot();
            std::fill_n(opened.slot(slot), 100000 - i, static_cast<std::uint8_t>(i));
            sender.send(slot, 4, i * 0.5, 100000 - i);
        }
        sender.send_end(4);
    });
    SharedReceiver receiver(receiver_socket, slots);
    for (int i = 0; i < 200; ++i) {
        const std::optional<SharedPicture> picture = receiver.receive();
        ASSERT_TRUE(picture.has_value());
        EXPECT_EQ(picture->camera, 4);
        EXPECT_EQ(picture->captured_ms, i * 0.5);
        EXPECT_EQ(picture->size, 100000U - i);
        EXPECT_TRUE(all_are(*picture, static_cast<std::uint8_t>(i)));
        receiver.release(*picture);
    }
    EXPECT_FALSE(receiver.receive().has_value());
    sending.join();
}

TEST(SharedMemory, ASlotIsNotReusedBeforeItIsReleased) {
    auto [sender_socket, receiver_socket] = connected_pair();
    sender_socket.set_timeout(milliseconds(50));
    const SharedSlots slots = SharedSlots::create(2, 10);
    SharedSender sender(sender_socket, slots);
    SharedReceiver receiver(receiver_socket, slots);
    sender.send(sender.free_slot(), 0, 0, 10);
    sender.send(sender.free_slot(), 0, 1, 10);
    const std::optional<SharedPicture> first = receiver.receive();
    EXPECT_THROW(sender.free_slot(), std::runtime_error);  // nothing is free in time
    receiver.release(*first);
    EXPECT_EQ(sender.free_slot(), first->slot);
}

TEST(SharedMemory, RejectsImpossibleMessages) {
    const SharedSlots slots = SharedSlots::create(2, 10);
    const SharedSlots larger = SharedSlots::create(5, 1000);
    const auto receive_after = [&](const std::function<void(SharedSender&)>& send) {
        auto [sender_socket, receiver_socket] = connected_pair();
        SharedSender sender(sender_socket, larger);  // it believes in more slots
        send(sender);
        SharedReceiver receiver(receiver_socket, slots);
        receiver.receive();
        receiver.receive();
    };
    EXPECT_NO_THROW(receive_after([](SharedSender& sender) {
        sender.send(0, 0, 0, 10);
        sender.send(1, 0, 0, 10);
    }));
    EXPECT_THROW(receive_after([](SharedSender& sender) { sender.send(2, 0, 0, 10); }),
                 std::runtime_error);
    EXPECT_THROW(receive_after([](SharedSender& sender) { sender.send(-1, 0, 0, 10); }),
                 std::runtime_error);
    EXPECT_THROW(receive_after([](SharedSender& sender) { sender.send(0, 0, 0, 11); }),
                 std::runtime_error);
    EXPECT_THROW(receive_after([](SharedSender& sender) {
                     sender.send(0, 0, 0, 10);
                     sender.send(0, 0, 0, 10);  // still being read
                 }),
                 std::runtime_error);
}

TEST(SharedMemory, ChecksNamesAndSizes) {
    std::string name;
    {
        const SharedSlots slots = SharedSlots::create(2, 10000);
        name = slots.name();
        EXPECT_NO_THROW(SharedSlots::open(name, 2, 10000));
        EXPECT_THROW(SharedSlots::open(name, 200, 10000), std::runtime_error);  // too small
    }
    EXPECT_THROW(SharedSlots::open(name, 2, 10000), std::runtime_error);  // it is gone
    EXPECT_THROW(SharedSlots::create(0, 10), std::invalid_argument);
}

// A real process that is killed while it owns a slot. The memory can't say so, but the
// socket does.
TEST(SharedMemory, NoticesWhenTheSenderIsKilled) {
    Listener listener;
    const SharedSlots slots = SharedSlots::create(2, 1000);
    const pid_t child = fork();
    ASSERT_GE(child, 0);
    if (child == 0) {
        const Socket socket = connect_to_this_computer(listener.port());
        SharedSender sender(socket, slots);
        const int slot = sender.free_slot();
        std::fill_n(slots.slot(slot), 1000, std::uint8_t{7});
        sender.send(slot, 0, 0, 1000);
        sender.free_slot();
        kill(getpid(), SIGKILL);
    }
    Socket socket = listener.accept(milliseconds(5000));
    socket.set_timeout(milliseconds(5000));
    SharedReceiver receiver(socket, slots);
    const std::optional<SharedPicture> picture = receiver.receive();
    ASSERT_TRUE(picture.has_value());
    EXPECT_TRUE(all_are(*picture, 7));
    try {
        receiver.receive();
        FAIL() << "a killed sender looks like one that is done";
    } catch (const std::runtime_error& error) {
        EXPECT_NE(std::string(error.what()).find("closed"), std::string::npos);
    }
    int status = 0;
    waitpid(child, &status, 0);
    EXPECT_TRUE(WIFSIGNALED(status));
}

}  // namespace
}  // namespace mfs
