// Times how a picture gets from one process to another on the same computer.
//
// The sender holds the picture in its own memory. "Ready" is when the receiver can use
// all of it, and "read" is when it has also looked at every byte. The last way leaves out
// the sender's copy: it is for a sender that can create the picture in the shared memory.
// Pictures are sent with a pause between them, as a camera does.

#include <signal.h>
#include <sys/resource.h>
#include <sys/socket.h>
#include <sys/wait.h>
#include <unistd.h>

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <exception>
#include <numeric>
#include <stdexcept>
#include <string>
#include <thread>
#include <utility>
#include <vector>

#include "mfs/net.hpp"
#include "mfs/shared_memory.hpp"

namespace {

constexpr int kPictures = 300;
constexpr int kWarmups = 20;  // not counted
constexpr int kRounds = 3;
constexpr int kSlots = 4;
constexpr auto kPause = std::chrono::milliseconds(4);

struct Size {
    const char* name;
    std::size_t bytes;
};
constexpr Size kSizes[] = {{"JPEG, 370 KB", 370'000}, {"decoded, 9.5 MB", 2048 * 1550 * 3}};

enum class Way { kTcp, kUnixSocket, kShared, kSharedInPlace };
constexpr std::pair<Way, const char*> kWays[] = {
    {Way::kTcp, "TCP"},
    {Way::kUnixSocket, "Unix socket"},
    {Way::kShared, "shared memory"},
    {Way::kSharedInPlace, "shared, in place"},
};

// Both processes read the same clock.
double now_us() {
    return std::chrono::duration<double, std::micro>(
               std::chrono::steady_clock::now().time_since_epoch())
        .count();
}

bool is_shared(Way way) { return way == Way::kShared || way == Way::kSharedInPlace; }

std::pair<mfs::Socket, mfs::Socket> connect(Way way) {
    if (way == Way::kUnixSocket) {
        int ends[2];
        if (socketpair(AF_UNIX, SOCK_STREAM, 0, ends) != 0) {
            throw std::runtime_error("can't open a Unix socket");
        }
        return {mfs::Socket(ends[0]), mfs::Socket(ends[1])};
    }
    mfs::Listener listener;
    mfs::Socket sender = mfs::connect_to_this_computer(listener.port());
    return {std::move(sender), listener.accept(std::chrono::seconds(5))};
}

void send_pictures(Way way, const mfs::Socket& socket, const mfs::SharedSlots& slots,
                   std::size_t size) {
    const std::vector<std::uint8_t> picture(size, 1);
    mfs::SharedSender sender(socket, slots);
    for (int i = 0; i < kPictures + kWarmups; i++) {
        std::this_thread::sleep_for(kPause);
        if (is_shared(way)) {
            const int slot = sender.free_slot();
            if (way == Way::kSharedInPlace) {
                std::memcpy(slots.slot(slot), picture.data(), size);  // stands for creating it
            }
            const double start_us = now_us();
            if (way == Way::kShared) {
                std::memcpy(slots.slot(slot), picture.data(), size);
            }
            sender.send(slot, 0, start_us, size);
        } else {
            const double start_us = now_us();
            mfs::send_all(socket, &start_us, sizeof(start_us));
            mfs::send_all(socket, picture.data(), size);
        }
    }
}

struct Times {
    std::vector<double> ready_us;
    std::vector<double> read_us;
};

Times receive_pictures(Way way, const mfs::Socket& socket, const mfs::SharedSlots& slots,
                       std::size_t size) {
    Times times;
    std::vector<std::uint8_t> buffer(size);  // reused, so that no time goes into reserving it
    mfs::SharedReceiver receiver(socket, slots);
    for (int i = 0; i < kPictures + kWarmups; i++) {
        double start_us = 0;
        const std::uint8_t* data = buffer.data();
        mfs::SharedPicture picture;
        if (is_shared(way)) {
            picture = receiver.receive().value();
            start_us = picture.captured_ms;  // carries the start time here
            data = picture.data;
        } else if (!mfs::receive_all(socket, &start_us, sizeof(start_us)) ||
                   !mfs::receive_all(socket, buffer.data(), size)) {
            throw std::runtime_error("the sender stopped");
        }
        const double ready_us = now_us();
        if (std::accumulate(data, data + size, std::uint64_t{0}) != size) {
            throw std::runtime_error("the picture is damaged");
        }
        const double read_us = now_us();
        if (is_shared(way)) {
            receiver.release(picture);
        }
        if (i >= kWarmups) {
            times.ready_us.push_back(ready_us - start_us);
            times.read_us.push_back(read_us - start_us);
        }
    }
    return times;
}

double percentile(std::vector<double> values, int percent) {
    std::sort(values.begin(), values.end());
    return values[values.size() * static_cast<std::size_t>(percent) / 100];
}

double cpu_us(int who) {
    rusage usage{};
    getrusage(who, &usage);
    const auto us = [](const timeval& time) {
        return static_cast<double>(time.tv_sec) * 1e6 + static_cast<double>(time.tv_usec);
    };
    return us(usage.ru_utime) + us(usage.ru_stime);
}

void measure(Way way, const char* name, std::size_t size) {
    auto [sender, receiver] = connect(way);
    const mfs::SharedSlots slots = mfs::SharedSlots::create(kSlots, size);
    const double cpu_before = cpu_us(RUSAGE_SELF) + cpu_us(RUSAGE_CHILDREN);
    const pid_t child = fork();
    if (child < 0) {
        throw std::runtime_error("can't start a process");
    }
    if (child == 0) {
        int code = 0;
        try {
            send_pictures(way, sender, slots, size);
        } catch (const std::exception& error) {
            std::fprintf(stderr, "sender: %s\n", error.what());
            code = 1;
        }
        _exit(code);  // without cleaning up what the parent still uses
    }
    sender = mfs::Socket(-1);  // so that only the child has this end
    receiver.set_timeout(std::chrono::seconds(5));
    const Times times = receive_pictures(way, receiver, slots, size);
    int status = 0;
    waitpid(child, &status, 0);
    if (status != 0) {
        throw std::runtime_error("the sender failed");
    }
    const double cpu = cpu_us(RUSAGE_SELF) + cpu_us(RUSAGE_CHILDREN) - cpu_before;
    std::printf("  %-18s%10.0f%10.0f%12.0f%10.0f%12.0f\n", name, percentile(times.ready_us, 50),
                percentile(times.ready_us, 99), percentile(times.read_us, 50),
                percentile(times.read_us, 99), cpu / (kPictures + kWarmups));
    std::fflush(stdout);
}

}  // namespace

int main() {
    try {
        for (int round = 1; round <= kRounds; round++) {
            for (const Size& size : kSizes) {
                std::printf("\nround %d, %s (microseconds)\n", round, size.name);
                std::printf(
                    "                      ready       p99        read       p99         CPU\n");
                std::fflush(stdout);  // or the child would print it again
                for (const auto& [way, name] : kWays) {
                    measure(way, name, size.bytes);
                }
            }
        }
    } catch (const std::exception& error) {
        std::fprintf(stderr, "stopped: %s\n", error.what());
        return 1;
    }
    return 0;
}
