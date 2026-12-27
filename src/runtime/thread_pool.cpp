#include "miniserve/runtime/thread_pool.hpp"

#include <algorithm>

#include "miniserve/core/error.hpp"

namespace miniserve {
namespace {

// About 50 microseconds of polling before sleeping: longer than the gap between
// two kernels of a forward pass, short enough to be free for an idle server.
constexpr int kSpins = 2000;

void pause() noexcept {
#if defined(__x86_64__)
    __builtin_ia32_pause();
#endif
}

// Waits until `value` is no longer `seen`, and returns the new value.
std::uint32_t await_change(const std::atomic<std::uint32_t>& value, std::uint32_t seen) noexcept {
    for (int i = 0; i < kSpins; ++i) {
        const std::uint32_t now = value.load(std::memory_order_acquire);
        if (now != seen) {
            return now;
        }
        pause();
    }
    value.wait(seen, std::memory_order_acquire);
    return value.load(std::memory_order_acquire);
}

}  // namespace

ThreadPool::ThreadPool(std::size_t threads, Schedule schedule) : schedule_(schedule) {
    if (threads == 0 || threads > 1024) {
        throw Error(ErrorCode::invalid_argument, "thread pool: thread count out of range");
    }
    workers_.reserve(threads - 1);
    for (std::size_t i = 1; i < threads; ++i) {
        workers_.emplace_back([this, i] { work(i); });
    }
}

ThreadPool::~ThreadPool() {
    stop_.store(true, std::memory_order_relaxed);
    epoch_.fetch_add(1, std::memory_order_release);
    epoch_.notify_all();
    for (std::thread& worker : workers_) {
        worker.join();
    }
}

void ThreadPool::share(std::size_t thread) noexcept {
    if (schedule_ == Schedule::kStatic) {
        const std::size_t begin = count_ * thread / size();
        const std::size_t end = count_ * (thread + 1) / size();
        if (begin < end) {
            task_(context_, begin, end);
        }
        return;
    }
    while (true) {
        const std::size_t begin = next_.fetch_add(grain_, std::memory_order_relaxed);
        if (begin >= count_) {
            return;
        }
        task_(context_, begin, std::min(count_, begin + grain_));
    }
}

void ThreadPool::work(std::size_t worker) {
    // The epoch starts at zero and only run() and the destructor advance it.
    std::uint32_t seen = 0;
    while (true) {
        std::uint32_t now = seen;
        while (now == seen) {
            now = await_change(epoch_, seen);
        }
        seen = now;
        if (stop_.load(std::memory_order_relaxed)) {
            return;
        }
        share(worker);
        if (busy_.fetch_sub(1, std::memory_order_acq_rel) == 1) {
            busy_.notify_one();
        }
    }
}

void ThreadPool::run(Task task, void* context, std::size_t count, std::size_t grain) {
    task_ = task;
    context_ = context;
    count_ = count;
    grain_ = std::max<std::size_t>(1, grain);
    next_.store(0, std::memory_order_relaxed);
    busy_.store(static_cast<std::uint32_t>(workers_.size()), std::memory_order_relaxed);
    epoch_.fetch_add(1, std::memory_order_release);
    epoch_.notify_all();

    share(0);
    // Every worker must have left the loop before its variables can change.
    std::uint32_t left = busy_.load(std::memory_order_acquire);
    while (left != 0) {
        left = await_change(busy_, left);
    }
}

}  // namespace miniserve
