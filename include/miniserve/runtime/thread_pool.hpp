#pragma once

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <thread>
#include <type_traits>
#include <vector>

namespace miniserve {

/// How the indices of a parallel loop are handed to threads.
enum class Schedule : std::uint8_t {
    kDynamic,  // threads claim chunks as they finish: suits unequal cores
    kStatic,   // one fixed share per thread; kept to measure the difference
};

/// A fixed set of worker threads for data-parallel loops. The calling thread
/// takes part, so a pool of one thread starts none. Idle workers spin briefly,
/// because the forward pass issues loops back to back, and then sleep.
///
/// One loop runs at a time: parallel_for is not to be called from two threads
/// at once, or from inside a loop body.
class ThreadPool {
public:
    explicit ThreadPool(std::size_t threads, Schedule schedule = Schedule::kDynamic);
    ~ThreadPool();
    ThreadPool(const ThreadPool&) = delete;
    ThreadPool& operator=(const ThreadPool&) = delete;

    std::size_t size() const noexcept { return workers_.size() + 1; }

    /// Calls body(begin, end) on disjoint ranges that cover [0, count), each at
    /// most `grain` long under the dynamic schedule. Returns when all are done.
    /// The body must not throw.
    template <typename Body>
    void parallel_for(std::size_t count, std::size_t grain, Body&& body) {
        if (count == 0) {
            return;
        }
        if (workers_.empty() || count <= grain) {
            body(std::size_t{0}, count);
            return;
        }
        using Plain = std::remove_reference_t<Body>;
        run([](void* context, std::size_t begin,
               std::size_t end) noexcept { (*static_cast<Plain*>(context))(begin, end); },
            const_cast<void*>(static_cast<const void*>(&body)), count, grain);
    }

private:
    using Task = void (*)(void*, std::size_t, std::size_t) noexcept;

    void run(Task task, void* context, std::size_t count, std::size_t grain);
    void work(std::size_t worker);
    void share(std::size_t thread) noexcept;

    Schedule schedule_;
    // The current loop. Written by run() before the epoch is advanced and read
    // by workers after they see it, which orders the accesses.
    Task task_ = nullptr;
    void* context_ = nullptr;
    std::size_t count_ = 0;
    std::size_t grain_ = 1;

    std::atomic<std::uint32_t> epoch_ = 0;  // advanced once per loop
    std::atomic<std::uint32_t> busy_ = 0;   // workers not yet done with it
    std::atomic<std::size_t> next_ = 0;     // first unclaimed index
    std::atomic<bool> stop_ = false;
    std::vector<std::thread> workers_;
};

}  // namespace miniserve
