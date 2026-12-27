#include "miniserve/runtime/thread_pool.hpp"

#include <gtest/gtest.h>

#include <atomic>
#include <chrono>
#include <numeric>
#include <thread>
#include <vector>

#include "miniserve/core/error.hpp"

namespace miniserve {
namespace {

class Pool : public ::testing::TestWithParam<std::tuple<std::size_t, Schedule>> {
protected:
    ThreadPool pool_{std::get<0>(GetParam()), std::get<1>(GetParam())};
};

INSTANTIATE_TEST_SUITE_P(Sizes, Pool,
                         ::testing::Combine(::testing::Values(1U, 2U, 3U, 8U),
                                            ::testing::Values(Schedule::kDynamic,
                                                              Schedule::kStatic)));

TEST_P(Pool, VisitsEveryIndexExactlyOnce) {
    for (const std::size_t count : {0U, 1U, 5U, 64U, 1000U}) {
        for (const std::size_t grain : {1U, 7U, 2000U}) {
            std::vector<std::atomic<int>> visits(count);
            pool_.parallel_for(count, grain, [&](std::size_t begin, std::size_t end) {
                ASSERT_LE(begin, end);
                for (std::size_t i = begin; i < end; ++i) {
                    visits[i].fetch_add(1);
                }
            });
            for (std::size_t i = 0; i < count; ++i) {
                ASSERT_EQ(visits[i].load(), 1) << "count " << count << " grain " << grain;
            }
        }
    }
}

// Plain (non-atomic) data written by the loop must be visible after it: this is
// what TSan checks.
TEST_P(Pool, ManyShortLoopsPublishTheirResults) {
    std::vector<std::size_t> data(257, 0);
    for (std::size_t round = 1; round <= 2000; ++round) {
        pool_.parallel_for(data.size(), 16, [&](std::size_t begin, std::size_t end) {
            for (std::size_t i = begin; i < end; ++i) {
                data[i] += i;
            }
        });
        ASSERT_EQ(data.back(), 256 * round);
    }
}

// Workers that have gone to sleep must wake for the next loop.
TEST_P(Pool, WakesAfterBeingIdle) {
    std::atomic<std::size_t> total = 0;
    for (int round = 0; round < 3; ++round) {
        std::this_thread::sleep_for(std::chrono::milliseconds(5));
        pool_.parallel_for(100, 1,
                           [&](std::size_t begin, std::size_t end) { total += end - begin; });
    }
    EXPECT_EQ(total.load(), 300U);
}

TEST(PoolLifetime, DestroysWithoutEverRunning) {
    for (int i = 0; i < 100; ++i) {
        const ThreadPool pool(4);
        EXPECT_EQ(pool.size(), 4U);
    }
}

TEST(PoolLifetime, RejectsZeroThreads) {
    EXPECT_THROW(ThreadPool(0), Error);
}

}  // namespace
}  // namespace miniserve
