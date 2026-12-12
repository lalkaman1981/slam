// Tests of thread_pool and execution_context::parallel_for (person 3, parallel mode).
// Also meant for the ThreadSanitizer build (-DSLAM_TSAN=ON).

#include "execution_context.hpp"
#include "thread_pool.hpp"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstddef>
#include <future>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

using slam::execution_context;
using slam::ExecutionMode;

void require(bool condition, const char *message) {
    if (!condition) {
        throw std::runtime_error(message);
    }
}

// Thread counts used throughout; 1 means no pool, the others start count - 1 workers.
const std::vector<std::size_t> thread_counts{1, 2, 3, 8};

void test_every_index_once() {
    for (const std::size_t threads : thread_counts) {
        const execution_context context(ExecutionMode::Parallel, threads);
        for (const std::size_t grain : {std::size_t{1}, std::size_t{7}, std::size_t{64}, std::size_t{5000}}) {
            constexpr std::size_t count = 1000;
            std::vector<int> visits(count, 0); // each index has one writer
            context.parallel_for(count, grain, [&visits](std::size_t begin, std::size_t end) {
                for (std::size_t i = begin; i < end; ++i) {
                    ++visits[i];
                }
            });
            for (const int visit : visits) {
                require(visit == 1, "parallel_for must run every index exactly once");
            }
        }
    }
}

void test_chunks_do_not_depend_on_threads() {
    // The chunk boundaries are part of the contract: [k * grain, min((k + 1) * grain, count)).
    constexpr std::size_t count = 103;
    constexpr std::size_t grain = 10;
    for (const std::size_t threads : {std::size_t{2}, std::size_t{3}, std::size_t{8}}) {
        const execution_context context(ExecutionMode::Parallel, threads);
        std::vector<std::size_t> chunk_end(count / grain + 1, 0);
        context.parallel_for(count, grain, [&chunk_end](std::size_t begin, std::size_t end) {
            chunk_end[begin / grain] = end;
        });
        for (std::size_t k = 0; k < chunk_end.size(); ++k) {
            require(chunk_end[k] == std::min(count, (k + 1) * grain), "chunk boundaries changed");
        }
    }
}

void test_serial_runs_inline() {
    for (const ExecutionMode mode : {ExecutionMode::Serial, ExecutionMode::SerialSimd}) {
        const execution_context context(mode);
        require(context.thread_count() == 1, "serial modes use one thread");
        int calls = 0;
        std::size_t seen_begin = 1;
        std::size_t seen_end = 0;
        context.parallel_for(500, 3, [&calls, &seen_begin, &seen_end](std::size_t begin, std::size_t end) {
            ++calls;
            seen_begin = begin;
            seen_end = end;
        });
        require(calls == 1 && seen_begin == 0 && seen_end == 500, "serial mode must make one call");
        context.parallel_for(0, 3, [&calls](std::size_t, std::size_t) { ++calls; });
        require(calls == 1, "an empty range must not call the function");
    }
}

void test_invalid_thread_counts() {
    bool thrown = false;
    try {
        const execution_context context(ExecutionMode::Parallel, 0);
    } catch (const std::invalid_argument &) {
        thrown = true;
    }
    require(thrown, "zero threads accepted");
    thrown = false;
    try {
        const execution_context context(ExecutionMode::Serial, 2);
    } catch (const std::invalid_argument &) {
        thrown = true;
    }
    require(thrown, "serial mode accepted several threads");
    const execution_context automatic(ExecutionMode::Parallel);
    require(automatic.thread_count() == slam::default_thread_count(), "default thread count");
    require(automatic.thread_count() >= 1 && automatic.thread_count() <= slam::max_default_threads,
            "default thread count out of range");
}

void test_first_exception_in_chunk_order() {
    for (const std::size_t threads : thread_counts) {
        const execution_context context(ExecutionMode::Parallel, threads);
        std::atomic<int> finished{0};
        std::string message;
        try {
            // Chunks of 4: index 13 is in chunk 3, index 29 in chunk 7. With one thread the whole
            // range is one call, which also stops at index 13.
            context.parallel_for(40, 4, [&finished](std::size_t begin, std::size_t end) {
                for (std::size_t i = begin; i < end; ++i) {
                    if (i == 29) {
                        throw std::runtime_error("chunk 7");
                    }
                    if (i == 13) {
                        throw std::runtime_error("chunk 3");
                    }
                }
                ++finished;
            });
        } catch (const std::runtime_error &error) {
            message = error.what();
        }
        require(message == "chunk 3", "the first exception in chunk order must be rethrown");
        if (threads > 1) {
            require(finished.load() == 8, "the other chunks must still run");
        }
    }
}

void test_nested_parallel_for() {
    for (const std::size_t threads : thread_counts) {
        const execution_context context(ExecutionMode::Parallel, threads);
        constexpr std::size_t outer = 16;
        constexpr std::size_t inner = 300;
        std::vector<std::size_t> sums(outer, 0);
        context.parallel_for(outer, 1, [&context, &sums](std::size_t begin, std::size_t end) {
            for (std::size_t o = begin; o < end; ++o) {
                std::vector<std::size_t> values(inner, 0);
                context.parallel_for(inner, 16, [&values, o](std::size_t b, std::size_t e) {
                    for (std::size_t i = b; i < e; ++i) {
                        values[i] = o * inner + i;
                    }
                });
                for (const std::size_t value : values) {
                    sums[o] += value;
                }
            }
        });
        for (std::size_t o = 0; o < outer; ++o) {
            const std::size_t first = o * inner;
            require(sums[o] == inner * first + inner * (inner - 1) / 2, "nested parallel_for result");
        }
    }
}

void test_pool_futures() {
    slam::thread_pool pool(3);
    require(pool.worker_count() == 3, "worker count");
    std::vector<int> results(20, 0);
    std::vector<std::future<void>> done;
    for (std::size_t i = 0; i < results.size(); ++i) {
        done.push_back(pool.submit([&results, i]() { results[i] = static_cast<int>(i * i); }));
    }
    for (std::future<void> &future : done) {
        future.get();
    }
    for (std::size_t i = 0; i < results.size(); ++i) {
        require(results[i] == static_cast<int>(i * i), "submitted task result");
    }

    std::future<void> failing = pool.submit([]() { throw std::logic_error("task failed"); });
    bool thrown = false;
    try {
        failing.get();
    } catch (const std::logic_error &) {
        thrown = true;
    }
    require(thrown, "a task exception must reach its future");
}

void test_destruction_finishes_queued_work() {
    std::atomic<int> ran{0};
    std::vector<std::future<void>> done;
    {
        slam::thread_pool pool(1);
        for (int i = 0; i < 200; ++i) {
            done.push_back(pool.submit([&ran]() { ++ran; }));
        }
    } // the destructor joins after the queue is empty
    require(ran.load() == 200, "queued tasks were dropped at shutdown");
    for (std::future<void> &future : done) {
        require(future.wait_for(std::chrono::seconds(0)) == std::future_status::ready, "future not ready");
    }
}

} // namespace

int main() {
    try {
        test_every_index_once();
        test_chunks_do_not_depend_on_threads();
        test_serial_runs_inline();
        test_invalid_thread_counts();
        test_first_exception_in_chunk_order();
        test_nested_parallel_for();
        test_pool_futures();
        test_destruction_finishes_queued_work();
        std::cout << "thread pool and parallel_for tests passed\n";
        return 0;
    } catch (const std::exception &error) {
        std::cerr << "thread pool test failed: " << error.what() << '\n';
        return 1;
    }
}
