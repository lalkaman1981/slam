#pragma once

// Execution mode plus the Parallel thread pool; the owner creates it once and every mapping call reuses it.

#include <algorithm>
#include <atomic>
#include <bit>
#include <concepts>
#include <condition_variable>
#include <cstddef>
#include <exception>
#include <future>
#include <memory>
#include <mutex>
#include <new>
#include <vector>

#include "execution_mode.hpp"
#include "profiling.hpp"
#include "thread_pool.hpp"

namespace slam {

#ifdef __cpp_lib_hardware_interference_size
inline constexpr std::size_t cache_line_size = std::hardware_destructive_interference_size;
#else
inline constexpr std::size_t cache_line_size = 64; // lecture p.5; libc++ does not provide the constant
#endif

// Default number of threads for ExecutionMode::Parallel: the hardware threads, at most this many.
inline constexpr std::size_t max_default_threads = 8;

static_assert(std::has_single_bit(cache_line_size), "alignas needs a power of two");
static_assert(max_default_threads >= 1, "parallel mode needs at least the calling thread");

// Work for parallel_for: called as function(begin, end) on a half-open index range.
template <typename Function>
concept range_function = std::invocable<Function &, std::size_t, std::size_t>;

[[nodiscard]] std::size_t default_thread_count() noexcept;

class execution_context {
  public:
    // Parallel mode uses default_thread_count() threads; the other modes use one.
    explicit execution_context(ExecutionMode mode);
    // thread_count counts the calling thread, which also runs chunks; 1 means no pool.
    execution_context(ExecutionMode mode, std::size_t thread_count);
    // Same, with the profiler name of the pool's workers (a string literal).
    execution_context(ExecutionMode mode, std::size_t thread_count, const char *thread_name);
    execution_context(const execution_context &) = delete("the context owns the pool that parallel_for uses");
    execution_context &operator=(const execution_context &) = delete("the context owns the pool that parallel_for uses");
    execution_context(execution_context &&) = delete("the context owns the pool that parallel_for uses");
    execution_context &operator=(execution_context &&) = delete("the context owns the pool that parallel_for uses");
    ~execution_context();

    [[nodiscard]] ExecutionMode mode() const noexcept;
    [[nodiscard]] std::size_t thread_count() const noexcept;

    // Fixed chunks: same result for any thread count; nested calls cannot deadlock; first exception rethrown.
    template <range_function Function> void parallel_for(std::size_t count, std::size_t grain, Function function) const;

  private:
    struct alignas(cache_line_size) chunk_counter_t {
        std::atomic<std::size_t> value{0};
    };
    struct parallel_for_state_t {
        chunk_counter_t next_chunk;     // claimed by workers and the caller
        chunk_counter_t finished_chunk; // separate cache line: written once per chunk
        std::mutex finished_mutex;
        std::condition_variable all_finished;
        std::vector<std::exception_ptr> errors; // one slot per chunk, written by its runner only
    };

    ExecutionMode mode_m;
    std::size_t thread_count_m;
    std::unique_ptr<thread_pool> pool_m; // only for ExecutionMode::Parallel with two or more threads
};

template <range_function Function>
void execution_context::parallel_for(std::size_t count, std::size_t grain, Function function) const {
    ZoneScopedN("pool: parallel_for");
    if (count == 0U) {
        return;
    }
    const std::size_t chunk = std::max<std::size_t>(grain, 1U);
    const std::size_t chunks = (count + chunk - 1U) / chunk;
    if (pool_m == nullptr || chunks < 2U) {
        function(std::size_t{0}, count);
        return;
    }

    const auto state = std::make_shared<parallel_for_state_t>();
    state->errors.resize(chunks);
    Function *const work = &function;
    // Late helpers find no chunk left and never touch `work`, so it is unused after this call returns.
    auto run_chunks = [state, work, chunk, chunks, count]() {
        ZoneScopedN("pool: chunks");
        for (;;) {
            const std::size_t k = state->next_chunk.value.fetch_add(1U);
            if (k >= chunks) {
                return;
            }
            try {
                (*work)(k * chunk, std::min(count, (k + 1U) * chunk));
            } catch (...) {
                state->errors[k] = std::current_exception();
            }
            if (state->finished_chunk.value.fetch_add(1U) + 1U == chunks) {
                const std::lock_guard<std::mutex> _(state->finished_mutex);
                state->all_finished.notify_all();
            }
        }
    };

    const std::size_t helpers = std::min(pool_m->worker_count(), chunks - 1U);
    std::vector<std::future<void>> helper_done; // completion is tracked by finished_chunk
    helper_done.reserve(helpers);
    for (std::size_t i = 0; i < helpers; ++i) {
        helper_done.push_back(pool_m->submit(run_chunks));
    }
    run_chunks();
    {
        ZoneScopedN("pool: wait for workers");  // caller idle = load imbalance
        std::unique_lock<std::mutex> lock(state->finished_mutex);
        state->all_finished.wait(lock, [state, chunks]() { return state->finished_chunk.value.load() == chunks; });
    } // release finished_mutex
    for (const std::exception_ptr &error : state->errors) {
        if (error) [[unlikely]] {
            std::rethrow_exception(error);
        }
    }
}

} // namespace slam
