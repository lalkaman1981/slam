#pragma once

// Thread pool adapted from the course lecture (pp. 173-175; Williams, C++ Concurrency in Action).

#include <condition_variable>
#include <cstddef>
#include <deque>
#include <future>
#include <mutex>
#include <thread>
#include <utility>
#include <vector>

namespace slam {

// Joins the vector's threads on destruction so none is destroyed joinable (lecture p.174, HIC 18.2.1).
class join_threads {
  public:
    explicit join_threads(std::vector<std::thread> &threads) noexcept;
    join_threads(const join_threads &) = delete("join_threads refers to one vector of threads");
    join_threads &operator=(const join_threads &) = delete("join_threads refers to one vector of threads");
    join_threads(join_threads &&) = delete("join_threads refers to one vector of threads");
    join_threads &operator=(join_threads &&) = delete("join_threads refers to one vector of threads");
    ~join_threads();

  private:
    std::vector<std::thread> &threads_m;
};

class thread_pool {
  public:
    explicit thread_pool(std::size_t worker_count);
    // thread_name labels the workers in a profiler; it must outlive the pool (a string literal).
    thread_pool(std::size_t worker_count, const char *thread_name);
    thread_pool(const thread_pool &) = delete("workers point to this pool");
    thread_pool &operator=(const thread_pool &) = delete("workers point to this pool");
    thread_pool(thread_pool &&) = delete("workers point to this pool");
    thread_pool &operator=(thread_pool &&) = delete("workers point to this pool");
    ~thread_pool();

    // Queues a task. The future becomes ready when the task has run and rethrows its exception.
    template <typename Function> [[nodiscard]] std::future<void> submit(Function function) {
        std::packaged_task<void()> task(std::move(function));
        std::future<void> result = task.get_future();
        {
            const std::lock_guard<std::mutex> _(queue_mutex_m); // C++26 placeholder: held to the end of the block
            work_queue_m.push_back(std::move(task));
        } // release queue_mutex_m
        queue_ready_m.notify_one();
        return result;
    }

    [[nodiscard]] std::size_t worker_count() const noexcept;
    [[nodiscard]] const char *thread_name() const noexcept;

  private:
    void worker_thread();

    const char *thread_name_m;
    std::mutex queue_mutex_m;
    std::condition_variable queue_ready_m;
    std::deque<std::packaged_task<void()>> work_queue_m; // guarded by queue_mutex_m
    bool done_m = false;                                 // guarded by queue_mutex_m
    std::vector<std::thread> threads_m;
    join_threads joiner_m; // declared last: its destructor joins the workers once they drain the queue
};

} // namespace slam
