#pragma once

// Thread pool after the course lecture (cpp1_app_parallel_threads, pp. 173-175, adapted from
// A. Williams, "C++ Concurrency in Action"). Three problems the lecture points out are fixed:
// workers sleep on a condition variable instead of spinning with yield(), submit() returns a
// future that carries the task's exception, and queued work is finished before shutdown.

#include <condition_variable>
#include <cstddef>
#include <deque>
#include <future>
#include <mutex>
#include <thread>
#include <utility>
#include <vector>

namespace slam {

// Joins every joinable thread of the vector when it goes out of scope (lecture p.174), so a
// thread is never destroyed while joinable (HIC 18.2.1).
class join_threads {
  public:
    explicit join_threads(std::vector<std::thread> &threads) noexcept;
    join_threads(const join_threads &) = delete;
    join_threads &operator=(const join_threads &) = delete;
    join_threads(join_threads &&) = delete;
    join_threads &operator=(join_threads &&) = delete;
    ~join_threads();

  private:
    std::vector<std::thread> &threads_m;
};

class thread_pool {
  public:
    explicit thread_pool(std::size_t worker_count);
    thread_pool(const thread_pool &) = delete;
    thread_pool &operator=(const thread_pool &) = delete;
    thread_pool(thread_pool &&) = delete;
    thread_pool &operator=(thread_pool &&) = delete;
    ~thread_pool();

    // Queues a task. The future becomes ready when the task has run and rethrows its exception.
    template <typename Function> [[nodiscard]] std::future<void> submit(Function function) {
        std::packaged_task<void()> task(std::move(function));
        std::future<void> result = task.get_future();
        {
            const std::lock_guard<std::mutex> lock(queue_mutex_m);
            work_queue_m.push_back(std::move(task));
        } // release queue_mutex_m
        queue_ready_m.notify_one();
        return result;
    }

    [[nodiscard]] std::size_t worker_count() const noexcept;

  private:
    void worker_thread();

    std::mutex queue_mutex_m;
    std::condition_variable queue_ready_m;
    std::deque<std::packaged_task<void()>> work_queue_m; // guarded by queue_mutex_m
    bool done_m = false;                                 // guarded by queue_mutex_m
    std::vector<std::thread> threads_m;
    join_threads joiner_m; // declared last: joins the workers before the queue is destroyed
};

} // namespace slam
