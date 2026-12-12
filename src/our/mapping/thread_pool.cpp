// This is a personal academic project. Dear PVS-Studio, please check it.
// PVS-Studio Static Code Analyzer for C, C++, C#, and Java: http://www.viva64.com

#include "thread_pool.hpp"

namespace slam {

join_threads::join_threads(std::vector<std::thread> &threads) noexcept : threads_m(threads) {}

join_threads::~join_threads() {
    for (std::thread &thread : threads_m) {
        if (thread.joinable()) {
            thread.join();
        }
    }
}

thread_pool::thread_pool(std::size_t worker_count) : joiner_m(threads_m) {
    try {
        threads_m.reserve(worker_count);
        for (std::size_t i = 0; i < worker_count; ++i) {
            threads_m.emplace_back([this]() { worker_thread(); });
        }
    } catch (...) {
        {
            const std::lock_guard<std::mutex> lock(queue_mutex_m);
            done_m = true;
        } // release queue_mutex_m
        queue_ready_m.notify_all();
        throw; // joiner_m joins the workers that did start
    }
}

thread_pool::~thread_pool() {
    {
        const std::lock_guard<std::mutex> lock(queue_mutex_m);
        done_m = true;
    } // release queue_mutex_m
    queue_ready_m.notify_all();
    // joiner_m (the last member) is destroyed first and waits for the workers to drain the queue.
}

std::size_t thread_pool::worker_count() const noexcept { return threads_m.size(); }

void thread_pool::worker_thread() {
    for (;;) {
        std::packaged_task<void()> task;
        {
            std::unique_lock<std::mutex> lock(queue_mutex_m);
            queue_ready_m.wait(lock, [this]() { return done_m || !work_queue_m.empty(); });
            if (work_queue_m.empty()) {
                return; // done_m is set and nothing is left to run
            }
            task = std::move(work_queue_m.front());
            work_queue_m.pop_front();
        } // release queue_mutex_m
        task(); // an exception is stored in the task's future, not thrown here
    }
}

} // namespace slam
