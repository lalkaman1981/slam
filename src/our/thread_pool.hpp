#pragma once
// Minimal persistent thread pool with a dynamic-scheduling parallel_for.
// The caller thread takes part in the work, so `total` threads means total-1 workers.
// Results must be written to pre-indexed slots by the task, which keeps the output
// independent of scheduling.
#include <atomic>
#include "profiling.hpp"
#include <condition_variable>
#include <cstddef>
#include <exception>
#include <functional>
#include <mutex>
#include <thread>
#include <vector>

namespace pe {

class ThreadPool {
public:
    explicit ThreadPool(unsigned total) : total_(total == 0 ? 1 : total) {
        for (unsigned i = 1; i < total_; ++i) workers_.emplace_back([this] { worker_loop(); });
    }

    ~ThreadPool() {
        {
            std::lock_guard<std::mutex> lock(mutex_);
            stop_ = true;
        }
        wake_.notify_all();
        for (auto& t : workers_) t.join();
    }

    ThreadPool(const ThreadPool&) = delete;
    ThreadPool& operator=(const ThreadPool&) = delete;

    unsigned size() const { return total_; }

    // Calls fn(i) for i in [0, n). Tasks are handed out one at a time (dynamic schedule).
    void parallel_for(std::size_t n, const std::function<void(std::size_t)>& fn) {
        ZoneScopedN("extract pool: parallel_for");
        if (n == 0) return;
        if (total_ == 1 || n == 1) {
            for (std::size_t i = 0; i < n; ++i) fn(i);
            return;
        }
        {
            std::lock_guard<std::mutex> lock(mutex_);
            job_ = &fn;
            count_ = n;
            next_.store(0);
            pending_ = workers_.size();
            error_ = nullptr;
            ++generation_;
        }
        wake_.notify_all();
        run_tasks();
        ZoneNamedN(wait_zone, "extract pool: wait for workers", true);  // caller idle = load imbalance
        std::unique_lock<std::mutex> lock(mutex_);
        done_.wait(lock, [this] { return pending_ == 0; });
        job_ = nullptr;
        if (error_) std::rethrow_exception(error_);
    }

private:
    void run_tasks() {
        ZoneScopedN("extract pool: tasks");
        for (;;) {
            const std::size_t i = next_.fetch_add(1);
            if (i >= count_) break;
            try {
                (*job_)(i);
            } catch (...) {
                std::lock_guard<std::mutex> lock(error_mutex_);
                if (!error_) error_ = std::current_exception();
            }
        }
    }

    void worker_loop() {
        SLAM_THREAD_NAME("extract worker");
        std::size_t seen = 0;
        for (;;) {
            std::unique_lock<std::mutex> lock(mutex_);
            wake_.wait(lock, [&] { return stop_ || generation_ != seen; });  // idle: no zone, shows as a gap
            if (stop_) return;
            seen = generation_;
            lock.unlock();
            run_tasks();
            lock.lock();
            if (--pending_ == 0) done_.notify_one();
        }
    }

    unsigned total_;
    std::vector<std::thread> workers_;
    std::mutex mutex_, error_mutex_;
    std::condition_variable wake_, done_;
    const std::function<void(std::size_t)>* job_ = nullptr;
    std::size_t count_ = 0;
    std::atomic<std::size_t> next_{0};
    std::size_t pending_ = 0;
    std::size_t generation_ = 0;
    bool stop_ = false;
    std::exception_ptr error_;
};

}  // namespace pe
