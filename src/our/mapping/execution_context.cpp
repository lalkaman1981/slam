// This is a personal academic project. Dear PVS-Studio, please check it.
// PVS-Studio Static Code Analyzer for C, C++, C#, and Java: http://www.viva64.com

#include "execution_context.hpp"

#include <stdexcept>
#include <thread>

namespace slam {

std::size_t default_thread_count() noexcept {
    const std::size_t hardware = std::thread::hardware_concurrency();
    return std::clamp<std::size_t>(hardware, 1U, max_default_threads);
}

execution_context::execution_context(ExecutionMode mode)
    : execution_context(mode, mode == ExecutionMode::Parallel ? default_thread_count() : std::size_t{1}) {}

execution_context::execution_context(ExecutionMode mode, std::size_t thread_count)
    : execution_context(mode, thread_count, "map worker") {}

execution_context::execution_context(ExecutionMode mode, std::size_t thread_count, const char *thread_name)
    : mode_m(mode), thread_count_m(thread_count) {
    if (thread_count_m == 0U) {
        throw std::invalid_argument("execution_context needs at least one thread");
    }
    if (mode_m != ExecutionMode::Parallel && thread_count_m != 1U) {
        throw std::invalid_argument("only ExecutionMode::Parallel can use more than one thread");
    }
    if (mode_m == ExecutionMode::Parallel && thread_count_m > 1U) {
        pool_m = std::make_unique<thread_pool>(thread_count_m - 1U, thread_name); // the caller is the last thread
    }
}

execution_context::~execution_context() = default;

ExecutionMode execution_context::mode() const noexcept { return mode_m; }

std::size_t execution_context::thread_count() const noexcept { return thread_count_m; }

} // namespace slam
