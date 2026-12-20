#pragma once

#include <array>
#include <cstddef>

namespace slam {

// Threads of each pool in parallel mode, caller included.
struct pipeline_threads_t {
    std::size_t features;
    std::size_t relocalization;
    std::size_t mapping;
};

// Single-thread seconds per stage on TUM fr1/desk2 at -O2 (M5 Max).
inline constexpr std::array<double, 3> pipeline_stage_work = {6.15, 4.18, 5.82};
// Equal weights: on desk2, 6/6/6 is faster than the work-proportional 7/5/6.
inline constexpr std::array<double, 3> pipeline_thread_weights = {1.0, 1.0, 1.0};

// Splits the hardware threads in proportion to weights (largest remainder); each pool keeps its caller.
[[nodiscard]] constexpr pipeline_threads_t split_pipeline_threads(std::size_t hardware,
                                                                  const std::array<double, 3> &weights) {
    constexpr std::size_t pools = 3;
    double total = 0.0;
    for (const double weight : weights) total += weight;
    std::array<std::size_t, pools> threads{};
    std::array<double, pools> remainder{};
    std::size_t used = 0;
    for (std::size_t i = 0; i < pools; ++i) {
        const double exact = static_cast<double>(hardware) * weights[i] / total;
        threads[i] = exact < 1.0 ? 1U : static_cast<std::size_t>(exact);
        remainder[i] = exact - static_cast<double>(threads[i]);
        used += threads[i];
    }
    while (used < hardware) {
        std::size_t best = 0;
        for (std::size_t i = 1; i < pools; ++i)
            if (remainder[i] > remainder[best]) best = i;
        ++threads[best];
        remainder[best] -= 1.0;
        ++used;
    }
    while (used > hardware) {
        std::size_t best = 0;
        for (std::size_t i = 1; i < pools; ++i)
            if (threads[i] > threads[best]) best = i;
        if (threads[best] == 1U) break;
        --threads[best];
        --used;
    }
    return {threads[0], threads[1], threads[2]};
}

[[nodiscard]] constexpr pipeline_threads_t split_pipeline_threads(std::size_t hardware) {
    return split_pipeline_threads(hardware, pipeline_thread_weights);
}

static_assert([] {
    const pipeline_threads_t split = split_pipeline_threads(18, pipeline_stage_work);
    return split.features == 7 && split.relocalization == 5 && split.mapping == 6;
}(), "split by single-thread work, 18 threads give 7/5/6");
static_assert([] {
    const pipeline_threads_t split = split_pipeline_threads(18);
    return split.features == 6 && split.relocalization == 6 && split.mapping == 6;
}(), "the default gives the M5 Max 6/6/6");
static_assert(split_pipeline_threads(1).mapping == 1, "every pool keeps its caller");

} // namespace slam
