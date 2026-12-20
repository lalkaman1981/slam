#pragma once
// Tables and plans that are computed or checked by the compiler (C++26, clang 21).
// Nothing here runs at program start or per call: the kernels read these constants directly.
#include <array>
#include <cstddef>
#include <cstdint>
#include <utility>

namespace pe::ct {

// ------------------------------------------------------------ integer square root

// floor(sqrt(n)) by bisection; std::sqrt is not constexpr in libc++ 21.
consteval int isqrt(int n) {
    int lo = 0, hi = n + 1;  // invariant: lo*lo <= n < hi*hi
    while (hi - lo > 1) {
        const int mid = lo + (hi - lo) / 2;
        (mid * mid <= n ? lo : hi) = mid;
    }
    return lo;
}

// ------------------------------------------------------------ orientation (intensity centroid)

inline constexpr int kOrientRadius = 15;
inline constexpr int kOrientRows = 2 * kOrientRadius + 1;

// Half width of the circular patch in row v: floor(sqrt(R^2 - v^2)). This is the same value the
// reference code gets from static_cast<int>(std::sqrt(R*R - v*v)).
inline constexpr std::array<int, kOrientRows> kOrientUmax = [] {
    std::array<int, kOrientRows> t{};
    for (int v = -kOrientRadius; v <= kOrientRadius; ++v) t[v + kOrientRadius] = isqrt(kOrientRadius * kOrientRadius - v * v);
    return t;
}();

// Number of pixels of the circular patch: sum over rows of 2*umax + 1.
inline constexpr int kOrientPixels = [] {
    int n = 0;
    for (int u : kOrientUmax) n += 2 * u + 1;
    return n;
}();
static_assert(kOrientUmax[kOrientRadius] == kOrientRadius && kOrientUmax[0] == 0 && kOrientUmax[kOrientRows - 1] == 0);
static_assert(kOrientPixels == 709, "radius 15 patch, as used by the original ORB");

// Column index u in [-R, R] stored as int16 (NEON multiplies it with the pixel row).
inline constexpr std::array<int16_t, kOrientRows> kOrientRamp = [] {
    std::array<int16_t, kOrientRows> t{};
    for (int u = -kOrientRadius; u <= kOrientRadius; ++u) t[u + kOrientRadius] = static_cast<int16_t>(u);
    return t;
}();

// ------------------------------------------------------------ BRIEF test pattern

inline constexpr int kBriefPatch = 31;
inline constexpr int kBriefPairs = 256;
using BriefPattern = std::array<std::array<int, 4>, kBriefPairs>;

// The values were produced by cv::RNG (see gen_brief_pattern.cpp), the checks below are done here.
inline constexpr BriefPattern kBriefPattern = {{
#include "brief_pattern_data.inc"
}};

static_assert([] {
    for (const auto& p : kBriefPattern)
        for (int v : p)
            if (v < -kBriefPatch / 2 || v > kBriefPatch / 2) return false;  // every point inside the patch
    return true;
}(), "BRIEF pattern leaves the 31x31 patch");

// ------------------------------------------------------------ FAST run plan

// A run of `arc` contiguous circle pixels is tested as the AND of precomputed runs of 8, 4, 2 and 1
// pixels. plan(arc) lists the pieces: level j covers 2^j pixels, `offset` is the distance from the
// run start. The decomposition is the greedy binary one: 12 = 8 + 4, 9 = 8 + 1, 15 = 8 + 4 + 2 + 1.
struct Piece {
    int level;   // 3 = 8 pixels, 2 = 4, 1 = 2, 0 = 1
    int offset;
};
struct RunPlan {
    std::array<Piece, 4> piece{};
    int count = 0;
    int top_level = 0;  // highest run length needed, so smaller tables are skipped
};

consteval RunPlan make_run_plan(int arc) {
    RunPlan plan;
    int offset = 0;
    for (int level = 3; level >= 0; --level) {
        while (arc >= (1 << level)) {  // 16 = 8 + 8
            plan.piece[plan.count++] = {level, offset};
            offset += 1 << level;
            arc -= 1 << level;
            if (plan.count == 1) plan.top_level = level;
        }
    }
    return plan;
}
static_assert(make_run_plan(12).count == 2 && make_run_plan(12).top_level == 3);
static_assert(make_run_plan(15).count == 4);
static_assert(make_run_plan(1).count == 1 && make_run_plan(1).top_level == 0);
static_assert(make_run_plan(16).count == 2 && make_run_plan(16).piece[1].offset == 8);
// Every plan for arc 1..16 covers exactly `arc` pixels.
static_assert([] {
    for (int arc = 1; arc <= 16; ++arc) {
        const RunPlan plan = make_run_plan(arc);
        int covered = 0;
        for (int i = 0; i < plan.count; ++i) {
            if (plan.piece[i].offset != covered) return false;
            covered += 1 << plan.piece[i].level;
        }
        if (covered != arc) return false;
    }
    return true;
}());

// Calls f(std::integral_constant<int, N>) for the run-time value `value` in [lo, hi].
// Returns false when value is out of range. Used to turn run-time parameters into template arguments.
template <int Lo, int Hi, typename F>
bool dispatch(int value, F&& f) {
    if (value < Lo || value > Hi) return false;
    [&]<int... I>(std::integer_sequence<int, I...>) {
        (void)((value == Lo + I ? (f(std::integral_constant<int, Lo + I>{}), true) : false) || ...);
    }(std::make_integer_sequence<int, Hi - Lo + 1>{});
    return true;
}

}  // namespace pe::ct
