#pragma once

// libc++ 21 has no constexpr <cmath>: `if consteval` uses plain arithmetic, run time calls the library.

#include <cmath>
#include <limits>

namespace slam {

[[nodiscard]] constexpr bool is_finite(double x) noexcept {
    if consteval {
        // Only comparisons: arithmetic that produces an infinity or NaN is not a constant expression.
        constexpr double infinity = std::numeric_limits<double>::infinity();
        return x == x && x != infinity && x != -infinity;
    } else {
        return std::isfinite(x);
    }
}

[[nodiscard]] constexpr double absolute(double x) noexcept {
    if consteval {
        if (x == 0.0) {
            return 0.0; // |-0.0| is +0.0, as with std::abs
        }
        return x < 0.0 ? -x : x;
    } else {
        return std::abs(x);
    }
}

// Run time: std::sqrt. Compile time: Newton's iteration from above, exact for perfect squares, else 1 ulp.
[[nodiscard]] constexpr double square_root(double x) noexcept {
    if consteval {
        if (!(x > 0.0)) {
            return x == 0.0 ? x : std::numeric_limits<double>::quiet_NaN();
        }
        if (x == std::numeric_limits<double>::infinity()) {
            return x;
        }
        double root = x > 1.0 ? x : 1.0; // at or above the root, so the iterates decrease
        for (;;) {
            const double next = 0.5 * (root + x / root);
            if (next >= root) {
                return root;
            }
            root = next;
        }
    } else {
        return std::sqrt(x);
    }
}

} // namespace slam
