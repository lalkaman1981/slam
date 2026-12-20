#pragma once

// Blocked Cholesky solve behind solveCholesky; the row runner is parallel_for at run time, a loop in tests.

#include <algorithm>
#include <cstddef>
#include <expected>
#include <limits>
#include <span>
#include <vector>

#include "constant_math.hpp"
#include "execution.hpp"
#include "linalg.hpp"

namespace slam::detail {

// Columns factored together before the rows below them are computed.
inline constexpr std::size_t cholesky_block_columns = 32;
// Multiply-adds per chunk: local BA (about 100 unknowns) stays on one thread, long pose graphs split.
inline constexpr std::size_t cholesky_chunk_work = 65536;
static_assert(cholesky_block_columns > 0 && cholesky_chunk_work >= cholesky_block_columns,
              "a block holds at least one column and a chunk at least one row of it");

// Runs rows(begin, end) over [0, count) in chunks of grain; parallel_for has this shape.
template <typename Runner>
concept row_runner = requires(const Runner &runner, void (*rows)(std::size_t, std::size_t)) {
    runner(std::size_t{}, std::size_t{}, rows);
};

// Runs every row on the calling thread, in order: the Serial schedule.
struct serial_rows_t {
    template <typename Rows> constexpr void operator()(std::size_t count, std::size_t, Rows rows) const {
        if (count > 0) {
            rows(std::size_t{0}, count);
        }
    }
};

// l(i, j) for j in [j0, j1): the unblocked algorithm's dot product, so entries match on any thread.
constexpr bool cholesky_row_block(const DenseMatrix &a, DenseMatrix &l, std::size_t i, std::size_t j0,
                                  std::size_t j1, ExecutionMode mode) {
    const auto lv = l.view();
    for (std::size_t j = j0; j < j1; ++j) {
        const double s = a(i, j) - innerProduct(l.row(i).first(j), l.row(j).first(j), mode);
        if (!is_finite(s)) [[unlikely]] {
            return false;
        }
        lv[i, j] = s / lv[j, j];
    }
    return true;
}

template <row_runner Runner>
constexpr std::expected<std::vector<double>, solve_error_t>
solve_cholesky_blocked(const DenseMatrix &a, std::span<const double> b, ExecutionMode mode, const Runner &run_rows) {
    const std::size_t n = a.rows();
    if (a.cols() != n || b.size() != n) {
        return std::unexpected(solve_error_t{solve_failure_t::dimension_mismatch, 0});
    }
    double scale = 0.0;
    for (std::size_t i = 0; i < n; ++i) {
        if (!is_finite(a(i, i)) || !is_finite(b[i])) [[unlikely]] {
            return std::unexpected(solve_error_t{solve_failure_t::non_finite_input, i});
        }
        scale = std::max(scale, absolute(a(i, i)));
    }
    const double tolerance = std::numeric_limits<double>::epsilon() * scale * static_cast<double>(n);
    DenseMatrix l(n, n);
    const auto lv = l.view();
    for (std::size_t j0 = 0; j0 < n; j0 += cholesky_block_columns) {
        const std::size_t j1 = std::min(n, j0 + cholesky_block_columns);
        for (std::size_t j = j0; j < j1; ++j) {
            const auto prefix = l.row(j).first(j);
            const double diag = a(j, j) - innerProduct(prefix, prefix, mode);
            if (!is_finite(diag) || diag <= tolerance) [[unlikely]] {
                return std::unexpected(solve_error_t{solve_failure_t::not_positive_definite, j});
            }
            lv[j, j] = square_root(diag);
            for (std::size_t i = j + 1; i < j1; ++i) {
                if (!cholesky_row_block(a, l, i, j, j + 1, mode)) [[unlikely]] {
                    return std::unexpected(solve_error_t{solve_failure_t::non_finite_result, i});
                }
            }
        }
        // The rows below the block depend only on the block and on their own earlier columns.
        const std::size_t below = n - j1;
        const std::size_t row_work = (j1 - j0) * (j0 + j1) / 2U; // multiply-adds per row below
        std::vector<unsigned char> row_ok(below, 1U);
        run_rows(below, std::max<std::size_t>(1U, cholesky_chunk_work / row_work),
                 [&a, &l, &row_ok, j0, j1, mode](std::size_t begin, std::size_t end) {
                     for (std::size_t r = begin; r < end; ++r) {
                         row_ok[r] = cholesky_row_block(a, l, j1 + r, j0, j1, mode) ? 1U : 0U;
                     }
                 });
        const auto failed = std::find(row_ok.begin(), row_ok.end(), 0U);
        if (failed != row_ok.end()) {
            return std::unexpected(solve_error_t{solve_failure_t::non_finite_result,
                                                 j1 + static_cast<std::size_t>(failed - row_ok.begin())});
        }
    }
    // Forward substitution L y = b, then backward L^T x = y.
    std::vector<double> x(n, 0.0);
    for (std::size_t i = 0; i < n; ++i) {
        const double s = b[i] - innerProduct(l.row(i).first(i), std::span<const double>(x).first(i), mode);
        x[i] = s / lv[i, i];
        if (!is_finite(x[i])) [[unlikely]] {
            return std::unexpected(solve_error_t{solve_failure_t::non_finite_result, i});
        }
    }
    for (std::size_t ii = n; ii-- > 0;) {
        double s = x[ii];
        for (std::size_t k = ii + 1; k < n; ++k)
            s -= lv[k, ii] * x[k];
        x[ii] = s / lv[ii, ii];
        if (!is_finite(x[ii])) [[unlikely]] {
            return std::unexpected(solve_error_t{solve_failure_t::non_finite_result, ii});
        }
    }
    return x;
}

} // namespace slam::detail
