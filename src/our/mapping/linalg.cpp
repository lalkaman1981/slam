// This is a personal academic project. Dear PVS-Studio, please check it.
// PVS-Studio Static Code Analyzer for C, C++, C#, and Java: http://www.viva64.com

#include "linalg.hpp"
#include "execution.hpp"

#include <algorithm>
#include <numeric>
#include <limits>

namespace slam {

const char *simdBackendName() noexcept { return detail::simdBackend(); }

bool invert3(const Mat3 &a, Mat3 &inverse) {
    const double c00 = a(1, 1) * a(2, 2) - a(1, 2) * a(2, 1);
    const double c01 = a(1, 2) * a(2, 0) - a(1, 0) * a(2, 2);
    const double c02 = a(1, 0) * a(2, 1) - a(1, 1) * a(2, 0);
    const double det = a(0, 0) * c00 + a(0, 1) * c01 + a(0, 2) * c02;
    double scale = 0.0;
    for (double v : a.data)
        scale = std::max(scale, std::abs(v));
    if (scale == 0.0 || std::abs(det) <= 1e-14 * scale * scale * scale) return false;
    const double inv = 1.0 / det;
    inverse(0, 0) = c00 * inv;
    inverse(0, 1) = (a(0, 2) * a(2, 1) - a(0, 1) * a(2, 2)) * inv;
    inverse(0, 2) = (a(0, 1) * a(1, 2) - a(0, 2) * a(1, 1)) * inv;
    inverse(1, 0) = c01 * inv;
    inverse(1, 1) = (a(0, 0) * a(2, 2) - a(0, 2) * a(2, 0)) * inv;
    inverse(1, 2) = (a(0, 2) * a(1, 0) - a(0, 0) * a(1, 2)) * inv;
    inverse(2, 0) = c02 * inv;
    inverse(2, 1) = (a(0, 1) * a(2, 0) - a(0, 0) * a(2, 1)) * inv;
    inverse(2, 2) = (a(0, 0) * a(1, 1) - a(0, 1) * a(1, 0)) * inv;
    return true;
}

namespace {

// Columns factored together before the rows below them are computed.
constexpr std::size_t cholesky_block_columns = 32;
// Multiply-adds per parallel chunk. Smaller systems (local BA, about 100 unknowns) then run on
// the calling thread; the pose graph of a long sequence (over 1000 unknowns) is split.
constexpr std::size_t cholesky_chunk_work = 65536;

// l(i, j) for j in [j0, j1) from the columns row i already holds. This is the same dot product as
// the unblocked algorithm, so every entry is bit-identical whichever thread computes it.
bool cholesky_row_block(const DenseMatrix &a, DenseMatrix &l, std::size_t i, std::size_t j0, std::size_t j1,
                        ExecutionMode mode) {
    for (std::size_t j = j0; j < j1; ++j) {
        const double s = a(i, j) - detail::innerProduct(l.row(i).first(j), l.row(j).first(j), mode);
        if (!std::isfinite(s)) {
            return false;
        }
        l(i, j) = s / l(j, j);
    }
    return true;
}

} // namespace

bool solveCholesky(const DenseMatrix &a, const std::vector<double> &b, std::vector<double> &x,
                   const execution_context &context) {
    const ExecutionMode mode = context.mode();
    const std::size_t n = a.rows();
    if (a.cols() != n || b.size() != n) return false;
    double scale = 0.0;
    for (std::size_t i = 0; i < n; ++i) {
        if (!std::isfinite(a(i, i)) || !std::isfinite(b[i])) return false;
        scale = std::max(scale, std::abs(a(i, i)));
    }
    const double tolerance = std::numeric_limits<double>::epsilon() * scale * static_cast<double>(n);
    DenseMatrix l(n, n);
    for (std::size_t j0 = 0; j0 < n; j0 += cholesky_block_columns) {
        const std::size_t j1 = std::min(n, j0 + cholesky_block_columns);
        // Diagonal block, column by column.
        for (std::size_t j = j0; j < j1; ++j) {
            const auto prefix = l.row(j).first(j);
            const double diag = a(j, j) - detail::innerProduct(prefix, prefix, mode);
            if (!std::isfinite(diag) || diag <= tolerance) return false;
            l(j, j) = std::sqrt(diag);
            for (std::size_t i = j + 1; i < j1; ++i) {
                if (!cholesky_row_block(a, l, i, j, j + 1, mode)) return false;
            }
        }
        // The rows below the block depend only on the block and on their own earlier columns.
        const std::size_t below = n - j1;
        const std::size_t row_work = (j1 - j0) * (j0 + j1) / 2U; // multiply-adds per row below
        std::vector<unsigned char> row_ok(below, 1U);
        context.parallel_for(below, std::max<std::size_t>(1U, cholesky_chunk_work / row_work),
                             [&a, &l, &row_ok, j0, j1, mode](std::size_t begin, std::size_t end) {
                                 for (std::size_t r = begin; r < end; ++r) {
                                     row_ok[r] = cholesky_row_block(a, l, j1 + r, j0, j1, mode) ? 1U : 0U;
                                 }
                             });
        if (std::find(row_ok.begin(), row_ok.end(), 0U) != row_ok.end()) return false;
    }
    // Forward substitution L y = b, then backward L^T x = y.
    x.assign(n, 0.0);
    for (std::size_t i = 0; i < n; ++i) {
        const double s = b[i] - detail::innerProduct(l.row(i).first(i), std::span<const double>(x).first(i), mode);
        x[i] = s / l(i, i);
        if (!std::isfinite(x[i])) return false;
    }
    for (std::size_t ii = n; ii-- > 0;) {
        double s = x[ii];
        for (std::size_t k = ii + 1; k < n; ++k)
            s -= l(k, ii) * x[k];
        x[ii] = s / l(ii, ii);
        if (!std::isfinite(x[ii])) return false;
    }
    return true;
}

void symmetricEigen(const DenseMatrix &a, std::vector<double> &values, DenseMatrix &vectors) {
    const std::size_t n = a.rows();
    DenseMatrix m = a;
    DenseMatrix v(n, n);
    for (std::size_t i = 0; i < n; ++i)
        v(i, i) = 1.0;

    constexpr int kMaxSweeps = 100;
    for (int sweep = 0; sweep < kMaxSweeps; ++sweep) {
        double offDiagonal = 0.0;
        for (std::size_t p = 0; p < n; ++p)
            for (std::size_t q = p + 1; q < n; ++q)
                offDiagonal += m(p, q) * m(p, q);
        if (offDiagonal < 1e-30) break;

        for (std::size_t p = 0; p < n; ++p) {
            for (std::size_t q = p + 1; q < n; ++q) {
                if (std::abs(m(p, q)) < 1e-300) continue;
                const double theta = (m(q, q) - m(p, p)) / (2.0 * m(p, q));
                const double t =
                    (theta >= 0.0 ? 1.0 : -1.0) / (std::abs(theta) + std::sqrt(theta * theta + 1.0));
                const double c = 1.0 / std::sqrt(t * t + 1.0);
                const double s = t * c;
                for (std::size_t k = 0; k < n; ++k) {
                    const double mkp = m(k, p);
                    const double mkq = m(k, q);
                    m(k, p) = c * mkp - s * mkq;
                    m(k, q) = s * mkp + c * mkq;
                }
                for (std::size_t k = 0; k < n; ++k) {
                    const double mpk = m(p, k);
                    const double mqk = m(q, k);
                    m(p, k) = c * mpk - s * mqk;
                    m(q, k) = s * mpk + c * mqk;
                }
                for (std::size_t k = 0; k < n; ++k) {
                    const double vkp = v(k, p);
                    const double vkq = v(k, q);
                    v(k, p) = c * vkp - s * vkq;
                    v(k, q) = s * vkp + c * vkq;
                }
            }
        }
    }

    std::vector<std::size_t> order(n);
    std::iota(order.begin(), order.end(), std::size_t{0});
    std::sort(order.begin(), order.end(), [&m](std::size_t i, std::size_t j) { return m(i, i) < m(j, j); });
    values.resize(n);
    vectors = DenseMatrix(n, n);
    for (std::size_t k = 0; k < n; ++k) {
        values[k] = m(order[k], order[k]);
        for (std::size_t r = 0; r < n; ++r)
            vectors(r, k) = v(r, order[k]);
    }
}

} // namespace slam
