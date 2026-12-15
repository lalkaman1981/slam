// This is a personal academic project. Dear PVS-Studio, please check it.
// PVS-Studio Static Code Analyzer for C, C++, C#, and Java: http://www.viva64.com

#include "linalg.hpp"
#include "cholesky.hpp"
#include "execution.hpp"

#include <algorithm>
#include <numeric>
#include <limits>

namespace slam {

const char *simdBackendName() noexcept { return detail::simdBackend(); }

std::expected<std::vector<double>, solve_error_t>
solveCholesky(const DenseMatrix &a, std::span<const double> b, const execution_context &context) {
    const auto parallel_rows = [&context](std::size_t count, std::size_t grain, auto rows) {
        context.parallel_for(count, grain, rows);
    };
    return detail::solve_cholesky_blocked(a, b, context.mode(), parallel_rows);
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
