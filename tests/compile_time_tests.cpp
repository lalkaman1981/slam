// static_assert tests of person 3's math (C++26), plus run-time checks that the folded forms match the loops.

#include "cholesky.hpp"
#include "constant_math.hpp"
#include "linalg.hpp"
#include "map.hpp"
#include "se3.hpp"

#include <bit>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <iostream>
#include <limits>
#include <random>
#include <stdexcept>
#include <vector>

namespace {

using slam::Mat3;
using slam::Vec3;

// --- constant_math.hpp ------------------------------------------------------------------------

static_assert(slam::square_root(169.0) == 13.0 && slam::square_root(0.25) == 0.5);
static_assert(slam::square_root(0.0) == 0.0 && slam::square_root(-1.0) != slam::square_root(-1.0)); // NaN
static_assert(slam::absolute(-2.5) == 2.5 && std::bit_cast<std::uint64_t>(slam::absolute(-0.0)) == 0U);
static_assert(slam::is_finite(1e308) && !slam::is_finite(std::numeric_limits<double>::infinity()));
static_assert(!slam::is_finite(std::numeric_limits<double>::quiet_NaN()));

// --- Pyramid tables (map.hpp), built by a consteval function -------------------------------------

static_assert(slam::pyramid.scale.size() == slam::pyramid_levels);
static_assert(slam::pyramid.scale[0] == 1.0 && slam::pyramid.scale[1] == slam::pyramid_scale);
static_assert(slam::pyramid.sigma2[2] == slam::pyramid.scale[2] * slam::pyramid.scale[2]);
static_assert(slam::Map::invLevelSigma2[0] == 1.0, "the Map views refer to the same tables");

// --- Fixed-size matrices (linalg.hpp) ---------------------------------------------------------

constexpr Mat3 rotation_z_90() { // 90 degrees about z: every entry is exact
    Mat3 r{};
    r(0, 1) = -1.0;
    r(1, 0) = 1.0;
    r(2, 2) = 1.0;
    return r;
}

static_assert(Mat3::identity() * Mat3::identity() == Mat3::identity());
static_assert(rotation_z_90() * rotation_z_90().transpose() == Mat3::identity(), "R R^T = I");
static_assert(slam::dot(slam::makeVec3(1, 2, 3), slam::makeVec3(4, 5, 6)) == 32.0);
static_assert(slam::norm(slam::makeVec3(3, 4, 12)) == 13.0);
static_assert(slam::cross(slam::makeVec3(1, 0, 0), slam::makeVec3(0, 1, 0)) == slam::makeVec3(0, 0, 1));
static_assert(slam::skew(slam::makeVec3(1, 2, 3)) * slam::makeVec3(4, 5, 6) ==
                  slam::cross(slam::makeVec3(1, 2, 3), slam::makeVec3(4, 5, 6)),
              "skew(v) w = v x w");

constexpr slam::Pose example_pose() {
    slam::Pose pose;
    pose.R = rotation_z_90();
    pose.t = slam::makeVec3(1, 2, 3);
    return pose;
}
static_assert(slam::transformPoint(example_pose(), slam::makeVec3(1, 0, 0)) == slam::makeVec3(1, 3, 3));

// Quaternions: the identity and a half turn about z convert exactly both ways.
static_assert(slam::rotationToQuaternion(Mat3::identity()) == std::array<double, 4>{0, 0, 0, 1});
constexpr Mat3 half_turn_z() {
    Mat3 r{};
    r(0, 0) = -1.0;
    r(1, 1) = -1.0;
    r(2, 2) = 1.0;
    return r;
}
static_assert(slam::rotationToQuaternion(half_turn_z()) == std::array<double, 4>{0, 0, 1, 0});
static_assert(slam::quaternionToRotation(0, 0, 0, 1) == half_turn_z());

// --- invert3 and std::expected ----------------------------------------------------------------

constexpr Mat3 diagonal(double a, double b, double c) {
    Mat3 m{};
    m(0, 0) = a;
    m(1, 1) = b;
    m(2, 2) = c;
    return m;
}
static_assert(slam::invert3(diagonal(2, 4, 8)).value() == diagonal(0.5, 0.25, 0.125));
static_assert(slam::invert3(Mat3{}).error() ==
              slam::solve_error_t{slam::solve_failure_t::singular, 0});

// --- Cholesky (cholesky.hpp), the same template solveCholesky runs ---------------------------

// a = L L^T with integer lower-triangular L, b = a x_true: sqrt and division are exact, so x == x_true.
constexpr slam::DenseMatrix product_with_transpose(const slam::DenseMatrix &lower) {
    const std::size_t n = lower.rows();
    slam::DenseMatrix a(n, n);
    for (std::size_t i = 0; i < n; ++i)
        for (std::size_t j = 0; j < n; ++j)
            for (std::size_t k = 0; k < n; ++k)
                a(i, j) += lower(i, k) * lower(j, k);
    return a;
}

constexpr std::vector<double> times(const slam::DenseMatrix &a, const std::vector<double> &x) {
    std::vector<double> b(a.rows(), 0.0);
    for (std::size_t i = 0; i < a.rows(); ++i)
        for (std::size_t j = 0; j < a.cols(); ++j)
            b[i] += a(i, j) * x[j];
    return b;
}

constexpr bool solves_exact_3x3() {
    slam::DenseMatrix lower(3, 3);
    lower(0, 0) = 2;
    lower(1, 0) = 1;
    lower(1, 1) = 3;
    lower(2, 0) = -1;
    lower(2, 1) = 2;
    lower(2, 2) = 4;
    const slam::DenseMatrix a = product_with_transpose(lower);
    const std::vector<double> truth{1, -2, 3};
    const auto x = slam::detail::solve_cholesky_blocked(a, times(a, truth), slam::ExecutionMode::Serial,
                                                        slam::detail::serial_rows_t{});
    return x.has_value() && *x == truth;
}
static_assert(solves_exact_3x3());

// 40 unknowns cross the 32-column block boundary, so the blocked part runs; L has 2 on the diagonal, 1 below.
constexpr bool solves_exact_blocked_system() {
    constexpr std::size_t n = 40;
    static_assert(n > slam::detail::cholesky_block_columns);
    // a = L L^T is written directly (tridiagonal); the general product exceeds the constexpr step limit.
    slam::DenseMatrix a(n, n);
    std::vector<double> truth(n);
    for (std::size_t i = 0; i < n; ++i) {
        a(i, i) = i == 0 ? 4.0 : 5.0;
        if (i > 0) a(i, i - 1) = a(i - 1, i) = 2.0;
        truth[i] = static_cast<double>(i % 5) - 2.0;
    }
    const auto x = slam::detail::solve_cholesky_blocked(a, times(a, truth), slam::ExecutionMode::SerialSimd,
                                                        slam::detail::serial_rows_t{});
    return x.has_value() && *x == truth;
}
static_assert(solves_exact_blocked_system());

constexpr slam::solve_error_t failure_of_indefinite() {
    slam::DenseMatrix a(2, 2);
    a(0, 0) = a(1, 1) = 1;
    a(0, 1) = a(1, 0) = 2; // eigenvalues 3 and -1
    const std::vector<double> b{1, 1};
    return slam::detail::solve_cholesky_blocked(a, b, slam::ExecutionMode::Serial, slam::detail::serial_rows_t{})
        .error();
}
static_assert(failure_of_indefinite() == slam::solve_error_t{slam::solve_failure_t::not_positive_definite, 1});

constexpr bool dense_matrix_is_row_major() {
    slam::DenseMatrix m(2, 3);
    m.view()[1, 2] = 7.0; // std::mdspan with the C++23 multidimensional subscript
    return m(1, 2) == 7.0 && m.row(1)[2] == 7.0 && m.view().extent(0) == 2 && m.view().extent(1) == 3;
}
static_assert(dense_matrix_is_row_major());

// Reading outside a matrix, as in static_assert(Mat3{}(3, 0) == 0.0), does not compile.

// --- Run time: the compile-time forms give the same doubles as the loops ----------------------

void require(bool condition, const char *message) {
    if (!condition) {
        throw std::runtime_error(message);
    }
}

bool same_bits(double a, double b) { return std::bit_cast<std::uint64_t>(a) == std::bit_cast<std::uint64_t>(b); }

void pyramid_matches_runtime_loop() {
    volatile double factor = slam::pyramid_scale; // keeps the loop below out of constant folding
    double s = 1.0;
    for (std::size_t level = 0; level < slam::pyramid_levels; ++level) {
        require(same_bits(slam::pyramid.scale[level], s), "pyramid scale differs from the run-time loop");
        require(same_bits(slam::pyramid.sigma2[level], s * s), "pyramid sigma2 differs from the run-time loop");
        require(same_bits(slam::pyramid.inv_sigma2[level], 1.0 / (s * s)),
                "pyramid 1/sigma2 differs from the run-time loop");
        s *= factor;
    }
}

template <std::size_t N> double loop_dot(const slam::Matrix<N, 1> &a, const slam::Matrix<N, 1> &b) {
    double s = 0.0;
    for (std::size_t i = 0; i < N; ++i)
        s += a[i] * b[i];
    return s;
}

// The left fold in slam::dot must match a sequential sum bit for bit.
template <std::size_t N> void fold_dot_matches_loop(std::mt19937_64 &rng) {
    std::uniform_real_distribution<double> value(-1e3, 1e3);
    for (int trial = 0; trial < 100000; ++trial) {
        slam::Matrix<N, 1> a, b;
        for (std::size_t i = 0; i < N; ++i) {
            a[i] = value(rng);
            b[i] = trial % 7 == 0 ? -0.0 : value(rng); // also signed zeros
        }
        require(same_bits(slam::dot(a, b), loop_dot(a, b)), "folded dot differs from the loop");
    }
}

void runtime_paths_unchanged(std::mt19937_64 &rng) {
    std::uniform_real_distribution<double> value(0.0, 1e6);
    for (int trial = 0; trial < 100000; ++trial) {
        const double x = value(rng);
        require(same_bits(slam::square_root(x), std::sqrt(x)), "run-time square_root is not std::sqrt");
    }
}

} // namespace

int main() {
    try {
        std::mt19937_64 rng(2026);
        pyramid_matches_runtime_loop();
        fold_dot_matches_loop<2>(rng);
        fold_dot_matches_loop<3>(rng);
        fold_dot_matches_loop<6>(rng);
        runtime_paths_unchanged(rng);
        std::cout << "compile-time tests passed (static_assert), run-time forms match the former code\n";
        return 0;
    } catch (const std::exception &error) {
        std::cerr << "compile-time test failed: " << error.what() << '\n';
        return 1;
    }
}
