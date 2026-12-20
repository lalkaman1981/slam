#pragma once

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <expected>
#include <mdspan>
#include <span>
#include <vector>

#include "constant_math.hpp"
#include "execution_context.hpp"
#include "execution_mode.hpp"

namespace slam {

// Fixed-size row-major matrix (column vectors are Matrix<N, 1>); constexpr, checked by static_assert tests.
template <std::size_t R, std::size_t C> struct Matrix {
    std::array<double, R * C> data{};

    static constexpr Matrix identity()
        requires(R == C)
    {
        Matrix m{};
        for (std::size_t i = 0; i < R; ++i)
            m(i, i) = 1.0;
        return m;
    }

    constexpr double &operator()(std::size_t r, std::size_t c) { return data[r * C + c]; }
    constexpr double operator()(std::size_t r, std::size_t c) const { return data[r * C + c]; }
    constexpr double &operator[](std::size_t i) { return data[i]; }
    constexpr double operator[](std::size_t i) const { return data[i]; }

    constexpr Matrix &operator+=(const Matrix &o) {
        for (std::size_t i = 0; i < R * C; ++i)
            data[i] += o.data[i];
        return *this;
    }
    constexpr Matrix &operator-=(const Matrix &o) {
        for (std::size_t i = 0; i < R * C; ++i)
            data[i] -= o.data[i];
        return *this;
    }
    constexpr Matrix &operator*=(double s) {
        for (double &v : data)
            v *= s;
        return *this;
    }

    [[nodiscard]] constexpr Matrix<C, R> transpose() const {
        Matrix<C, R> out{};
        for (std::size_t r = 0; r < R; ++r)
            for (std::size_t c = 0; c < C; ++c)
                out(c, r) = (*this)(r, c);
        return out;
    }

    constexpr bool operator==(const Matrix &) const = default;
};

template <std::size_t R, std::size_t C> constexpr Matrix<R, C> operator+(Matrix<R, C> a, const Matrix<R, C> &b) {
    a += b;
    return a;
}

template <std::size_t R, std::size_t C> constexpr Matrix<R, C> operator-(Matrix<R, C> a, const Matrix<R, C> &b) {
    a -= b;
    return a;
}

template <std::size_t R, std::size_t C> constexpr Matrix<R, C> operator-(Matrix<R, C> a) {
    a *= -1.0;
    return a;
}

template <std::size_t R, std::size_t C> constexpr Matrix<R, C> operator*(Matrix<R, C> a, double s) {
    a *= s;
    return a;
}

template <std::size_t R, std::size_t C> constexpr Matrix<R, C> operator*(double s, Matrix<R, C> a) {
    a *= s;
    return a;
}

template <std::size_t R, std::size_t K, std::size_t C>
constexpr Matrix<R, C> operator*(const Matrix<R, K> &a, const Matrix<K, C> &b) {
    Matrix<R, C> out{};
    for (std::size_t r = 0; r < R; ++r)
        for (std::size_t k = 0; k < K; ++k) {
            const double v = a(r, k);
            if (v == 0.0) continue;
            for (std::size_t c = 0; c < C; ++c)
                out(r, c) += v * b(k, c);
        }
    return out;
}

using Vec2 = Matrix<2, 1>;
using Vec3 = Matrix<3, 1>;
using Vec4 = Matrix<4, 1>;
using Vec6 = Matrix<6, 1>;
using Mat3 = Matrix<3, 3>;
using Mat6 = Matrix<6, 6>;
using Mat36 = Matrix<3, 6>;
using Mat63 = Matrix<6, 3>;

constexpr Vec3 makeVec3(double x, double y, double z) {
    Vec3 v;
    v[0] = x;
    v[1] = y;
    v[2] = z;
    return v;
}

// C++26 binding pack; the fold starts at 0.0 and adds terms in index order, so the sum is fixed.
template <std::size_t N> constexpr double dot(const Matrix<N, 1> &a, const Matrix<N, 1> &b) {
    const auto &[... x] = a.data;
    const auto &[... y] = b.data;
    return (0.0 + ... + (x * y));
}

template <std::size_t N> constexpr double squaredNorm(const Matrix<N, 1> &a) { return dot(a, a); }

template <std::size_t N> constexpr double norm(const Matrix<N, 1> &a) { return square_root(dot(a, a)); }

constexpr Vec3 cross(const Vec3 &a, const Vec3 &b) {
    return makeVec3(a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]);
}

constexpr Mat3 skew(const Vec3 &v) {
    Mat3 m{};
    m(0, 1) = -v[2];
    m(0, 2) = v[1];
    m(1, 0) = v[2];
    m(1, 2) = -v[0];
    m(2, 0) = -v[1];
    m(2, 1) = v[0];
    return m;
}

template <std::size_t BR, std::size_t BC, std::size_t R, std::size_t C>
constexpr void setBlock(Matrix<R, C> &m, std::size_t r0, std::size_t c0, const Matrix<BR, BC> &b) {
    for (std::size_t r = 0; r < BR; ++r)
        for (std::size_t c = 0; c < BC; ++c)
            m(r0 + r, c0 + c) = b(r, c);
}

// Why a solve failed; index is the column or row where it stopped.
enum class solve_failure_t {
    dimension_mismatch,    // the matrix is not square or the right-hand side has another size
    non_finite_input,      // a diagonal entry or right-hand side entry is NaN or infinite (index: row)
    not_positive_definite, // a pivot is at or below the tolerance (index: column)
    singular,              // invert3: the determinant is negligible against the entries
    non_finite_result,     // an intermediate value overflowed (index: row)
};

struct solve_error_t {
    solve_failure_t reason;
    std::size_t index;

    constexpr bool operator==(const solve_error_t &) const = default;
};

[[nodiscard]] constexpr std::expected<Mat3, solve_error_t> invert3(const Mat3 &a) {
    const double c00 = a(1, 1) * a(2, 2) - a(1, 2) * a(2, 1);
    const double c01 = a(1, 2) * a(2, 0) - a(1, 0) * a(2, 2);
    const double c02 = a(1, 0) * a(2, 1) - a(1, 1) * a(2, 0);
    const double det = a(0, 0) * c00 + a(0, 1) * c01 + a(0, 2) * c02;
    double scale = 0.0;
    for (double v : a.data)
        scale = std::max(scale, absolute(v));
    if (scale == 0.0 || absolute(det) <= 1e-14 * scale * scale * scale) {
        return std::unexpected(solve_error_t{solve_failure_t::singular, 0});
    }
    const double inv = 1.0 / det;
    Mat3 inverse;
    inverse(0, 0) = c00 * inv;
    inverse(0, 1) = (a(0, 2) * a(2, 1) - a(0, 1) * a(2, 2)) * inv;
    inverse(0, 2) = (a(0, 1) * a(1, 2) - a(0, 2) * a(1, 1)) * inv;
    inverse(1, 0) = c01 * inv;
    inverse(1, 1) = (a(0, 0) * a(2, 2) - a(0, 2) * a(2, 0)) * inv;
    inverse(1, 2) = (a(0, 2) * a(1, 0) - a(0, 0) * a(1, 2)) * inv;
    inverse(2, 0) = c02 * inv;
    inverse(2, 1) = (a(0, 1) * a(2, 0) - a(0, 0) * a(2, 1)) * inv;
    inverse(2, 2) = (a(0, 0) * a(1, 1) - a(0, 1) * a(1, 0)) * inv;
    return inverse;
}

// Row-major dynamic matrix for the reduced camera system and pose graph (std::mdspan layout_right).
class DenseMatrix {
  public:
    using extents_t = std::dextents<std::size_t, 2>;
    using mapping_t = std::layout_right::mapping<extents_t>;

    constexpr DenseMatrix() = default;
    constexpr DenseMatrix(std::size_t rows, std::size_t cols)
        : mapping_m(extents_t(rows, cols)), values_m(rows * cols, 0.0) {}

    [[nodiscard]] constexpr std::size_t rows() const { return mapping_m.extents().extent(0); }
    [[nodiscard]] constexpr std::size_t cols() const { return mapping_m.extents().extent(1); }

    constexpr double &operator()(std::size_t r, std::size_t c) { return values_m[mapping_m(r, c)]; }
    constexpr double operator()(std::size_t r, std::size_t c) const { return values_m[mapping_m(r, c)]; }

    [[nodiscard]] constexpr std::mdspan<double, extents_t> view() {
        return std::mdspan<double, extents_t>(values_m.data(), mapping_m);
    }
    [[nodiscard]] constexpr std::mdspan<const double, extents_t> view() const {
        return std::mdspan<const double, extents_t>(values_m.data(), mapping_m);
    }

    [[nodiscard]] constexpr std::span<const double> row(std::size_t r) const {
        return std::span<const double>(values_m).subspan(mapping_m(r, 0), cols());
    }

    template <std::size_t BR, std::size_t BC>
    constexpr void addBlock(std::size_t r0, std::size_t c0, const Matrix<BR, BC> &b) {
        for (std::size_t r = 0; r < BR; ++r)
            for (std::size_t c = 0; c < BC; ++c)
                (*this)(r0 + r, c0 + c) += b(r, c);
    }

  private:
    mapping_t mapping_m{};
    std::vector<double> values_m;
};

// Solves a x = b from the lower triangle of SPD a; Parallel gives the same result as Serial.
[[nodiscard]] std::expected<std::vector<double>, solve_error_t>
solveCholesky(const DenseMatrix &a, std::span<const double> b, const execution_context &context);

// Cyclic Jacobi eigen decomposition; values ascending, column k of vectors is the eigenvector of values[k].
void symmetricEigen(const DenseMatrix &a, std::vector<double> &values, DenseMatrix &vectors);

} // namespace slam
