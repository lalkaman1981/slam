#pragma once

// std::simd where the library has it (GCC 16); on Apple clang 21 (libc++ 21 has no <simd>) the subset pose
// estimation uses, with 2 FP64 lanes like SSE2 and NEON, so sums are added in the same order.

#if __has_include(<simd>)
#include <simd>
namespace simd_api = std::simd;
#else
#include <array>
#include <cstddef>
#include <span>
#include <type_traits>

namespace simd_api {

template <class T> struct basic_mask {
    std::array<bool, 2> lanes{};
    constexpr bool operator[](std::size_t i) const { return lanes[i]; }
};

template <class T> class vec {
  public:
    using value_type = T;
    using mask_type = basic_mask<T>;

    static constexpr std::size_t size() noexcept { return 2; }

    constexpr vec() noexcept = default;
    constexpr vec(T value) noexcept : lanes_{value, value} {}
    template <class Generator>
        requires std::is_invocable_r_v<T, Generator, std::integral_constant<std::size_t, 0>>
    constexpr explicit vec(Generator &&generator)
        : lanes_{generator(std::integral_constant<std::size_t, 0>{}), generator(std::integral_constant<std::size_t, 1>{})} {}

    constexpr T operator[](std::size_t i) const { return lanes_[i]; }

    friend constexpr vec operator+(const vec &a, const vec &b) { return pair(a[0] + b[0], a[1] + b[1]); }
    friend constexpr vec operator-(const vec &a, const vec &b) { return pair(a[0] - b[0], a[1] - b[1]); }
    friend constexpr vec operator*(const vec &a, const vec &b) { return pair(a[0] * b[0], a[1] * b[1]); }
    friend constexpr vec operator/(const vec &a, const vec &b) { return pair(a[0] / b[0], a[1] / b[1]); }
    friend constexpr vec operator-(const vec &a) { return pair(-a[0], -a[1]); }
    constexpr vec &operator+=(const vec &b) { return *this = *this + b; }
    constexpr vec &operator-=(const vec &b) { return *this = *this - b; }

    friend constexpr mask_type operator<=(const vec &a, const vec &b) { return {{a[0] <= b[0], a[1] <= b[1]}}; }
    friend constexpr mask_type operator<(const vec &a, const vec &b) { return {{a[0] < b[0], a[1] < b[1]}}; }
    friend constexpr mask_type operator>=(const vec &a, const vec &b) { return b <= a; }
    friend constexpr mask_type operator>(const vec &a, const vec &b) { return b < a; }

  private:
    static constexpr vec pair(T a, T b) { return vec([a, b](auto k) { return k == 0 ? a : b; }); }
    std::array<T, 2> lanes_{};
};

template <class T> constexpr vec<T> select(const basic_mask<T> &m, const vec<T> &a, const vec<T> &b) {
    return vec<T>([&](auto k) { return m[k] ? a[k] : b[k]; });
}

template <class T> constexpr T reduce(const vec<T> &v) { return v[0] + v[1]; }

template <class V> constexpr V unchecked_load(std::span<const typename V::value_type> s) {
    return V([&](auto k) { return s[k]; });
}

} // namespace simd_api
#endif
