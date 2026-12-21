#pragma once
// Matrix backends for bench_matrix_backends: type aliases, the adapters where APIs differ, and the concepts.

#include <array>
#include <cmath>
#include <concepts>

#include <opencv2/core.hpp>

#include "linalg.hpp"

#ifdef SLAM_BENCH_EIGEN
#include <Eigen/Dense>
#endif

// ---------------------------------------------------------------- adapters

// |v|: Eigen and the virtual backend have v.norm(); cv::norm and slam::norm are found by ADL
template <class V> double length(const V& v) {
	if constexpr (requires { v.norm(); }) return v.norm();
	else return norm(v);
}

// M^T: cv has M.t(), slam and Eigen have M.transpose()
template <class M> auto transpose(const M& m) {
	if constexpr (requires { m.t(); }) return m.t();
	else return m.transpose();
}

// 0 matrix: cv M::zeros(), Eigen M::Zero(), slam and virtual zero-initialise
template <class M> M zeros() {
	if constexpr (requires { M::zeros(); }) return M::zeros();
	else if constexpr (requires { M::Zero(); }) return M::Zero();
	else return M{};
}

// ---------------------------------------------------------------- concepts

// what computeAlignmentErrors uses: R a + t - b, |v|, element write (input conversion)
// element access: M(i, j) for matrices, v[i] for vectors (cv::Vec has no (i, j))
template <class B>
concept AlignmentBackend = requires(const typename B::Mat3 R, typename B::Vec3 v, double s) {
	{ length(R * v + v - v) } -> std::convertible_to<double>;
	v[0] = s;
	zeros<typename B::Vec3>();
};

// plus what Horn and accumulatePoseSystem use
template <class B>
concept MatrixBackend = AlignmentBackend<B> &&
	requires(typename B::Mat3 M, typename B::Vec3 v, typename B::Vec2 r, typename B::Mat26 J,
	         typename B::Mat66 H, typename B::Vec6 b, double s) {
	M += typename B::Vec3(v - v) * transpose(typename B::Vec3(v - v));  // S += a' b'^T
	{ r[0] } -> std::convertible_to<double>;
	v += v;
	v = v * s;
	M(0, 0) = s;
	{ M(0, 0) + v[0] } -> std::convertible_to<double>;
	H += s * (transpose(J) * J);        // H += w J^T J
	b -= s * (transpose(J) * r);        // b -= w J^T r
	{ length(r) } -> std::convertible_to<double>;
	{ H(0, 0) + b[0] } -> std::convertible_to<double>;
	zeros<typename B::Mat3>();
	zeros<typename B::Mat66>();
	zeros<typename B::Vec6>();
};

// ---------------------------------------------------------------- backends

struct OpenCvBackend {
	using Vec2 = cv::Vec2d;
	using Vec3 = cv::Vec3d;
	using Vec6 = cv::Vec6d;
	using Mat3 = cv::Matx33d;
	using Mat26 = cv::Matx<double, 2, 6>;
	using Mat66 = cv::Matx66d;
};

struct CustomBackend {
	using Vec2 = slam::Vec2;
	using Vec3 = slam::Vec3;
	using Vec6 = slam::Vec6;
	using Mat3 = slam::Mat3;
	using Mat26 = slam::Matrix<2, 6>;
	using Mat66 = slam::Mat6;
};

#ifdef SLAM_BENCH_EIGEN
// benchmark only: the course bans Eigen in deliverables
struct EigenBackend {
	using Vec2 = Eigen::Vector2d;
	using Vec3 = Eigen::Vector3d;
	using Vec6 = Eigen::Matrix<double, 6, 1>;
	using Mat3 = Eigen::Matrix3d;
	using Mat26 = Eigen::Matrix<double, 2, 6>;
	using Mat66 = Eigen::Matrix<double, 6, 6>;
};
#endif

// abstract interface, one virtual call per operation; built plain and with final concrete classes
namespace virtual_plain {
#define MAYBE_FINAL
#include "virtual_backend.inc"
#undef MAYBE_FINAL
}
namespace virtual_final {
#define MAYBE_FINAL final
#include "virtual_backend.inc"
#undef MAYBE_FINAL
}

static_assert(MatrixBackend<OpenCvBackend> && MatrixBackend<CustomBackend>);
static_assert(AlignmentBackend<virtual_plain::Backend> && AlignmentBackend<virtual_final::Backend>);
#ifdef SLAM_BENCH_EIGEN
static_assert(MatrixBackend<EigenBackend>);
#endif
