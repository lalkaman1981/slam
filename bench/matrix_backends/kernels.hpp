#pragma once
// The three pose_estimation hot kernels, written once for every backend (copies of src/our/pose_estimation.cpp).

#include "backends.hpp"

#include <cstddef>
#include <optional>
#include <span>
#include <vector>

namespace mb {  // apart from the same names in pose_estimation.hpp

template <class B> struct Pose {
	typename B::Mat3 R;
	typename B::Vec3 t;
};

template <class B> struct PoseSystem {
	typename B::Mat66 H;
	typename B::Vec6 b;
	double cost = 0.0;
	size_t numValid = 0;
};

constexpr double KERNEL_HUBER_DELTA = 2.4477;  // = HUBER_DELTA in pose_estimation.hpp

// errors[i] = |R a_i + t - b_i|
template <AlignmentBackend B>
void computeAlignmentErrors(std::span<const typename B::Vec3> a, std::span<const typename B::Vec3> b,
	const Pose<B>& T, std::vector<double>& errors) {
	for (size_t i = 0; i < a.size(); ++i)
		errors[i] = length(T.R * a[i] + T.t - b[i]);
}

// Horn: N (4x4) from S = sum a' b'^T, q = eigenvector of the largest eigenvalue, t = cb - R ca
// The 4x4 eigen step is cv::eigen on a cv::Matx44d in every backend.
template <MatrixBackend B>
std::optional<Pose<B>> estimateRigidTransform(std::span<const typename B::Vec3> a, std::span<const typename B::Vec3> b) {
	using Vec3 = typename B::Vec3;
	using Mat3 = typename B::Mat3;
	if (a.size() < 3) return std::nullopt;

	Vec3 ca = zeros<Vec3>(), cb = zeros<Vec3>();
	for (size_t i = 0; i < a.size(); ++i) { ca += a[i]; cb += b[i]; }
	ca = ca * (1.0 / a.size());
	cb = cb * (1.0 / a.size());

	Mat3 S = zeros<Mat3>();
	for (size_t i = 0; i < a.size(); ++i)
		S += Vec3(a[i] - ca) * transpose(Vec3(b[i] - cb));

	const double xx = S(0,0), xy = S(0,1), xz = S(0,2);
	const double yx = S(1,0), yy = S(1,1), yz = S(1,2);
	const double zx = S(2,0), zy = S(2,1), zz = S(2,2);
	const cv::Matx44d N(xx + yy + zz, yz - zy,       zx - xz,       xy - yx,
	              yz - zy,      xx - yy - zz,  xy + yx,       zx + xz,
	              zx - xz,      xy + yx,      -xx + yy - zz,  yz + zy,
	              xy - yx,      zx + xz,       yz + zy,      -xx - yy + zz);

	cv::Matx41d lambda;
	cv::Matx44d E;                                  // row i = eigenvector of lambda(i), descending
	cv::eigen(N, lambda, E);
	if (lambda(0) - lambda(1) <= 1e-10 * std::abs(lambda(0))) return std::nullopt;

	const double w = E(0, 0), x = E(0, 1), y = E(0, 2), z = E(0, 3);
	Mat3 R = zeros<Mat3>();
	R(0,0) = 1 - 2 * (y * y + z * z); R(0,1) =     2 * (x * y - w * z); R(0,2) =     2 * (x * z + w * y);
	R(1,0) =     2 * (x * y + w * z); R(1,1) = 1 - 2 * (x * x + z * z); R(1,2) =     2 * (y * z - w * x);
	R(2,0) =     2 * (x * z - w * y); R(2,1) =     2 * (y * z + w * x); R(2,2) = 1 - 2 * (x * x + y * y);
	return Pose<B>{R, Vec3(cb - R * ca)};
}

// Huber cost of e: e^2 / 2 if e <= delta, else delta (e - delta / 2)
inline double huberCost(double e) {
	return e <= KERNEL_HUBER_DELTA ? 0.5 * e * e : KERNEL_HUBER_DELTA * (e - 0.5 * KERNEL_HUBER_DELTA);
}

// H = sum w info J^T J, b = -sum w info J^T r; e = sqrt(info) |r|, w = min(1, HUBER_DELTA / e); skips NaN r
template <MatrixBackend B>
PoseSystem<B> accumulatePoseSystem(std::span<const typename B::Vec2> residuals,
	std::span<const typename B::Mat26> jacobians, std::span<const double> information) {
	PoseSystem<B> system{zeros<typename B::Mat66>(), zeros<typename B::Vec6>()};
	for (size_t i = 0; i < residuals.size(); ++i) {
		const auto& r = residuals[i];
		if (std::isnan(r[0])) continue;
		const double info = information[i];
		const double e = std::sqrt(info) * length(r);
		const double wInfo = (e <= KERNEL_HUBER_DELTA ? 1.0 : KERNEL_HUBER_DELTA / e) * info;
		const auto& J = jacobians[i];
		system.H += wInfo * (transpose(J) * J);
		system.b -= wInfo * (transpose(J) * r);
		system.cost += huberCost(e);
		++system.numValid;
	}
	return system;
}

}  // namespace mb
