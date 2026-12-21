#pragma once
// Steps of estimatePoseRansac and refinePose, for pose_estimation.cpp, the tests and the benchmarks.

#include "pose_estimation.hpp"

#include <array>
#include <cstddef>
#include <cstdint>
#include <optional>
#include <span>
#include <vector>

using Jacobian26 = slam::Matrix<2, 6>;  // d(u, v) / d(rho, phi)
using Sample = std::array<size_t, 3>;   // indices into the pairs

// (H + lambda diag H) delta = b, with b = -sum w J^T r
struct PoseSystem {
	slam::Mat6 H;
	slam::Vec6 b;
	double cost=0.0;                       // sum of Huber costs
	size_t numValid=0;                     // points in front of the camera
};

// ---------------------------------------------------------------- 3D-3D pose steps

// level-0 pixel = coords * 1.3^level -> round -> depth -> back-project; drops pairs without depth; sort by idxA
// cv: cv::rgbd::depthTo3dSparse on both frames + filtering by hand; matches = std::vector<cv::DMatch>
std::vector<PointPair3D> build3DCorrespondences(const Frame& a, const Frame& b,
	const orb_matches_t& matches, const slam::Mat3& K);

// In A or B: some |pi - pj| < MIN_SAMPLE_SPACING, or |(p1-p0) x (p2-p0)| / 2 < MIN_TRIANGLE_AREA
// cv: none public (internal checkSubset of estimateAffine3D)
bool isDegenerateSample(std::span<const PointPair3D, 3> sample);

// 3 distinct indices < numPairs (numPairs >= 3), depending only on (seed, iteration)
// cv: none public (internal getSubset); cv::RNG for random numbers
Sample sampleRansacHypothesis(uint64_t seed, int iteration, size_t numPairs);

// mask[i] = errors[i] <= threshold
// cv: cv::compare(errors, threshold, mask, cv::CMP_LE) (writes 255, not 1)
InlierMask selectInliers(std::span<const double> errors, double threshold);

// SoA: one array per coordinate, so a SIMD load takes the same coordinate of consecutive pairs
struct PairsSoA {
	std::vector<double> ax, ay, az, bx, by, bz;
};
PairsSoA toSoA(std::span<const PointPair3D> pairs);

// #{i : |R a_i + t - b_i|^2 <= threshold^2}; RANSAC needs only the count per hypothesis
// cv: countNonZero(errors <= threshold), without the errors array and the sqrt
size_t countInliersScalar(const PairsSoA& pairs, const slam::Pose& T_ba, double threshold);
size_t countInliersSimd(const PairsSoA& pairs, const slam::Pose& T_ba, double threshold);

// ---------------------------------------------------------------- 3D-2D refinement steps

// r_i = project(T_cw P_i) - uv_i; NaN if the point is behind the camera
// cv: cv::projectPoints, then subtract imagePoints
std::vector<slam::Vec2> computeReprojectionResiduals(std::span<const MapObservation> observations,
	const slam::Pose& T_cw, const slam::Mat3& K);

// J_i = d project/d pc * [I | -[pc]x], pc = T_cw P_i
// cv: cv::projectPoints(pc, rvec = 0, tvec = 0, ..., jacobian): cols 0-2 = phi, 3-5 = rho (ours: rho first)
std::vector<Jacobian26> computePoseJacobians(std::span<const MapObservation> observations,
	const slam::Pose& T_cw, const slam::Mat3& K);

// H = sum w info J^T J, b = -sum w info J^T r; e = sqrt(info) |r|, w = min(1, HUBER_DELTA / e); skips NaN r
// cv: none public (solvePnPRefineLM does it internally, without robust weights)
PoseSystem accumulatePoseSystem(std::span<const slam::Vec2> residuals,
	std::span<const Jacobian26> jacobians, std::span<const MapObservation> observations);

// SoA: one array per field, so a SIMD load takes the same field of consecutive observations
struct ObservationsSoA {
	std::vector<double> X, Y, Z, u, v, info;
};
ObservationsSoA toSoA(std::span<const MapObservation> observations);

// accumulatePoseSystem(computeReprojectionResiduals, computePoseJacobians) in one pass, no per-point arrays
// cv: none (solvePnPRefineLM builds J^T J internally)
PoseSystem accumulatePoseSystemScalar(const ObservationsSoA& observations, const slam::Pose& T_cw, const slam::Mat3& K);
PoseSystem accumulatePoseSystemSimd(const ObservationsSoA& observations, const slam::Pose& T_cw, const slam::Mat3& K);

// (H + lambda diag H) delta = b by LDL^T; nullopt if a pivot is ~0
// cv: cv::solve(H, b, delta, cv::DECOMP_CHOLESKY) (returns false if singular)
std::optional<slam::Vec6> solvePoseIncrement(const slam::Mat6& H, const slam::Vec6& b, double lambda=0.0);
