#pragma once
#ifndef TEMPLATE_POSE_ESTIMATION_H
#define TEMPLATE_POSE_ESTIMATION_H

// Conventions:
//   Pose maps p_out = R p_in + t. T_cw = world -> camera (same as OpenCV's rvec/tvec).
//   Twist = (rho, phi): translation first, rotation last. Update: T <- expSE3(delta) * T.
//   Residual = predicted - observed, pixels of pyramid level 0. Distances in metres.
//   mode: Serial = scalar kernels; SerialSimd and Parallel = std::simd kernels, on the calling thread.
// "cv:" lines name the OpenCV function to compare against (tests only, not for use here).
// The RANSAC and refinement steps (SoA kernels, Jacobians, LDL^T) are in pose_estimation_internal.hpp.

#include "feature_extractor.hpp"
#include "mapping/execution_mode.hpp"
#include "mapping/se3.hpp"  // slam::Pose and slam::Matrix, the matrices shared with person 3

#include <array>
#include <cstddef>
#include <cstdint>
#include <optional>
#include <span>
#include <vector>
#include <opencv2/core.hpp>  // cv::Mat depth image and cv::Point pixel indices only

// ---------------------------------------------------------------- types

// Pose = slam::Pose: R (slam::Mat3), t (slam::Vec3); default = identity. Vectors are slam::Matrix<N, 1>: v[0], v[1], v[2].
// composePose / inversePose / expSE3 / logSE3 are our own; cv::Affine3d and cv::Rodrigues are oracles in the tests only.
// Camera = slam::Mat3 K = [fx 0 cx; 0 fy cy; 0 0 1], no distortion.

struct Frame {
	std::vector<ORB_Descriptor> features;  // cv: std::vector<cv::KeyPoint> (pixels of level Candidate.level)
	cv::Mat depth;                         // CV_16UC1, raw sensor units
};

// Same 3D point seen from camera A and camera B; cv: src[i], dst[i] of estimateAffine3D
struct PointPair3D {
	slam::Vec3 a;
	slam::Vec3 b;
	size_t idxA=0;                         // feature index in frame A; cv::DMatch::queryIdx
	size_t idxB=0;                         // feature index in frame B; cv::DMatch::trainIdx
};

// cv: objectPoints[i], imagePoints[i] of solvePnP
struct MapObservation {
	slam::Vec3 pointWorld;
	slam::Vec2 pixel;                      // level 0
	double information=1.0;                // 1 / sigma^2 = 1.3^(-2 level)
};

using InlierMask = std::vector<uint8_t>;    // 1 = inlier; cv: CV_8U mask, cv::Mat(mask)

struct RansacResult {
	slam::Pose T_ba;                       // b = R a + t
	InlierMask inliers;
	size_t numInliers=0;
};

struct RefineResult {
	slam::Pose T_cw;
	double initialRms=0.0;                 // pixels
	double finalRms=0.0;
	size_t numInliers=0;
};

enum class TrackingStatus { OK, LOST };

struct TrackResult {
	TrackingStatus status=TrackingStatus::LOST;
	slam::Pose T_cw;                       // meaningful only if status == OK
	orb_matches_t inlierMatches;           // geometrically verified: reference idx -> frame idx
};

// One keyframe to try in relocalizeFrame (filled by person 3)
struct RelocalizationCandidate {
	Frame keyframe;
	slam::Pose T_cw;
	orb_matches_t matches;                 // keyframe idx -> frame idx
};

// ---------------------------------------------------------------- parameters

constexpr double DEPTH_SCALE = 5000.0;          // raw units per metre (TUM)
constexpr double MIN_DEPTH = 0.1;               // metres
constexpr double MAX_DEPTH = 8.0;
constexpr double MIN_SAMPLE_SPACING = 0.05;     // metres
constexpr double MIN_TRIANGLE_AREA = 1e-4;      // m^2
constexpr double RANSAC_THRESHOLD = 0.03;       // metres
constexpr int RANSAC_MAX_ITERATIONS = 500;
constexpr double RANSAC_CONFIDENCE = 0.99;
constexpr uint64_t RANSAC_SEED = 42;
constexpr size_t MIN_INLIERS = 15;
constexpr double HUBER_DELTA = 2.4477;          // sqrt(5.991): chi^2, 2 dof, 95%
constexpr int REFINE_MAX_ITERATIONS = 10;

// ---------------------------------------------------------------- SE(3), shared with person 3

// A*B: R = Ra Rb, t = Ra tb + ta
// cv: cv::Affine3d A * B; cv::composeRT(B, A) -- arguments reversed, its first transform is applied first
slam::Pose composePose(const slam::Pose& A, const slam::Pose& B);

// R^T, -R^T t
// cv: cv::Affine3d::inv()
slam::Pose inversePose(const slam::Pose& T);

// R = exp([phi]x), t = V(phi) rho; slam::expSE3 (mapping) takes (phi, rho), so call this one as ::expSE3
// cv: cv::Rodrigues(phi) for R only; tvec is t itself, NOT rho
slam::Pose expSE3(const slam::Vec6& xi);

// phi = log(R), rho = V(phi)^-1 t; inverse of expSE3 for |phi| < pi
// cv: cv::Rodrigues(R) for phi only; call as ::logSE3, like ::expSE3
slam::Vec6 logSE3(const slam::Pose& T);

// ---------------------------------------------------------------- camera

// d = raw / DEPTH_SCALE; nullopt if outside the image, raw == 0, or d outside [MIN_DEPTH, MAX_DEPTH]
// cv: cv::rgbd::rescaleDepth (contrib; whole image, marks invalid as NaN)
std::optional<double> readValidDepth(const Frame& frame, const cv::Point& pixel);

// X = (u - cx) Z / fx, Y = (v - cy) Z / fy, Z = depth
// cv: cv::rgbd::depthTo3dSparse (contrib); cv::undistortPoints gives (X/Z, Y/Z) only
slam::Vec3 backProject(const slam::Vec2& pixel, double depth, const slam::Mat3& K);

// u = fx X/Z + cx, v = fy Y/Z + cy; nullopt if Z <= 0
// cv: cv::projectPoints with rvec = tvec = 0 (it does not check Z > 0)
std::optional<slam::Vec2> project(const slam::Vec3& pointCamera, const slam::Mat3& K);

// out[i] = R points[i] + t
// cv: cv::transform(src, dst, 3x4 [R|t])
std::vector<slam::Vec3> transformPoints(std::span<const slam::Vec3> points, const slam::Pose& pose);

// ---------------------------------------------------------------- 3D-3D pose

// Horn: N (4x4) from S = sum a' b'^T, q = eigenvector of the largest eigenvalue, t = cb - R ca
// nullopt if fewer than 3 pairs or the rotation is ambiguous
// cv: cv::estimateAffine3D(src, dst, nullptr, true) (Umeyama/SVD, scale = 1); N by slam::symmetricEigen (Jacobi)
std::optional<slam::Pose> estimateRigidTransform(std::span<const PointPair3D> pairs);

// errors[i] = |R a_i + t - b_i|
// cv: cv::transform, then cv::norm per row (internal computeError of estimateAffine3D)
std::vector<double> computeAlignmentErrors(std::span<const PointPair3D> pairs, const slam::Pose& T_ba);

// sample -> degenerate? -> Horn -> inlier count -> keep best -> its mask -> refit on its inliers
// nullopt if the best hypothesis has fewer than MIN_INLIERS
// cv: cv::estimateAffine3D(src, dst, out, inliers, threshold, confidence) -- fits a 12-dof affine, not rigid
std::optional<RansacResult> estimatePoseRansac(std::span<const PointPair3D> pairs,
	slam::ExecutionMode mode=slam::ExecutionMode::Serial,
	double threshold=RANSAC_THRESHOLD,
	int maxIterations=RANSAC_MAX_ITERATIONS,
	double confidence=RANSAC_CONFIDENCE,
	uint64_t seed=RANSAC_SEED);

// ---------------------------------------------------------------- 3D-2D refinement

// mapMatches: frame feature idx -> index in mapPoints (from match_frame2map)
// cv: none; fills objectPoints / imagePoints for solvePnP
std::vector<MapObservation> buildMapObservations(const Frame& frame,
	std::span<const slam::Vec3> mapPoints, const orb_matches_t& mapMatches);

// repeat: H b, solve, T <- exp(delta) T; on cost increase reject and raise lambda
// nullopt if the system is degenerate
// cv: cv::solvePnPRefineLM (no Huber)
std::optional<RefineResult> refinePose(std::span<const MapObservation> observations,
	const slam::Pose& initialT_cw, const slam::Mat3& K,
	slam::ExecutionMode mode=slam::ExecutionMode::Serial, int maxIterations=REFINE_MAX_ITERATIONS);

// ---------------------------------------------------------------- tracking

// matches: reference idx -> frame idx. RANSAC -> T_cw = T_cr T_rw -> refinePose on map observations -> OK / LOST
// cv: cv::rgbd::RgbdOdometry::compute (contrib; dense); with a map: cv::solvePnPRansac + solvePnPRefineLM
TrackResult trackFrame(const Frame& frame, const Frame& reference, const slam::Pose& referenceT_rw,
	const orb_matches_t& matches, std::span<const slam::Vec3> mapPoints,
	const orb_matches_t& mapMatches, const slam::Mat3& K,
	slam::ExecutionMode mode=slam::ExecutionMode::Serial);

// matches: candidate idx -> current idx. T_ba = candidate -> current, nullopt if rejected
// cv: cv::estimateAffine3D (RANSAC) on depth; without depth: cv::findEssentialMat + cv::recoverPose
std::optional<RansacResult> verifyLoopGeometry(const Frame& current, const Frame& candidate,
	const orb_matches_t& matches, const slam::Mat3& K, slam::ExecutionMode mode=slam::ExecutionMode::Serial);

// Candidate with the most verified inliers: T_cw = T_ck T_kw; LOST if none passes
// cv: cv::solvePnPRansac per candidate
TrackResult relocalizeFrame(const Frame& frame,
	std::span<const RelocalizationCandidate> candidates, const slam::Mat3& K,
	slam::ExecutionMode mode=slam::ExecutionMode::Serial);

#endif //TEMPLATE_POSE_ESTIMATION_H
