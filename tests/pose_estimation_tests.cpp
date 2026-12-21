// SE(3) tests; cv::Affine3d is the oracle for compose, inverse and the rotation part of exp.
#include "pose_estimation_internal.hpp"

#include <opencv2/core/affine.hpp>  // oracle only

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <numbers>
#include <span>
#include <vector>

static int failures = 0;

static void checkSmall(double error, const char* name, double theta) {
	if (error <= 1e-9) return;
	++failures;
	std::printf("FAIL %s, theta = %g: error %g\n", name, theta, error);
}

using slam::Mat3;
using slam::Mat6;
using slam::Pose;
using slam::Vec2;
using slam::Vec3;
using slam::Vec6;

static Vec3 vec3(double x, double y, double z) { return slam::makeVec3(x, y, z); }
static Vec6 vec6(double a, double b, double c, double d, double e, double f) { return Vec6{{a, b, c, d, e, f}}; }

// OpenCV oracles get copies of our matrices.
static cv::Affine3d toCv(const Pose& T) {
	cv::Matx33d R;
	cv::Vec3d t;
	for (size_t r = 0; r < 3; ++r) {
		t[int(r)] = T.t[r];
		for (size_t c = 0; c < 3; ++c) R(int(r), int(c)) = T.R(r, c);
	}
	return {R, t};
}
static Pose fromCv(const cv::Affine3d& A) {
	Pose T;
	for (size_t r = 0; r < 3; ++r) {
		T.t[r] = A.translation()[int(r)];
		for (size_t c = 0; c < 3; ++c) T.R(r, c) = A.rotation()(int(r), int(c));
	}
	return T;
}

// Frobenius norm of the 3x4 [R|t] difference
static double distance(const Pose& A, const Pose& B) {
	double sum = 0.0;
	for (size_t i = 0; i < 9; ++i) sum += (A.R.data[i] - B.R.data[i]) * (A.R.data[i] - B.R.data[i]);
	for (size_t i = 0; i < 3; ++i) sum += (A.t[i] - B.t[i]) * (A.t[i] - B.t[i]);
	return std::sqrt(sum);
}

static double frobenius(const Mat6& M) {
	double sum = 0.0;
	for (const double x : M.data) sum += x * x;
	return std::sqrt(sum);
}

int main() {
	constexpr double pi = std::numbers::pi;
	cv::RNG rng(1);
	for (double theta : {0.0, 1e-12, 1e-6, 9.99e-4, 1.001e-3, 0.1, 1.0, pi / 2, 3.0, pi - 1e-4, pi - 1e-7}) {
		for (int i = 0; i < 100; ++i) {
			const cv::Vec3d axis = cv::normalize(cv::Vec3d(rng.gaussian(1), rng.gaussian(1), rng.gaussian(1)));
			const cv::Vec3d phi = theta * axis;
			const Vec6 xi = vec6(rng.gaussian(1), rng.gaussian(1), rng.gaussian(1), phi[0], phi[1], phi[2]);
			const Pose T = ::expSE3(xi);
			const Pose half = ::expSE3(xi * 0.5);
			const Pose other = ::expSE3(vec6(1, -2, 3, 0.3, 0.2, -0.5));

			checkSmall(cv::norm(toCv(T).rotation() - cv::Affine3d(phi).rotation()), "exp rotation", theta);
			checkSmall(slam::norm(::logSE3(T) - xi), "log(exp(xi)) = xi", theta);
			checkSmall(distance(fromCv(toCv(half) * toCv(half)), T), "exp(xi/2)^2 = exp(xi)", theta);
			checkSmall(distance(composePose(T, other), fromCv(toCv(T) * toCv(other))), "compose", theta);
			checkSmall(distance(inversePose(T), fromCv(toCv(T).inv())), "inverse", theta);
		}
	}

	// Moving along x while turning 90 degrees left: a quarter circle of radius 2/pi.
	const Pose arc = ::expSE3(vec6(1, 0, 0, 0, 0, pi / 2));
	checkSmall(slam::norm(arc.t - vec3(2 / pi, 2 / pi, 0)), "quarter circle", pi / 2);

	// Exactly pi: the axis sign is free, so check the pose, not the twist.
	for (const Mat3& R : {Mat3{{1, 0, 0, 0, -1, 0, 0, 0, -1}}, Mat3{{-1, 0, 0, 0, 1, 0, 0, 0, -1}},
	                      Mat3{{-1, 0, 0, 0, -1, 0, 0, 0, 1}}}) {
		const Pose T{R, vec3(1, 2, 3)};
		checkSmall(distance(::expSE3(::logSE3(T)), T), "exp(log(T)) = T", pi);
	}

	// Horn + RANSAC on a random scene: 200 pairs, 30% shuffled outliers.
	const Pose T_true = ::expSE3(vec6(0.1, -0.2, 0.05, 0.2, -0.1, 0.3));
	std::vector<PointPair3D> pairs;
	for (size_t i = 0; i < 200; ++i) {
		const Vec3 a = vec3(rng.uniform(-1.0, 1.0), rng.uniform(-1.0, 1.0), rng.uniform(1.0, 4.0));
		pairs.push_back({a, slam::transformPoint(T_true, a), i, i});
	}
	const auto horn = estimateRigidTransform(pairs);
	checkSmall(horn ? distance(*horn, T_true) : 1.0, "Horn exact", 0);
	for (size_t i = 0; i < 60; ++i) pairs[i].b[0] += 0.5;  // outliers: 50 cm off
	const auto ransac = estimatePoseRansac(pairs);
	checkSmall(ransac ? distance(ransac->T_ba, T_true) : 1.0, "RANSAC pose", 0);
	checkSmall(ransac ? std::abs(double(ransac->numInliers) - 140) : 1.0, "RANSAC inliers", 0);

	const std::vector<PointPair3D> line{{vec3(0, 0, 1), vec3(0, 0, 1)}, {vec3(1, 0, 1), vec3(1, 0, 1)},
	                                    {vec3(2, 0, 1), vec3(2, 0, 1)}};
	checkSmall(estimateRigidTransform(line).has_value(), "collinear -> nullopt", 0);
	checkSmall(isDegenerateSample(std::span<const PointPair3D, 3>(line.data(), 3)) ? 0 : 1, "collinear degenerate", 0);

	const Sample s = sampleRansacHypothesis(7, 3, 5);
	checkSmall(s == sampleRansacHypothesis(7, 3, 5) && s[0] != s[1] && s[0] != s[2] && s[1] != s[2]
	           && s[0] < 5 && s[1] < 5 && s[2] < 5 ? 0 : 1, "sample distinct, deterministic", 0);

	// 3D-2D refinement: 300 world points seen by a camera at T_cw, 2D noise sigma = 0.5 px.
	const Mat3 K{{525, 0, 319.5, 0, 525, 239.5, 0, 0, 1}};
	const Pose T_cw = ::expSE3(vec6(0.05, -0.1, 0.2, 0.05, 0.1, -0.02));
	std::vector<MapObservation> observations;
	for (int i = 0; i < 300; ++i) {
		const Vec3 P = vec3(rng.uniform(-2.0, 2.0), rng.uniform(-1.5, 1.5), rng.uniform(2.0, 6.0));
		const Vec2 uv = *project(slam::transformPoint(T_cw, P), K);
		const double du = rng.gaussian(0.5), dv = rng.gaussian(0.5);
		observations.push_back({P, uv + Vec2{{du, dv}}, 1.0});
	}

	// Jacobian = central differences of the residual under T <- exp(eps e_k) T
	const auto J = computePoseJacobians(observations, T_cw, K);
	double jacobianError = 0.0;
	for (size_t k = 0; k < 6; ++k) {
		Vec6 eps{};
		eps[k] = 1e-6;
		const auto rp = computeReprojectionResiduals(observations, composePose(::expSE3(eps), T_cw), K);
		const auto rm = computeReprojectionResiduals(observations, composePose(::expSE3(-eps), T_cw), K);
		for (size_t i = 0; i < observations.size(); ++i) {
			const Vec2 numeric = (rp[i] - rm[i]) * (0.5 / eps[k]);
			jacobianError = std::max({jacobianError, std::abs(numeric[0] - J[i](0, k)), std::abs(numeric[1] - J[i](1, k))});
		}
	}
	checkSmall(jacobianError * 1e-3, "Jacobian vs finite differences", 0);  // ~1e-6 px absolute

	// LDL^T solve = cv::solve
	const auto residuals = computeReprojectionResiduals(observations, T_cw, K);
	const PoseSystem system = accumulatePoseSystem(residuals, J, observations);
	cv::Matx66d damped;
	cv::Vec6d rhs, expected;
	for (int r = 0; r < 6; ++r) {
		rhs[r] = system.b[size_t(r)];
		for (int c = 0; c < 6; ++c) damped(r, c) = system.H(size_t(r), size_t(c));
	}
	for (int i = 0; i < 6; ++i) damped(i, i) *= 1.5;
	cv::solve(damped, rhs, expected, cv::DECOMP_CHOLESKY);
	const auto delta = solvePoseIncrement(system.H, system.b, 0.5);
	double deltaError = 0.0;
	for (int i = 0; delta && i < 6; ++i) deltaError += ((*delta)[size_t(i)] - expected[i]) * ((*delta)[size_t(i)] - expected[i]);
	checkSmall(delta ? std::sqrt(deltaError) / cv::norm(expected) : 1.0, "LDL^T vs cv::solve", 0);
	checkSmall(solvePoseIncrement(Mat6{}, system.b).has_value(), "singular -> nullopt", 0);

	// refinePose from a perturbed start converges to the truth within noise
	const Pose start = composePose(::expSE3(vec6(0.05, 0.03, -0.05, 0.02, -0.03, 0.01)), T_cw);
	const auto refined = refinePose(observations, start, K);
	checkSmall(refined ? std::max(0.0, distance(refined->T_cw, T_cw) - 0.01) : 1.0, "refinePose pose", 0);
	checkSmall(refined ? std::max(0.0, refined->finalRms - 0.8) : 1.0, "refinePose rms ~ 0.71", 0);
	checkSmall(refined && refined->initialRms > 10 && refined->numInliers > 280 ? 0 : 1, "refinePose rms drop, inliers", 0);


	// Pose system: fused scalar and SIMD = the old residuals -> Jacobians -> accumulate path, relative 1e-12.
	// At the perturbed start (mostly Huber outliers) and the truth (mostly inliers), weights 1.3^(-2 level), every 31st point behind the camera,
	// n % width != 0 (tail).
	{
		std::vector<MapObservation> varied;
		for (size_t i = 0; i < observations.size(); ++i) {
			MapObservation o = observations[i];
			o.information = std::pow(1.3, -2.0 * double(i % 4));
			if (i % 31 == 0) {
				const Vec3 pc = vec3(rng.uniform(-1.0, 1.0), rng.uniform(-1.0, 1.0), -rng.uniform(0.0, 2.0));
				o.pointWorld = slam::transformPoint(inversePose(start), pc);
			}
			varied.push_back(o);
		}
		for (const Pose& T : {start, T_cw})
		for (const size_t n : {0, 1, 2, 3, 5, 7, 31, 32, 33, 300}) {
			const std::span<const MapObservation> obs(varied.data(), n);
			const PoseSystem old = accumulatePoseSystem(computeReprojectionResiduals(obs, T, K),
			                                            computePoseJacobians(obs, T, K), obs);
			const ObservationsSoA soa = toSoA(obs);
			for (const PoseSystem& fused : {accumulatePoseSystemScalar(soa, T, K), accumulatePoseSystemSimd(soa, T, K)}) {
				const bool same = frobenius(fused.H - old.H) <= 1e-12 * frobenius(old.H)
				               && slam::norm(fused.b - old.b) <= 1e-12 * slam::norm(old.b)
				               && std::abs(fused.cost - old.cost) <= 1e-12 * old.cost && fused.numValid == old.numValid;
				checkSmall(same ? 0 : 1, "fused pose system = accumulatePoseSystem", double(n));
			}
		}
	}

	// refinePose must not "improve" by pushing points behind the camera (accept only if numValid is unchanged).
	// Start 10 cm behind the truth; 10 weak extra points sit 3-6 cm in front of the start camera.
	// The good points pull the camera forward 10 cm in one step, which would put those 10 points behind it.
	{
		const Pose back = composePose(::expSE3(vec6(0, 0, 0.1, 0, 0, 0)), T_cw);  // camera moved -z
		std::vector<MapObservation> mixed(observations.begin(), observations.begin() + 100);
		for (int i = 0; i < 10; ++i) {
			const Vec3 pc = vec3(rng.uniform(-0.01, 0.01), rng.uniform(-0.01, 0.01), rng.uniform(0.03, 0.06));
			mixed.push_back({slam::transformPoint(inversePose(back), pc), *project(pc, K), 1e-6});  // weak: do not resist
		}
		const auto r = refinePose(mixed, back, K);
		size_t behind = 0;
		if (r)
			for (const auto& e : computeReprojectionResiduals(mixed, r->T_cw, K)) behind += std::isnan(e[0]);
		checkSmall(r ? double(behind) : 1.0, "refinePose keeps every point in front", 0);
	}

	// buildMapObservations: observed pixel = coords * 1.3^level, not rounded; information = 1.3^(-2 level)
	{
		Frame frame;
		frame.features.push_back({Candidate{0.f, {7, 10}, 4}, {}, 0.f});
		const std::vector<Vec3> mapPoints{vec3(1, 2, 3)};
		const auto obs = buildMapObservations(frame, mapPoints, {{0, 0}});
		const double scale = std::pow(1.3, 4);  // 2.8561: 10 -> 28.561, rounding would give 29
		checkSmall(obs.size() == 1 ? slam::norm(obs[0].pixel - Vec2{{7 * scale, 10 * scale}}) : 1.0,
		           "map observation pixel unrounded", 4);
		checkSmall(obs.size() == 1 ? std::abs(obs[0].information - 1 / (scale * scale)) : 1.0,
		           "map observation information", 4);
	}

	// Inlier count: scalar = SIMD = count(selectInliers(errors)), also when n % width != 0 (tail).
	// Noise ~ threshold gives a mix of in- and outliers.
	for (const size_t n : {0, 1, 2, 3, 5, 7, 8, 9, 201, 1000}) {
		std::vector<PointPair3D> random;
		for (size_t i = 0; i < n; ++i) {
			const Vec3 a = vec3(rng.uniform(-1.0, 1.0), rng.uniform(-1.0, 1.0), rng.uniform(1.0, 4.0));
			const Vec3 noise = vec3(rng.gaussian(0.03), rng.gaussian(0.03), rng.gaussian(0.03));
			random.push_back({a, slam::transformPoint(T_true, a) + noise, i, i});
		}
		const PairsSoA soa = toSoA(random);
		const auto reference = static_cast<size_t>(
			std::ranges::count(selectInliers(computeAlignmentErrors(random, T_true), RANSAC_THRESHOLD), 1));
		checkSmall(countInliersScalar(soa, T_true, RANSAC_THRESHOLD) == reference ? 0 : 1, "countInliersScalar", double(n));
		checkSmall(countInliersSimd(soa, T_true, RANSAC_THRESHOLD) == reference ? 0 : 1, "countInliersSimd", double(n));
	}

	// Tracking: 200 points seen by a reference camera and the current one, both with depth images.
	Frame reference{{}, cv::Mat::zeros(480, 640, CV_16UC1)}, current{{}, cv::Mat::zeros(480, 640, CV_16UC1)};
	const Pose T_rw = ::expSE3(vec6(0.3, 0.1, -0.2, 0.1, 0.2, 0.05));
	const Pose T_cr = ::expSE3(vec6(0.05, -0.02, 0.03, 0.02, -0.04, 0.01));
	const Pose T_wr = inversePose(T_rw);
	orb_matches_t trackMatches, frameToMap;
	std::vector<Vec3> mapPointsW;
	auto addFeature = [](Frame& f, const Vec3& pc, const Mat3& K) {
		const Vec2 uv = *project(pc, K);
		const cv::Point px(cvRound(uv[0]), cvRound(uv[1]));
		f.depth.at<uint16_t>(px) = static_cast<uint16_t>(std::lround(pc[2] * DEPTH_SCALE));
		f.features.push_back({{0.0f, {px.x, px.y}, 0}, {}, 0.0f});
	};
	while (trackMatches.size() < 200) {
		const Vec3 pr = vec3(rng.uniform(-1.5, 1.5), rng.uniform(-1.0, 1.0), rng.uniform(1.5, 4.0));
		const Vec3 pc = slam::transformPoint(T_cr, pr);
		const auto uvR = project(pr, K), uvC = project(pc, K);
		auto inside = [](const std::optional<Vec2>& uv) { return uv && (*uv)[0] >= 1 && (*uv)[1] >= 1 && (*uv)[0] <= 638 && (*uv)[1] <= 478; };
		if (!inside(uvC) || !inside(uvR)) continue;
		trackMatches.emplace(reference.features.size(), current.features.size());
		frameToMap.emplace(current.features.size(), mapPointsW.size());
		mapPointsW.push_back(slam::transformPoint(T_wr, pr));
		addFeature(reference, pr, K);
		addFeature(current, pc, K);
	}
	const Pose T_cw_true = composePose(T_cr, T_rw);

	const TrackResult tracked = trackFrame(current, reference, T_rw, trackMatches, mapPointsW, frameToMap, K);
	checkSmall(tracked.status == TrackingStatus::OK ? std::max(0.0, distance(tracked.T_cw, T_cw_true) - 0.005) : 1.0, "trackFrame pose", 0);
	checkSmall(tracked.inlierMatches.size() >= 190 ? 0 : 1, "trackFrame inliers", 0);
	checkSmall(trackFrame(current, reference, T_rw, {}, mapPointsW, frameToMap, K).status == TrackingStatus::LOST ? 0 : 1, "no matches -> LOST", 0);

	const std::vector<RelocalizationCandidate> candidates{{current, T_rw, {}}, {reference, T_rw, trackMatches}};
	const TrackResult relocalized = relocalizeFrame(current, candidates, K);
	checkSmall(relocalized.status == TrackingStatus::OK ? std::max(0.0, distance(relocalized.T_cw, T_cw_true) - 0.01) : 1.0, "relocalizeFrame pose", 0);
	checkSmall(relocalizeFrame(current, {}, K).status == TrackingStatus::LOST ? 0 : 1, "no candidates -> LOST", 0);

	// Serial and SerialSimd: same RANSAC result, same refined pose within 1e-9, same tracking result
	{
		using enum slam::ExecutionMode;
		const auto serial = estimatePoseRansac(pairs, Serial), simd = estimatePoseRansac(pairs, SerialSimd);
		checkSmall(serial && simd && serial->inliers == simd->inliers && serial->numInliers == simd->numInliers
		           ? distance(serial->T_ba, simd->T_ba) : 1.0, "RANSAC Serial = SerialSimd", 0);
		checkSmall(serial && serial->numInliers == size_t(std::ranges::count(serial->inliers, 1)) ? 0 : 1, "RANSAC count = mask", 0);
		const auto r0 = refinePose(observations, start, K, Serial), r1 = refinePose(observations, start, K, SerialSimd);
		checkSmall(r0 && r1 ? slam::norm(::logSE3(composePose(inversePose(r0->T_cw), r1->T_cw))) : 1.0, "refinePose Serial = SerialSimd", 0);
		const TrackResult t0 = trackFrame(current, reference, T_rw, trackMatches, mapPointsW, frameToMap, K, Serial);
		const TrackResult t1 = trackFrame(current, reference, T_rw, trackMatches, mapPointsW, frameToMap, K, SerialSimd);
		checkSmall(t0.status == t1.status && t0.inlierMatches == t1.inlierMatches ? distance(t0.T_cw, t1.T_cw) : 1.0,
		           "trackFrame Serial = SerialSimd", 0);
	}

	std::printf("%d failures\n", failures);
	return failures != 0;
}
