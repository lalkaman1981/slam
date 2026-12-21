// Person 2, SIMD: RANSAC's per-hypothesis inlier count, from the old path to std::simd.
// Run: bin/slam_bench_inliers [POSE_INPUT]
//   POSE_INPUT: pose_input.hpp format (bench/inputs/*.txt, record_pose_input.cpp); only the pairs are used.
//   No file: 201 synthetic pairs (about one frame), 30% outliers.
#include "best_of.hpp"
#include "pose_input.hpp"

#include <algorithm>
#include <random>
#include "simd_compat.hpp"

// old path: errors (AoS, sqrt, allocation) -> mask (allocation) -> count
[[gnu::noinline]] size_t count_old(std::span<const PointPair3D> pairs, const slam::Pose& T, double thr) {
	return static_cast<size_t>(std::ranges::count(selectInliers(computeAlignmentErrors(pairs, T), thr), 1));
}

// countInliersScalar without `#pragma GCC novector`: what the auto-vectorizer makes of the SoA loop
size_t count_auto(const PairsSoA& p, const slam::Pose& T, double thr) {
	const slam::Mat3& R = T.R;
	const slam::Vec3& t = T.t;
	const double t2 = thr * thr;
	size_t c = 0;
	for (size_t i = 0; i < p.ax.size(); ++i) {
		const double dx = R(0,0) * p.ax[i] + R(0,1) * p.ay[i] + R(0,2) * p.az[i] + t[0] - p.bx[i];
		const double dy = R(1,0) * p.ax[i] + R(1,1) * p.ay[i] + R(1,2) * p.az[i] + t[1] - p.by[i];
		const double dz = R(2,0) * p.ax[i] + R(2,1) * p.ay[i] + R(2,2) * p.az[i] + t[2] - p.bz[i];
		c += dx * dx + dy * dy + dz * dz <= t2;
	}
	return c;
}

// b = T a + 5 mm noise for inliers, a random point for outliers
static std::vector<PointPair3D> syntheticPairs(const slam::Pose& T, size_t n, double outlierRatio) {
	std::mt19937 rng(7);
	std::uniform_real_distribution<double> U(0, 1);
	std::normal_distribution<double> G(0, 0.005);
	std::vector<PointPair3D> pairs;
	for (size_t i = 0; i < n; ++i) {
		const double ax = 2 * U(rng) - 1, ay = 2 * U(rng) - 1, az = 1 + 3 * U(rng);
		const slam::Vec3 a = slam::makeVec3(ax, ay, az);
		slam::Vec3 b;
		if (U(rng) < outlierRatio) {
			const double bx = 4 * U(rng) - 2, by = 4 * U(rng) - 2, bz = 1 + 3 * U(rng);
			b = slam::makeVec3(bx, by, bz);
		} else {
			const double nx = G(rng), ny = G(rng), nz = G(rng);
			b = slam::transformPoint(T, a) + slam::makeVec3(nx, ny, nz);
		}
		pairs.push_back({a, b, i, i});
	}
	return pairs;
}

int main(int argc, char** argv) {
	const slam::Pose T_true = ::expSE3(slam::Vec6{{0.05, -0.02, 0.03, 0.02, -0.04, 0.01}});
	const auto pairs = argc > 1 ? readPoseInput(argv[1]).pairs : syntheticPairs(T_true, 201, 0.3);
	if (pairs.empty()) { std::printf("cannot read pairs from %s\n", argv[1]); return 1; }
	const auto ransac = estimatePoseRansac(pairs);  // a realistic hypothesis: RANSAC's own answer
	const slam::Pose T = ransac ? ransac->T_ba : T_true;
	const double thr = RANSAC_THRESHOLD;
	const PairsSoA soa = toSoA(pairs);
	const size_t n = pairs.size();
	keep(soa.ax.data()); keep(soa.bx.data());

	const size_t ref = count_old(pairs, T, thr);
	std::printf("W = %zu doubles per vec, %zu pairs, %zu inliers\n", simd_api::vec<double>::size(), n, ref);
	if (countInliersScalar(soa, T, thr) != ref || count_auto(soa, T, thr) != ref || countInliersSimd(soa, T, thr) != ref)
		std::printf("WRONG: some version disagrees with count_old\n");

	bench("count_old", n, [&] { keep(count_old(pairs, T, thr)); });
	bench("countInliersScalar", n, [&] { keep(countInliersScalar(soa, T, thr)); });
	bench("count_auto", n, [&] { keep(count_auto(soa, T, thr)); });
	bench("countInliersSimd", n, [&] { keep(countInliersSimd(soa, T, thr)); });
	bench("toSoA (once per frame)", n, [&] { keep(toSoA(pairs)); });
}
