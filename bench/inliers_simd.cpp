// Person 2, SIMD: RANSAC's per-hypothesis inlier count, from the old path to std::simd.
// Run: bin/slam_bench_inliers [POSE_INPUT]
//   POSE_INPUT: "fx fy cx cy", "N", N lines "ax ay az bx by bz" (bench/ pose input format; the rest is ignored).
//   No file: 201 synthetic pairs (about one frame), 30% outliers.
#include "best_of.hpp"
#include "pose_estimation.hpp"

#include <algorithm>
#include <fstream>
#include <random>
#include <simd>

// old path: errors (AoS, sqrt, allocation) -> mask (allocation) -> count
[[gnu::noinline]] size_t count_old(std::span<const PointPair3D> pairs, const cv::Affine3d& T, double thr) {
	return static_cast<size_t>(std::ranges::count(selectInliers(computeAlignmentErrors(pairs, T), thr), 1));
}

// countInliersScalar without `#pragma GCC novector`: what the auto-vectorizer makes of the SoA loop
size_t count_auto(const PairsSoA& p, const cv::Affine3d& T, double thr) {
	const cv::Matx33d R = T.rotation();
	const cv::Vec3d t = T.translation();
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

static std::vector<PointPair3D> readPairs(const char* path) {
	std::ifstream file(path);
	double fx, fy, cx, cy;
	size_t n;
	std::vector<PointPair3D> pairs;
	if (!(file >> fx >> fy >> cx >> cy >> n)) return pairs;
	for (size_t i = 0; i < n; ++i) {
		PointPair3D p{};
		file >> p.a.x >> p.a.y >> p.a.z >> p.b.x >> p.b.y >> p.b.z;
		p.idxA = p.idxB = i;
		pairs.push_back(p);
	}
	if (!file) pairs.clear();
	return pairs;
}

// b = T a + 5 mm noise for inliers, a random point for outliers
static std::vector<PointPair3D> syntheticPairs(const cv::Affine3d& T, size_t n, double outlierRatio) {
	std::mt19937 rng(7);
	std::uniform_real_distribution<double> U(0, 1);
	std::normal_distribution<double> G(0, 0.005);
	std::vector<PointPair3D> pairs;
	for (size_t i = 0; i < n; ++i) {
		const cv::Vec3d a(2 * U(rng) - 1, 2 * U(rng) - 1, 1 + 3 * U(rng));
		const cv::Vec3d b = U(rng) < outlierRatio ? cv::Vec3d(4 * U(rng) - 2, 4 * U(rng) - 2, 1 + 3 * U(rng))
		                                          : T * a + cv::Vec3d(G(rng), G(rng), G(rng));
		pairs.push_back({{a[0], a[1], a[2]}, {b[0], b[1], b[2]}, i, i});
	}
	return pairs;
}

int main(int argc, char** argv) {
	const cv::Affine3d T_true = expSE3(cv::Vec6d(0.05, -0.02, 0.03, 0.02, -0.04, 0.01));
	const auto pairs = argc > 1 ? readPairs(argv[1]) : syntheticPairs(T_true, 201, 0.3);
	if (pairs.empty()) { std::printf("cannot read pairs from %s\n", argv[1]); return 1; }
	const auto ransac = estimatePoseRansac(pairs);  // a realistic hypothesis: RANSAC's own answer
	const cv::Affine3d T = ransac ? ransac->T_ba : T_true;
	const double thr = RANSAC_THRESHOLD;
	const PairsSoA soa = toSoA(pairs);
	const size_t n = pairs.size();
	keep(soa.ax.data()); keep(soa.bx.data());

	const size_t ref = count_old(pairs, T, thr);
	std::printf("W = %zu doubles per vec, %zu pairs, %zu inliers\n", std::simd::vec<double>::size(), n, ref);
	if (countInliersScalar(soa, T, thr) != ref || count_auto(soa, T, thr) != ref || countInliersSimd(soa, T, thr) != ref)
		std::printf("WRONG: some version disagrees with count_old\n");

	bench("count_old", n, [&] { keep(count_old(pairs, T, thr)); });
	bench("countInliersScalar", n, [&] { keep(countInliersScalar(soa, T, thr)); });
	bench("count_auto", n, [&] { keep(count_auto(soa, T, thr)); });
	bench("countInliersSimd", n, [&] { keep(countInliersSimd(soa, T, thr)); });
	bench("toSoA (once per frame)", n, [&] { keep(toSoA(pairs)); });
}
