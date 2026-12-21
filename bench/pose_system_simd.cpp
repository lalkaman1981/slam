// Person 2, SIMD: refinePose's per-point residual + Jacobian + H, b accumulation, from the old path to std::simd.
// Run: bin/slam_bench_pose_system [POSE_INPUT]   (pose_input.hpp format; uses its observations and RANSAC on its pairs)
//   No file: 300 synthetic observations, 1 px noise, 10% wrong pixels.
#include "best_of.hpp"
#include "pose_input.hpp"

#include <cmath>
#include <random>
#include "simd_compat.hpp"

// old path: residuals (array) -> Jacobians (array of 2x6) -> accumulate (Matx products, full 6x6)
[[gnu::noinline]] PoseSystem system_old(std::span<const MapObservation> obs, const slam::Pose& T, const slam::Mat3& K) {
	return accumulatePoseSystem(computeReprojectionResiduals(obs, T, K), computePoseJacobians(obs, T, K), obs);
}

// accumulatePoseSystemScalar without `#pragma GCC novector`: what the auto-vectorizer makes of the SoA loop
[[gnu::noinline]] PoseSystem system_auto(const ObservationsSoA& o, const slam::Pose& T, const slam::Mat3& K) {
	const slam::Mat3& R = T.R;
	const slam::Vec3& t = T.t;
	const double fx = K(0,0), sk = K(0,1), cx = K(0,2), fy = K(1,1), cy = K(1,2);
	PoseSystem s{};
	for (size_t i = 0; i < o.X.size(); ++i) {
		const double x = R(0,0) * o.X[i] + R(0,1) * o.Y[i] + R(0,2) * o.Z[i] + t[0];
		const double y = R(1,0) * o.X[i] + R(1,1) * o.Y[i] + R(1,2) * o.Z[i] + t[1];
		const double z = R(2,0) * o.X[i] + R(2,1) * o.Y[i] + R(2,2) * o.Z[i] + t[2];
		if (z <= 1e-9) continue;
		const double iz = 1.0 / z;
		const double ru = fx * x * iz + sk * y * iz + cx - o.u[i];
		const double rv = fy * y * iz + cy - o.v[i];
		const double e = std::sqrt(o.info[i]) * std::sqrt(ru * ru + rv * rv);
		const double w = (e <= HUBER_DELTA ? 1.0 : HUBER_DELTA / e) * o.info[i];
		const double a0 = fx * iz, a1 = sk * iz, a2 = -(fx * x + sk * y) * iz * iz;
		const double c1 = fy * iz, c2 = -fy * y * iz * iz;
		const double Ju[6]{a0, a1, a2, a2 * y - a1 * z, a0 * z - a2 * x, a1 * x - a0 * y};
		const double Jv[6]{0.0, c1, c2, c2 * y - c1 * z, -c2 * x, c1 * x};
		for (size_t r = 0; r < 6; ++r) {
			for (size_t c = r; c < 6; ++c) s.H(r, c) += w * (Ju[r] * Ju[c] + Jv[r] * Jv[c]);
			s.b[r] -= w * (Ju[r] * ru + Jv[r] * rv);
		}
		s.cost += e <= HUBER_DELTA ? 0.5 * e * e : HUBER_DELTA * (e - 0.5 * HUBER_DELTA);
		++s.numValid;
	}
	for (size_t r = 1; r < 6; ++r)
		for (size_t c = 0; c < r; ++c) s.H(r, c) = s.H(c, r);
	return s;
}

// world points in view of T, pixel = projection + 1 px noise, 10% random pixels
static std::vector<MapObservation> syntheticObservations(const slam::Pose& T, const slam::Mat3& K, size_t n) {
	std::mt19937 rng(7);
	std::uniform_real_distribution<double> U(0, 1);
	std::normal_distribution<double> G(0, 1.0);
	const slam::Pose T_wc = inversePose(T);
	std::vector<MapObservation> obs;
	for (size_t i = 0; i < n; ++i) {
		const double z = 1 + 3 * U(rng);
		const double x = (620 * U(rng) + 10 - K(0, 2)) / K(0, 0) * z, y = (460 * U(rng) + 10 - K(1, 2)) / K(1, 1) * z;
		const slam::Vec3 pc = slam::makeVec3(x, y, z);
		const slam::Vec2 uv = *project(pc, K);
		slam::Vec2 pixel;
		if (U(rng) < 0.1) {
			const double u = 640 * U(rng), v = 480 * U(rng);
			pixel = slam::Vec2{{u, v}};
		} else {
			const double du = G(rng), dv = G(rng);
			pixel = uv + slam::Vec2{{du, dv}};
		}
		obs.push_back({slam::transformPoint(T_wc, pc), pixel, 1.0});
	}
	return obs;
}

// relative difference of H, b and cost
static double gap(const PoseSystem& s, const PoseSystem& ref) {
	double dH = 0.0, nH = 0.0;
	for (size_t i = 0; i < 36; ++i) {
		dH += (s.H.data[i] - ref.H.data[i]) * (s.H.data[i] - ref.H.data[i]);
		nH += ref.H.data[i] * ref.H.data[i];
	}
	return std::max({std::sqrt(dH / nH), slam::norm(s.b - ref.b) / slam::norm(ref.b),
	                 std::abs(s.cost - ref.cost) / ref.cost});
}

int main(int argc, char** argv) {
	PoseInput in{slam::Mat3{{525, 0, 319.5, 0, 525, 239.5, 0, 0, 1}}, {}, {}};
	slam::Pose T = ::expSE3(slam::Vec6{{0.05, -0.02, 0.03, 0.02, -0.04, 0.01}});
	if (argc > 1) {
		in = readPoseInput(argv[1]);
		if (in.pairs.empty() || in.observations.empty()) { std::printf("cannot read %s\n", argv[1]); return 1; }
		if (const auto ransac = estimatePoseRansac(in.pairs)) T = ransac->T_ba;  // refinePose's real starting pose
	} else {
		in.observations = syntheticObservations(T, in.K, 300);
	}
	const auto& obs = in.observations;
	const ObservationsSoA soa = toSoA(obs);
	const size_t n = obs.size();
	keep(soa.X.data()); keep(soa.u.data());

	const PoseSystem ref = system_old(obs, T, in.K);
	std::printf("W = %zu doubles per vec, %zu observations, %zu valid, cost %.6g\n",
	            simd_api::vec<double>::size(), n, ref.numValid, ref.cost);
	const double worst = std::max({gap(accumulatePoseSystemScalar(soa, T, in.K), ref), gap(system_auto(soa, T, in.K), ref),
	                               gap(accumulatePoseSystemSimd(soa, T, in.K), ref)});
	std::printf("max relative difference from system_old: %.2e%s\n", worst, worst <= 1e-12 ? "" : "  WRONG");

	bench("system_old", n, [&] { keep(system_old(obs, T, in.K).cost); });
	bench("accumulatePoseSystemScalar", n, [&] { keep(accumulatePoseSystemScalar(soa, T, in.K).cost); });
	bench("system_auto", n, [&] { keep(system_auto(soa, T, in.K).cost); });
	bench("accumulatePoseSystemSimd", n, [&] { keep(accumulatePoseSystemSimd(soa, T, in.K).cost); });
	bench("toSoA (once per frame)", n, [&] { keep(toSoA(obs).X.data()); });
}
