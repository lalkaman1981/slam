// bench_matrix_backends: the three pose_estimation hot kernels with every matrix backend, on real TUM frame pairs.
// Usage: bench_matrix_backends [DATASET] [--pairs N] [--reps R]
// Exits 1 if any backend disagrees with pose_estimation (inlier masks equal, values within 1e-9 relative).

#include "kernels.hpp"
#include "pose_estimation_internal.hpp"

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <functional>
#include <sstream>
#include <string>

#include <opencv2/imgcodecs.hpp>

namespace fs = std::filesystem;

// ---------------------------------------------------------------- input: real frame pairs

struct PairInput {                       // one frame pair, in pose_estimation's slam types
	std::vector<PointPair3D> pairs;
	std::vector<PointPair3D> inliers;    // RANSAC inliers: Horn's refit input
	slam::Pose T_ba;
	std::vector<slam::Vec2> residuals;   // frame-B observations of frame-A points, at T_ba
	std::vector<Jacobian26> jacobians;
	std::vector<double> information;
};

// TUM list: "time path" per line, '#' = comment
static std::vector<std::pair<double, fs::path>> readList(const fs::path& file) {
	std::ifstream in(file);
	if (!in) throw std::runtime_error("cannot open " + file.string());
	std::vector<std::pair<double, fs::path>> list;
	for (std::string line; std::getline(in, line);) {
		std::istringstream row(line);
		double time;
		std::string name;
		if (line.starts_with('#') || !(row >> time >> name)) continue;
		list.push_back({time, file.parent_path() / name});
	}
	return list;
}

// frames 0..n: the depth image closest in time to each rgb image (as apps/slam_rgbd.cpp)
static std::vector<Frame> loadFrames(const fs::path& dataset, size_t n) {
	const auto rgb = readList(dataset / "rgb.txt");
	const auto depth = readList(dataset / "depth.txt");
	std::vector<Frame> frames;
	for (size_t i = 0, j = 0; i < rgb.size() && frames.size() < n; ++i) {
		while (j + 1 < depth.size() && std::abs(depth[j + 1].first - rgb[i].first) < std::abs(depth[j].first - rgb[i].first)) ++j;
		const cv::Mat gray = cv::imread(rgb[i].second.string(), cv::IMREAD_GRAYSCALE);
		cv::Mat d = cv::imread(depth[j].second.string(), cv::IMREAD_UNCHANGED);
		if (gray.empty() || d.type() != CV_16UC1) throw std::runtime_error("cannot read frame " + rgb[i].second.string());
		frames.push_back({extractFeatures(gray), d});
	}
	return frames;
}

// match -> 3D pairs -> RANSAC (pose_estimation) -> 3D-2D observations of A's points in B
static std::vector<PairInput> loadPairs(const fs::path& dataset, size_t numPairs, const slam::Mat3& K) {
	const auto frames = loadFrames(dataset, numPairs + 1);
	std::vector<PairInput> inputs;
	for (size_t f = 0; f + 1 < frames.size(); ++f) {
		PairInput in;
		in.pairs = build3DCorrespondences(frames[f], frames[f + 1], match_frames(frames[f].features, frames[f + 1].features), K);
		const auto ransac = estimatePoseRansac(in.pairs);
		if (!ransac) continue;
		in.T_ba = ransac->T_ba;
		std::vector<slam::Vec3> mapPoints;
		orb_matches_t mapMatches;        // idxB -> index in mapPoints
		for (size_t i = 0; i < in.pairs.size(); ++i) {
			if (ransac->inliers[i]) in.inliers.push_back(in.pairs[i]);
			mapMatches[in.pairs[i].idxB] = mapPoints.size();
			mapPoints.push_back(in.pairs[i].a);
		}
		const auto observations = buildMapObservations(frames[f + 1], mapPoints, mapMatches);
		in.residuals = computeReprojectionResiduals(observations, in.T_ba, K);
		in.jacobians = computePoseJacobians(observations, in.T_ba, K);
		for (const auto& o : observations) in.information.push_back(o.information);
		inputs.push_back(std::move(in));
	}
	return inputs;
}

// ---------------------------------------------------------------- conversion (outside timing)

// out(i, j) = m(i, j); vectors (C == 1) through v[i]
template <class M, std::size_t R, std::size_t C> M fromSlam(const slam::Matrix<R, C>& m) {
	M out = zeros<M>();
	for (std::size_t i = 0; i < R; ++i)
		for (std::size_t j = 0; j < C; ++j)
			if constexpr (C == 1) out[static_cast<int>(i)] = m(i, 0);
			else out(static_cast<int>(i), static_cast<int>(j)) = m(i, j);
	return out;
}

// flattened row-major copy of a matrix, for comparing backends
template <class M> std::vector<double> flat(const M& m, int rows, int cols) {
	std::vector<double> out;
	for (int i = 0; i < rows; ++i)
		for (int j = 0; j < cols; ++j) out.push_back(m(i, j));
	return out;
}

// copy of a vector
template <class V> std::vector<double> flat(const V& v, int n) {
	std::vector<double> out;
	for (int i = 0; i < n; ++i) out.push_back(v[i]);
	return out;
}

template <class B> struct AlignmentInput {  // one frame pair, in backend B's types
	std::vector<typename B::Vec3> a, b, inlierA, inlierB;
	mb::Pose<B> T;
};
template <class B> struct BackendInput : AlignmentInput<B> {};
template <MatrixBackend B> struct BackendInput<B> : AlignmentInput<B> {
	std::vector<typename B::Vec2> residuals;
	std::vector<typename B::Mat26> jacobians;
	std::vector<double> information;
};

template <class B> BackendInput<B> convert(const PairInput& in) {
	using Vec3 = typename B::Vec3;
	BackendInput<B> out;
	for (const auto& p : in.pairs) {
		out.a.push_back(fromSlam<Vec3>(p.a));
		out.b.push_back(fromSlam<Vec3>(p.b));
	}
	out.T = {fromSlam<typename B::Mat3>(in.T_ba.R), fromSlam<Vec3>(in.T_ba.t)};
	if constexpr (MatrixBackend<B>) {
		for (const auto& p : in.inliers) {
			out.inlierA.push_back(fromSlam<Vec3>(p.a));
			out.inlierB.push_back(fromSlam<Vec3>(p.b));
		}
		for (const auto& r : in.residuals) out.residuals.push_back(fromSlam<typename B::Vec2>(r));
		for (const auto& J : in.jacobians) out.jacobians.push_back(fromSlam<typename B::Mat26>(J));
		out.information = in.information;
	}
	return out;
}

// ---------------------------------------------------------------- results and correctness

struct Results {                          // all frame pairs, flattened
	std::vector<double> errors;
	std::vector<uint8_t> mask;            // errors <= RANSAC_THRESHOLD
	std::vector<double> horn;             // R, t per pair; NaN if Horn returned nullopt
	std::vector<double> system;           // H, b, cost, numValid per pair
};

template <class B> Results run(const std::vector<BackendInput<B>>& inputs) {
	Results res;
	for (const auto& in : inputs) {
		std::vector<double> errors(in.a.size());
		mb::computeAlignmentErrors<B>(in.a, in.b, in.T, errors);
		for (const double e : errors) res.mask.push_back(e <= RANSAC_THRESHOLD);
		res.errors.insert(res.errors.end(), errors.begin(), errors.end());
		if constexpr (MatrixBackend<B>) {
			const auto T = mb::estimateRigidTransform<B>(in.inlierA, in.inlierB);
			const auto R = T ? flat(T->R, 3, 3) : std::vector<double>(9, NAN);
			const auto t = T ? flat(T->t, 3) : std::vector<double>(3, NAN);
			res.horn.insert(res.horn.end(), R.begin(), R.end());
			res.horn.insert(res.horn.end(), t.begin(), t.end());
			const auto s = mb::accumulatePoseSystem<B>(in.residuals, in.jacobians, in.information);
			const auto H = flat(s.H, 6, 6), b = flat(s.b, 6);
			res.system.insert(res.system.end(), H.begin(), H.end());
			res.system.insert(res.system.end(), b.begin(), b.end());
			res.system.push_back(s.cost);
			res.system.push_back(static_cast<double>(s.numValid));
		}
	}
	return res;
}

// max |got - ref| <= 1e-9 max |ref|; NaN only where ref is NaN
static bool matches(const std::vector<double>& ref, const std::vector<double>& got) {
	if (ref.size() != got.size()) return false;
	double scale = 0.0, diff = 0.0;
	for (size_t i = 0; i < ref.size(); ++i) {
		if (std::isnan(ref[i]) || std::isnan(got[i])) {
			if (std::isnan(ref[i]) != std::isnan(got[i])) return false;
			continue;
		}
		scale = std::max(scale, std::abs(ref[i]));
		diff = std::max(diff, std::abs(got[i] - ref[i]));
	}
	return diff <= 1e-9 * scale;
}

// reference = the real pose_estimation functions, so the template copies are checked too
static Results library(const std::vector<PairInput>& inputs) {
	Results res;
	for (const auto& in : inputs) {
		const auto errors = ::computeAlignmentErrors(in.pairs, in.T_ba);
		for (const double e : errors) res.mask.push_back(e <= RANSAC_THRESHOLD);
		res.errors.insert(res.errors.end(), errors.begin(), errors.end());
		const auto T = ::estimateRigidTransform(in.inliers);
		const auto R = T ? flat(T->R, 3, 3) : std::vector<double>(9, NAN);
		const auto t = T ? flat(T->t, 3) : std::vector<double>(3, NAN);
		res.horn.insert(res.horn.end(), R.begin(), R.end());
		res.horn.insert(res.horn.end(), t.begin(), t.end());
		std::vector<MapObservation> obs;
		for (const double info : in.information) obs.push_back({{}, {}, info});
		const auto s = ::accumulatePoseSystem(in.residuals, in.jacobians, obs);
		const auto H = flat(s.H, 6, 6), b = flat(s.b, 6);
		res.system.insert(res.system.end(), H.begin(), H.end());
		res.system.insert(res.system.end(), b.begin(), b.end());
		res.system.push_back(s.cost);
		res.system.push_back(static_cast<double>(s.numValid));
	}
	return res;
}

// ---------------------------------------------------------------- timing

struct Row {
	std::string kernel, backend;
	std::function<double()> sweep;        // every frame pair once; returns a value for the checksum
	std::vector<double> nsPerCall;
};

// rows for backend B; inputs must outlive the rows
template <class B> void addRows(std::vector<Row>& rows, const std::string& name, const std::vector<BackendInput<B>>& inputs) {
	rows.push_back({"computeAlignmentErrors", name, [&inputs, errors = std::vector<double>()]() mutable {
		double sum = 0.0;
		for (const auto& in : inputs) {
			errors.resize(in.a.size());
			mb::computeAlignmentErrors<B>(in.a, in.b, in.T, errors);
			sum += errors.back();
		}
		return sum;
	}, {}});
	if constexpr (MatrixBackend<B>) {
		rows.push_back({"estimateRigidTransform", name, [&inputs] {
			double sum = 0.0;
			for (const auto& in : inputs)
				if (const auto T = mb::estimateRigidTransform<B>(in.inlierA, in.inlierB)) sum += T->R(0, 0) + T->t[0];
			return sum;
		}, {}});
		rows.push_back({"accumulatePoseSystem", name, [&inputs] {
			double sum = 0.0;
			for (const auto& in : inputs) {
				const auto s = mb::accumulatePoseSystem<B>(in.residuals, in.jacobians, in.information);
				sum += s.H(0, 0) + s.b[0] + s.cost;
			}
			return sum;
		}, {}});
	}
}

// value at quantile q of sorted v
static double quantile(std::vector<double> v, double q) {
	std::ranges::sort(v);
	return v[static_cast<size_t>(q * (v.size() - 1))];
}

// ---------------------------------------------------------------- main

template <class B> std::vector<BackendInput<B>> convertAll(const std::vector<PairInput>& inputs) {
	std::vector<BackendInput<B>> out;
	for (const auto& in : inputs) out.push_back(convert<B>(in));
	return out;
}

int main(int argc, char** argv) {
	fs::path dataset = "rgbd_dataset_freiburg1_xyz";
	size_t numPairs = 200;
	int reps = 200;
	for (int i = 1; i < argc; ++i) {
		const std::string arg = argv[i];
		if (arg == "--pairs" && i + 1 < argc) numPairs = std::stoul(argv[++i]);
		else if (arg == "--reps" && i + 1 < argc) reps = std::stoi(argv[++i]);
		else dataset = arg;
	}
	const slam::Mat3 K{{525.0, 0, 319.5, 0, 525.0, 239.5, 0, 0, 1}};  // TUM default, as apps/slam_rgbd.cpp

	const auto inputs = loadPairs(dataset, numPairs, K);
	if (inputs.empty()) { std::fprintf(stderr, "no frame pair passed RANSAC\n"); return 1; }
	size_t numPoints = 0, numObs = 0;
	for (const auto& in : inputs) { numPoints += in.pairs.size(); numObs += in.residuals.size(); }
	std::printf("%zu frame pairs from %s: %.0f 3D pairs, %.0f observations per frame pair (mean)\n",
		inputs.size(), dataset.c_str(), double(numPoints) / inputs.size(), double(numObs) / inputs.size());

	const auto cvIn = convertAll<OpenCvBackend>(inputs);
	const auto customIn = convertAll<CustomBackend>(inputs);
	const auto plainIn = convertAll<virtual_plain::Backend>(inputs);
	const auto finalIn = convertAll<virtual_final::Backend>(inputs);
#ifdef SLAM_BENCH_EIGEN
	const auto eigenIn = convertAll<EigenBackend>(inputs);
#endif

	// correctness first
	const Results lib = library(inputs);
	bool ok = true;
	auto check = [&](const std::string& name, const Results& r) {
		const bool full = !r.horn.empty();
		const bool good = r.mask == lib.mask && matches(lib.errors, r.errors) &&
			(!full || (matches(lib.horn, r.horn) && matches(lib.system, r.system)));
		if (!good) std::fprintf(stderr, "MISMATCH: %s differs from pose_estimation\n", name.c_str());
		ok = ok && good;
	};
	check("opencv", run(cvIn));
	check("custom", run(customIn));
	check("virtual", run(plainIn));
	check("virtual final", run(finalIn));
#ifdef SLAM_BENCH_EIGEN
	check("eigen", run(eigenIn));
#endif
	if (!ok) return 1;

	std::vector<Row> rows;
	addRows(rows, "opencv", cvIn);
	addRows(rows, "custom", customIn);
	addRows(rows, "virtual", plainIn);
	addRows(rows, "virtual final", finalIn);
#ifdef SLAM_BENCH_EIGEN
	addRows(rows, "eigen (benchmark only)", eigenIn);
#endif

	// warm-up, then reps rounds; every round runs every row once, so clock drift hits all backends alike
	double checksum = 0.0;
	const int warmup = std::max(1, reps / 10);
	for (int rep = -warmup; rep < reps; ++rep)
		for (auto& row : rows) {
			const auto t0 = std::chrono::steady_clock::now();
			checksum += row.sweep();
			const auto t1 = std::chrono::steady_clock::now();
			if (rep >= 0) row.nsPerCall.push_back(std::chrono::duration<double, std::nano>(t1 - t0).count() / inputs.size());
		}

	std::printf("\n%-24s %-24s %12s %12s\n", "kernel", "backend", "median ns", "p95 ns");
	std::ranges::stable_sort(rows, {}, &Row::kernel);
	for (const auto& row : rows)
		std::printf("%-24s %-24s %12.0f %12.0f\n", row.kernel.c_str(), row.backend.c_str(),
			quantile(row.nsPerCall, 0.5), quantile(row.nsPerCall, 0.95));
	std::printf("\nns per call, %d reps after %d warm-up; Horn's 4x4 eigen step is cv::eigen in every backend\n", reps, warmup);
	std::printf("checksum %.17g\nall backends match pose_estimation\n", checksum);
	return 0;
}
