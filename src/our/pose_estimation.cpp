#include "pose_estimation.hpp"
#include "profiling.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <limits>
#include <span>
#include <simd>  // C++26, experimental in GCC 16

#define DEFAULT_SCALE_FACTOR 1.3

// ---------------------------------------------------------------- SE(3), shared with person 3

// A(B(p)) = Ra (Rb p + tb) + ta
cv::Affine3d composePose(const cv::Affine3d& A, const cv::Affine3d& B) {
	ZoneScopedN("composePose");
	const cv::Matx33d Ra = A.rotation();
	return {Ra * B.rotation(), Ra * B.translation() + A.translation()};
}

// q = R p + t  =>  p = R^T q - R^T t
cv::Affine3d inversePose(const cv::Affine3d& T) {
	ZoneScopedN("inversePose");
	const cv::Matx33d Rt = T.rotation().t();
	return {Rt, -(Rt * T.translation())};
}

// [phi]x v = phi x v
static cv::Matx33d skew(const cv::Vec3d& phi) {
	return {      0, -phi[2],  phi[1],
	         phi[2],       0, -phi[0],
	        -phi[1],  phi[0],       0};
}

// Below this angle the formulas approach 0/0, so Taylor series are used instead.
constexpr double SMALL_ANGLE = 1e-3;

// a = sin(theta) / theta
static double sinCoefficient(double theta) {
	return theta < SMALL_ANGLE ? 1.0 - theta * theta / 6.0 : std::sin(theta) / theta;
}

// b = (1 - cos(theta)) / theta^2 = (sin(theta/2) / (theta/2))^2 / 2
static double cosCoefficient(double theta) {
	const double s = sinCoefficient(theta / 2.0);
	return s * s / 2.0;
}

// R = I + a [phi]x + b [phi]x^2,  V = I + b [phi]x + c [phi]x^2,  t = V rho
cv::Affine3d expSE3(const cv::Vec6d& xi) {
	ZoneScopedN("expSE3");
	const cv::Vec3d rho(xi[0], xi[1], xi[2]);
	const cv::Vec3d phi(xi[3], xi[4], xi[5]);
	const double theta = cv::norm(phi);

	const double a = sinCoefficient(theta);
	const double b = cosCoefficient(theta);
	const double c = theta < SMALL_ANGLE ? 1.0 / 6.0 - theta * theta / 120.0
	                                     : (1.0 - a) / (theta * theta);

	const cv::Matx33d I = cv::Matx33d::eye();
	const cv::Matx33d W = skew(phi);
	const cv::Matx33d R = I + a * W + b * (W * W);
	const cv::Matx33d V = I + b * W + c * (W * W);
	return {R, V * rho};
}

// phi = theta * axis,  theta = atan2(sin, cos)
static cv::Vec3d logRotation(const cv::Matx33d& R) {
	ZoneScopedN("logRotation");
	const cv::Vec3d w(R(2,1) - R(1,2), R(0,2) - R(2,0), R(1,0) - R(0,1));  // 2 sin(theta) axis
	const double sinTheta = cv::norm(w) / 2.0;
	const double cosTheta = (R(0,0) + R(1,1) + R(2,2) - 1.0) / 2.0;
	const double theta = std::atan2(sinTheta, cosTheta);

	if (cosTheta > 0.0)
		return w * (0.5 / sinCoefficient(theta));

	// Near pi w vanishes, so take the axis from (R + R^T)/2 - cos I = (1 - cos) axis axis^T.
	const cv::Matx33d S = 0.5 * (R + R.t()) - cosTheta * cv::Matx33d::eye();
	int k = 0;                              // the longest column is the most accurate
	if (S(1,1) > S(k,k)) k = 1;
	if (S(2,2) > S(k,k)) k = 2;
	const cv::Vec3d axis = cv::normalize(cv::Vec3d(S(0,k), S(1,k), S(2,k)));
	return axis * (axis.dot(w) < 0.0 ? -theta : theta);
}

// rho = V^-1 t,  V^-1 = I - [phi]x / 2 + d [phi]x^2,  d = (1 - a / (2b)) / theta^2
cv::Vec6d logSE3(const cv::Affine3d& T) {
	ZoneScopedN("logSE3");
	const cv::Vec3d phi = logRotation(T.rotation());
	const double theta = cv::norm(phi);

	const double a = sinCoefficient(theta);
	const double b = cosCoefficient(theta);
	const double d = theta < SMALL_ANGLE ? 1.0 / 12.0 + theta * theta / 720.0
	                                     : (1.0 - a / (2.0 * b)) / (theta * theta);

	const cv::Matx33d W = skew(phi);
	const cv::Matx33d Vinv = cv::Matx33d::eye() - 0.5 * W + d * (W * W);
	const cv::Vec3d rho = Vinv * T.translation();
	return {rho[0], rho[1], rho[2], phi[0], phi[1], phi[2]};
}

// ---------------------------------------------------------------- camera

// d = raw / DEPTH_SCALE; nullopt if outside the image, raw == 0, or d outside [MIN_DEPTH, MAX_DEPTH]
std::optional<double> readValidDepth(const Frame& frame, const cv::Point& pixel) {
	const cv::Rect image(0, 0, frame.depth.cols, frame.depth.rows);
	if (!image.contains(pixel)) return std::nullopt;

	const uint16_t raw = frame.depth.at<uint16_t>(pixel);  // at(Point) = (row y, col x)
	if (raw == 0) return std::nullopt;

	const double d = raw / DEPTH_SCALE;
	if (d < MIN_DEPTH || d > MAX_DEPTH) return std::nullopt;
	return d;
}

cv::Point3d backProject(const cv::Point2d& pixel, double depth, const cv::Matx33d& K) {
	const double cx = K(0, 2);
	const double cy = K(1, 2);
	const double fx = K(0, 0);
	const double fy = K(1, 1);

	return {(pixel.x - cx) / fx * depth, (pixel.y - cy) / fy * depth, depth};
}

std::optional<cv::Point2d> project(const cv::Point3d& pointCamera, const cv::Matx33d& K) {
	constexpr double kMinDepth = 1e-9;          
	if (pointCamera.z <= kMinDepth)
		return std::nullopt;

	const double invZ = 1.0 / pointCamera.z;
	const double u = K(0,0) * pointCamera.x * invZ + K(0,1) * pointCamera.y * invZ + K(0,2);
	const double v = K(1,1) * pointCamera.y * invZ + K(1,2);
	return cv::Point2d{u, v};
}

// out[i] = R points[i] + t
std::vector<cv::Point3d> transformPoints(std::span<const cv::Point3d> points, const cv::Affine3d& pose) {
	const cv::Matx33d R = pose.rotation();
	const cv::Vec3d t = pose.translation();
	std::vector<cv::Point3d> result;
	result.reserve(points.size());
	for (const auto& p : points) {
		const cv::Vec3d q = R * cv::Vec3d(p) + t;
		result.emplace_back(q[0], q[1], q[2]);
	}
	return result;
}

// ---------------------------------------------------------------- 3D-3D pose

// level-0 pixel = round(coords * 1.3^level)
static cv::Point levelZeroPixel(const Candidate& c, double scale_factor=DEFAULT_SCALE_FACTOR) {
	const auto [x, y] = scale_coords(c.coords, std::pow(scale_factor, c.level));
	return {x, y};
}
// pair (i,j): level-0 pixel -> depth -> back-project, in both frames; sorted by idxA
std::vector<PointPair3D> build3DCorrespondences(const Frame& a, const Frame& b,
	const orb_matches_t& matches, const cv::Matx33d& K)
{
	ZoneScopedN("build3DCorrespondences");
	std::vector<PointPair3D> pairs;
	pairs.reserve(matches.size());
	for (const auto& [i, j] : matches) {
		const cv::Point pa = levelZeroPixel(a.features[i].candidate);
		const cv::Point pb = levelZeroPixel(b.features[j].candidate);
		const auto za = readValidDepth(a, pa);
		const auto zb = readValidDepth(b, pb);
		if (!za || !zb) continue;
		pairs.push_back({backProject(pa, *za, K), backProject(pb, *zb, K), i, j});
	}
	std::ranges::sort(pairs, {}, &PointPair3D::idxA);
	return pairs;
}

// any |pi - pj| < MIN_SAMPLE_SPACING or |(p1-p0) x (p2-p0)| / 2 < MIN_TRIANGLE_AREA
static bool isDegenerateTriangle(const cv::Point3d& p0, const cv::Point3d& p1, const cv::Point3d& p2) {
	const bool tooClose = cv::norm(p1 - p0) < MIN_SAMPLE_SPACING || cv::norm(p2 - p0) < MIN_SAMPLE_SPACING
	                   || cv::norm(p2 - p1) < MIN_SAMPLE_SPACING;
	return tooClose || cv::norm((p1 - p0).cross(p2 - p0)) / 2.0 < MIN_TRIANGLE_AREA;
}

bool isDegenerateSample(std::span<const PointPair3D, 3> sample) {
	return isDegenerateTriangle(sample[0].a, sample[1].a, sample[2].a)
	    || isDegenerateTriangle(sample[0].b, sample[1].b, sample[2].b);
}

// unit q = (w, x, y, z) -> R
static cv::Matx33d quaternionToRotation(double w, double x, double y, double z) {
	return {1 - 2 * (y * y + z * z),     2 * (x * y - w * z),     2 * (x * z + w * y),
	            2 * (x * y + w * z), 1 - 2 * (x * x + z * z),     2 * (y * z - w * x),
	            2 * (x * z - w * y),     2 * (y * z + w * x), 1 - 2 * (x * x + y * y)};
}

// Horn: N (4x4) from S = sum a' b'^T, q = eigenvector of the largest eigenvalue, t = cb - R ca
std::optional<cv::Affine3d> estimateRigidTransform(std::span<const PointPair3D> pairs) {
	ZoneScopedN("estimateRigidTransform");
	if (pairs.size() < 3) return std::nullopt;

	cv::Point3d ca, cb;
	for (const auto& p : pairs) { ca += p.a; cb += p.b; }
	ca *= 1.0 / pairs.size();
	cb *= 1.0 / pairs.size();

	cv::Matx33d S = cv::Matx33d::zeros();
	for (const auto& p : pairs)
		S += cv::Vec3d(p.a - ca) * cv::Vec3d(p.b - cb).t();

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
	if (lambda(0) - lambda(1) <= 1e-10 * std::abs(lambda(0))) return std::nullopt;  // collinear: rotation about the line is free
	const cv::Matx33d R = quaternionToRotation(E(0, 0), E(0, 1), E(0, 2), E(0, 3));
	const cv::Vec3d t = cv::Vec3d(cb) - R * cv::Vec3d(ca);
	return cv::Affine3d(R, t);
}

// splitmix64: a well-mixed 64-bit hash of a counter
static uint64_t splitmix64(uint64_t x) {
	x += 0x9E3779B97F4A7C15ull;
	x = (x ^ (x >> 30)) * 0xBF58476D1CE4E5B9ull;
	x = (x ^ (x >> 27)) * 0x94D049BB133111EBull;
	return x ^ (x >> 31);
}

// 3 distinct indices from the counter stream splitmix64(seed, iteration, k)
Sample sampleRansacHypothesis(uint64_t seed, int iteration, size_t numPairs) {
	uint64_t state = splitmix64(seed) ^ static_cast<uint64_t>(iteration);
	Sample s{};
	for (size_t n = 0; n < 3;) {
		s[n] = splitmix64(state++) % numPairs;  // shortcut: modulo bias ~numPairs / 2^64, negligible
		if (std::find(s.begin(), s.begin() + n, s[n]) == s.begin() + n) ++n;
	}
	return s;
}

// errors[i] = |R a_i + t - b_i|
std::vector<double> computeAlignmentErrors(std::span<const PointPair3D> pairs, const cv::Affine3d& T_ba) {
	ZoneScopedN("computeAlignmentErrors");
	const cv::Matx33d R = T_ba.rotation();
	const cv::Vec3d t = T_ba.translation();
	std::vector<double> errors;
	errors.reserve(pairs.size());
	for (const auto& p : pairs)
		errors.push_back(cv::norm(R * cv::Vec3d(p.a) + t - cv::Vec3d(p.b)));
	return errors;
}

// mask[i] = errors[i] <= threshold
InlierMask selectInliers(std::span<const double> errors, double threshold) {
	ZoneScopedN("selectInliers");
	InlierMask mask;
	mask.reserve(errors.size());
	for (const double e : errors) mask.push_back(e <= threshold);
	return mask;
}

// ---------------------------------------------------------------- inlier count, scalar and std::simd

namespace simd = std::simd;
using Vd = simd::vec<double>;  // native width: 2 (SSE2, our default flags), 4 (AVX2), 8 (AVX-512)
constexpr size_t W = Vd::size();

PairsSoA toSoA(std::span<const PointPair3D> pairs) {
	PairsSoA soa;
	for (const auto& p : pairs) {
		soa.ax.push_back(p.a.x); soa.ay.push_back(p.a.y); soa.az.push_back(p.a.z);
		soa.bx.push_back(p.b.x); soa.by.push_back(p.b.y); soa.bz.push_back(p.b.z);
	}
	return soa;
}

// |R a_i + t - b_i|^2, same operation order as one SIMD lane below, so both round alike
static double squaredError(const PairsSoA& p, size_t i, const cv::Matx33d& R, const cv::Vec3d& t) {
	const double dx = R(0,0) * p.ax[i] + R(0,1) * p.ay[i] + R(0,2) * p.az[i] + t[0] - p.bx[i];
	const double dy = R(1,0) * p.ax[i] + R(1,1) * p.ay[i] + R(1,2) * p.az[i] + t[1] - p.by[i];
	const double dz = R(2,0) * p.ax[i] + R(2,1) * p.ay[i] + R(2,2) * p.az[i] + t[2] - p.bz[i];
	return dx * dx + dy * dy + dz * dz;
}

size_t countInliersScalar(const PairsSoA& pairs, const cv::Affine3d& T_ba, double threshold) {
	ZoneScopedN("countInliersScalar");
	const cv::Matx33d R = T_ba.rotation();
	const cv::Vec3d t = T_ba.translation();
	const double t2 = threshold * threshold;
	size_t c = 0;
#pragma GCC novector  // serial baseline: if GCC vectorized it, serial vs SIMD would measure nothing
	for (size_t i = 0; i < pairs.ax.size(); ++i) c += squaredError(pairs, i, R, t) <= t2;
	return c;
}

size_t countInliersSimd(const PairsSoA& pairs, const cv::Affine3d& T_ba, double threshold) {
	ZoneScopedN("countInliersSimd");
	const cv::Matx33d R = T_ba.rotation();
	const cv::Vec3d t = T_ba.translation();
	const double t2 = threshold * threshold;
	const std::span ax(pairs.ax), ay(pairs.ay), az(pairs.az), bx(pairs.bx), by(pairs.by), bz(pairs.bz);
	Vd acc{};  // lane counters: one reduce at the end, not a popcount per vector (lesson 3, _acc)
	size_t i = 0;
	for (; i + W <= ax.size(); i += W) {
		const Vd x = simd::unchecked_load<Vd>(ax.subspan(i, W));
		const Vd y = simd::unchecked_load<Vd>(ay.subspan(i, W));
		const Vd z = simd::unchecked_load<Vd>(az.subspan(i, W));
		const Vd dx = R(0,0) * x + R(0,1) * y + R(0,2) * z + t[0] - simd::unchecked_load<Vd>(bx.subspan(i, W));
		const Vd dy = R(1,0) * x + R(1,1) * y + R(1,2) * z + t[1] - simd::unchecked_load<Vd>(by.subspan(i, W));
		const Vd dz = R(2,0) * x + R(2,1) * y + R(2,2) * z + t[2] - simd::unchecked_load<Vd>(bz.subspan(i, W));
		acc += simd::select(dx * dx + dy * dy + dz * dz <= t2, Vd(1.0), Vd(0.0));  // exact below 2^53
	}
	auto c = static_cast<size_t>(simd::reduce(acc));
	for (; i < ax.size(); ++i) c += squaredError(pairs, i, R, t) <= t2;  // tail: last n % W pairs
	return c;
}

static size_t countInliers(const InlierMask& mask) {
	return std::ranges::count(mask, 1);
}

// k = log(1 - confidence) / log(1 - w^3), w = inlier ratio
static int requiredIterations(size_t numInliers, size_t numPairs, double confidence) {
	const double w3 = std::pow(static_cast<double>(numInliers) / numPairs, 3);
	if (w3 >= 1.0) return 0;
	if (w3 <= 0.0) return std::numeric_limits<int>::max();
	return static_cast<int>(std::ceil(std::log(1.0 - confidence) / std::log(1.0 - w3)));
}

// sample -> degenerate? -> Horn -> inlier count -> keep best -> its mask -> refit on its inliers
std::optional<RansacResult> estimatePoseRansac(std::span<const PointPair3D> pairs,
	slam::ExecutionMode mode,
	double threshold,
	int maxIterations,
	double confidence,
	uint64_t seed) {
	ZoneScopedN("estimatePoseRansac");
	if (pairs.size() < 3) return std::nullopt;

	const PairsSoA soa = toSoA(pairs);
	const auto count = mode == slam::ExecutionMode::Serial ? countInliersScalar : countInliersSimd;
	std::optional<RansacResult> best;
	int limit = maxIterations;
	for (int it = 0; it < limit; ++it) {
		const Sample s = sampleRansacHypothesis(seed, it, pairs.size());
		const std::array<PointPair3D, 3> sample{pairs[s[0]], pairs[s[1]], pairs[s[2]]};
		if (isDegenerateSample(sample)) continue;
		const auto T = estimateRigidTransform(sample);
		if (!T) continue;

		const size_t n = count(soa, *T, threshold);
		if (best && n <= best->numInliers) continue;
		best = RansacResult{*T, {}, n};
		limit = std::min(maxIterations, requiredIterations(n, pairs.size(), confidence));
	}
	if (!best || best->numInliers < MIN_INLIERS) return std::nullopt;
	best->inliers = selectInliers(computeAlignmentErrors(pairs, best->T_ba), threshold);  // mask only for the winner
	best->numInliers = countInliers(best->inliers);

	std::vector<PointPair3D> inliers;
	for (size_t i = 0; i < pairs.size(); ++i)
		if (best->inliers[i]) inliers.push_back(pairs[i]);
	if (const auto T = estimateRigidTransform(inliers)) {
		InlierMask mask = selectInliers(computeAlignmentErrors(pairs, *T), threshold);
		const size_t n = countInliers(mask);
		if (n >= best->numInliers) *best = RansacResult{*T, std::move(mask), n};
	}
	return best;
}

// ---------------------------------------------------------------- 3D-2D refinement

// (frame idx i -> map idx j): {mapPoints[j], coords * 1.3^level, 1.3^(-2 level)}; sorted by i
std::vector<MapObservation> buildMapObservations(const Frame& frame,
	std::span<const cv::Point3d> mapPoints, const orb_matches_t& mapMatches) {
	ZoneScopedN("buildMapObservations");
	std::vector<std::pair<size_t, size_t>> matches(mapMatches.begin(), mapMatches.end());
	std::ranges::sort(matches);  // unordered_map order is unspecified; fixed order keeps sums reproducible
	std::vector<MapObservation> observations;
	observations.reserve(matches.size());
	for (const auto& [i, j] : matches) {
		if (i >= frame.features.size() || j >= mapPoints.size()) continue;
		const Candidate& c = frame.features[i].candidate;
		const double scale = std::pow(DEFAULT_SCALE_FACTOR, c.level);
		const cv::Point2d pixel(c.coords.first * scale, c.coords.second * scale);  // unrounded, unlike the depth lookup
		observations.push_back({mapPoints[j], pixel, 1.0 / (scale * scale)});
	}
	return observations;
}

// pc = R P + t
static cv::Vec3d toCamera(const cv::Point3d& pointWorld, const cv::Matx33d& R, const cv::Vec3d& t) {
	return R * cv::Vec3d(pointWorld) + t;
}

// r_i = project(T_cw P_i) - uv_i; NaN if the point is behind the camera
std::vector<cv::Point2d> computeReprojectionResiduals(std::span<const MapObservation> observations,
	const cv::Affine3d& T_cw, const cv::Matx33d& K) {
	ZoneScopedN("computeReprojectionResiduals");
	constexpr double nan = std::numeric_limits<double>::quiet_NaN();
	const cv::Matx33d R = T_cw.rotation();
	const cv::Vec3d t = T_cw.translation();
	std::vector<cv::Point2d> residuals;
	residuals.reserve(observations.size());
	for (const auto& o : observations) {
		const cv::Vec3d pc = toCamera(o.pointWorld, R, t);
		const auto uv = project({pc[0], pc[1], pc[2]}, K);
		residuals.push_back(uv ? *uv - o.pixel : cv::Point2d(nan, nan));
	}
	return residuals;
}

// J_i = d project/d pc * [I | -[pc]x], pc = T_cw P_i
std::vector<Jacobian26> computePoseJacobians(std::span<const MapObservation> observations,
	const cv::Affine3d& T_cw, const cv::Matx33d& K) {
	ZoneScopedN("computePoseJacobians");
	const double fx = K(0, 0), s = K(0, 1), fy = K(1, 1);
	const cv::Matx33d R = T_cw.rotation();
	const cv::Vec3d t = T_cw.translation();
	std::vector<Jacobian26> jacobians;
	jacobians.reserve(observations.size());
	for (const auto& o : observations) {
		const cv::Vec3d pc = toCamera(o.pointWorld, R, t);
		const double x = pc[0], y = pc[1], iz = 1.0 / pc[2];
		const cv::Matx23d dpi(fx * iz, s * iz, -(fx * x + s * y) * iz * iz,
		                      0,       fy * iz, -fy * y * iz * iz);
		const cv::Matx33d minusSkew = -skew(pc);
		cv::Matx<double, 3, 6> dpc;  // [I | -[pc]x]
		for (int r = 0; r < 3; ++r) {
			dpc(r, r) = 1.0;
			for (int c = 0; c < 3; ++c) dpc(r, 3 + c) = minusSkew(r, c);
		}
		jacobians.push_back(dpi * dpc);
	}
	return jacobians;
}

// Huber cost of e: e^2 / 2 if e <= delta, else delta (e - delta / 2)
static double huberCost(double e) {
	return e <= HUBER_DELTA ? 0.5 * e * e : HUBER_DELTA * (e - 0.5 * HUBER_DELTA);
}

// H = sum w info J^T J, b = -sum w info J^T r; e = sqrt(info) |r|, w = min(1, HUBER_DELTA / e); skips NaN r
PoseSystem accumulatePoseSystem(std::span<const cv::Point2d> residuals,
	std::span<const Jacobian26> jacobians, std::span<const MapObservation> observations) {
	ZoneScopedN("accumulatePoseSystem");
	PoseSystem system{cv::Matx66d::zeros(), cv::Vec6d::zeros()};
	for (size_t i = 0; i < residuals.size(); ++i) {
		const cv::Vec2d r(residuals[i].x, residuals[i].y);
		if (std::isnan(r[0])) continue;
		const double info = observations[i].information;
		const double e = std::sqrt(info) * cv::norm(r);
		const double wInfo = (e <= HUBER_DELTA ? 1.0 : HUBER_DELTA / e) * info;
		const Jacobian26& J = jacobians[i];
		system.H += wInfo * (J.t() * J);
		system.b -= wInfo * (J.t() * r);
		system.cost += huberCost(e);
		++system.numValid;
	}
	return system;
}

// ---------------------------------------------------------------- pose system, scalar and std::simd

ObservationsSoA toSoA(std::span<const MapObservation> observations) {
	ObservationsSoA soa;
	for (const auto& o : observations) {
		soa.X.push_back(o.pointWorld.x); soa.Y.push_back(o.pointWorld.y); soa.Z.push_back(o.pointWorld.z);
		soa.u.push_back(o.pixel.x); soa.v.push_back(o.pixel.y); soa.info.push_back(o.information);
	}
	return soa;
}

constexpr double MIN_PROJECT_DEPTH = 1e-9;  // project()'s limit: closer points have a NaN residual

// H(r, c) = H(c, r) for c < r: the kernels sum only the upper triangle
static void mirrorUpperTriangle(cv::Matx66d& H) {
	for (int r = 1; r < 6; ++r)
		for (int c = 0; c < r; ++c) H(r, c) = H(c, r);
}

// adds observations [begin, end) to s: J_u = (a0, a1, a2, a2 y - a1 z, a0 z - a2 x, a1 x - a0 y),
// J_v = (0, c1, c2, c2 y - c1 z, -c2 x, c1 x): rows of d project/d pc * [I | -[pc]x]
static void accumulateObservations(const ObservationsSoA& o, const cv::Matx33d& R, const cv::Vec3d& t,
	const cv::Matx33d& K, size_t begin, size_t end, PoseSystem& s) {
	const double fx = K(0,0), sk = K(0,1), cx = K(0,2), fy = K(1,1), cy = K(1,2);
#pragma GCC novector  // serial baseline: if GCC vectorized it, serial vs SIMD would measure nothing
	for (size_t i = begin; i < end; ++i) {
		const double x = R(0,0) * o.X[i] + R(0,1) * o.Y[i] + R(0,2) * o.Z[i] + t[0];
		const double y = R(1,0) * o.X[i] + R(1,1) * o.Y[i] + R(1,2) * o.Z[i] + t[1];
		const double z = R(2,0) * o.X[i] + R(2,1) * o.Y[i] + R(2,2) * o.Z[i] + t[2];
		if (z <= MIN_PROJECT_DEPTH) continue;
		const double iz = 1.0 / z;
		const double ru = fx * x * iz + sk * y * iz + cx - o.u[i];
		const double rv = fy * y * iz + cy - o.v[i];
		const double e = std::sqrt(o.info[i]) * std::sqrt(ru * ru + rv * rv);
		const double w = (e <= HUBER_DELTA ? 1.0 : HUBER_DELTA / e) * o.info[i];
		const double a0 = fx * iz, a1 = sk * iz, a2 = -(fx * x + sk * y) * iz * iz;
		const double c1 = fy * iz, c2 = -fy * y * iz * iz;
		const double Ju[6]{a0, a1, a2, a2 * y - a1 * z, a0 * z - a2 * x, a1 * x - a0 * y};
		const double Jv[6]{0.0, c1, c2, c2 * y - c1 * z, -c2 * x, c1 * x};
		for (int r = 0; r < 6; ++r) {
			for (int c = r; c < 6; ++c) s.H(r, c) += w * (Ju[r] * Ju[c] + Jv[r] * Jv[c]);
			s.b[r] -= w * (Ju[r] * ru + Jv[r] * rv);
		}
		s.cost += huberCost(e);
		++s.numValid;
	}
}

PoseSystem accumulatePoseSystemScalar(const ObservationsSoA& observations, const cv::Affine3d& T_cw, const cv::Matx33d& K) {
	ZoneScopedN("accumulatePoseSystemScalar");
	PoseSystem s{cv::Matx66d::zeros(), cv::Vec6d::zeros()};
	accumulateObservations(observations, T_cw.rotation(), T_cw.translation(), K, 0, observations.X.size(), s);
	mirrorUpperTriangle(s.H);
	return s;
}

// GCC 16's <simd> has no math functions: one sqrt per lane (sqrtpd with -fno-math-errno)
static Vd sqrt(const Vd& x) {
	return Vd([&](auto k) { return std::sqrt(x[k]); });
}

// the same per-point formulas as accumulateObservations; lanes behind the camera get weight 0
PoseSystem accumulatePoseSystemSimd(const ObservationsSoA& o, const cv::Affine3d& T_cw, const cv::Matx33d& K) {
	ZoneScopedN("accumulatePoseSystemSimd");
	const cv::Matx33d R = T_cw.rotation();
	const cv::Vec3d t = T_cw.translation();
	const double fx = K(0,0), sk = K(0,1), cx = K(0,2), fy = K(1,1), cy = K(1,2);
	const std::span X(o.X), Y(o.Y), Z(o.Z), U(o.u), V(o.v), I(o.info);
	std::array<Vd, 21> h{};  // lane sums of H's upper triangle, row by row
	std::array<Vd, 6> g{};   // lane sums of b
	Vd cost{}, valid{};
	size_t i = 0;
	for (; i + W <= X.size(); i += W) {
		const Vd Xi = simd::unchecked_load<Vd>(X.subspan(i, W));
		const Vd Yi = simd::unchecked_load<Vd>(Y.subspan(i, W));
		const Vd Zi = simd::unchecked_load<Vd>(Z.subspan(i, W));
		const Vd info = simd::unchecked_load<Vd>(I.subspan(i, W));
		const Vd x = R(0,0) * Xi + R(0,1) * Yi + R(0,2) * Zi + t[0];
		const Vd y = R(1,0) * Xi + R(1,1) * Yi + R(1,2) * Zi + t[1];
		const Vd z = R(2,0) * Xi + R(2,1) * Yi + R(2,2) * Zi + t[2];
		const auto front = z > MIN_PROJECT_DEPTH;
		const Vd iz = 1.0 / simd::select(front, z, Vd(1.0));  // lanes behind stay finite; their weight is 0
		const Vd ru = fx * x * iz + sk * y * iz + cx - simd::unchecked_load<Vd>(U.subspan(i, W));
		const Vd rv = fy * y * iz + cy - simd::unchecked_load<Vd>(V.subspan(i, W));
		const Vd e = sqrt(info) * sqrt(ru * ru + rv * rv);
		const auto inner = e <= HUBER_DELTA;
		const Vd w = simd::select(front, simd::select(inner, Vd(1.0), HUBER_DELTA / e) * info, Vd(0.0));
		const Vd a0 = fx * iz, a1 = sk * iz, a2 = -(fx * x + sk * y) * iz * iz;
		const Vd c1 = fy * iz, c2 = -fy * y * iz * iz;
		const std::array<Vd, 6> Ju{a0, a1, a2, a2 * y - a1 * z, a0 * z - a2 * x, a1 * x - a0 * y};
		const std::array<Vd, 6> Jv{Vd(0.0), c1, c2, c2 * y - c1 * z, -c2 * x, c1 * x};
		for (size_t r = 0, k = 0; r < 6; ++r) {
			for (size_t c = r; c < 6; ++c, ++k) h[k] += w * (Ju[r] * Ju[c] + Jv[r] * Jv[c]);
			g[r] -= w * (Ju[r] * ru + Jv[r] * rv);
		}
		const Vd huber = simd::select(inner, 0.5 * e * e, HUBER_DELTA * (e - 0.5 * HUBER_DELTA));
		cost += simd::select(front, huber, Vd(0.0));
		valid += simd::select(front, Vd(1.0), Vd(0.0));
	}
	PoseSystem s{cv::Matx66d::zeros(), cv::Vec6d::zeros(), simd::reduce(cost), static_cast<size_t>(simd::reduce(valid))};
	for (int r = 0, k = 0; r < 6; ++r) {
		for (int c = r; c < 6; ++c, ++k) s.H(r, c) = simd::reduce(h[k]);
		s.b[r] = simd::reduce(g[r]);
	}
	accumulateObservations(o, R, t, K, i, X.size(), s);  // tail: last n % W observations
	mirrorUpperTriangle(s.H);
	return s;
}

// (H + lambda diag H) delta = b by LDL^T; nullopt if a pivot is ~0
std::optional<cv::Vec6d> solvePoseIncrement(const cv::Matx66d& H, const cv::Vec6d& b, double lambda) {
	ZoneScopedN("solvePoseIncrement");
	cv::Matx66d A = H;
	double maxDiag = 0.0;
	for (int i = 0; i < 6; ++i) {
		A(i, i) += lambda * H(i, i);
		maxDiag = std::max(maxDiag, std::abs(A(i, i)));
	}

	cv::Matx66d L = cv::Matx66d::eye();
	cv::Vec6d D;
	for (int j = 0; j < 6; ++j) {  // D_j = A_jj - sum L_jk^2 D_k,  L_ij = (A_ij - sum L_ik L_jk D_k) / D_j
		D[j] = A(j, j);
		for (int k = 0; k < j; ++k) D[j] -= L(j, k) * L(j, k) * D[k];
		if (D[j] <= 1e-12 * maxDiag) return std::nullopt;  // also rejects non-positive-definite H
		for (int i = j + 1; i < 6; ++i) {
			L(i, j) = A(i, j);
			for (int k = 0; k < j; ++k) L(i, j) -= L(i, k) * L(j, k) * D[k];
			L(i, j) /= D[j];
		}
	}

	cv::Vec6d x = b;
	for (int i = 0; i < 6; ++i)       // L y = b
		for (int k = 0; k < i; ++k) x[i] -= L(i, k) * x[k];
	for (int i = 0; i < 6; ++i) x[i] /= D[i];
	for (int i = 5; i >= 0; --i)      // L^T x = D^-1 y
		for (int k = i + 1; k < 6; ++k) x[i] -= L(k, i) * x[k];
	return x;
}

// rms = sqrt(mean |r|^2) over valid r;  inliers: sqrt(info) |r| <= HUBER_DELTA
static std::pair<double, size_t> rmsAndInliers(std::span<const MapObservation> observations,
	const cv::Affine3d& T_cw, const cv::Matx33d& K) {
	const auto residuals = computeReprojectionResiduals(observations, T_cw, K);
	double sum = 0.0;
	size_t valid = 0, inliers = 0;
	for (size_t i = 0; i < residuals.size(); ++i) {
		const double r2 = residuals[i].dot(residuals[i]);
		if (std::isnan(r2)) continue;
		sum += r2;
		++valid;
		inliers += observations[i].information * r2 <= HUBER_DELTA * HUBER_DELTA;
	}
	return {valid ? std::sqrt(sum / valid) : 0.0, inliers};
}

// repeat: H b, solve, T <- exp(delta) T; on cost increase reject and raise lambda
std::optional<RefineResult> refinePose(std::span<const MapObservation> observations,
	const cv::Affine3d& initialT_cw, const cv::Matx33d& K, slam::ExecutionMode mode, int maxIterations) {
	ZoneScopedN("refinePose");
	cv::Affine3d T = initialT_cw;
	const ObservationsSoA soa = toSoA(observations);
	const auto systemAt = mode == slam::ExecutionMode::Serial ? accumulatePoseSystemScalar : accumulatePoseSystemSimd;
	PoseSystem system = systemAt(soa, T, K);
	if (system.numValid < 3) return std::nullopt;  // 6 dof need at least 3 points

	double lambda = 1e-4;
	for (int it = 0; it < maxIterations; ++it) {
		const auto delta = solvePoseIncrement(system.H, system.b, lambda);
		if (!delta) {
			if (it == 0) return std::nullopt;  // degenerate from the start; later, keep the progress
			lambda *= 10.0;
			continue;
		}
		const cv::Affine3d candidate = composePose(expSE3(*delta), T);
		const PoseSystem next = systemAt(soa, candidate, K);
		if (next.numValid == system.numValid && next.cost < system.cost) {  // losing points must not count as lower cost
			T = candidate;
			system = next;
			lambda /= 10.0;
		} else {
			lambda *= 10.0;
		}
		if (cv::norm(*delta) < 1e-10) break;
	}

	const auto [initialRms, ignored] = rmsAndInliers(observations, initialT_cw, K);
	const auto [finalRms, numInliers] = rmsAndInliers(observations, T, K);
	return RefineResult{T, initialRms, finalRms, numInliers};
}

// ---------------------------------------------------------------- tracking

// inlier pairs -> (idxA -> idxB)
static orb_matches_t inlierMatches(std::span<const PointPair3D> pairs, const InlierMask& mask) {
	orb_matches_t matches;
	for (size_t i = 0; i < pairs.size(); ++i)
		if (mask[i]) matches.emplace(pairs[i].idxA, pairs[i].idxB);
	return matches;
}

// RANSAC T_cr -> T_cw = T_cr T_rw -> refinePose on map observations -> OK / LOST
TrackResult trackFrame(const Frame& frame, const Frame& reference, const cv::Affine3d& referenceT_rw,
	const orb_matches_t& matches, std::span<const cv::Point3d> mapPoints,
	const orb_matches_t& mapMatches, const cv::Matx33d& K, slam::ExecutionMode mode) {
	ZoneScopedN("trackFrame");
	const auto pairs = build3DCorrespondences(reference, frame, matches, K);
	const auto ransac = estimatePoseRansac(pairs, mode);
	if (!ransac) return {};

	TrackResult result{TrackingStatus::OK, composePose(ransac->T_ba, referenceT_rw), inlierMatches(pairs, ransac->inliers)};
	const auto refined = refinePose(buildMapObservations(frame, mapPoints, mapMatches), result.T_cw, K, mode);
	if (refined && refined->numInliers >= MIN_INLIERS)  // otherwise the RANSAC pose stands: map matches may be bad
		result.T_cw = refined->T_cw;
	return result;
}

// T_ba = candidate -> current, nullopt if rejected
std::optional<RansacResult> verifyLoopGeometry(const Frame& current, const Frame& candidate,
	const orb_matches_t& matches, const cv::Matx33d& K, slam::ExecutionMode mode) {
	ZoneScopedN("verifyLoopGeometry");
	return estimatePoseRansac(build3DCorrespondences(candidate, current, matches, K), mode);
}

// Candidate with the most verified inliers: T_cw = T_ck T_kw; LOST if none passes
TrackResult relocalizeFrame(const Frame& frame,
	std::span<const RelocalizationCandidate> candidates, const cv::Matx33d& K, slam::ExecutionMode mode) {
	ZoneScopedN("relocalizeFrame");
	TrackResult best;
	size_t bestInliers = 0;
	for (const auto& c : candidates) {
		const auto pairs = build3DCorrespondences(c.keyframe, frame, c.matches, K);
		const auto ransac = estimatePoseRansac(pairs, mode);
		if (!ransac || ransac->numInliers <= bestInliers) continue;
		bestInliers = ransac->numInliers;
		best = {TrackingStatus::OK, composePose(ransac->T_ba, c.T_cw), inlierMatches(pairs, ransac->inliers)};
	}
	return best;
}
