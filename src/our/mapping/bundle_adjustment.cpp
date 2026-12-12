// This is a personal academic project. Dear PVS-Studio, please check it.
// PVS-Studio Static Code Analyzer for C, C++, C#, and Java: http://www.viva64.com

#include "bundle_adjustment.hpp"
#include "execution.hpp"

#include <algorithm>
#include <cmath>
#include <map>
#include <set>
#include <span>
#include <utility>

namespace slam {

namespace {

constexpr double kInitialLambdaScale = 1e-5; // g2o LM tau
constexpr int kMaxLambdaTries = 10;
constexpr int kPointIterations = 10;

double chi2Threshold(const BAProblem &p, const BAObservation &obs) {
    return obs.hasDepth ? p.chi2Stereo : p.chi2Mono;
}

// Huber kernel applied to the squared error, as g2o::RobustKernelHuber with delta^2 = threshold.
double robustCost(double chi2, double delta2, bool robust) {
    if (!robust || chi2 <= delta2) return chi2;
    return 2.0 * std::sqrt(chi2 * delta2) - delta2;
}

double robustWeight(double chi2, double delta2, bool robust) {
    if (!robust || chi2 <= delta2) return 1.0;
    return std::sqrt(delta2 / chi2);
}

struct NormalEquations {
    std::vector<Mat6> A; // pose-pose blocks (diagonal only)
    std::vector<Vec6> gp;
    std::vector<Mat3> C; // point-point blocks
    std::vector<Vec3> gx;
    std::vector<Mat63> B; // pose-point block per observation of a free pose
};

// Observation indices grouped by owner (a point or a pose) in one flat array, so building the
// groups costs no allocation per owner.
struct observation_groups_t {
    std::vector<std::size_t> offsets; // group g is indices[offsets[g], offsets[g + 1])
    std::vector<std::size_t> indices;

    [[nodiscard]] std::span<const std::size_t> group(std::size_t g) const {
        return std::span<const std::size_t>(indices).subspan(offsets[g], offsets[g + 1] - offsets[g]);
    }
};

// Entries are (group, observation) in the order each group should keep (counting sort).
observation_groups_t groupObservations(std::size_t groupCount,
                                       const std::vector<std::pair<std::size_t, std::size_t>> &entries) {
    observation_groups_t groups;
    groups.offsets.assign(groupCount + 1, 0);
    for (const auto &[group, k] : entries)
        ++groups.offsets[group + 1];
    for (std::size_t g = 0; g < groupCount; ++g)
        groups.offsets[g + 1] += groups.offsets[g];
    groups.indices.resize(entries.size());
    std::vector<std::size_t> next(groups.offsets.begin(), groups.offsets.end() - 1);
    for (const auto &[group, k] : entries)
        groups.indices[next[group]++] = k;
    return groups;
}

// Which active observations belong to which point and pose. It changes only when observations
// are deactivated, so optimizeBAProblem builds it once per call, not once per iteration.
struct observation_layout_t {
    observation_groups_t byPoint;        // ascending observation index
    observation_groups_t byPose;         // free poses only, ascending observation index
    observation_groups_t byPoseAndPoint; // free poses only, ascending point, then observation
};

observation_layout_t makeObservationLayout(const BAProblem &problem) {
    std::vector<std::pair<std::size_t, std::size_t>> pointEntries, poseEntries, posePointEntries;
    pointEntries.reserve(problem.observations.size());
    poseEntries.reserve(problem.observations.size());
    for (std::size_t k = 0; k < problem.observations.size(); ++k) {
        const BAObservation &obs = problem.observations[k];
        if (!obs.active) continue;
        pointEntries.emplace_back(obs.pointIndex, k);
        if (!problem.fixedPose[obs.poseIndex]) poseEntries.emplace_back(obs.poseIndex, k);
    }
    observation_layout_t layout;
    layout.byPoint = groupObservations(problem.points.size(), pointEntries);
    layout.byPose = groupObservations(problem.poses.size(), poseEntries);
    posePointEntries.reserve(poseEntries.size());
    for (std::size_t j = 0; j < problem.points.size(); ++j)
        for (std::size_t k : layout.byPoint.group(j))
            if (!problem.fixedPose[problem.observations[k].poseIndex])
                posePointEntries.emplace_back(problem.observations[k].poseIndex, k);
    layout.byPoseAndPoint = groupObservations(problem.poses.size(), posePointEntries);
    return layout;
}

// Items per parallel chunk (execution_context::parallel_for). Every item writes only its own
// outputs and every sum keeps the serial order, so the grains change speed, never results. They
// are sized so that a chunk costs more than handing it to a pool thread (measured on fr1/desk2).
constexpr std::size_t jacobian_grain = 256;  // observations with Jacobians (even: SIMD pairs)
constexpr std::size_t residual_grain = 1024; // observations without Jacobians (even: SIMD pairs)
constexpr std::size_t point_grain = 128;
constexpr std::size_t pose_grain = 1;
constexpr std::size_t landmark_grain = 16;

double evaluateCost(const BAProblem &problem, bool robust, const execution_context &context) {
    std::vector<ObservationResidual> residuals;
    computeObservationResiduals(problem, residuals, false, context);
    double cost = 0.0;
    for (std::size_t k = 0; k < residuals.size(); ++k) {
        const BAObservation &obs = problem.observations[k];
        if (obs.active) cost += robustCost(residuals[k].chi2, chi2Threshold(problem, obs), robust);
    }
    return cost;
}

double observationWeight(const BAProblem &problem, const BAObservation &obs, const ObservationResidual &r,
                         bool robust) {
    return obs.information * robustWeight(r.chi2, chi2Threshold(problem, obs), robust);
}

// Each pose sums its own blocks (A, gp, and B per observation) and each point its own (C, gx),
// both in ascending observation order: the order of one serial pass over the observations. So
// the sums are the same in every mode and for any thread count, with no per-thread buffers.
void buildNormalEquations(const BAProblem &problem, const observation_layout_t &layout,
                          const std::vector<ObservationResidual> &residuals, bool robust, NormalEquations &ne,
                          const execution_context &context) {
    const ExecutionMode mode = context.mode();
    ne.A.assign(problem.poses.size(), Mat6{});
    ne.gp.assign(problem.poses.size(), Vec6{});
    ne.C.assign(problem.points.size(), Mat3{});
    ne.gx.assign(problem.points.size(), Vec3{});
    ne.B.resize(problem.observations.size()); // every entry that is read is written below

    context.parallel_for(problem.poses.size(), pose_grain,
                         [&problem, &layout, &residuals, &ne, robust, mode](std::size_t begin, std::size_t end) {
                             for (std::size_t i = begin; i < end; ++i) {
                                 for (std::size_t k : layout.byPose.group(i)) {
                                     const ObservationResidual &r = residuals[k];
                                     const double w = observationWeight(problem, problem.observations[k], r, robust);
                                     const auto JpT = r.jacobianPose.transpose();
                                     ne.A[i] += w * detail::multiply(JpT, r.jacobianPose, mode);
                                     ne.gp[i] += w * (JpT * r.error);
                                     ne.B[k] = w * detail::multiply(JpT, r.jacobianPoint, mode);
                                 }
                             }
                         });
    context.parallel_for(problem.points.size(), point_grain,
                         [&problem, &layout, &residuals, &ne, robust, mode](std::size_t begin, std::size_t end) {
                             for (std::size_t j = begin; j < end; ++j) {
                                 for (std::size_t k : layout.byPoint.group(j)) {
                                     const ObservationResidual &r = residuals[k];
                                     const double w = observationWeight(problem, problem.observations[k], r, robust);
                                     const auto JxT = r.jacobianPoint.transpose();
                                     ne.C[j] += w * detail::multiply(JxT, r.jacobianPoint, mode);
                                     ne.gx[j] += w * (JxT * r.error);
                                 }
                             }
                         });
}

// Solves the damped system with the points eliminated (Schur complement):
// (A - B C^-1 B^T) dp = -gp + B C^-1 gx,  dx = C^-1 (-gx - B^T dp).
// Each free pose owns its block row of S and adds its terms in point order, the order of the
// serial loop over points, so the reduced system is the same in every mode. solveCholesky reads
// only the lower triangle, so a row forms only the blocks left of the diagonal and the diagonal.
bool solveSchur(const BAProblem &problem, const observation_layout_t &layout, const NormalEquations &ne,
                double lambda, std::vector<Vec6> &dp, std::vector<Vec3> &dx, const execution_context &context) {
    const ExecutionMode mode = context.mode();
    std::vector<int> freeIndex(problem.poses.size(), -1);
    std::size_t nFree = 0;
    for (std::size_t i = 0; i < problem.poses.size(); ++i)
        if (!problem.fixedPose[i]) freeIndex[i] = static_cast<int>(nFree++);

    const Mat3 damp3 = lambda * Mat3::identity();
    const Mat6 damp6 = lambda * Mat6::identity();
    DenseMatrix S(6 * nFree, 6 * nFree);
    std::vector<double> rhs(6 * nFree, 0.0);
    for (std::size_t i = 0; i < problem.poses.size(); ++i) {
        if (freeIndex[i] < 0) continue;
        const std::size_t o = 6 * static_cast<std::size_t>(freeIndex[i]);
        S.addBlock(o, o, ne.A[i] + damp6);
        for (std::size_t r = 0; r < 6; ++r)
            rhs[o + r] = -ne.gp[i][r];
    }

    std::vector<Mat3> Cinv(problem.points.size());
    std::vector<unsigned char> invertible(problem.points.size(), 1U);
    context.parallel_for(problem.points.size(), point_grain,
                         [&ne, &Cinv, &invertible, &damp3](std::size_t begin, std::size_t end) {
                             for (std::size_t j = begin; j < end; ++j)
                                 invertible[j] = invert3(ne.C[j] + damp3, Cinv[j]) ? 1U : 0U;
                         });
    if (std::find(invertible.begin(), invertible.end(), 0U) != invertible.end()) return false;

    // Rows are taken last pose first: later free poses own more blocks, so the long rows start
    // early and the threads finish together. The order of rows does not change any sum.
    const std::size_t poseCount = problem.poses.size();
    context.parallel_for(
        poseCount, pose_grain,
        [&problem, &layout, &ne, &freeIndex, &Cinv, &S, &rhs, poseCount, mode](std::size_t begin, std::size_t end) {
            for (std::size_t r = begin; r < end; ++r) {
                const std::size_t i = poseCount - 1 - r;
                if (freeIndex[i] < 0) continue;
                const std::size_t oa = 6 * static_cast<std::size_t>(freeIndex[i]);
                for (std::size_t a : layout.byPoseAndPoint.group(i)) {
                    const std::size_t j = problem.observations[a].pointIndex;
                    const Mat63 BCinv = detail::multiply(ne.B[a], Cinv[j], mode);
                    const Vec6 r = BCinv * ne.gx[j];
                    for (std::size_t q = 0; q < 6; ++q)
                        rhs[oa + q] += r[q];
                    for (std::size_t b : layout.byPoint.group(j)) {
                        const int freeB = freeIndex[problem.observations[b].poseIndex];
                        if (freeB < 0 || freeB > freeIndex[i]) continue;
                        S.addBlock(oa, 6 * static_cast<std::size_t>(freeB),
                                   -detail::multiply(BCinv, ne.B[b].transpose(), mode));
                    }
                }
            }
        });

    std::vector<double> x;
    if (nFree > 0 && !solveCholesky(S, rhs, x, context)) return false;
    dp.assign(problem.poses.size(), Vec6{});
    for (std::size_t i = 0; i < problem.poses.size(); ++i) {
        if (freeIndex[i] < 0) continue;
        const std::size_t o = 6 * static_cast<std::size_t>(freeIndex[i]);
        for (std::size_t q = 0; q < 6; ++q)
            dp[i][q] = x[o + q];
    }
    dx.assign(problem.points.size(), Vec3{});
    context.parallel_for(problem.points.size(), point_grain,
                         [&problem, &layout, &ne, &freeIndex, &Cinv, &dp, &dx](std::size_t begin, std::size_t end) {
                             for (std::size_t j = begin; j < end; ++j) {
                                 Vec3 r = -ne.gx[j];
                                 for (std::size_t k : layout.byPoint.group(j)) {
                                     const std::size_t pi = problem.observations[k].poseIndex;
                                     if (freeIndex[pi] >= 0) r -= ne.B[k].transpose() * dp[pi];
                                 }
                                 dx[j] = Cinv[j] * r;
                             }
                         });
    return true;
}

} // namespace

ObservationResidual evaluateObservation(const Pose &T_cw, const Vec3 &point, const BAObservation &obs,
                                        const CameraIntrinsics &camera, bool withJacobians) {
    ObservationResidual r;
    const Vec3 Xc = transformPoint(T_cw, point);
    r.inFront = Xc[2] > 0.0;
    const double z = std::abs(Xc[2]) < 1e-9 ? 1e-9 : Xc[2];
    const double invZ = 1.0 / z;
    const double u = camera.fx * Xc[0] * invZ + camera.cx;
    const double v = camera.fy * Xc[1] * invZ + camera.cy;
    r.error[0] = obs.measured[0] - u;
    r.error[1] = obs.measured[1] - v;
    r.error[2] = obs.hasDepth ? obs.measured[2] - (u - camera.bf * invZ) : 0.0;
    r.chi2 = obs.information * squaredNorm(r.error);
    if (!withJacobians) return r;

    // d projection / d Xc.
    Mat3 P{};
    P(0, 0) = camera.fx * invZ;
    P(0, 2) = -camera.fx * Xc[0] * invZ * invZ;
    P(1, 1) = camera.fy * invZ;
    P(1, 2) = -camera.fy * Xc[1] * invZ * invZ;
    if (obs.hasDepth) {
        P(2, 0) = P(0, 0);
        P(2, 2) = P(0, 2) + camera.bf * invZ * invZ;
    }
    // d Xc / d [omega, upsilon] for T <- exp(delta) * T.
    Mat36 dXc{};
    setBlock(dXc, 0, 0, -skew(Xc));
    setBlock(dXc, 0, 3, Mat3::identity());
    r.jacobianPose = -(P * dXc);
    r.jacobianPoint = -(P * T_cw.R);
    return r;
}

namespace {

void evaluateObservationPair(const Pose &poseA, const Pose &poseB, const Vec3 &pointA, const Vec3 &pointB,
                             const BAObservation &obsA, const BAObservation &obsB,
                             const CameraIntrinsics &camera, bool withJacobians, ObservationResidual &outA,
                             ObservationResidual &outB) {
    using detail::Double2;
    auto xyz = detail::transformPair(poseA, poseB, pointA, pointB);
    double depths[2];
    xyz[2].store(depths);
    outA = {};
    outB = {};
    outA.inFront = depths[0] > 0.0;
    outB.inFront = depths[1] > 0.0;
    for (double &z : depths)
        if (std::abs(z) < 1e-9) z = 1e-9;
    const Double2 iz = Double2(1.0) / Double2(depths[0], depths[1]);
    const Double2 u = Double2(camera.fx) * xyz[0] * iz + Double2(camera.cx);
    const Double2 v = Double2(camera.fy) * xyz[1] * iz + Double2(camera.cy);
    auto scatter = [](Double2 v2, double &a, double &b) {
        double lanes[2];
        v2.store(lanes);
        a = lanes[0];
        b = lanes[1];
    };
    scatter(Double2(obsA.measured[0], obsB.measured[0]) - u, outA.error[0], outB.error[0]);
    scatter(Double2(obsA.measured[1], obsB.measured[1]) - v, outA.error[1], outB.error[1]);
    scatter(Double2(obsA.measured[2], obsB.measured[2]) - (u - Double2(camera.bf) * iz), outA.error[2],
            outB.error[2]);
    if (!obsA.hasDepth) outA.error[2] = 0.0;
    if (!obsB.hasDepth) outB.error[2] = 0.0;
    outA.chi2 = obsA.information * squaredNorm(outA.error);
    outB.chi2 = obsB.information * squaredNorm(outB.error);
    if (!withJacobians) return;
    std::array<std::array<Double2, 3>, 3> P{};
    P[0][0] = Double2(camera.fx) * iz;
    P[0][2] = -Double2(camera.fx) * xyz[0] * iz * iz;
    P[1][1] = Double2(camera.fy) * iz;
    P[1][2] = -Double2(camera.fy) * xyz[1] * iz * iz;
    const Double2 depthMask(obsA.hasDepth ? 1.0 : 0.0, obsB.hasDepth ? 1.0 : 0.0);
    P[2][0] = P[0][0] * depthMask;
    P[2][2] = (P[0][2] + Double2(camera.bf) * iz * iz) * depthMask;
    std::array<std::array<Double2, 6>, 3> dX{};
    dX[0][1] = xyz[2];
    dX[0][2] = -xyz[1];
    dX[0][3] = Double2(1.0);
    dX[1][0] = -xyz[2];
    dX[1][2] = xyz[0];
    dX[1][4] = Double2(1.0);
    dX[2][0] = xyz[1];
    dX[2][1] = -xyz[0];
    dX[2][5] = Double2(1.0);
    for (std::size_t r = 0; r < 3; ++r) {
        for (std::size_t c = 0; c < 6; ++c) {
            Double2 j(0.0);
            for (std::size_t k = 0; k < 3; ++k)
                j = j + P[r][k] * dX[k][c];
            scatter(-j, outA.jacobianPose(r, c), outB.jacobianPose(r, c));
        }
        for (std::size_t c = 0; c < 3; ++c) {
            Double2 j(0.0);
            for (std::size_t k = 0; k < 3; ++k)
                j = j + P[r][k] * Double2(poseA.R(k, c), poseB.R(k, c));
            scatter(-j, outA.jacobianPoint(r, c), outB.jacobianPoint(r, c));
        }
    }
}

} // namespace

void computeObservationResiduals(const BAProblem &problem, std::vector<ObservationResidual> &out,
                                 bool withJacobians, const execution_context &context) {
    out.resize(problem.observations.size());
    const ExecutionMode mode = context.mode();
    // Both grains are even, so SerialSimd pairs never straddle two chunks.
    context.parallel_for(out.size(), withJacobians ? jacobian_grain : residual_grain,
                         [&problem, &out, withJacobians, mode](std::size_t begin, std::size_t end) {
        std::size_t k = begin;
        if (mode == ExecutionMode::SerialSimd) {
            for (; k + 1 < end; k += 2) {
                const auto &a = problem.observations[k];
                const auto &b = problem.observations[k + 1];
                evaluateObservationPair(problem.poses[a.poseIndex], problem.poses[b.poseIndex],
                                        problem.points[a.pointIndex], problem.points[b.pointIndex], a, b,
                                        problem.camera, withJacobians, out[k], out[k + 1]);
            }
        }
        for (; k < end; ++k) {
            const BAObservation &obs = problem.observations[k];
            out[k] = evaluateObservation(problem.poses[obs.poseIndex], problem.points[obs.pointIndex], obs,
                                         problem.camera, withJacobians);
        }
    });
}

double optimizeBAProblem(BAProblem &problem, int iterations, bool robust, const execution_context &context) {
    double lambda = -1.0;
    double nu = 2.0;
    std::vector<ObservationResidual> residuals;
    NormalEquations ne;
    const observation_layout_t layout = makeObservationLayout(problem); // active flags are fixed here
    double cost = evaluateCost(problem, robust, context);

    for (int it = 0; it < iterations; ++it) {
        computeObservationResiduals(problem, residuals, true, context);
        buildNormalEquations(problem, layout, residuals, robust, ne, context);
        if (lambda < 0.0) {
            double maxDiag = 0.0;
            for (const Mat6 &a : ne.A)
                for (std::size_t q = 0; q < 6; ++q)
                    maxDiag = std::max(maxDiag, a(q, q));
            for (const Mat3 &c : ne.C)
                for (std::size_t q = 0; q < 3; ++q)
                    maxDiag = std::max(maxDiag, c(q, q));
            lambda = kInitialLambdaScale * std::max(maxDiag, 1e-12);
        }

        bool accepted = false;
        double maxStep = 0.0;
        for (int attempt = 0; attempt < kMaxLambdaTries && !accepted; ++attempt) {
            std::vector<Vec6> dp;
            std::vector<Vec3> dx;
            if (!solveSchur(problem, layout, ne, lambda, dp, dx, context)) {
                lambda *= nu;
                nu *= 2.0;
                continue;
            }
            // The step is tried in place: only poses and points change, so only they are kept
            // for a rejected step (copying the whole problem would also copy the observations).
            std::vector<Pose> previousPoses = problem.poses;
            std::vector<Vec3> previousPoints = problem.points;
            double predicted = 0.0;
            maxStep = 0.0;
            for (std::size_t i = 0; i < problem.poses.size(); ++i) {
                if (problem.fixedPose[i]) continue;
                problem.poses[i] = applyLeftIncrement(previousPoses[i], dp[i]);
                predicted += dot(dp[i], lambda * dp[i] - ne.gp[i]);
                for (std::size_t q = 0; q < 6; ++q)
                    maxStep = std::max(maxStep, std::abs(dp[i][q]));
            }
            for (std::size_t j = 0; j < problem.points.size(); ++j) {
                problem.points[j] = previousPoints[j] + dx[j];
                predicted += dot(dx[j], lambda * dx[j] - ne.gx[j]);
                for (std::size_t q = 0; q < 3; ++q)
                    maxStep = std::max(maxStep, std::abs(dx[j][q]));
            }
            const double newCost = evaluateCost(problem, robust, context);
            const double rho = predicted > 0.0 ? (cost - newCost) / predicted : -1.0;
            if (std::isfinite(newCost) && rho > 0.0) {
                cost = newCost;
                const double t = 2.0 * rho - 1.0;
                lambda *= std::max(1.0 / 3.0, 1.0 - t * t * t);
                nu = 2.0;
                accepted = true;
            } else {
                problem.poses = std::move(previousPoses);
                problem.points = std::move(previousPoints);
                lambda *= nu;
                nu *= 2.0;
            }
        }
        if (!accepted || maxStep < 1e-10) break;
    }
    return cost;
}

BAProblem buildLocalBAProblem(const Map &map, int keyframeId) {
    BAProblem problem;
    problem.camera = map.camera;
    problem.chi2Mono = map.config.chi2Mono;
    problem.chi2Stereo = map.config.chi2Stereo;

    std::vector<int> localKeyframes{keyframeId};
    for (int id : covisibleKeyframes(map, keyframeId))
        localKeyframes.push_back(id);
    const std::set<int> localSet(localKeyframes.begin(), localKeyframes.end());

    std::set<int> pointSet;
    for (int kfId : localKeyframes) {
        for (int slot : map.keyframes.at(kfId).landmarkIds) {
            const int id = resolveLandmarkId(map, slot);
            if (id >= 0 && pointSet.insert(id).second) problem.landmarkIds.push_back(id);
        }
    }
    std::vector<int> fixedKeyframes;
    std::set<int> fixedSet;
    for (int id : problem.landmarkIds) {
        for (const auto &[kfId, idx] : map.landmarks.at(id).observations) {
            if (localSet.count(kfId) == 0 && !map.keyframes.at(kfId).bad && fixedSet.insert(kfId).second)
                fixedKeyframes.push_back(kfId);
        }
    }

    std::map<int, std::size_t> poseIndex;
    auto addPose = [&](int kfId, bool fixed) {
        poseIndex[kfId] = problem.poses.size();
        problem.keyframeIds.push_back(kfId);
        problem.poses.push_back(map.keyframes.at(kfId).T_cw);
        problem.fixedPose.push_back(fixed);
    };
    for (int kfId : localKeyframes)
        addPose(kfId, kfId == map.originKeyframeId);
    for (int kfId : fixedKeyframes)
        addPose(kfId, true);

    for (std::size_t j = 0; j < problem.landmarkIds.size(); ++j) {
        const Landmark &lm = map.landmarks.at(problem.landmarkIds[j]);
        problem.points.push_back(lm.position);
        for (const auto &[kfId, idx] : lm.observations) {
            const auto it = poseIndex.find(kfId);
            if (it == poseIndex.end()) continue;
            const Keyframe &kf = map.keyframes.at(kfId);
            const Keypoint &kp = kf.frame.keypoints[static_cast<std::size_t>(idx)];
            const float depth = kf.frame.depths[static_cast<std::size_t>(idx)];
            BAObservation obs;
            obs.poseIndex = it->second;
            obs.pointIndex = j;
            obs.hasDepth = map.config.useDepthInBundleAdjustment && depth > 0.0f;
            obs.measured = makeVec3(kp.u, kp.v, obs.hasDepth ? kp.u - map.camera.bf / depth : 0.0);
            obs.information = map.invLevelSigma2[static_cast<std::size_t>(kp.octave)];
            obs.keyframeId = kfId;
            obs.landmarkId = lm.id;
            problem.observations.push_back(obs);
        }
    }
    return problem;
}

BAResult localBundleAdjustment(Map &map, int keyframeId, const execution_context &context) {
    BAResult result;
    BAProblem problem = buildLocalBAProblem(map, keyframeId);
    for (bool fixed : problem.fixedPose) {
        if (fixed)
            ++result.fixedKeyframes;
        else
            ++result.optimizedKeyframes;
    }
    result.optimizedPoints = static_cast<int>(problem.points.size());
    result.observations = static_cast<int>(problem.observations.size());
    if (problem.observations.empty()) return result;

    result.initialCost = evaluateCost(problem, true, context);
    optimizeBAProblem(problem, map.config.baFirstIterations, true, context);

    // ORB-SLAM 2015 removes first-pass outlier edges permanently, then runs ten more
    // iterations with the Huber kernels still attached.
    std::vector<ObservationResidual> residuals;
    computeObservationResiduals(problem, residuals, false, context);
    for (std::size_t k = 0; k < residuals.size(); ++k) {
        BAObservation &obs = problem.observations[k];
        if (!std::isfinite(residuals[k].chi2) || residuals[k].chi2 > chi2Threshold(problem, obs) ||
            !residuals[k].inFront)
            obs.active = false;
    }
    result.finalCost = optimizeBAProblem(problem, map.config.baSecondIterations, true, context);

    // ...and at the end.
    computeObservationResiduals(problem, residuals, false, context);
    std::vector<std::pair<int, int>> outliers;
    for (std::size_t k = 0; k < residuals.size(); ++k) {
        const BAObservation &obs = problem.observations[k];
        if (!obs.active || !std::isfinite(residuals[k].chi2) ||
            residuals[k].chi2 > chi2Threshold(problem, obs) || !residuals[k].inFront)
            outliers.emplace_back(obs.landmarkId, obs.keyframeId);
    }
    for (const auto &[landmarkId, kfId] : outliers) {
        if (map.landmarks.at(landmarkId).bad) continue;
        eraseObservation(map, landmarkId, kfId);
        ++result.outliersRemoved;
    }

    for (std::size_t i = 0; i < problem.poses.size(); ++i)
        if (!problem.fixedPose[i]) map.keyframes.at(problem.keyframeIds[i]).T_cw = problem.poses[i];
    // Each point writes only its own landmark and reads the keyframe poses set above.
    context.parallel_for(problem.points.size(), point_grain, [&map, &problem](std::size_t begin, std::size_t end) {
        for (std::size_t j = begin; j < end; ++j) {
            const int id = problem.landmarkIds[j];
            if (map.landmarks.at(id).bad) continue;
            map.landmarks.at(id).position = problem.points[j];
            updateNormalAndDepth(map, id);
        }
    });
    return result;
}

LandmarkRefinement refineLandmark(const Map &map, int landmarkId, ExecutionMode mode) {
    LandmarkRefinement result;
    result.landmarkId = landmarkId;
    const Landmark &lm = map.landmarks.at(landmarkId);
    result.position = lm.position;

    std::vector<std::pair<Pose, BAObservation>> observations;
    for (const auto &[kfId, idx] : lm.observations) {
        const Keyframe &kf = map.keyframes.at(kfId);
        const Keypoint &kp = kf.frame.keypoints[static_cast<std::size_t>(idx)];
        const float depth = kf.frame.depths[static_cast<std::size_t>(idx)];
        BAObservation obs;
        obs.hasDepth = map.config.useDepthInBundleAdjustment && depth > 0.0f;
        obs.measured = makeVec3(kp.u, kp.v, obs.hasDepth ? kp.u - map.camera.bf / depth : 0.0);
        obs.information = map.invLevelSigma2[static_cast<std::size_t>(kp.octave)];
        observations.emplace_back(kf.T_cw, obs);
    }
    if (observations.empty()) return result;

    auto evaluate = [&](const Vec3 &X, bool jacobians) {
        std::vector<ObservationResidual> values(observations.size());
        std::size_t i = 0;
        if (mode == ExecutionMode::SerialSimd) {
            for (; i + 1 < observations.size(); i += 2)
                evaluateObservationPair(observations[i].first, observations[i + 1].first, X, X,
                                        observations[i].second, observations[i + 1].second, map.camera,
                                        jacobians, values[i], values[i + 1]);
        }
        for (; i < observations.size(); ++i)
            values[i] =
                evaluateObservation(observations[i].first, X, observations[i].second, map.camera, jacobians);
        return values;
    };
    auto cost = [&](const Vec3 &X) {
        double c = 0.0;
        const auto values = evaluate(X, false);
        for (std::size_t i = 0; i < observations.size(); ++i) {
            const auto &obs = observations[i].second;
            const double threshold = obs.hasDepth ? map.config.chi2Stereo : map.config.chi2Mono;
            c += robustCost(values[i].chi2, threshold, true);
        }
        return c;
    };

    Vec3 X = lm.position;
    double current = cost(X);
    result.initialChi2 = current;
    for (int it = 0; it < kPointIterations; ++it) {
        Mat3 H{};
        Vec3 g{};
        const auto values = evaluate(X, true);
        for (std::size_t i = 0; i < observations.size(); ++i) {
            const auto &obs = observations[i].second;
            const ObservationResidual &r = values[i];
            if (!r.inFront) continue;
            const double threshold = obs.hasDepth ? map.config.chi2Stereo : map.config.chi2Mono;
            const double w = obs.information * robustWeight(r.chi2, threshold, true);
            const Mat3 JT = r.jacobianPoint.transpose();
            H += w * detail::multiply(JT, r.jacobianPoint, mode);
            g += w * (JT * r.error);
        }
        Mat3 Hinv;
        if (!invert3(H, Hinv)) break;
        const Vec3 step = -(Hinv * g);
        const Vec3 candidate = X + step;
        const double next = cost(candidate);
        if (!(next < current)) break;
        X = candidate;
        current = next;
        if (norm(step) < 1e-8) break;
    }
    result.position = X;
    result.finalChi2 = current;
    result.improved = current < result.initialChi2;
    return result;
}

int refineLandmarks(Map &map, const LocalMap &localMap, const execution_context &context) {
    std::vector<int> ids;
    std::set<int> seen;
    for (int slot : localMap.landmarkIds) {
        const int id = resolveLandmarkId(map, slot);
        if (id >= 0 && seen.insert(id).second) ids.push_back(id);
    }
    std::vector<LandmarkRefinement> results(ids.size());
    const ExecutionMode mode = context.mode();
    context.parallel_for(ids.size(), landmark_grain, [&map, &ids, &results, mode](std::size_t begin, std::size_t end) {
        for (std::size_t i = begin; i < end; ++i)
            results[i] = refineLandmark(map, ids[i], mode);
    });
    // Shared map is written only after all points are computed.
    int improved = 0;
    for (const LandmarkRefinement &r : results) {
        if (!r.improved) continue;
        map.landmarks.at(r.landmarkId).position = r.position;
        updateNormalAndDepth(map, r.landmarkId);
        ++improved;
    }
    return improved;
}

double meanReprojectionError(const Map &map, const std::vector<int> &landmarkIds) {
    double sum = 0.0;
    std::size_t count = 0;
    for (int slot : landmarkIds) {
        const int id = resolveLandmarkId(map, slot);
        if (id < 0) continue;
        const Landmark &lm = map.landmarks.at(id);
        for (const auto &[kfId, idx] : lm.observations) {
            const Keyframe &kf = map.keyframes.at(kfId);
            const Keypoint &kp = kf.frame.keypoints[static_cast<std::size_t>(idx)];
            BAObservation obs;
            obs.measured = makeVec3(kp.u, kp.v, 0.0);
            obs.information = 1.0;
            const ObservationResidual r = evaluateObservation(kf.T_cw, lm.position, obs, map.camera, false);
            sum += std::sqrt(r.chi2);
            ++count;
        }
    }
    return count > 0 ? sum / static_cast<double>(count) : 0.0;
}

} // namespace slam
