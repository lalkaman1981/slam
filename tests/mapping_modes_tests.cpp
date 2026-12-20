#include "bundle_adjustment.hpp"
#include "execution.hpp"
#include "execution_context.hpp"
#include "pose_graph.hpp"
#include "loop_closing.hpp"

#include <algorithm>
#include <bit>
#include <cmath>
#include <cstdint>
#include <iostream>
#include <limits>
#include <map>
#include <stdexcept>
#include <string>
#include <tuple>
#include <vector>

namespace {
using namespace slam;
void require(bool ok, const char *message) {
    if (!ok) throw std::runtime_error(message);
}
void close(double a, double b, double tolerance, const char *message) {
    require(std::isfinite(a) && std::isfinite(b) && std::abs(a - b) <= tolerance * (1.0 + std::abs(a)),
            message);
}
template <std::size_t R, std::size_t C>
void closeMatrix(const Matrix<R, C> &a, const Matrix<R, C> &b, double tolerance, const char *message) {
    for (std::size_t i = 0; i < R * C; ++i)
        close(a[i], b[i], tolerance, message);
}

// ExecutionMode::Parallel must give the Serial result bit for bit, for any thread count.
const std::vector<std::size_t> parallelThreadCounts{1, 2, 3, 8};

void same(double a, double b, const char *message) {
    require(std::bit_cast<std::uint64_t>(a) == std::bit_cast<std::uint64_t>(b), message);
}
template <std::size_t R, std::size_t C>
void sameMatrix(const Matrix<R, C> &a, const Matrix<R, C> &b, const char *message) {
    for (std::size_t i = 0; i < R * C; ++i)
        same(a[i], b[i], message);
}
void samePoses(const std::vector<Pose> &a, const std::vector<Pose> &b, const char *message) {
    require(a.size() == b.size(), message);
    for (std::size_t i = 0; i < a.size(); ++i) {
        sameMatrix(a[i].R, b[i].R, message);
        sameMatrix(a[i].t, b[i].t, message);
    }
}
void sameMaps(const Map &a, const Map &b, const char *message) {
    require(a.landmarks.size() == b.landmarks.size() && a.keyframes.size() == b.keyframes.size(), message);
    for (const auto &[id, lm] : a.landmarks) {
        const Landmark &other = b.landmarks.at(id);
        require(lm.bad == other.bad && lm.observations == other.observations && lm.descriptor == other.descriptor,
                message);
        sameMatrix(lm.position, other.position, message);
        sameMatrix(lm.normal, other.normal, message);
        same(lm.minDistance, other.minDistance, message);
        same(lm.maxDistance, other.maxDistance, message);
    }
    for (const auto &[id, kf] : a.keyframes) {
        const Keyframe &other = b.keyframes.at(id);
        require(kf.landmarkIds == other.landmarkIds, message);
        sameMatrix(kf.T_cw.R, other.T_cw.R, message);
        sameMatrix(kf.T_cw.t, other.T_cw.t, message);
    }
}

BAProblem makeProblem() {
    BAProblem p;
    p.poses.resize(3);
    p.poses[1].t = makeVec3(-0.2, 0.03, 0.02);
    p.poses[2].t = makeVec3(-0.4, -0.03, 0.01);
    p.fixedPose = {true, false, false};
    for (int j = 0; j < 81; ++j) {
        const Vec3 truth = makeVec3((j % 9 - 4) * 0.2, (j / 9 - 4) * 0.15, 3.0 + 0.1 * (j % 7));
        p.points.push_back(truth + makeVec3(0.008, -0.006, 0.012));
        for (std::size_t i = 0; i < 3; ++i) {
            const auto x = transformPoint(p.poses[i], truth);
            BAObservation obs;
            obs.poseIndex = i;
            obs.pointIndex = static_cast<std::size_t>(j);
            obs.hasDepth = (j % 3) != 0;
            obs.information = 1.0 / (1.0 + static_cast<double>(j % 4));
            const double u = p.camera.fx * x[0] / x[2] + p.camera.cx;
            obs.measured = makeVec3(u, p.camera.fy * x[1] / x[2] + p.camera.cy,
                                    obs.hasDepth ? u - p.camera.bf / x[2] : 0.0);
            p.observations.push_back(obs);
        }
    }
    p.poses[1].t += makeVec3(0.006, -0.009, 0.003);
    p.poses[2].t += makeVec3(-0.005, 0.002, -0.004);
    return p;
}

// Large enough for every parallel BA stage to split into chunks: 6 cameras, 1500 points, partial visibility.
BAProblem makeLargeProblem() {
    BAProblem p;
    constexpr std::size_t poseCount = 6;
    p.poses.resize(poseCount);
    p.fixedPose.assign(poseCount, false);
    p.fixedPose[0] = true;
    for (std::size_t i = 0; i < poseCount; ++i)
        p.poses[i].t = makeVec3(-0.08 * static_cast<double>(i), 0.01 * static_cast<double>(i % 3), 0.0);
    for (int j = 0; j < 1500; ++j) {
        const Vec3 truth = makeVec3((j % 50 - 25) * 0.04, ((j / 50) % 30 - 15) * 0.04, 3.0 + 0.05 * (j % 11));
        p.points.push_back(truth + makeVec3(0.01 * std::sin(j), -0.01 * std::cos(j), 0.02 * std::sin(0.5 * j)));
        for (std::size_t i = 0; i < poseCount; ++i) {
            if ((static_cast<std::size_t>(j) + i) % 4 == 0) continue;
            const auto x = transformPoint(p.poses[i], truth);
            BAObservation obs;
            obs.poseIndex = i;
            obs.pointIndex = static_cast<std::size_t>(j);
            obs.hasDepth = (j % 3) != 0;
            obs.information = 1.0 / (1.0 + static_cast<double>(j % 4));
            const double u = p.camera.fx * x[0] / x[2] + p.camera.cx + 0.3 * std::sin(1.7 * j + i);
            obs.measured = makeVec3(u, p.camera.fy * x[1] / x[2] + p.camera.cy + 0.3 * std::cos(0.9 * j - i),
                                    obs.hasDepth ? u - p.camera.bf / x[2] : 0.0);
            p.observations.push_back(obs);
        }
    }
    for (std::size_t i = 1; i < poseCount; ++i)
        p.poses[i].t += makeVec3(0.004 * std::sin(i), -0.006 * std::cos(i), 0.003);
    return p;
}

void sameResiduals(const std::vector<ObservationResidual> &a, const std::vector<ObservationResidual> &b,
                   const char *message) {
    require(a.size() == b.size(), message);
    for (std::size_t i = 0; i < a.size(); ++i) {
        sameMatrix(a[i].error, b[i].error, message);
        sameMatrix(a[i].jacobianPose, b[i].jacobianPose, message);
        sameMatrix(a[i].jacobianPoint, b[i].jacobianPoint, message);
        same(a[i].chi2, b[i].chi2, message);
        require(a[i].inFront == b[i].inFront, message);
    }
}

void testResidualsAndJacobians() {
    const execution_context serialContext(ExecutionMode::Serial);
    const execution_context simdContext(ExecutionMode::SerialSimd);
    const auto p = makeProblem();
    std::vector<ObservationResidual> serial;
    computeObservationResiduals(p, serial, true, serialContext);
    {
        std::vector<ObservationResidual> other;
        computeObservationResiduals(p, other, true, simdContext);
        require(serial.size() == other.size(), "residual size");
        for (std::size_t i = 0; i < serial.size(); ++i) {
            closeMatrix(serial[i].error, other[i].error, 1e-11, "residual parity");
            closeMatrix(serial[i].jacobianPose, other[i].jacobianPose, 1e-11, "pose Jacobian parity");
            closeMatrix(serial[i].jacobianPoint, other[i].jacobianPoint, 1e-11, "point Jacobian parity");
            close(serial[i].chi2, other[i].chi2, 1e-10, "chi2 parity");
            require(serial[i].inFront == other[i].inFront, "front parity");
        }
    }
    const auto large = makeLargeProblem();
    std::vector<ObservationResidual> largeSerial, largeSerialNoJacobians;
    computeObservationResiduals(large, largeSerial, true, serialContext);
    computeObservationResiduals(large, largeSerialNoJacobians, false, serialContext);
    for (const std::size_t threads : parallelThreadCounts) {
        const execution_context parallel(ExecutionMode::Parallel, threads);
        std::vector<ObservationResidual> other;
        computeObservationResiduals(p, other, true, parallel);
        sameResiduals(serial, other, "parallel residuals differ from serial");
        computeObservationResiduals(large, other, true, parallel);
        sameResiduals(largeSerial, other, "parallel residuals differ from serial (large)");
        computeObservationResiduals(large, other, false, parallel);
        sameResiduals(largeSerialNoJacobians, other, "parallel residuals differ from serial (no Jacobians)");
    }
    const auto &obs = p.observations[4];
    const auto &T = p.poses[obs.poseIndex];
    const auto &X = p.points[obs.pointIndex];
    const auto analytic = evaluateObservation(T, X, obs, p.camera, true);
    constexpr double epsilon = 1e-6;
    for (std::size_t q = 0; q < 6; ++q) {
        Vec6 d;
        d[q] = epsilon;
        const auto plus = evaluateObservation(applyLeftIncrement(T, d), X, obs, p.camera, false);
        const auto minus = evaluateObservation(applyLeftIncrement(T, -d), X, obs, p.camera, false);
        for (std::size_t r = 0; r < 3; ++r)
            close(analytic.jacobianPose(r, q), (plus.error[r] - minus.error[r]) / (2 * epsilon), 1e-6,
                  "pose finite difference");
    }
    for (std::size_t q = 0; q < 3; ++q) {
        Vec3 d;
        d[q] = epsilon;
        const auto plus = evaluateObservation(T, X + d, obs, p.camera, false);
        const auto minus = evaluateObservation(T, X - d, obs, p.camera, false);
        for (std::size_t r = 0; r < 3; ++r)
            close(analytic.jacobianPoint(r, q), (plus.error[r] - minus.error[r]) / (2 * epsilon), 1e-6,
                  "point finite difference");
    }
    // Includes the scalar tail, behind-camera and near-zero-depth cases.
    auto exceptional = p;
    exceptional.points[0][2] = -1.0;
    exceptional.points[1][2] = 0.0;
    std::vector<ObservationResidual> a, b;
    computeObservationResiduals(exceptional, a, true, serialContext);
    computeObservationResiduals(exceptional, b, true, simdContext);
    for (std::size_t i = 0; i < a.size(); ++i) {
        closeMatrix(a[i].error, b[i].error, 1e-10, "exceptional projection parity");
        require(a[i].inFront == b[i].inFront, "exceptional front parity");
    }
}

void testBundleAdjustment() {
    const execution_context serialContext(ExecutionMode::Serial);
    auto serial = makeProblem();
    const auto initial = serial;
    const double serialCost = optimizeBAProblem(serial, 12, true, serialContext);
    require(serialCost < 1e-4, "BA must converge on exact observations");
    closeMatrix(serial.poses[0].t, initial.poses[0].t, 0.0, "BA gauge fixed");
    {
        const execution_context simdContext(ExecutionMode::SerialSimd);
        auto p = initial;
        const double cost = optimizeBAProblem(p, 12, true, simdContext);
        require(cost < 1e-4, "variant BA convergence");
        close(cost, serialCost, 1e-7, "BA cost parity");
        for (std::size_t i = 0; i < p.poses.size(); ++i) {
            closeMatrix(p.poses[i].R, serial.poses[i].R, 1e-6, "BA rotation parity");
            closeMatrix(p.poses[i].t, serial.poses[i].t, 1e-6, "BA translation parity");
        }
        for (std::size_t i = 0; i < p.points.size(); ++i)
            closeMatrix(p.points[i], serial.points[i], 1e-6, "BA point parity");
    }
    auto largeSerial = makeLargeProblem();
    const auto largeInitial = largeSerial;
    const double largeCost = optimizeBAProblem(largeSerial, 8, true, serialContext);
    for (const std::size_t threads : parallelThreadCounts) {
        const execution_context parallel(ExecutionMode::Parallel, threads);
        for (const auto &[start, reference, referenceCost] :
             {std::tuple{&initial, &serial, serialCost}, std::tuple{&largeInitial, &largeSerial, largeCost}}) {
            auto p = *start;
            same(optimizeBAProblem(p, start == &initial ? 12 : 8, true, parallel), referenceCost,
                 "parallel BA cost differs from serial");
            samePoses(p.poses, reference->poses, "parallel BA poses differ from serial");
            for (std::size_t i = 0; i < p.points.size(); ++i)
                sameMatrix(p.points[i], reference->points[i], "parallel BA points differ from serial");
        }
    }
}

// Known-solution Cholesky checks with odd SIMD tails and uniformly rescaled systems (same conditioning).
void testCholesky() {
    // Sizes above one 32-column block, with enough rows below it for several parallel chunks.
    for (const std::size_t size : {1, 2, 3, 7, 16, 31, 33, 100, 300}) {
        for (const double scale : {1e-100, 1.0, 1e100}) {
            DenseMatrix matrix(size, size);
            std::vector<double> truth(size), rhs(size, 0.0), serial;
            for (std::size_t i = 0; i < size; ++i)
                truth[i] = (i % 2 ? -1.0 : 1.0) * static_cast<double>(i + 1) / size;
            for (std::size_t i = 0; i < size; ++i) {
                for (std::size_t j = 0; j < size; ++j) {
                    const auto distance = i > j ? i - j : j - i;
                    matrix(i, j) = scale * ((i == j ? 2.0 * size : 0.0) + 1.0 / (1.0 + distance));
                    rhs[i] += matrix(i, j) * truth[j];
                }
            }
            for (const auto mode : {ExecutionMode::Serial, ExecutionMode::SerialSimd}) {
                const execution_context context(mode);
                const auto result = solveCholesky(matrix, rhs, context);
                require(result.has_value(), "scaled SPD system rejected");
                const std::vector<double> &solution = *result;
                if (mode == ExecutionMode::Serial) serial = solution;
                for (std::size_t i = 0; i < size; ++i) {
                    close(solution[i], truth[i], 1e-12, "Cholesky known solution");
                    close(solution[i], serial[i], 1e-12, "Cholesky SIMD parity");
                }
            }
            for (const std::size_t threads : parallelThreadCounts) {
                const execution_context parallel(ExecutionMode::Parallel, threads);
                const auto result = solveCholesky(matrix, rhs, parallel);
                require(result.has_value(), "scaled SPD system rejected (parallel)");
                const std::vector<double> &solution = *result;
                for (std::size_t i = 0; i < size; ++i)
                    same(solution[i], serial[i], "parallel Cholesky differs from serial");
            }
        }
    }
    for (const auto mode : {ExecutionMode::Serial, ExecutionMode::SerialSimd, ExecutionMode::Parallel}) {
        const execution_context context(mode);
        const auto fails = [&context](const DenseMatrix &a, const std::vector<double> &b, solve_failure_t reason,
                                      std::size_t index) {
            const auto result = solveCholesky(a, b, context);
            return !result.has_value() && result.error() == solve_error_t{reason, index};
        };
        require(fails(DenseMatrix(2, 3), {1.0, 1.0}, solve_failure_t::dimension_mismatch, 0),
                "nonsquare Cholesky input accepted");
        require(fails(DenseMatrix(2, 2), {1.0}, solve_failure_t::dimension_mismatch, 0),
                "mismatched Cholesky RHS accepted");
        DenseMatrix invalid(2, 2);
        invalid(0, 0) = invalid(0, 1) = invalid(1, 0) = invalid(1, 1) = 1.0;
        require(fails(invalid, {1.0, 1.0}, solve_failure_t::not_positive_definite, 1), "singular system accepted");
        invalid(0, 1) = invalid(1, 0) = 2.0;
        require(fails(invalid, {1.0, 1.0}, solve_failure_t::not_positive_definite, 1), "indefinite system accepted");
        invalid(0, 1) = invalid(1, 0) = 0.0;
        const double nan = std::numeric_limits<double>::quiet_NaN();
        require(fails(invalid, {nan, 1.0}, solve_failure_t::non_finite_input, 0), "nonfinite RHS accepted");
        invalid(0, 0) = std::numeric_limits<double>::infinity();
        require(fails(invalid, {1.0, 1.0}, solve_failure_t::non_finite_input, 0), "infinite diagonal accepted");
        invalid(0, 0) = 1.0;
        invalid(1, 0) = nan;
        require(fails(invalid, {1.0, 1.0}, solve_failure_t::non_finite_result, 1), "nonfinite matrix accepted");
    }
}

Map singleLandmarkMap(const std::vector<int> &octaves) {
    Map map = createMap(CameraIntrinsics{});
    map.originKeyframeId = 0;
    Landmark landmark;
    landmark.id = 0;
    landmark.referenceKeyframeId = 0;
    landmark.position = makeVec3(2.5 * 3.0 / map.camera.fx, 0.0, 3.0);
    for (std::size_t i = 0; i < octaves.size(); ++i) {
        Keyframe keyframe;
        keyframe.id = static_cast<int>(i);
        keyframe.frame.keypoints.push_back(
            {static_cast<float>(map.camera.cx), static_cast<float>(map.camera.cy), octaves[i], 0, 0});
        keyframe.frame.depths.push_back(3.0f);
        keyframe.frame.descriptors.push_back({});
        keyframe.landmarkIds.push_back(0);
        landmark.observations[keyframe.id] = 0;
        map.keyframes.emplace(keyframe.id, std::move(keyframe));
    }
    map.landmarks.emplace(0, std::move(landmark));
    updateNormalAndDepth(map, 0);
    return map;
}

void testLocalBundleAdjustment() {
    for (const auto mode : {ExecutionMode::Serial, ExecutionMode::SerialSimd, ExecutionMode::Parallel}) {
        const execution_context context(mode);
        auto fixed = singleLandmarkMap({0});
        const Pose anchor = fixed.keyframes.at(0).T_cw;
        const auto result = localBundleAdjustment(fixed, 0, context);
        require(result.optimizedKeyframes == 0 && result.fixedKeyframes == 1,
                "fixed-camera BA fixture acquired a movable camera");
        require(result.finalCost < result.initialCost * 1e-6, "fixed-camera BA skipped point refinement");
        closeMatrix(fixed.keyframes.at(0).T_cw.R, anchor.R, 0.0, "fixed-camera BA moved rotation");
        closeMatrix(fixed.keyframes.at(0).T_cw.t, anchor.t, 0.0, "fixed-camera BA moved translation");
        closeMatrix(fixed.landmarks.at(0).position, makeVec3(0, 0, 3), 1e-6,
                    "fixed-camera BA failed to recover point");

        // The fine-scale observation is a first-pass outlier and must stay rejected after the final fit.
        auto rejected = singleLandmarkMap({2, 2, 2, 0});
        rejected.config.baFirstIterations = 0;
        rejected.config.baSecondIterations = 10;
        const auto removed = localBundleAdjustment(rejected, 3, context);
        const auto &landmark = rejected.landmarks.at(0);
        require(removed.outliersRemoved == 1 && !landmark.bad && landmark.observations.size() == 3,
                "first-pass BA outlier was resurrected");
        require(landmark.observations.count(3) == 0 && rejected.keyframes.at(3).landmarkIds[0] == -1,
                "BA outlier removal left inconsistent observations");
        closeMatrix(landmark.position, makeVec3(0, 0, 3), 1e-6, "second-pass BA failed to refine point");
    }
}

PoseGraph makeGraph() {
    PoseGraph g;
    for (int i = 0; i < 12; ++i) {
        Pose pose;
        pose.t = makeVec3(0.11 * i, 0.005 * i, 0.0);
        addGraphNode(g, i, pose, i == 0);
        if (i > 0) {
            Pose delta;
            delta.t = makeVec3(-0.1, 0.0, 0.0);
            addOdometryEdge(g, i - 1, i, delta);
        }
    }
    Pose loop;
    loop.t = makeVec3(-1.1, 0.0, 0.0);
    addLoopEdge(g, 0, 11, loop);
    return g;
}
void testPoseGraph() {
    const auto initial = makeGraph();
    const execution_context serialContext(ExecutionMode::Serial);
    const auto a = linearizePoseGraph(initial, serialContext);
    {
        const execution_context simdContext(ExecutionMode::SerialSimd);
        const auto b = linearizePoseGraph(initial, simdContext);
        close(a.chi2, b.chi2, 1e-12, "graph cost parity");
        for (std::size_t r = 0; r < a.b.size(); ++r) {
            close(a.b[r], b.b[r], 1e-12, "graph gradient parity");
            for (std::size_t c = 0; c < a.b.size(); ++c)
                close(a.H(r, c), b.H(r, c), 1e-12, "graph Hessian parity");
        }
    }
    auto serialGraph = initial;
    const auto serialResult = optimizePoseGraph(serialGraph, 20, serialContext);
    for (const std::size_t threads : parallelThreadCounts) {
        const execution_context parallel(ExecutionMode::Parallel, threads);
        const auto b = linearizePoseGraph(initial, parallel);
        same(a.chi2, b.chi2, "parallel graph cost differs from serial");
        for (std::size_t r = 0; r < a.b.size(); ++r) {
            same(a.b[r], b.b[r], "parallel graph gradient differs from serial");
            for (std::size_t c = 0; c < a.b.size(); ++c)
                same(a.H(r, c), b.H(r, c), "parallel graph Hessian differs from serial");
        }
        auto g = initial;
        const auto result = optimizePoseGraph(g, 20, parallel);
        same(result.finalChi2, serialResult.finalChi2, "parallel graph optimization differs from serial");
        samePoses(g.poses, serialGraph.poses, "parallel graph poses differ from serial");
    }
    for (auto mode : {ExecutionMode::Serial, ExecutionMode::SerialSimd, ExecutionMode::Parallel}) {
        const execution_context context(mode);
        auto g = initial;
        const auto result = optimizePoseGraph(g, 20, context);
        require(result.finalChi2 < result.initialChi2 * 1e-6, "pose graph decreases drift");
        closeMatrix(g.poses[0].t, initial.poses[0].t, 0.0, "graph anchor fixed");
        close(g.poses.back().t[0], 1.1, 1e-6, "loop corrects endpoint");
    }
}

// One keyframe per pose and one landmark per point of a BA problem.
Map makeMapFrom(const BAProblem &problem) {
    Map map = createMap(CameraIntrinsics{});
    map.originKeyframeId = 0;
    std::map<std::pair<std::size_t, std::size_t>, int> keypointOf; // (pose, point) -> keypoint
    for (std::size_t i = 0; i < problem.poses.size(); ++i) {
        Keyframe kf;
        kf.id = static_cast<int>(i);
        kf.frame.id = kf.id;
        kf.T_cw = problem.poses[i];
        for (const auto &obs : problem.observations) {
            if (obs.poseIndex != i) continue;
            keypointOf[{i, obs.pointIndex}] = static_cast<int>(kf.frame.keypoints.size());
            kf.frame.keypoints.push_back(
                {static_cast<float>(obs.measured[0]), static_cast<float>(obs.measured[1]), 0, 0, 0});
            const auto x = transformPoint(problem.poses[i], problem.points[obs.pointIndex]);
            kf.frame.depths.push_back(static_cast<float>(x[2]));
            kf.frame.descriptors.push_back({});
            kf.landmarkIds.push_back(static_cast<int>(obs.pointIndex));
        }
        map.keyframes[kf.id] = kf;
    }
    for (std::size_t j = 0; j < problem.points.size(); ++j) {
        Landmark lm;
        lm.id = static_cast<int>(j);
        lm.position = problem.points[j];
        for (std::size_t i = 0; i < problem.poses.size(); ++i) {
            const auto it = keypointOf.find({i, j});
            if (it != keypointOf.end()) lm.observations[static_cast<int>(i)] = it->second;
        }
        lm.referenceKeyframeId = lm.observations.begin()->first;
        map.landmarks[lm.id] = lm;
        updateNormalAndDepth(map, lm.id);
    }
    return map;
}

Map makeMap() { return makeMapFrom(makeProblem()); }

// The large problem as a map, with covisibility so that local BA has a window of keyframes.
Map makeLargeMap() {
    Map map = makeMapFrom(makeLargeProblem());
    std::vector<int> ids;
    for (const auto &[id, kf] : map.keyframes)
        ids.push_back(id);
    for (int id : ids)
        updateCovisibility(map, id);
    return map;
}

void testLandmarksAndCorrection() {
    const auto initial = makeMap();
    LocalMap local;
    for (const auto &[id, lm] : initial.landmarks)
        local.landmarkIds.push_back(id);
    const execution_context serialContext(ExecutionMode::Serial);
    const auto a = findVisibleLandmarks(initial, local, Pose{}, initial.camera, serialContext);
    auto serial = initial;
    const int refined = refineLandmarks(serial, local, serialContext);
    require(refined > 0, "structure refinement improves points");
    {
        const execution_context simdContext(ExecutionMode::SerialSimd);
        const auto b = findVisibleLandmarks(initial, local, Pose{}, initial.camera, simdContext);
        require(a.size() == b.size(), "visible count parity");
        for (std::size_t i = 0; i < a.size(); ++i) {
            require(a[i].landmarkId == b[i].landmarkId, "visible order parity");
            close(a[i].u, b[i].u, 1e-12, "visible projection parity");
        }
        auto map = initial;
        require(refineLandmarks(map, local, simdContext) == refined, "refinement count parity");
        for (const auto &[id, lm] : map.landmarks)
            closeMatrix(lm.position, serial.landmarks.at(id).position, 1e-8, "refinement parity");
    }

    // Parallel against serial on a map large enough to give several chunks per stage.
    const Map large = makeLargeMap();
    LocalMap largeLocal;
    for (const auto &[id, lm] : large.landmarks)
        largeLocal.landmarkIds.push_back(id);
    Pose viewpoint;
    viewpoint.t = makeVec3(-0.1, 0.0, 0.0);
    const auto visibleSerial = findVisibleLandmarks(large, largeLocal, viewpoint, large.camera, serialContext);
    require(visibleSerial.size() > 1000, "large map fixture is not visible");
    auto refinedSerial = large;
    const int largeRefined = refineLandmarks(refinedSerial, largeLocal, serialContext);
    auto baSerial = large;
    const BAResult baResult = localBundleAdjustment(baSerial, 5, serialContext);
    require(baResult.optimizedKeyframes == 5 && baResult.fixedKeyframes == 1, "large local BA window");
    std::map<int, Pose> largeOld, largeNew;
    for (const auto &[id, kf] : large.keyframes) {
        largeOld[id] = kf.T_cw;
        largeNew[id] = kf.T_cw;
        largeNew[id].t[1] += 0.05 * id;
    }
    auto correctedSerial = large;
    applyMapCorrection(correctedSerial, largeOld, largeNew, 99, serialContext);
    for (const std::size_t threads : parallelThreadCounts) {
        const execution_context parallel(ExecutionMode::Parallel, threads);
        const auto visible = findVisibleLandmarks(large, largeLocal, viewpoint, large.camera, parallel);
        require(visible.size() == visibleSerial.size(), "parallel visible count differs from serial");
        for (std::size_t i = 0; i < visible.size(); ++i) {
            require(visible[i].landmarkId == visibleSerial[i].landmarkId &&
                        visible[i].predictedLevel == visibleSerial[i].predictedLevel,
                    "parallel visible landmarks differ from serial");
            same(visible[i].u, visibleSerial[i].u, "parallel visible projection differs from serial");
            same(visible[i].v, visibleSerial[i].v, "parallel visible projection differs from serial");
            same(visible[i].viewCos, visibleSerial[i].viewCos, "parallel viewing angle differs from serial");
        }
        auto map = large;
        require(refineLandmarks(map, largeLocal, parallel) == largeRefined, "parallel refinement count");
        sameMaps(map, refinedSerial, "parallel refinement differs from serial");
        map = large;
        const BAResult result = localBundleAdjustment(map, 5, parallel);
        require(result.outliersRemoved == baResult.outliersRemoved, "parallel local BA outliers differ");
        same(result.initialCost, baResult.initialCost, "parallel local BA initial cost differs");
        same(result.finalCost, baResult.finalCost, "parallel local BA final cost differs");
        sameMaps(map, baSerial, "parallel local BA map differs from serial");
        map = large;
        applyMapCorrection(map, largeOld, largeNew, 99, parallel);
        sameMaps(map, correctedSerial, "parallel map correction differs from serial");
    }

    auto map = initial;
    std::map<int, Pose> oldPoses, newPoses;
    for (auto &[id, kf] : map.keyframes) {
        oldPoses[id] = kf.T_cw;
        kf.T_cw.t[0] += 0.2;
        newPoses[id] = kf.T_cw;
    }
    applyMapCorrection(map, oldPoses, newPoses, 99, serialContext);
    for (const auto &[id, lm] : map.landmarks) {
        const auto &before = initial.landmarks.at(id);
        closeMatrix(transformPoint(oldPoses.at(0), before.position),
                    transformPoint(newPoses.at(0), lm.position), 1e-12, "map follows corrected reference");
    }
}

template <std::size_t R, std::size_t K, std::size_t C> void checkSimdProduct() {
    Matrix<R, K> a;
    Matrix<K, C> b;
    for (std::size_t i = 0; i < R * K; ++i) a[i] = std::sin(0.37 * static_cast<double>(i) + 1.0) * 3.0;
    for (std::size_t i = 0; i < K * C; ++i) b[i] = std::cos(0.11 * static_cast<double>(i)) * 2.0;
    closeMatrix(detail::multiply(a, b, ExecutionMode::SerialSimd), a * b, 1e-14, "SIMD matrix product");
}

// serial_simd building blocks under every SLAM_SIMD_BACKEND: lane order, sums, dot tails, odd widths.
void testSimdPrimitives() {
    using detail::Double2;
    require(std::string(simdBackendName()).size() > 0, "SIMD backend name");
    const double in[2]{1.5, -7.25};
    double out[2]{};
    Double2::load(in).store(out);
    require(out[0] == 1.5 && out[1] == -7.25, "SIMD load/store lane order");
    Double2(3.0, 4.0).store(out);
    require(out[0] == 3.0 && out[1] == 4.0, "SIMD constructor lane order");
    require(Double2(3.0, 4.0).sum() == 7.0, "SIMD horizontal sum");
    (-(Double2(8.0, 9.0) / Double2(2.0, 3.0) - Double2(1.0))).store(out);
    require(out[0] == -3.0 && out[1] == -2.0, "SIMD arithmetic lanes");
    for (std::size_t n = 0; n <= 19; ++n) {
        std::vector<double> a(n), b(n);
        double reference = 0.0;
        for (std::size_t i = 0; i < n; ++i) {
            a[i] = std::sin(0.7 * static_cast<double>(i) + 1.0) * 10.0;
            b[i] = std::cos(1.3 * static_cast<double>(i)) * 0.1;
            reference += a[i] * b[i];
        }
        close(detail::innerProduct(a, b, ExecutionMode::SerialSimd), reference, 1e-14, "SIMD dot-product tail");
    }
    checkSimdProduct<3, 6, 6>();
    checkSimdProduct<6, 3, 3>();
    checkSimdProduct<1, 5, 7>();
    checkSimdProduct<6, 6, 1>();
}
} // namespace
int main() {
    try {
        std::cout << "serial_simd backend: " << simdBackendName() << '\n';
        testSimdPrimitives();
        testResidualsAndJacobians();
        testBundleAdjustment();
        testCholesky();
        testLocalBundleAdjustment();
        testPoseGraph();
        testLandmarksAndCorrection();
        std::cout << "Mapping modes, Jacobians, BA, graph, refinement and correction passed\n";
        return 0;
    } catch (const std::exception &e) {
        std::cerr << "Mapping test failed: " << e.what() << '\n';
        return 1;
    }
}
