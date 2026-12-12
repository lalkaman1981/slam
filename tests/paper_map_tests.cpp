#include "map.hpp"

#include <bit>
#include <cmath>
#include <cstdint>
#include <iostream>
#include <stdexcept>
#include <vector>

namespace {
using namespace slam;

void require(bool condition, const char *message) {
    if (!condition) throw std::runtime_error(message);
}

Frame makeFrame(int id, int count) {
    Frame frame;
    frame.id = id;
    frame.timestamp = id;
    for (int i = 0; i < count; ++i) {
        frame.keypoints.push_back({static_cast<float>(180 + i * 7), 200.0f, 0, 0.0f, 1.0f});
        Descriptor descriptor;
        std::uint32_t state = 12345u + static_cast<std::uint32_t>(i) * 6789u;
        for (auto &byte : descriptor) {
            state = state * 1664525u + 1013904223u;
            byte = static_cast<std::uint8_t>(state >> 24);
        }
        frame.descriptors.push_back(descriptor);
        frame.depths.push_back(2.0f);
    }
    return frame;
}

Map makeMap() {
    MapConfig config;
    config.minInitialPoints = 1;
    return createMap({}, config);
}

void testCovisibility() {
    auto map = makeMap();
    const int origin = initializeMap(map, makeFrame(0, 25));
    const int strong = insertKeyframe(map, makeFrame(1, 25), {});
    const int weak = insertKeyframe(map, makeFrame(2, 25), {});
    for (int i = 0; i < 25; ++i)
        addObservation(map, i, i < 20 ? strong : weak, i);
    updateCovisibility(map, origin);

    require(map.keyframes.at(origin).covisibilityWeights.at(weak) == 5, "weak connection lost");
    require(map.keyframes.at(weak).covisibilityWeights.at(origin) == 5, "missing reciprocal weak link");
    require(connectedKeyframes(map, origin) == std::vector<int>({strong, weak}), "all connected frames");
    require(covisibleKeyframes(map, origin) == std::vector<int>({strong}), "strong-neighbor selection");
    require(bestCovisibleKeyframes(map, weak, 10) == std::vector<int>({origin}), "strongest fallback");
    require(covisibleKeyframes(map, weak, 10).empty(), "explicit threshold must have no fallback");

    updateCovisibility(map, weak);
    require(map.keyframes.at(origin).covisibilityWeights.at(strong) == 20,
            "updating weak neighbor removed unrelated connection");
    for (int i = 20; i < 25; ++i)
        setLandmarkBad(map, i);
    updateCovisibility(map, origin);
    require(!map.keyframes.at(origin).covisibilityWeights.contains(weak) &&
                !map.keyframes.at(weak).covisibilityWeights.contains(origin),
            "removed shared points left a stale reciprocal link");
}

void testActiveKeyframeCount() {
    auto map = makeMap();
    map.config.maxFramesAfterRelocalization = 2;
    map.config.minTrackedPoints = 1;
    map.config.useCloseDepthRule = false;
    const int origin = initializeMap(map, makeFrame(0, 4));
    for (int i = 1; i <= 3; ++i) {
        const int id = insertKeyframe(map, makeFrame(i, 0), {});
        map.keyframes.at(id).parentId = origin;
        map.keyframes.at(origin).childIds.insert(id);
        setKeyframeBad(map, id);
    }
    map.lastRelocalizationFrameId = 9;
    TrackingResult tracking;
    tracking.ok = true;
    tracking.referenceKeyframeId = origin;
    tracking.landmarkIds = {0, 1, -1, -1};
    require(shouldInsertKeyframe(makeFrame(10, 4), tracking, map),
            "culled trajectory references counted as active keyframes");
    map.config.localMappingIdle = false;
    require(!shouldInsertKeyframe(makeFrame(100, 4), tracking, map),
            "busy local mapper accepted a keyframe");
}

void testMeanViewingDirection() {
    auto map = makeMap();
    const int origin = initializeMap(map, makeFrame(0, 1));
    Pose secondPose;
    secondPose.t = makeVec3(-std::sqrt(3.0), 0.0, -1.0);
    const int second = insertKeyframe(map, makeFrame(1, 1), secondPose);
    map.keyframes.at(origin).T_cw.t = makeVec3(std::sqrt(3.0), 0.0, -1.0);
    map.landmarks.at(0).position = makeVec3(0.0, 0.0, 2.0);
    addObservation(map, 0, second, 0);
    updateNormalAndDepth(map, 0);
    require(norm(map.landmarks.at(0).normal - makeVec3(0.0, 0.0, 0.5)) < 1e-12,
            "mean viewing ray was renormalized and lost angular spread");
}

void testFusionDepthGate() {
    auto map = makeMap();
    const auto reference = makeFrame(0, 1);
    initializeMap(map, reference);
    auto target = makeFrame(1, 1);
    target.depths[0] = 1.0f;
    const int id = insertKeyframe(map, target, {});
    const execution_context serial(ExecutionMode::Serial);
    require(fuseLandmarksIntoKeyframe(map, id, {0}, 3.0, true, false, serial) == 0,
            "fusion accepted matching pixels at conflicting depths");
    require(map.keyframes.at(id).landmarkIds[0] < 0, "rejected fusion changed associations");
    map.keyframes.at(id).frame.depths[0] = 2.0f;
    require(fuseLandmarksIntoKeyframe(map, id, {0}, 3.0, true, false, serial) == 1,
            "fusion rejected consistent pixels and depth");
    require(map.landmarks.at(0).observations.at(id) == 0, "fusion observation is not reciprocal");
}

void testTriangulationWithoutOrientationHistogram() {
    auto map = makeMap();
    auto reference = makeFrame(0, 6);
    auto current = makeFrame(1, 6);
    std::vector<Vec3> positions;
    Pose pose;
    pose.t = makeVec3(-0.3, 0.0, 0.0);
    for (int i = 0; i < 6; ++i) {
        const float u = 180.0f + 50.0f * i;
        const float v = 170.0f + 15.0f * i;
        positions.push_back(makeVec3((u - map.camera.cx) * 3.0 / map.camera.fx,
                                     (v - map.camera.cy) * 3.0 / map.camera.fy, 3.0));
        reference.keypoints[i] = {u, v, 0, 0.0f, 1.0f};
        current.keypoints[i] = {u - 52.5f, v, 0, 30.0f * i, 1.0f};
        reference.depths[i] = current.depths[i] = i == 5 ? 3.0f : 0.0f;
    }
    initializeMap(map, reference);
    const int currentId = insertKeyframe(map, current, pose);
    addObservation(map, 0, currentId, 5); // One known point supplies the covisibility link.
    updateCovisibility(map, currentId);
    const execution_context serial(ExecutionMode::Serial);
    require(triangulateNewLandmarks(map, currentId, serial) == 5,
            "triangulation discarded geometrically valid matches by their orientations");
    for (int i = 0; i < 5; ++i) {
        const int id = map.keyframes.at(currentId).landmarkIds[i];
        require(id >= 0 && norm(map.landmarks.at(id).position - positions[i]) < 1e-5,
                "triangulated point differs from known geometry");
    }
}

// ---- Parallel triangulation and fusion must reproduce the serial result exactly ----

Descriptor classDescriptor(int cls) {
    Descriptor descriptor;
    std::uint32_t state = 2654435761u * static_cast<std::uint32_t>(cls + 1);
    for (auto &byte : descriptor) {
        state = state * 1664525u + 1013904223u;
        byte = static_cast<std::uint8_t>(state >> 24);
    }
    return descriptor;
}

bool sameDouble(double a, double b) { return std::bit_cast<std::uint64_t>(a) == std::bit_cast<std::uint64_t>(b); }

bool sameMap(const Map &a, const Map &b) {
    if (a.landmarks.size() != b.landmarks.size() || a.nextLandmarkId != b.nextLandmarkId) return false;
    for (const auto &[id, lm] : a.landmarks) {
        const Landmark &other = b.landmarks.at(id);
        if (lm.bad != other.bad || lm.replacedBy != other.replacedBy || lm.observations != other.observations ||
            lm.descriptor != other.descriptor || lm.foundCount != other.foundCount ||
            lm.visibleCount != other.visibleCount || !sameDouble(lm.minDistance, other.minDistance) ||
            !sameDouble(lm.maxDistance, other.maxDistance))
            return false;
        for (std::size_t q = 0; q < 3; ++q)
            if (!sameDouble(lm.position[q], other.position[q]) || !sameDouble(lm.normal[q], other.normal[q]))
                return false;
    }
    for (const auto &[id, kf] : a.keyframes)
        if (kf.landmarkIds != b.keyframes.at(id).landmarkIds) return false;
    return true;
}

// Two cameras `baseline` metres apart along x, four rows of 30 keypoints. Descriptors repeat
// every five keypoints, so most keypoints have several equally close partners on their
// epipolar line and the greedy pairing with its tie rule decides the pairs. Only the first
// keypoint has depth; it gives the covisibility link.
Frame stereoRowFrame(int id, double baseline, const CameraIntrinsics &camera) {
    Frame frame;
    frame.id = id;
    frame.timestamp = id;
    for (int row = 0; row < 4; ++row) {
        for (int k = 0; k < 30; ++k) {
            const double depth = 2.0 + 0.05 * k + 0.1 * row;
            const double u = 80.0 + 16.0 * k - camera.fx * baseline / depth;
            frame.keypoints.push_back({static_cast<float>(u), static_cast<float>(120 + 80 * row), 0, 0.0f, 1.0f});
            frame.descriptors.push_back(classDescriptor(k % 5));
            frame.depths.push_back(row == 0 && k == 0 ? static_cast<float>(depth) : 0.0f);
        }
    }
    return frame;
}

// Every keypoint has depth and its own descriptor. With twins, every fourth point also has a
// twin 0.4 px away with the same descriptor, so two landmarks compete for one keypoint.
Frame depthGridFrame(int id, double baseline, bool twins, const CameraIntrinsics &camera) {
    Frame frame;
    frame.id = id;
    frame.timestamp = id;
    for (int row = 0; row < 6; ++row) {
        for (int k = 0; k < 25; ++k) {
            const double depth = 1.5 + 0.04 * k + 0.05 * row;
            const double u = 40.0 + 22.0 * k - camera.fx * baseline / depth;
            const auto v = static_cast<float>(60 + 70 * row);
            for (int copy = 0; copy < (twins && k % 4 == 0 ? 2 : 1); ++copy) {
                frame.keypoints.push_back({static_cast<float>(u + 0.4 * copy), v, 0, 0.0f, 1.0f});
                frame.descriptors.push_back(classDescriptor(100 + 25 * row + k));
                frame.depths.push_back(static_cast<float>(depth));
            }
        }
    }
    return frame;
}

// The reference keyframe's landmarks and the second keyframe's duplicates of them.
struct FusionFixture {
    Map map = makeMap();
    int reference = -1;
    int current = -1;
    std::vector<int> referenceIds;

    FusionFixture() {
        reference = initializeMap(map, depthGridFrame(0, 0.0, true, map.camera));
        Pose pose;
        pose.t = makeVec3(-0.05, 0.0, 0.0);
        current = insertKeyframe(map, depthGridFrame(1, 0.05, false, map.camera), pose);
        createLandmarks(map, current, unmatchedFeatures(map, current));
        referenceIds = map.keyframes.at(reference).landmarkIds;
    }
};

void testParallelTriangulationAndFusion() {
    const execution_context serial(ExecutionMode::Serial);
    const std::vector<std::size_t> threadCounts{1, 2, 3, 8};

    auto triangulationMap = [] {
        Map map = makeMap();
        initializeMap(map, stereoRowFrame(0, 0.0, map.camera));
        Pose pose;
        pose.t = makeVec3(-0.3, 0.0, 0.0);
        const int current = insertKeyframe(map, stereoRowFrame(1, 0.3, map.camera), pose);
        addObservation(map, 0, current, 0);
        updateCovisibility(map, current);
        return std::pair{map, current};
    };
    auto [triangulatedSerial, current] = triangulationMap();
    const int created = triangulateNewLandmarks(triangulatedSerial, current, serial);
    require(created > 40, "triangulation fixture created too few points to test chunks");

    // The slot list repeats every landmark: in the second round each one has been changed by
    // this pass and must be searched again.
    FusionFixture fusionSerial;
    std::vector<int> slots = fusionSerial.referenceIds;
    slots.insert(slots.end(), fusionSerial.referenceIds.begin(), fusionSerial.referenceIds.end());
    const int fused = fuseLandmarksIntoKeyframe(fusionSerial.map, fusionSerial.current, slots, 3.0, true, false, serial);
    int replaced = 0;
    for (const auto &[id, lm] : fusionSerial.map.landmarks)
        replaced += lm.bad ? 1 : 0;
    require(fused > 150 && replaced > 150, "fusion fixture did not replace duplicate points");

    auto neighborsFixture = [&serial] {
        FusionFixture fixture;
        fuseLandmarksIntoKeyframe(fixture.map, fixture.current, {fixture.referenceIds[0]}, 3.0, true, false, serial);
        updateCovisibility(fixture.map, fixture.current);
        updateCovisibility(fixture.map, fixture.reference);
        return fixture;
    };
    FusionFixture neighborsSerial = neighborsFixture();
    const int neighborFused = fuseLandmarksInNeighbors(neighborsSerial.map, neighborsSerial.current, serial);
    require(neighborFused > 100, "neighbour fusion fixture fused too few points");

    for (const std::size_t threads : threadCounts) {
        const execution_context parallel(ExecutionMode::Parallel, threads);
        auto [map, id] = triangulationMap();
        require(triangulateNewLandmarks(map, id, parallel) == created, "parallel triangulation count differs");
        require(sameMap(map, triangulatedSerial), "parallel triangulation differs from serial");

        FusionFixture fusion;
        require(fuseLandmarksIntoKeyframe(fusion.map, fusion.current, slots, 3.0, true, false, parallel) == fused,
                "parallel fusion count differs");
        require(sameMap(fusion.map, fusionSerial.map), "parallel fusion differs from serial");

        FusionFixture neighbors = neighborsFixture();
        require(fuseLandmarksInNeighbors(neighbors.map, neighbors.current, parallel) == neighborFused,
                "parallel neighbour fusion count differs");
        require(sameMap(neighbors.map, neighborsSerial.map), "parallel neighbour fusion differs from serial");
    }
}

void testReplacementChain() {
    auto map = makeMap();
    for (int i = 0; i <= 80; ++i) {
        Landmark landmark;
        landmark.id = i;
        landmark.bad = i != 80;
        landmark.replacedBy = i + 1;
        map.landmarks.emplace(i, landmark);
    }
    require(resolveLandmarkId(map, 0) == 80, "long valid fusion chain was truncated");
    map.landmarks.at(80).bad = true;
    map.landmarks.at(80).replacedBy = 0;
    require(resolveLandmarkId(map, 0) == -1, "replacement cycle was not rejected");
}
} // namespace

int main() {
    try {
        testCovisibility();
        testActiveKeyframeCount();
        testMeanViewingDirection();
        testFusionDepthGate();
        testTriangulationWithoutOrientationHistogram();
        testParallelTriangulationAndFusion();
        testReplacementChain();
        std::cout << "paper map tests passed\n";
    } catch (const std::exception &error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
