#pragma once

// Map data shared by updateMap, RgbdPipeline and the exports; the operations on it are in map.hpp.

#include <array>
#include <cstddef>
#include <map>
#include <set>
#include <vector>

#include "slam_types.hpp"

namespace slam {

// Person 1's ORB pyramid (Sec. III-A); integration_adapters.cpp checks pyramid_scale against PYRAMID_SCALE.
inline constexpr std::size_t pyramid_levels = 8;
inline constexpr double pyramid_scale = 1.3;

struct pyramid_tables_t {
    std::array<double, pyramid_levels> scale{};
    std::array<double, pyramid_levels> sigma2{};     // scale^2, the variance of a level's keypoints
    std::array<double, pyramid_levels> inv_sigma2{}; // 1 / scale^2, the observation information
};

// Repeated multiplication; std::pow differs from it from level 3 up (see integration_adapters.cpp).
consteval pyramid_tables_t make_pyramid_tables() {
    pyramid_tables_t tables;
    double s = 1.0;
    for (std::size_t level = 0; level < pyramid_levels; ++level) {
        tables.scale[level] = s;
        tables.sigma2[level] = s * s;
        tables.inv_sigma2[level] = 1.0 / (s * s);
        s *= pyramid_scale;
    }
    return tables;
}

inline constexpr pyramid_tables_t pyramid = make_pyramid_tables();

struct MapConfig {
    // New keyframe decision (Sec. V-E).
    int maxFramesAfterRelocalization = 20;
    int maxFramesBetweenKeyframes = 20;
    int minTrackedPoints = 50;
    double referenceTrackedRatio = 0.9;
    bool localMappingIdle = true; // serial pipeline: local mapping finishes before the next frame
    // RGB-D addition from ORB-SLAM2: insert when many close points are not tracked yet.
    bool useCloseDepthRule = true;
    double closeDepth = 3.2; // ORB-SLAM2 ThDepth * baseline for TUM RGB-D (metres)
    int closeTrackedLimit = 100;
    int closeUntrackedLimit = 70;

    // Map initialization and point creation from depth (ORB-SLAM2 RGB-D).
    int minInitialPoints = 500;
    int minNewPointsPerKeyframe = 100;

    // Covisibility graph (Sec. III-D) and essential graph (Sec. III-E).
    int covisibilityMinShared = 15;
    int essentialMinShared = 100;

    // Recent map point culling (Sec. VI-B).
    double minFoundRatio = 0.25;
    int minObservingKeyframes = 3;

    // New map point creation (Sec. VI-C).
    int triangulationNeighbors = 20;
    double minBaselineDepthRatio = 0.01;
    double maxParallaxCos = 0.9998;
    int descriptorThresholdLow = 50; // ORB-SLAM TH_LOW
    int fuseNeighbors = 20;
    int fuseSecondNeighbors = 5;
    double fuseRadius = 3.0;

    // Local bundle adjustment (Sec. VI-D, appendix).
    int baFirstIterations = 5;
    int baSecondIterations = 10;
    double chi2Mono = 5.991;   // 95% chi-square, 2 DoF
    double chi2Stereo = 7.815; // 95% chi-square, 3 DoF (RGB-D observation)
    bool useDepthInBundleAdjustment = true;

    // Local keyframe culling (Sec. VI-E).
    double redundantRatio = 0.9;
    int redundantObservers = 3;

    // Loop closing (Sec. VII).
    int keyframesBetweenLoops = 10;
    int loopNeighborMinShared = 30;
    int loopConsistency = 3;
    int loopMinKeyframeGap = 5; // exclude close temporal neighbours (team plan)
    int loopMinMatchesForGeometry = 20;
    int loopMinInliers = 20;
    int loopMinTotalMatches = 40;
    double loopProjectionRadius = 10.0;
    double loopFuseRadius = 4.0;
    int loopMinOccupiedCells = 4;   // distribution check on a 4x4 image grid (team plan)
    int poseGraphIterations = 20;

    // Keypoint grid used for area searches (ORB-SLAM FRAME_GRID_COLS / ROWS).
    int gridCols = 64;
    int gridRows = 48;
};

struct Keyframe {
    int id = -1;
    Frame frame;
    Pose T_cw;
    std::vector<int> landmarkIds; // per keypoint, -1 when unassociated

    std::map<int, int> covisibilityWeights; // all connected keyframes -> shared landmark count
    int parentId = -1;                      // spanning tree
    std::set<int> childIds;
    std::set<int> loopEdgeIds;

    bool bad = false;
    Pose T_cp;                          // pose relative to parent, kept when culled
    std::vector<std::vector<int>> grid; // keypoint indices per grid cell
};

struct Landmark {
    int id = -1;
    Vec3 position{};
    Vec3 normal{};            // mean viewing direction
    Descriptor descriptor{};
    double minDistance = 0.0; // scale invariance limits
    double maxDistance = 0.0;
    std::map<int, int> observations; // keyframe id -> keypoint index
    int referenceKeyframeId = -1;
    int firstKeyframeId = -1;
    int visibleCount = 1;
    int foundCount = 1;
    bool bad = false;
    int replacedBy = -1;
    int correctedByKeyframeId = -1; // loop correction bookkeeping
    int correctedReferenceId = -1;
};

// Frame pose relative to its reference keyframe, so it follows map corrections (as in ORB-SLAM).
struct FrameRecord {
    double timestamp = 0.0;
    int referenceKeyframeId = -1;
    Pose T_cr;
};

struct ConsistentGroup {
    std::set<int> keyframeIds;
    int consistency = 0;
};

struct Map {
    CameraIntrinsics camera;
    MapConfig config;
    // Aliases of the pyramid tables under the ORB-SLAM names.
    static constexpr const std::array<double, pyramid_levels> &scaleFactors = pyramid.scale;
    static constexpr const std::array<double, pyramid_levels> &levelSigma2 = pyramid.sigma2;
    static constexpr const std::array<double, pyramid_levels> &invLevelSigma2 = pyramid.inv_sigma2;

    std::map<int, Keyframe> keyframes;
    std::map<int, Landmark> landmarks;
    int nextKeyframeId = 0;
    int nextLandmarkId = 0;
    int originKeyframeId = -1;

    std::vector<int> recentLandmarkIds;
    int lastKeyframeId = -1;
    int lastKeyframeFrameId = -1;
    int lastRelocalizationFrameId = -1;
    int lastLoopKeyframeId = 0;
    std::vector<ConsistentGroup> consistentGroups;
    std::vector<FrameRecord> frameRecords;
};

Map createMap(const CameraIntrinsics &camera, const MapConfig &config = MapConfig{});

struct BAResult {
    int optimizedKeyframes = 0;
    int fixedKeyframes = 0;
    int optimizedPoints = 0;
    int observations = 0;
    double initialCost = 0.0;
    double finalCost = 0.0;
    int outliersRemoved = 0;
};

struct PoseGraphResult {
    double initialChi2 = 0.0;
    double finalChi2 = 0.0;
    int iterations = 0;
};

struct LoopClosureResult {
    bool detected = false;
    bool closed = false;
    int loopKeyframeId = -1;
    int candidates = 0;
    int matches = 0;
    int fusedLandmarks = 0;
    int correctedKeyframes = 0;
    PoseGraphResult graph;
    int graphEdges = 0;
    int loopEdgesInGraph = 0;
};

} // namespace slam
