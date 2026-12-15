#pragma once

// updateMap runs Local Mapping (Sec. VI A-E) and then Loop Closing (Sec. VII) for each new keyframe.

#include <string>

#include "bundle_adjustment.hpp"
#include "loop_closing.hpp"
#include "map.hpp"

namespace slam {

struct MapUpdateResult {
    bool initialized = false;
    bool keyframeInserted = false;
    int keyframeId = -1;
    int associated = 0;
    int createdFromDepth = 0;
    int triangulated = 0;
    int fused = 0;
    int culledLandmarks = 0;
    int culledKeyframes = 0;
    BAResult localBA;
    LoopClosureResult loop;
};

// The caller owns the context and keeps it for the whole sequence, so Parallel starts its threads once.
MapUpdateResult updateMap(Map &map, const Frame &frame, const TrackingResult &tracking,
                          const execution_context &context);

// Map points as an ASCII PLY point cloud.
bool exportMap(const Map &map, const std::string &path);
// Every frame in TUM format (camera-to-world), rebuilt via reference keyframes to include map corrections.
bool exportTrajectory(const Map &map, const std::string &path);
bool exportKeyframeTrajectory(const Map &map, const std::string &path);

} // namespace slam
