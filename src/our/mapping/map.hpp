#pragma once

// ORB-SLAM map (T-RO 2015, arXiv:1502.00956) with ORB-SLAM2 RGB-D changes; Sec. numbers cite the 2015 paper.
// Map operations used inside updateMap; the data types are in map_types.hpp.

#include <array>
#include <cstddef>
#include <map>
#include <set>
#include <utility>
#include <vector>

#include "execution_context.hpp"
#include "map_types.hpp"

namespace slam {

struct LocalMap {
    std::vector<int> keyframeIds;
    std::vector<int> landmarkIds;
    int referenceKeyframeId = -1;
};

struct VisibleLandmark {
    int landmarkId = -1;
    double u = 0.0;
    double v = 0.0;
    int predictedLevel = 0;
    double viewCos = 0.0;
};

// ---- Functions from the team plan (person 3) ----
int initializeMap(Map &map, const Frame &firstFrame);
bool shouldInsertKeyframe(const Frame &frame, const TrackingResult &tracking, const Map &map);
int insertKeyframe(Map &map, const Frame &frame, const Pose &T_cw);
LocalMap selectLocalMap(const Map &map, const std::vector<int> &trackedLandmarkIds);
std::vector<VisibleLandmark> findVisibleLandmarks(const Map &map, const LocalMap &localMap,
                                                  const Pose &predictedPose, const CameraIntrinsics &camera,
                                                  const execution_context &context);
int associateObservations(Map &map, int keyframeId, const TrackingResult &tracking);
std::vector<int> createLandmarks(Map &map, int keyframeId, const std::vector<int> &unmatchedFeatures);
void chooseRepresentativeDescriptor(Map &map, int landmarkId);
int cullLandmarks(Map &map, int currentKeyframeId);
void updateCovisibility(Map &map, int keyframeId);

// Sec. VI steps within updateMap: parallel search, serial apply, same result in every mode and thread count.
int triangulateNewLandmarks(Map &map, int keyframeId, const execution_context &context);
int fuseLandmarksInNeighbors(Map &map, int keyframeId, const execution_context &context);
int cullKeyframes(Map &map, int currentKeyframeId);

std::vector<int> unmatchedFeatures(const Map &map, int keyframeId);
int resolveLandmarkId(const Map &map, int landmarkId); // follows replacements, -1 if bad
void addObservation(Map &map, int landmarkId, int keyframeId, int keypointIdx);
void eraseObservation(Map &map, int landmarkId, int keyframeId);
void setLandmarkBad(Map &map, int landmarkId);
void replaceLandmark(Map &map, int oldId, int newId);
void setKeyframeBad(Map &map, int keyframeId);
void updateNormalAndDepth(Map &map, int landmarkId);
int predictScaleLevel(const Landmark &landmark, double distance);
// All connected active keyframes, strongest first, including weak connections.
std::vector<int> connectedKeyframes(const Map &map, int keyframeId);
// Default: >= covisibilityMinShared or the strongest neighbor; a positive minWeight filters, no fallback.
std::vector<int> covisibleKeyframes(const Map &map, int keyframeId, int minWeight = 0);
std::vector<int> bestCovisibleKeyframes(const Map &map, int keyframeId, std::size_t n);
int trackedLandmarks(const Map &map, int keyframeId, int minObservations);
std::vector<int> featuresInArea(const Map &map, const Keyframe &keyframe, double u, double v, double radius,
                                int minLevel, int maxLevel);
// Projection-based fusion (ORB-SLAM ORBmatcher::Fuse). Returns the number of fused points.
int fuseLandmarksIntoKeyframe(Map &map, int keyframeId, const std::vector<int> &landmarkIds,
                              double radiusFactor, bool checkReprojection, bool preferIncoming,
                              const execution_context &context);
// ORB-SLAM SearchByProjection with the given pose; fills matchedLandmarks, returns the new match count.
int searchByProjection(const Map &map, const Keyframe &keyframe, const Pose &T_cw,
                       const std::vector<int> &landmarkIds, std::vector<int> &matchedLandmarks,
                       double radiusFactor);

} // namespace slam
