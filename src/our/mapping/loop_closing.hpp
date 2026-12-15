#pragma once

#include <map>
#include <limits>
#include <set>
#include <vector>

#include "map.hpp"
#include "pose_graph.hpp"
#include "teammate_interfaces.hpp"

namespace slam {

// ORB-SLAM Sec. VII loop closing; scoring and matching come from person 1, verifyLoopGeometry from person 2.
struct LoopGeometry {
    bool success = false;
    int candidateKeyframeId = -1;
    LoopGeometryResult geometry;         // person 2's hypothesis, refined using map reprojections
    Pose correctedT_cw;                  // current keyframe pose expressed in the loop side frame
    std::vector<int> matchedLandmarkIds; // per current keypoint: loop-side landmark or -1
    std::vector<int> loopLandmarkIds;    // landmarks of the candidate and its neighbours
    int inlierMatches = 0;
    int totalMatches = 0;
    double meanReprojectionChi2 = std::numeric_limits<double>::infinity();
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

// Sec. VII-A candidates (score >= s_min, three consecutive consistent groups); updates map.consistentGroups.
std::vector<int> findLoopCandidates(Map &map, int keyframeId, const execution_context &context);

// Sec. VII-B: descriptor matches, geometric verification, then guided search with the estimated transform.
LoopGeometry computeLoopGeometry(const Map &map, int keyframeId, int candidateId, const execution_context &context);
// Fixed-scale Sim(3) refinement; the pose maps candidate-camera coordinates to current.
int refineLoopTransform(const Map &map, int keyframeId, int candidateId,
                        std::vector<int> &matchedLandmarkIds, Pose &T_current_candidate,
                        const execution_context &context);
// Checks the number, image distribution and alignment quality of the loop correspondences.
bool confirmLoopCandidate(const Map &map, int keyframeId, const LoopGeometry &geometry);

// Sec. VII-D Essential Graph: spanning tree, covisibility edges with >= 100 shared points, loop edges.
PoseGraph buildEssentialGraph(const Map &map, int currentId, int loopId,
                              const std::map<int, Pose> &nonCorrected, const std::map<int, Pose> &corrected,
                              const std::map<int, std::set<int>> &loopConnections);

// Moves every map point with the correction of its reference keyframe (Sec. VII-D).
void applyMapCorrection(Map &map, const std::map<int, Pose> &oldPoses, const std::map<int, Pose> &newPoses,
                        int currentKeyframeId, const execution_context &context);

// Sec. VII-C + VII-D: pose propagation, loop fusion, essential graph optimization.
LoopClosureResult correctLoop(Map &map, int keyframeId, const LoopGeometry &geometry,
                              const execution_context &context);

// Candidates are checked in parallel on the read-only map; checks may nest parallel_for on the same context.
LoopClosureResult runLoopClosing(Map &map, int keyframeId, const execution_context &context);

} // namespace slam
