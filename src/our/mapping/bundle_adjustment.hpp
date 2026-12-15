#pragma once

#include <vector>

#include "execution_context.hpp"
#include "map.hpp"

namespace slam {

// Local bundle adjustment (ORB-SLAM Sec. VI-D): own Levenberg-Marquardt, Schur complement on the points.
struct BAObservation {
    std::size_t poseIndex = 0;
    std::size_t pointIndex = 0;
    Vec3 measured{}; // (u, v, u_right)
    bool hasDepth = false;
    double information = 1.0; // inverse sigma^2 of the keypoint's pyramid level
    int keyframeId = -1;
    int landmarkId = -1;
    bool active = true;
};

struct BAProblem {
    CameraIntrinsics camera;
    double chi2Mono = 5.991;
    double chi2Stereo = 7.815;
    std::vector<int> keyframeIds;
    std::vector<Pose> poses; // T_cw
    std::vector<bool> fixedPose;
    std::vector<int> landmarkIds;
    std::vector<Vec3> points; // world coordinates
    std::vector<BAObservation> observations;
};

struct ObservationResidual {
    Vec3 error{};
    Mat36 jacobianPose{}; // d error / d (left SE(3) increment), twist order [omega, upsilon]
    Mat3 jacobianPoint{};
    double chi2 = 0.0;
    bool inFront = false;
};

struct BAResult {
    int optimizedKeyframes = 0;
    int fixedKeyframes = 0;
    int optimizedPoints = 0;
    int observations = 0;
    double initialCost = 0.0;
    double finalCost = 0.0;
    int outliersRemoved = 0;
};

struct LandmarkRefinement {
    int landmarkId = -1;
    Vec3 position{};
    double initialChi2 = 0.0;
    double finalChi2 = 0.0;
    bool improved = false;
};

// ORB-SLAM2 RGB-D residual [u, v, u_R] = measured - projected, with u_R = u - bf / z (valid depth only).
ObservationResidual evaluateObservation(const Pose &T_cw, const Vec3 &point, const BAObservation &obs,
                                        const CameraIntrinsics &camera, bool withJacobians);
// Batch form; serial_simd evaluates observations in pairs.
void computeObservationResiduals(const BAProblem &problem, std::vector<ObservationResidual> &out,
                                 bool withJacobians, const execution_context &context);

// Sec. VI-D window: the keyframe, its covisible keyframes and their points are free; other observers fixed.
BAProblem buildLocalBAProblem(const Map &map, int keyframeId);
// Returns the final cost, Huber-weighted when robust is set.
double optimizeBAProblem(BAProblem &problem, int iterations, bool robust, const execution_context &context);

BAResult localBundleAdjustment(Map &map, int keyframeId, const execution_context &context);

// refineLandmark only computes (poses fixed); refineLandmarks writes to the map after all points finish.
LandmarkRefinement refineLandmark(const Map &map, int landmarkId, ExecutionMode mode);
int refineLandmarks(Map &map, const LocalMap &localMap, const execution_context &context);

// Mean reprojection error in pixels over all observations of the landmarks.
double meanReprojectionError(const Map &map, const std::vector<int> &landmarkIds);

} // namespace slam
