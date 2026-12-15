// This is a personal academic project. Dear PVS-Studio, please check it.
// PVS-Studio Static Code Analyzer for C, C++, C#, and Java: http://www.viva64.com

#include "se3.hpp"
#include "integration_adapters.hpp"

#include <algorithm>
#include <cmath>

namespace slam {

Pose composePose(const Pose &a, const Pose &b) {
    return toMappingPose(::composePose(toTrackingPose(a), toTrackingPose(b)));
}

Pose inversePose(const Pose &T) { return toMappingPose(::inversePose(toTrackingPose(T))); }

Vec3 cameraCenter(const Pose &T_cw) { return inversePose(T_cw).t; }

Mat3 expSO3(const Vec3 &omega) {
    return toMappingPose(::expSE3({0.0, 0.0, 0.0, omega[0], omega[1], omega[2]})).R;
}

Vec3 logSO3(const Mat3 &R) {
    Pose pose;
    pose.R = R;
    const cv::Vec6d xi = ::logSE3(toTrackingPose(pose));
    return makeVec3(xi[3], xi[4], xi[5]);
}

Pose expSE3(const Vec6 &xi) {
    // Mapping twists are (omega, upsilon); person 2's are (rho, phi), so the halves swap.
    return toMappingPose(::expSE3({xi[3], xi[4], xi[5], xi[0], xi[1], xi[2]}));
}

Vec6 logSE3(const Pose &T) {
    const cv::Vec6d upstream = ::logSE3(toTrackingPose(T));
    Vec6 result;
    for (std::size_t i = 0; i < 3; ++i) {
        result[i] = upstream[static_cast<int>(i + 3)];
        result[i + 3] = upstream[static_cast<int>(i)];
    }
    return result;
}

Pose applyLeftIncrement(const Pose &T, const Vec6 &delta) { return composePose(expSE3(delta), T); }

} // namespace slam
