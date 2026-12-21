// This is a personal academic project. Dear PVS-Studio, please check it.
// PVS-Studio Static Code Analyzer for C, C++, C#, and Java: http://www.viva64.com

#include "se3.hpp"
#include "../pose_estimation.hpp"

namespace slam {

Vec3 cameraCenter(const Pose &T_cw) { return inversePose(T_cw).t; }

Mat3 expSO3(const Vec3 &omega) { return ::expSE3(Vec6{{0.0, 0.0, 0.0, omega[0], omega[1], omega[2]}}).R; }

Vec3 logSO3(const Mat3 &R) {
    const Vec6 xi = ::logSE3(Pose{R, Vec3{}});
    return makeVec3(xi[3], xi[4], xi[5]);
}

// Mapping twists are (omega, upsilon); person 2's are (rho, phi), so the halves swap.
Pose expSE3(const Vec6 &xi) { return ::expSE3(Vec6{{xi[3], xi[4], xi[5], xi[0], xi[1], xi[2]}}); }

Vec6 logSE3(const Pose &T) {
    const Vec6 upstream = ::logSE3(T);
    return Vec6{{upstream[3], upstream[4], upstream[5], upstream[0], upstream[1], upstream[2]}};
}

Pose applyLeftIncrement(const Pose &T, const Vec6 &delta) { return composePose(expSE3(delta), T); }

} // namespace slam
