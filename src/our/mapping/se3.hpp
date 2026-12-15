#pragma once

#include <array>

#include "linalg.hpp"

namespace slam {

// T_ab maps frame b to frame a: x_a = R * x_b + t. Frame and keyframe poses are T_cw (world to camera).
struct Pose {
    Mat3 R = Mat3::identity();
    Vec3 t{};
};

constexpr Vec3 transformPoint(const Pose &T, const Vec3 &p) { return T.R * p + T.t; }
// composePose, inversePose, expSE3 and logSE3 call person 2's implementation (integration_adapters.hpp).
Pose composePose(const Pose &a, const Pose &b); // a * b
Pose inversePose(const Pose &T);
Vec3 cameraCenter(const Pose &T_cw); // camera origin in world coordinates

Mat3 expSO3(const Vec3 &omega);
Vec3 logSO3(const Mat3 &R);
// Twist order is [omega, upsilon] (rotation first, as g2o SE3Quat); increments apply on the left.
Pose expSE3(const Vec6 &xi);
Vec6 logSE3(const Pose &T);
Pose applyLeftIncrement(const Pose &T, const Vec6 &delta);

// rotationToQuaternion returns (x, y, z, w); quaternionToRotation takes (w, x, y, z). constexpr for tests.
constexpr std::array<double, 4> rotationToQuaternion(const Mat3 &R) {
    const double trace = R(0, 0) + R(1, 1) + R(2, 2);
    double w = 0.0, x = 0.0, y = 0.0, z = 0.0;
    if (trace > 0.0) {
        const double s = 0.5 / square_root(trace + 1.0);
        w = 0.25 / s;
        x = (R(2, 1) - R(1, 2)) * s;
        y = (R(0, 2) - R(2, 0)) * s;
        z = (R(1, 0) - R(0, 1)) * s;
    } else if (R(0, 0) > R(1, 1) && R(0, 0) > R(2, 2)) {
        const double s = 2.0 * square_root(1.0 + R(0, 0) - R(1, 1) - R(2, 2));
        w = (R(2, 1) - R(1, 2)) / s;
        x = 0.25 * s;
        y = (R(0, 1) + R(1, 0)) / s;
        z = (R(0, 2) + R(2, 0)) / s;
    } else if (R(1, 1) > R(2, 2)) {
        const double s = 2.0 * square_root(1.0 + R(1, 1) - R(0, 0) - R(2, 2));
        w = (R(0, 2) - R(2, 0)) / s;
        x = (R(0, 1) + R(1, 0)) / s;
        y = 0.25 * s;
        z = (R(1, 2) + R(2, 1)) / s;
    } else {
        const double s = 2.0 * square_root(1.0 + R(2, 2) - R(0, 0) - R(1, 1));
        w = (R(1, 0) - R(0, 1)) / s;
        x = (R(0, 2) + R(2, 0)) / s;
        y = (R(1, 2) + R(2, 1)) / s;
        z = 0.25 * s;
    }
    const double n = square_root(w * w + x * x + y * y + z * z);
    return {x / n, y / n, z / n, w / n};
}

constexpr Mat3 quaternionToRotation(double w, double x, double y, double z) {
    const double n = square_root(w * w + x * x + y * y + z * z);
    w /= n;
    x /= n;
    y /= n;
    z /= n;
    Mat3 R;
    R(0, 0) = 1 - 2 * (y * y + z * z);
    R(0, 1) = 2 * (x * y - w * z);
    R(0, 2) = 2 * (x * z + w * y);
    R(1, 0) = 2 * (x * y + w * z);
    R(1, 1) = 1 - 2 * (x * x + z * z);
    R(1, 2) = 2 * (y * z - w * x);
    R(2, 0) = 2 * (x * z - w * y);
    R(2, 1) = 2 * (y * z + w * x);
    R(2, 2) = 1 - 2 * (x * x + y * y);
    return R;
}

} // namespace slam
