#pragma once

#include <algorithm>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

#include <opencv2/core.hpp>
#include <opencv2/imgcodecs.hpp>

#include "options_parser.h"
#include "time_measurements.cpp"

#include "execution_context.hpp"
#include "execution_mode.hpp"
#include "pipeline_threads.hpp"
#include "pose_estimation_internal.hpp"

#ifdef BENCH_OPENCV
#include <cfloat>
#include <opencv2/calib3d.hpp>
#include <opencv2/core/affine.hpp>
#endif

// every operation is built once per variant (see bench/CMakeLists.txt):
// <op>_serial, <op>_simd and <op>_parallel run our code in that execution mode, <op>_opencv
// runs the OpenCV counterpart. BENCHMARK.md lists how the methods differ.
#if defined(BENCH_SIMD)
constexpr slam::ExecutionMode bench_mode = slam::ExecutionMode::SerialSimd;
#elif defined(BENCH_PARALLEL)
constexpr slam::ExecutionMode bench_mode = slam::ExecutionMode::Parallel;
#else
constexpr slam::ExecutionMode bench_mode = slam::ExecutionMode::Serial;
#endif

// serial: scalar extractor on one thread; simd: NEON on one thread; parallel: NEON on the pipeline's share
inline OrbParams bench_orb_params(int top_k) {
    OrbParams params;
    params.top_k = top_k;
#if defined(BENCH_PARALLEL)
    params.threads = static_cast<int>(
        slam::split_pipeline_threads(std::max(1U, std::thread::hardware_concurrency())).features);
#elif defined(BENCH_SIMD)
    params.use_simd = true;
    params.threads = 1;
#else
    params.use_simd = false;
    params.threads = 1;
#endif
    return params;
}

// results go here after the measurement, so the compiler cannot drop the measured work
inline long long sink = 0;

inline long long micro(double value) { return static_cast<long long>(value * 1e6); }

// starts the extractor pool before the timer (parallel variant only)
inline void start_extractor_pool([[maybe_unused]] const cv::Mat& gray) {
#if defined(BENCH_PARALLEL)
    const cv::Mat crop = gray(cv::Rect(0, 0, std::min(gray.cols, 256), std::min(gray.rows, 256))).clone();
    sink = sink + static_cast<long long>(extractFeatures(crop, bench_orb_params(1000)).size());
#endif
}

#ifdef BENCH_OPENCV
// OpenCV copies of our matrices, for the OpenCV variants
inline cv::Matx33d to_cv(const slam::Mat3& m) {
    return {m(0, 0), m(0, 1), m(0, 2), m(1, 0), m(1, 1), m(1, 2), m(2, 0), m(2, 1), m(2, 2)};
}
inline cv::Point3d to_cv(const slam::Vec3& v) { return {v[0], v[1], v[2]}; }
inline cv::Point2d to_cv(const slam::Vec2& v) { return {v[0], v[1]}; }
inline slam::Pose from_cv(const cv::Affine3d& a) {
    slam::Pose pose;
    for (std::size_t r = 0; r < 3; ++r) {
        pose.t[r] = a.translation()[static_cast<int>(r)];
        for (std::size_t c = 0; c < 3; ++c) pose.R(r, c) = a.rotation()(static_cast<int>(r), static_cast<int>(c));
    }
    return pose;
}

// cv::estimateAffine3D fits a 12-dof affine; its 3x3 part is projected to the closest
// rotation (SVD) and becomes the starting pose of cv::solvePnPRefineLM
inline void rigid_from_affine(const cv::Mat& affine, cv::Mat& rvec, cv::Mat& tvec) {
    const cv::SVD svd(affine(cv::Rect(0, 0, 3, 3)));
    cv::Mat R = svd.u * svd.vt;
    if (cv::determinant(R) < 0) R = svd.u * cv::Mat::diag((cv::Mat_<double>(3, 1) << 1, 1, -1)) * svd.vt;
    cv::Rodrigues(R, rvec);
    tvec = affine.col(3).clone();
}

// the same iteration cap as refinePose
inline cv::TermCriteria refine_criteria() {
    return {cv::TermCriteria::COUNT + cv::TermCriteria::EPS, REFINE_MAX_ITERATIONS, FLT_EPSILON};
}
#endif

// a synthetic RGB-D sequence: manifest line "side fx fy cx cy depth_scale frames",
// then one line "gray.png depth.png" per frame, paths relative to the manifest
struct Sequence {
    int side = 0;
    slam::Mat3 K;
    double depth_scale = 0.0;
    std::vector<cv::Mat> gray;
    std::vector<cv::Mat> depth;
};

inline Sequence read_sequence(const std::string& path) {
    std::ifstream file(path);
    Sequence sequence;
    double fx, fy, cx, cy;
    int frames;
    if (!(file >> sequence.side >> fx >> fy >> cx >> cy >> sequence.depth_scale >> frames))
        throw std::runtime_error("bad sequence manifest " + path);
    sequence.K = slam::Mat3{{fx, 0, cx, 0, fy, cy, 0, 0, 1}};
    const auto folder = std::filesystem::path(path).parent_path();
    std::string gray, depth;
    for (int i = 0; i < frames && file >> gray >> depth; ++i) {
        sequence.gray.push_back(cv::imread((folder / gray).string(), cv::IMREAD_GRAYSCALE));
        sequence.depth.push_back(cv::imread((folder / depth).string(), cv::IMREAD_ANYDEPTH));
        if (sequence.gray.back().empty() || sequence.depth.back().type() != CV_16UC1)
            throw std::runtime_error("cannot read frame " + std::to_string(i) + " of " + path);
    }
    if (static_cast<int>(sequence.gray.size()) != frames) throw std::runtime_error("missing frames in " + path);
    return sequence;
}

// pose input: "fx fy cx cy", then "N" and N lines "ax ay az bx by bz" (3D-3D pairs),
// then "M" and M lines "X Y Z u v" (3D-2D observations of the second camera)
struct PoseInput {
    slam::Mat3 K;
    std::vector<PointPair3D> pairs;
    std::vector<MapObservation> observations;
};

inline PoseInput read_pose_input(const std::string& path) {
    std::ifstream file(path);
    PoseInput input;
    double fx, fy, cx, cy;
    size_t n, m;
    if (!(file >> fx >> fy >> cx >> cy >> n)) throw std::runtime_error("bad pose input " + path);
    input.K = slam::Mat3{{fx, 0, cx, 0, fy, cy, 0, 0, 1}};
    for (size_t i = 0; i < n; ++i) {
        PointPair3D p;
        file >> p.a[0] >> p.a[1] >> p.a[2] >> p.b[0] >> p.b[1] >> p.b[2];
        p.idxA = p.idxB = i;
        input.pairs.push_back(p);
    }
    file >> m;
    for (size_t i = 0; i < m; ++i) {
        MapObservation o;
        file >> o.pointWorld[0] >> o.pointWorld[1] >> o.pointWorld[2] >> o.pixel[0] >> o.pixel[1];
        input.observations.push_back(o);
    }
    if (!file) throw std::runtime_error("truncated pose input " + path);
    return input;
}

// linear system, binary: int64 n, then n*n doubles (row-major A), then n doubles (b)
struct LinearSystem {
    size_t n = 0;
    std::vector<double> A;
    std::vector<double> b;
};

inline LinearSystem read_system(const std::string& path) {
    std::ifstream file(path, std::ios::binary);
    std::int64_t n = 0;
    file.read(reinterpret_cast<char*>(&n), sizeof n);
    if (!file || n <= 0) throw std::runtime_error("bad system file " + path);
    LinearSystem system;
    system.n = static_cast<size_t>(n);
    system.A.resize(system.n * system.n);
    system.b.resize(system.n);
    file.read(reinterpret_cast<char*>(system.A.data()), static_cast<std::streamsize>(system.A.size() * sizeof(double)));
    file.read(reinterpret_cast<char*>(system.b.data()), static_cast<std::streamsize>(system.b.size() * sizeof(double)));
    if (!file) throw std::runtime_error("truncated system file " + path);
    return system;
}
