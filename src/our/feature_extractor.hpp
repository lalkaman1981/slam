#pragma once
// ORB extraction and matching. The pyramid, FAST, Harris, BRIEF and matcher steps are in feature_extractor_internal.hpp.

#include <array>
#include <cstddef>
#include <unordered_map>
#include <utility>
#include <vector>
#include <opencv2/core.hpp>

constexpr int FAST_CORNER_THRESHOLD = 20;
constexpr int FAST_ARC_LENGTH = 12;
// Scale factor between pyramid levels. Defaults below were chosen with our_tune (tune_params.cpp)
// on TUM freiburg1_xyz and freiburg1_room, judged with depth and ground-truth poses.
constexpr double PYRAMID_SCALE = 1.3;
// Execution defaults, chosen from the benchmarks in parallel_extract/ (M3 Max, 640x480):
// NEON kernels plus 8 threads was the fastest setting; 14 threads was 4 to 7 % slower.
constexpr bool DEFAULT_USE_SIMD = true;
constexpr int DEFAULT_THREADS = 8;

using brief_desc_t = std::array<long long, 4>;

struct Candidate {
    float score;
    std::pair<int, int> coords;
    int level;
};

struct ORB_Descriptor {
    Candidate candidate;
    brief_desc_t descriptor;
    float orientation;
};

using orb_matches_t = std::unordered_map<size_t, size_t>;

// Tunable parameters of the feature extractor.
struct OrbParams {
    int fast_threshold = FAST_CORNER_THRESHOLD;  // intensity difference for the FAST segment test
    int fast_arc = FAST_ARC_LENGTH;              // contiguous circle pixels required
    int levels = 8;                              // pyramid levels
    double scale = PYRAMID_SCALE;                // scale factor between levels
    int top_k = 16000;                           // corners kept per image before grid selection (more than needed on purpose)
    int grid_side = 8;                           // grid cell size (level-0 pixels)
    int max_in_cell = 3;                         // keypoints kept per grid cell
    float harris_k = 0.05f;
    int harris_radius = 3;
    int blur_ksize = 7;                          // smoothing before BRIEF (odd)
    double blur_sigma = 2.0;

    // Execution options. They change only the speed, never the result.
    bool use_simd = DEFAULT_USE_SIMD;            // ARM NEON kernels (scalar fallback where NEON is not compiled in)
    int threads = DEFAULT_THREADS;               // threads used per call, caller included; 1 = single thread, 0 = all hardware threads
};

// Tunable parameters of the matcher.
struct MatchParams {
    int dist_thrs = 80;      // maximum Hamming distance of the best match
    double alpha = 0.85;     // ratio test: best < alpha * second best
    bool angle_check = false; // rotation consistency filter (cost more correct matches than it removed outliers)
    int angle_bins = 30;
    int angle_top_bins = 3;
    double angle_min_ratio = 0.1;
};


struct MapCandidate {
    ORB_Descriptor descriptor;
    float predicted_x;
    float predicted_y;
    int predicted_level = -1;
};

// Uses params.use_simd and params.threads (defaults: SIMD on, 8 threads). The output is
// bit-identical for every combination. Calls with the same (use_simd, threads) share one
// thread pool and are serialised; use threads = 1 when calling from several threads.
std::vector<ORB_Descriptor> extractFeatures(const cv::Mat& gray, const OrbParams& params = {});

// Convenience overload: default parameters with only the keypoint budget changed.
// Note that top_k is the number of corners kept before the grid selection, so the
// number of returned features is smaller.
std::vector<ORB_Descriptor> extractFeatures(const cv::Mat& gray, int top_k);

int hamming_distance(const brief_desc_t& desc1, const brief_desc_t& desc2);

// Level-local pixel -> level-0 pixel: coords * rescale, rounded.
std::pair<int, int> scale_coords(std::pair<int, int> coords, double rescale = PYRAMID_SCALE);

orb_matches_t match_frames(
    const std::vector<ORB_Descriptor>& features1,
    const std::vector<ORB_Descriptor>& features2,
    bool angle_check = false);

orb_matches_t match_frames(
    const std::vector<ORB_Descriptor>& features1,
    const std::vector<ORB_Descriptor>& features2,
    const MatchParams& params);

orb_matches_t match_frames(
    const cv::Mat& gray1,
    const cv::Mat& gray2,
    bool angle_check = false);

double score_keyframe_similarity(
    const std::vector<ORB_Descriptor>& a,
    const std::vector<ORB_Descriptor>& b);

orb_matches_t match_frame2map(
    const std::vector<ORB_Descriptor>& frame,
    const std::vector<MapCandidate>& candidates,
    float search_radius = 15.0f,
    int level_tolerance = 1,
    double scale = PYRAMID_SCALE,
    int dist_thrs = 100,
    double alpha = 0.9,
    bool angle_check = false);
