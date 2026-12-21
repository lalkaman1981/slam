#pragma once
// Steps of extractFeatures and match_frames, for feature_extractor.cpp, parallel_extractor.cpp and kernels.cpp.

#include "feature_extractor.hpp"

#include <array>
#include <cstddef>
#include <optional>
#include <utility>
#include <vector>
#include <opencv2/core.hpp>

constexpr size_t INIT_CORNERS = 128;
constexpr size_t RESERVED_CANDIDATES_INIT = 100;
// Candidates stay this far from the border (orientation radius / BRIEF patch half-size is 15).
constexpr int PATCH_BORDER = 16;
constexpr int DESC_SIZE = 4;

using pyramid_t = std::vector<cv::Mat>;
using pyramid_level_t = cv::Mat;
using level_corner_t = std::vector<std::pair<int, int>>;
using pyramid_corners_t = std::vector<level_corner_t>;
using candidates_scores_t = std::vector<float>;
using level_scores_t = std::vector<candidates_scores_t>;

pyramid_t build_pyramid(const cv::Mat& gray,
    int level_num = 8, double scale_factor = PYRAMID_SCALE);

pyramid_corners_t detect_fast_corners(
    const pyramid_t& pyramid,
    int threshold = FAST_CORNER_THRESHOLD,
    int arc_length = FAST_ARC_LENGTH);

candidates_scores_t evaluate_level(
    const level_corner_t& level_candidates,
    const pyramid_level_t& level,
    const int radius = 3,
    const float k = 0.05f);

level_scores_t get_corners_scores(
    const pyramid_corners_t& pyramid_candidates,
    const pyramid_t& pyramid,
    int radius = 3,
    float k = 0.05f);

int scale_k(
    int curr_level,
    int top_k = 100,
    int level_num = 8,
    float scale = static_cast<float>(PYRAMID_SCALE));

std::vector<Candidate> select_keypoints_by_grid(
    const std::vector<Candidate>& candidates,
    int grid_side = 8,
    int max_in_cell = 3,
    double scale = PYRAMID_SCALE);

std::vector<Candidate> create_valid_candidates(
    const pyramid_corners_t& pyramid_candidates,
    const level_scores_t& pyramid_scores,
    int top_k = 100,
    float scale = static_cast<float>(PYRAMID_SCALE),
    int grid_side = 8,
    int max_in_cell = 3);

float compute_orientation(
    const cv::Mat& image,
    const std::pair<int, int>& point);

std::vector<float> get_orientations(
    const pyramid_t& pyramid,
    const std::vector<Candidate>& candidates);

// 256 sample pairs (x1, y1, x2, y2), relative to the patch centre, for a given patch size.
const std::vector<std::array<int, 4>>& get_brief_pattern(int kernel_size);

brief_desc_t compute_brief_descriptor(
    pyramid_level_t level,
    std::pair<int, int> point,
    int kernel_size = 31);

std::vector<brief_desc_t> get_descriptors(
    const pyramid_t& pyramid,
    const std::vector<Candidate>& candidates);

std::vector<ORB_Descriptor> create_orb_descs(
    const std::vector<Candidate>& candidates,
    const std::vector<brief_desc_t>& descriptors,
    const std::vector<float>& orientations);

// Original single-threaded scalar implementation, kept as the reference for tests and benchmarks.
std::vector<ORB_Descriptor> extractFeaturesReference(const cv::Mat& gray, const OrbParams& params = {});

bool filter_descriptor_matches(
    int dist1, int dist2,
    int dist_thrs = 80,
    double alpha = 0.85);

std::optional<size_t> find_two_nearest(
    const ORB_Descriptor& query,
    const std::vector<ORB_Descriptor>& candidates,
    int dist_thrs = 80,
    double alpha = 0.85);

orb_matches_t get_matches(
    const std::vector<ORB_Descriptor>& orb_descriptors_query,
    const std::vector<ORB_Descriptor>& orb_descriptors_key,
    int dist_thrs = 80,
    double alpha = 0.85);

orb_matches_t mutual_check(
    const orb_matches_t& matches12,
    const orb_matches_t& matches21);


orb_matches_t filter_matches_by_angle(
    const orb_matches_t& matches,
    const std::vector<float>& angles_query,
    const std::vector<float>& angles_key,
    int bins = 30,
    int top_bins = 3,
    double min_ratio = 0.1);

orb_matches_t filter_matches_by_angle(
    const orb_matches_t& matches,
    const std::vector<ORB_Descriptor>& features_query,
    const std::vector<ORB_Descriptor>& features_key,
    int bins = 30,
    int top_bins = 3,
    double min_ratio = 0.1);
