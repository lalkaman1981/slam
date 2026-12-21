#pragma once
// Hot loops of the ORB extractor, each in a scalar and an ARM NEON version.
// Both versions return bit-identical results (integer arithmetic, same float expression).
#include <array>
#include <vector>
#include <opencv2/core.hpp>

#include "compile_time.hpp"
#include "feature_extractor_internal.hpp"

namespace pe {

// True if this build has NEON kernels (AArch64). Otherwise `simd=true` falls back to scalar.
bool simd_compiled();

// FAST segment test for rows [y0, y1) (y0 >= PATCH_BORDER, y1 <= rows - PATCH_BORDER).
// Appends corners in row-major order.
void fast_scan(const cv::Mat& img, int y0, int y1, int threshold, int arc, bool simd, level_corner_t& out);

// Sobel derivatives (CV_16SC1) for output rows [y0, y1), 1 <= y0, y1 <= rows - 1, columns 1..cols-2.
void sobel_rows(const cv::Mat& img, int y0, int y1, cv::Mat& ix, cv::Mat& iy, bool simd);

// Harris response for corners [begin, end): window sums of Ix^2, Iy^2, IxIy, then A*C - B^2 - k*(A+C)^2.
void harris_scores(const cv::Mat& ix, const cv::Mat& iy, const level_corner_t& corners,
                   std::size_t begin, std::size_t end, int radius, float k, float* out, bool simd);

// Intensity-centroid orientation (radians), circle of radius 15.
float orientation(const cv::Mat& img, int x, int y, bool simd);

// BRIEF: byte offsets of the 256 point pairs relative to the keypoint, for a given row step.
// The pattern is the compile-time table ct::kBriefPattern.
struct BriefOffsets {
    std::array<int, ct::kBriefPairs> a, b;
};
BriefOffsets make_brief_offsets(int step, const ct::BriefPattern& pattern = ct::kBriefPattern);
brief_desc_t brief(const uchar* center, const BriefOffsets& offsets, bool simd);

}  // namespace pe
