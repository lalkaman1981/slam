#include "parallel_extractor.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <numeric>
#include <stdexcept>
#include <opencv2/imgproc.hpp>

#include "feature_extractor_internal.hpp"
#include "kernels.hpp"
#include "mapping/execution_context.hpp"

namespace pe {

namespace {

constexpr int kFastBandRows = 32;
constexpr int kSobelBandRows = 32;
constexpr std::size_t kHarrisChunk = 1024;
constexpr std::size_t kOrientChunk = 256;
constexpr std::size_t kBriefChunk = 128;

// Splits [lo, hi) into bands of about max_rows rows with equal sizes.
std::vector<std::pair<int, int>> split_rows(int lo, int hi, int max_rows) {
    std::vector<std::pair<int, int>> bands;
    if (hi <= lo) return bands;
    const int n = (hi - lo + max_rows - 1) / max_rows;
    for (int i = 0; i < n; ++i) bands.emplace_back(lo + (hi - lo) * i / n, lo + (hi - lo) * (i + 1) / n);
    return bands;
}

struct Band {
    int level, y0, y1;
};

class Stopwatch {
public:
    Stopwatch() : last_(Clock::now()), start_(last_) {}
    double lap() {
        const auto now = Clock::now();
        const double ms = std::chrono::duration<double, std::milli>(now - last_).count();
        last_ = now;
        return ms;
    }
    double total() const { return std::chrono::duration<double, std::milli>(Clock::now() - start_).count(); }

private:
    using Clock = std::chrono::steady_clock;
    Clock::time_point last_, start_;
};

}  // namespace

ParallelExtractor::ParallelExtractor(ExtractOptions options)
    : options_(options),
      pool_(std::make_unique<slam::execution_context>(slam::ExecutionMode::Parallel,
                                                      std::max(options.threads, 1U), "extract worker")) {}

ParallelExtractor::~ParallelExtractor() = default;

std::vector<ORB_Descriptor> ParallelExtractor::extract(const cv::Mat& gray, const OrbParams& params,
                                                       StageTimes* times) {
    ZoneScopedN("ParallelExtractor::extract");
    if (gray.empty() || gray.type() != CV_8UC1)
        throw std::invalid_argument("gray must be a non-empty CV_8UC1 image");
    if (params.levels < 1) throw std::invalid_argument("levels must be bigger than 0");
    if (params.scale <= 1.0) throw std::invalid_argument("scale must be > 1");

    const bool simd = options_.simd;
    const slam::execution_context& pool = *pool_;
    auto run = [&](const char* stage, std::size_t n, auto&& fn) {
        ZoneTransientN(stage_zone, stage, true);  // transient: the name is a runtime string
        pool.parallel_for(n, 1, [&fn](std::size_t begin, std::size_t end) {  // grain 1: tasks are claimed one by one
            for (std::size_t i = begin; i < end; ++i) fn(i);
        });
    };
    StageTimes t;
    Stopwatch watch;

    // 1. Pyramid: every level is resized from the full-resolution image, so levels are independent.
    int level_count = 1;
    for (int i = 1; i < params.levels; ++i) {
        const double s = 1.0 / std::pow(params.scale, i);
        if (static_cast<int>(std::lround(gray.rows * s)) < 1 || static_cast<int>(std::lround(gray.cols * s)) < 1) break;
        ++level_count;
    }
    pyramid_t pyramid(level_count);
    pyramid[0] = gray;
    run("extract: pyramid", static_cast<std::size_t>(level_count - 1), [&](std::size_t i) {
        const int level = static_cast<int>(i) + 1;
        const double s = 1.0 / std::pow(params.scale, level);
        const cv::Size size(static_cast<int>(std::lround(gray.cols * s)), static_cast<int>(std::lround(gray.rows * s)));
        cv::resize(gray, pyramid[level], size, 0, 0, cv::INTER_AREA);
    });
    t.pyramid = watch.lap();

    // 2. FAST corners, row bands of every level are separate tasks, merged in band order.
    std::vector<Band> fast_bands;
    for (int l = 0; l < level_count; ++l)
        for (auto [y0, y1] : split_rows(PATCH_BORDER, pyramid[l].rows - PATCH_BORDER, kFastBandRows))
            fast_bands.push_back({l, y0, y1});
    std::vector<level_corner_t> parts(fast_bands.size());
    run("extract: FAST", fast_bands.size(), [&](std::size_t i) {
        const Band& b = fast_bands[i];
        fast_scan(pyramid[b.level], b.y0, b.y1, params.fast_threshold, params.fast_arc, simd, parts[i]);
    });
    pyramid_corners_t corners(level_count);
    for (std::size_t i = 0; i < fast_bands.size(); ++i) {
        auto& dst = corners[fast_bands[i].level];
        dst.insert(dst.end(), parts[i].begin(), parts[i].end());
    }
    t.fast = watch.lap();

    // 3. Harris: Sobel maps by row bands, then window sums per corner chunk.
    std::vector<cv::Mat> ix(level_count), iy(level_count);
    std::vector<Band> sobel_bands;
    for (int l = 0; l < level_count; ++l) {
        ix[l].create(pyramid[l].size(), CV_16SC1);
        iy[l].create(pyramid[l].size(), CV_16SC1);
        for (auto [y0, y1] : split_rows(1, pyramid[l].rows - 1, kSobelBandRows)) sobel_bands.push_back({l, y0, y1});
    }
    run("extract: Sobel", sobel_bands.size(), [&](std::size_t i) {
        const Band& b = sobel_bands[i];
        sobel_rows(pyramid[b.level], b.y0, b.y1, ix[b.level], iy[b.level], simd);
    });
    level_scores_t scores(level_count);
    struct Chunk {
        int level;
        std::size_t begin, end;
    };
    std::vector<Chunk> harris_chunks;
    for (int l = 0; l < level_count; ++l) {
        scores[l].resize(corners[l].size());
        for (std::size_t b = 0; b < corners[l].size(); b += kHarrisChunk)
            harris_chunks.push_back({l, b, std::min(b + kHarrisChunk, corners[l].size())});
    }
    run("extract: Harris", harris_chunks.size(), [&](std::size_t i) {
        const Chunk& c = harris_chunks[i];
        harris_scores(ix[c.level], iy[c.level], corners[c.level], c.begin, c.end, params.harris_radius,
                      params.harris_k, scores[c.level].data(), simd);
    });
    t.harris = watch.lap();

    // 4. Selection: top-k per level in parallel, then the grid filter (sequential, order matters).
    const float scale_f = static_cast<float>(params.scale);
    std::vector<std::vector<Candidate>> per_level(level_count);
    run("extract: top-k", static_cast<std::size_t>(level_count), [&](std::size_t li) {
        const int l = static_cast<int>(li);
        const auto& sc = scores[l];
        const std::size_t n = std::min(sc.size(), static_cast<std::size_t>(std::max(0, scale_k(l, params.top_k, level_count, scale_f))));
        std::vector<std::size_t> order(sc.size());
        std::iota(order.begin(), order.end(), std::size_t{0});
        std::partial_sort(order.begin(), order.begin() + n, order.end(),
                          [&](std::size_t a, std::size_t b) { return sc[a] > sc[b]; });
        per_level[l].reserve(n);
        for (std::size_t i = 0; i < n; ++i) per_level[l].push_back(Candidate{sc[order[i]], corners[l][order[i]], l});
    });
    std::vector<Candidate> all;
    for (auto& v : per_level) all.insert(all.end(), v.begin(), v.end());
    std::vector<Candidate> candidates;
    {
        ZoneScopedN("extract: grid filter (sequential)");
        candidates = select_keypoints_by_grid(all, params.grid_side, params.max_in_cell, scale_f);
    }
    t.select = watch.lap();

    // 5. Orientation
    std::vector<float> orientations(candidates.size());
    run("extract: orientation", (candidates.size() + kOrientChunk - 1) / kOrientChunk, [&](std::size_t c) {
        const std::size_t end = std::min((c + 1) * kOrientChunk, candidates.size());
        for (std::size_t i = c * kOrientChunk; i < end; ++i) {
            const Candidate& cand = candidates[i];
            orientations[i] = orientation(pyramid[cand.level], cand.coords.first, cand.coords.second, simd);
        }
    });
    t.orient = watch.lap();

    // 6. Gaussian smoothing, one task per level. Row bands are not used here: OpenCV's blur is
    //    not bit-identical when applied to image tiles (differences of +-1 grey level appear),
    //    and smoothing is only about 2 % of the time.
    pyramid_t smoothed(level_count);
    run("extract: blur", static_cast<std::size_t>(level_count), [&](std::size_t l) {
        cv::GaussianBlur(pyramid[l], smoothed[l], cv::Size(params.blur_ksize, params.blur_ksize), params.blur_sigma);
    });
    t.blur = watch.lap();

    // 7. BRIEF
    std::vector<BriefOffsets> offsets;
    offsets.reserve(level_count);
    for (int l = 0; l < level_count; ++l) offsets.push_back(make_brief_offsets(static_cast<int>(smoothed[l].step[0])));
    std::vector<ORB_Descriptor> result(candidates.size());
    run("extract: BRIEF", (candidates.size() + kBriefChunk - 1) / kBriefChunk, [&](std::size_t c) {
        const std::size_t end = std::min((c + 1) * kBriefChunk, candidates.size());
        for (std::size_t i = c * kBriefChunk; i < end; ++i) {
            const Candidate& cand = candidates[i];
            const uchar* center = smoothed[cand.level].ptr<uchar>(cand.coords.second) + cand.coords.first;
            result[i] = ORB_Descriptor{cand, brief(center, offsets[cand.level], simd), orientations[i]};
        }
    });
    t.brief = watch.lap();
    t.total = watch.total();
    if (times) *times = t;
    return result;
}

}  // namespace pe
