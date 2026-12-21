#pragma once

// Public API of the whole system: persons 1, 2 and 3 behind one class; their steps stay in the .cpp files.

#include "mapping/map_pipeline.hpp"
#include "pipeline_threads.hpp"

#include <cstddef>
#include <memory>
#include <opencv2/core/mat.hpp>

namespace slam {

struct PipelineConfig {
    CameraIntrinsics camera;
    // Thresholds for the upstream grid filter, which often returns far fewer than maxFeatures points.
    MapConfig mapping = [] {
        MapConfig config;
        config.minInitialPoints = 60;
        config.minTrackedPoints = 15;
        return config;
    }();
    // Serial: scalar extraction, one thread; SerialSimd: NEON, one thread; Parallel: a pool per part.
    ExecutionMode mode = ExecutionMode::Serial;
    // Parallel-mode threads per pool, caller included; 0 takes split_pipeline_threads().
    std::size_t threads = 0; // mapping pool
    std::size_t featureThreads = 0;
    std::size_t relocalizationThreads = 0;
    int maxFeatures = 1000;
    size_t relocalizationCandidates = 5;
};

struct PipelineResult {
    bool initialized = false;
    bool tracked = false;
    bool relocalized = false;
    size_t features = 0;
    size_t matches = 0;
    size_t inliers = 0;
    Pose T_cw;
    MapUpdateResult mapping;
    double featureSeconds = 0.0;
    double trackingSeconds = 0.0;       // includes relocalizationSeconds
    double relocalizationSeconds = 0.0;
    double mappingSeconds = 0.0;
};

// Takes registered RGB-D frames (depth CV_16UC1, 5000 units/m) with strictly increasing timestamps.
class RgbdPipeline {
  public:
    explicit RgbdPipeline(const PipelineConfig &config = {});
    RgbdPipeline(RgbdPipeline &&) noexcept;
    RgbdPipeline &operator=(RgbdPipeline &&) noexcept;
    ~RgbdPipeline();

    PipelineResult process(const cv::Mat &image, const cv::Mat &depth, double timestamp);
    [[nodiscard]] const Map &map() const;
    [[nodiscard]] const pipeline_threads_t &threads() const;

  private:
    struct State; // pools, map and the previous frame; defined in rgbd_pipeline.cpp
    std::unique_ptr<State> state_;
};

} // namespace slam
