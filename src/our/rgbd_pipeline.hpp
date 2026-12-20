#pragma once

#include "pose_estimation.hpp"
#include "mapping/integration_adapters.hpp"
#include "mapping/map_pipeline.hpp"
#include "pipeline_threads.hpp"

#include <cstddef>
#include <map>
#include <memory>
#include <optional>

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
    PipelineResult process(const cv::Mat &image, const cv::Mat &depth, double timestamp);
    const Map &map() const { return map_; }
    const pipeline_threads_t &threads() const { return threads_; }

  private:
    Pose recordedPose(size_t index) const;
    TrackingResult associateMap(const ::Frame &frame, const Pose &initialPose,
                                const std::vector<int> &seedIds, bool relocalized);

    PipelineConfig config_;
    pipeline_threads_t threads_;
    std::unique_ptr<execution_context> context_;               // map pool; the pointer keeps the class movable
    std::unique_ptr<execution_context> relocalizationContext_;
    Map map_;
    int nextFrameId_ = 0;
    std::optional<double> lastTimestamp_;
    std::optional<::Frame> previous_;
    size_t previousRecord_ = 0;
    std::vector<int> previousLandmarks_;
    std::map<int, ::Frame> keyframeImages_;
    bool wasLost_ = false;
};

} // namespace slam
