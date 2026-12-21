#include "rgbd_pipeline.hpp"
#include "mapping/integration_adapters.hpp"
#include "mapping/map.hpp"
#include "pose_estimation.hpp"
#include "processor.hpp"
#include "profiling.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <map>
#include <optional>
#include <set>
#include <stdexcept>
#include <thread>

namespace slam {
namespace {
using Clock = std::chrono::steady_clock;
double secondsSince(Clock::time_point start) {
    return std::chrono::duration<double>(Clock::now() - start).count();
}
PipelineConfig checkedConfig(const PipelineConfig &config) {
    const auto &c = config.camera;
    if (!std::isfinite(c.fx) || !std::isfinite(c.fy) || !std::isfinite(c.cx) || !std::isfinite(c.cy) ||
        c.fx <= 0 || c.fy <= 0 || c.width < 64 || c.height < 64 ||
        config.maxFeatures < static_cast<int>(MIN_INLIERS) || config.mapping.minInitialPoints < 3 ||
        !std::isfinite(c.bf) || c.bf <= 0)
        throw std::invalid_argument("Invalid camera or pipeline configuration");
    // The pyramid matches person 1's extractor at compile time (integration_adapters.cpp).
    return config;
}
pipeline_threads_t poolThreads(const PipelineConfig &config) {
    if (config.mode != ExecutionMode::Parallel) {
        if (config.threads > 1U || config.featureThreads > 1U || config.relocalizationThreads > 1U)
            throw std::invalid_argument("Only parallel mode can use more than one thread per pool");
        return {1U, 1U, 1U};
    }
    const pipeline_threads_t split = split_pipeline_threads(std::max(1U, std::thread::hardware_concurrency()));
    return {config.featureThreads == 0U ? split.features : config.featureThreads,
            config.relocalizationThreads == 0U ? split.relocalization : config.relocalizationThreads,
            config.threads == 0U ? split.mapping : config.threads};
}
::OrbParams extractorParams(const PipelineConfig &config, std::size_t threads) {
    ::OrbParams params;
    params.top_k = config.maxFeatures;
    params.use_simd = config.mode != ExecutionMode::Serial;
    params.threads = static_cast<int>(threads);
    return params;
}
} // namespace

struct RgbdPipeline::State {
    explicit State(const PipelineConfig &config);
    PipelineResult process(const cv::Mat &image, const cv::Mat &depth, double timestamp);
    Pose recordedPose(size_t index) const;
    TrackingResult associateMap(const ::Frame &frame, const Pose &initialPose, const std::vector<int> &seedIds,
                                bool relocalized);

    PipelineConfig config_;
    pipeline_threads_t threads_;
    execution_context context_; // map pool
    execution_context relocalizationContext_;
    Map map_;
    int nextFrameId_ = 0;
    std::optional<double> lastTimestamp_;
    std::optional<::Frame> previous_;
    size_t previousRecord_ = 0;
    std::vector<int> previousLandmarks_;
    std::map<int, ::Frame> keyframeImages_;
    bool wasLost_ = false;
};

RgbdPipeline::RgbdPipeline(const PipelineConfig &config) : state_(std::make_unique<State>(config)) {}
RgbdPipeline::RgbdPipeline(RgbdPipeline &&) noexcept = default;
RgbdPipeline &RgbdPipeline::operator=(RgbdPipeline &&) noexcept = default;
RgbdPipeline::~RgbdPipeline() = default;

PipelineResult RgbdPipeline::process(const cv::Mat &image, const cv::Mat &depth, double timestamp) {
    return state_->process(image, depth, timestamp);
}
const Map &RgbdPipeline::map() const { return state_->map_; }
const pipeline_threads_t &RgbdPipeline::threads() const { return state_->threads_; }

RgbdPipeline::State::State(const PipelineConfig &config)
    : config_(checkedConfig(config)), threads_(poolThreads(config_)),
      context_(config_.mode, threads_.mapping, "map worker"),
      relocalizationContext_(config_.mode, threads_.relocalization, "track worker"),
      map_(createMap(config_.camera, config_.mapping)) {}

Pose RgbdPipeline::State::recordedPose(size_t index) const {
    const auto &record = map_.frameRecords.at(index);
    Pose relative = record.T_cr;
    int id = record.referenceKeyframeId;
    while (map_.keyframes.at(id).bad) {
        relative = composePose(relative, map_.keyframes.at(id).T_cp);
        id = map_.keyframes.at(id).parentId;
    }
    return composePose(relative, map_.keyframes.at(id).T_cw);
}

TrackingResult RgbdPipeline::State::associateMap(const ::Frame &frame, const Pose &initialPose,
                                                 const std::vector<int> &seedIds, bool relocalized) {
    ZoneScopedN("associateMap");
    TrackingResult tracking;
    tracking.ok = true; // incoming pose has already passed upstream depth RANSAC
    tracking.T_cw = initialPose;
    tracking.relocalized = relocalized;
    tracking.landmarkIds.assign(frame.features.size(), -1);
    LocalMap local = selectLocalMap(map_, seedIds);
    if (local.keyframeIds.empty())
        local = selectLocalMap(map_, map_.keyframes.at(map_.lastKeyframeId).landmarkIds);
    tracking.referenceKeyframeId = local.referenceKeyframeId;
    const auto visible = findVisibleLandmarks(map_, local, initialPose, map_.camera, context_);
    std::vector<MapCandidate> candidates;
    std::vector<Vec3> points;
    std::vector<int> ids;
    for (const auto &view : visible) {
        const auto &lm = map_.landmarks.at(view.landmarkId);
        ORB_Descriptor descriptor{};
        descriptor.descriptor = toTrackingDescriptor(lm.descriptor);
        descriptor.candidate.level = view.predictedLevel;
        // A representative point has no camera orientation, so angle filtering is off; geometry decides.
        candidates.push_back(
            {descriptor, static_cast<float>(view.u), static_cast<float>(view.v), view.predictedLevel});
        points.push_back(lm.position);
        ids.push_back(view.landmarkId);
        tracking.visibleLandmarkIds.push_back(view.landmarkId);
    }
    const auto projectedMatches =
        ::match_frame2map(frame.features, candidates, 15.0f, 1, 1.3, 80, 0.8, false);
    // Carry verified frame-to-frame associations forward; rematching loses observations to the ratio test.
    orb_matches_t matches;
    std::set<int> usedLandmarks;
    for (size_t feature = 0; feature < seedIds.size(); ++feature) {
        const int id = resolveLandmarkId(map_, seedIds[feature]);
        if (id < 0 || !usedLandmarks.insert(id).second) continue;
        auto it = std::find(ids.begin(), ids.end(), id);
        if (it == ids.end()) {
            matches.emplace(feature, points.size());
            points.push_back(map_.landmarks.at(id).position);
            ids.push_back(id);
        } else
            matches.emplace(feature, static_cast<size_t>(it - ids.begin()));
    }
    for (const auto &[feature, point] : projectedMatches) {
        if (matches.count(feature) == 0 && usedLandmarks.insert(ids.at(point)).second)
            matches.emplace(feature, point);
    }
    const auto K = toCameraMatrix(map_.camera);
    const auto observations = ::buildMapObservations(frame, points, matches);
    const auto refined = ::refinePose(observations, initialPose, K, config_.mode);
    if (refined && refined->numInliers >= MIN_INLIERS) tracking.T_cw = refined->T_cw;

    // Only geometrically verified map matches may become persistent observations.
    const Pose &T = tracking.T_cw;
    for (const auto &[feature, point] : matches) {
        const auto &f = frame.features.at(feature);
        const double scale = std::pow(1.3, f.candidate.level);
        const Vec2 pixel{{f.candidate.coords.first * scale, f.candidate.coords.second * scale}};
        const Vec3 pc = ::transformPoints(std::span<const Vec3>(&points.at(point), 1), T).front();
        const auto projected = ::project(pc, K);
        if (!projected) continue;
        const Vec2 error = *projected - pixel;
        if (std::sqrt(error[0] * error[0] + error[1] * error[1]) > HUBER_DELTA * scale) continue;
        const auto measuredDepth = ::readValidDepth(frame, {cvRound(pixel[0]), cvRound(pixel[1])});
        if (measuredDepth && std::abs(pc[2] - *measuredDepth) > std::max(0.05, 0.02 * *measuredDepth))
            continue;
        tracking.landmarkIds.at(feature) = ids.at(point);
    }
    return tracking;
}

PipelineResult RgbdPipeline::State::process(const cv::Mat &image, const cv::Mat &depth, double timestamp) {
    ZoneScopedN("frame");
    if (image.empty() || image.depth() != CV_8U ||
        (image.channels() != 1 && image.channels() != 3 && image.channels() != 4) ||
        depth.type() != CV_16UC1 || image.size() != depth.size() || image.cols != map_.camera.width ||
        image.rows != map_.camera.height)
        throw std::invalid_argument(
            "Expected calibrated-size 8-bit RGB/gray and registered 16-bit depth images");
    if (!std::isfinite(timestamp) || (lastTimestamp_ && timestamp <= *lastTimestamp_))
        throw std::invalid_argument("Frame timestamps must be finite and strictly increasing");
    lastTimestamp_ = timestamp;
    PipelineResult result;
    auto start = Clock::now();
    ::Frame frame = [&] {
        ZoneScopedN("stage: extract");
        return ::Frame{::extractFeatures(::prepare_image(image), extractorParams(config_, threads_.features)),
                       depth.clone()};
    }();
    result.features = frame.features.size();
    const auto mapped = toMappingFrame(frame, nextFrameId_++, timestamp, map_.camera);
    result.featureSeconds = secondsSince(start);

    TrackingResult tracking;
    if (!map_.keyframes.empty()) {
        ZoneScopedN("stage: track");
        start = Clock::now();
        TrackResult pose;
        std::vector<int> seedIds(frame.features.size(), -1);
        if (previous_ && !wasLost_) {
            const auto matches = ::match_frames(previous_->features, frame.features);
            result.matches = matches.size();
            pose = ::trackFrame(frame, *previous_, recordedPose(previousRecord_), matches, {},
                                {}, toCameraMatrix(map_.camera), config_.mode);
            for (const auto &[ref, current] : pose.inlierMatches) {
                if (ref < previousLandmarks_.size()) seedIds.at(current) = previousLandmarks_[ref];
            }
        }
        if (pose.status == TrackingStatus::LOST) {
            ZoneScopedN("relocalize");
            const auto relocalizationStart = Clock::now();
            std::vector<std::pair<double, int>> scores;
            std::vector<const ::Frame *> cachedFrames;
            for (const auto &[id, cached] : keyframeImages_) {
                if (!map_.keyframes.at(id).bad) {
                    scores.emplace_back(0.0, id);
                    cachedFrames.push_back(&cached);
                }
            }
            // Each keyframe's score goes to its own slot, so the ranking below is the same for any thread count.
            relocalizationContext_.parallel_for(
                scores.size(), 1, [&scores, &cachedFrames, &frame](std::size_t begin, std::size_t end) {
                    for (std::size_t i = begin; i < end; ++i)
                        scores[i].first = ::score_keyframe_similarity(frame.features, cachedFrames[i]->features);
                });
            std::sort(scores.begin(), scores.end(), [](const auto &a, const auto &b) {
                return a.first > b.first || (a.first == b.first && a.second < b.second);
            });
            for (size_t i = 0; i < std::min(scores.size(), config_.relocalizationCandidates); ++i) {
                const int id = scores[i].second;
                const auto &cached = keyframeImages_.at(id);
                const auto matches = ::match_frames(cached.features, frame.features);
                const RelocalizationCandidate candidate{cached, map_.keyframes.at(id).T_cw, matches};
                const auto recovered = ::relocalizeFrame(frame, {&candidate, 1}, toCameraMatrix(map_.camera), config_.mode);
                if (recovered.status != TrackingStatus::OK ||
                    recovered.inlierMatches.size() <= pose.inlierMatches.size())
                    continue;
                pose = recovered;
                result.matches = matches.size();
                result.relocalized = true;
                std::fill(seedIds.begin(), seedIds.end(), -1);
                for (const auto &[ref, current] : recovered.inlierMatches)
                    seedIds.at(current) = map_.keyframes.at(id).landmarkIds.at(ref);
            }
            result.relocalizationSeconds = secondsSince(relocalizationStart);
        }
        result.inliers = pose.inlierMatches.size();
        if (pose.status == TrackingStatus::OK)
            tracking = associateMap(frame, pose.T_cw, seedIds, result.relocalized);
        result.trackingSeconds = secondsSince(start);
    }

    start = Clock::now();
    result.mapping = [&] {
        ZoneScopedN("stage: map");
        return updateMap(map_, mapped, tracking, context_);
    }();
    result.mappingSeconds = secondsSince(start);
    result.initialized = result.mapping.initialized;
    result.tracked = result.initialized || tracking.ok;
    if (result.tracked) {
        previous_ = std::move(frame);
        previousRecord_ = map_.frameRecords.size() - 1;
        result.T_cw = recordedPose(previousRecord_);
        previousLandmarks_ = result.mapping.keyframeInserted
                                 ? map_.keyframes.at(result.mapping.keyframeId).landmarkIds
                                 : tracking.landmarkIds;
        if (result.mapping.keyframeInserted) keyframeImages_[result.mapping.keyframeId] = *previous_;
        for (auto it = keyframeImages_.begin(); it != keyframeImages_.end();) {
            if (map_.keyframes.at(it->first).bad)
                it = keyframeImages_.erase(it);
            else
                ++it;
        }
    }
    wasLost_ = !result.tracked;
    FrameMark;
    return result;
}

} // namespace slam
