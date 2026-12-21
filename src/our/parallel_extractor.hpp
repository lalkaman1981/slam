#pragma once
// ORB feature extraction with optional SIMD (ARM NEON) kernels and a slam::execution_context thread pool.
// The output is bit-identical for every combination of the two options.
#include <memory>
#include <vector>
#include <opencv2/core.hpp>

#include "feature_extractor.hpp"

namespace slam {
class execution_context;
}

namespace pe {

struct ExtractOptions {
    bool simd = false;       // use NEON kernels (falls back to scalar if not compiled in)
    unsigned threads = 1;    // total threads including the caller; 1 = no parallelism
};

// Wall time of each stage in milliseconds.
struct StageTimes {
    double pyramid = 0, fast = 0, harris = 0, select = 0, orient = 0, blur = 0, brief = 0, total = 0;
    StageTimes& operator+=(const StageTimes& o) {
        pyramid += o.pyramid; fast += o.fast; harris += o.harris; select += o.select;
        orient += o.orient; blur += o.blur; brief += o.brief; total += o.total;
        return *this;
    }
};

class   ParallelExtractor {
public:
    explicit ParallelExtractor(ExtractOptions options);
    ~ParallelExtractor();
    ParallelExtractor(const ParallelExtractor&) = delete;
    ParallelExtractor& operator=(const ParallelExtractor&) = delete;

    std::vector<ORB_Descriptor> extract(const cv::Mat& gray, const OrbParams& params = {},
                                        StageTimes* times = nullptr);
    const ExtractOptions& options() const { return options_; }

private:
    ExtractOptions options_;
    std::unique_ptr<slam::execution_context> pool_;
};

}  // namespace pe
