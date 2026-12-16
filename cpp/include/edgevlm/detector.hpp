#pragma once
// The seam between "what the pipeline needs" and "how a given runtime does it".
// OrtYoloDetector is the ONNX Runtime implementation. A vendor-SDK implementation (for example a
// compiled-model runner on an automotive SoC) would be another subclass; the CLI and the Python
// side would not change.
#include <vector>

#include <opencv2/core.hpp>

#include "edgevlm/types.hpp"

namespace edgevlm {

struct Timings {
    double pre_ms = 0, infer_ms = 0, post_ms = 0;
    double total() const { return pre_ms + infer_ms + post_ms; }
};

class IDetector {
public:
    virtual ~IDetector() = default;
    virtual std::vector<Detection> detect(const cv::Mat& bgr, float conf_threshold) = 0;
    virtual Timings last_timings() const = 0;
};

}  // namespace edgevlm
