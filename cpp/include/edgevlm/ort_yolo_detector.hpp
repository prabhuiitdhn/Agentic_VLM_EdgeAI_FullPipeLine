#pragma once
#include <memory>
#include <string>
#include <vector>

#include <onnxruntime_cxx_api.h>

#include "edgevlm/detector.hpp"
#include "edgevlm/postprocess.hpp"

namespace edgevlm {

struct DetectorOptions {
    std::string model_path;
    int num_classes = 80;
    float iou_threshold = 0.45f;
    int max_detections = 100;
    int intra_op_threads = 0;  // 0 = ORT decides
    int fallback_input_size = 640;  // used only if the model input is dynamic
    OutputLayout layout = OutputLayout::Auto;
};

class OrtYoloDetector final : public IDetector {
public:
    explicit OrtYoloDetector(const DetectorOptions& options);
    std::vector<Detection> detect(const cv::Mat& bgr, float conf_threshold) override;
    Timings last_timings() const override { return timings_; }
    int input_size() const { return size_; }

private:
    DetectorOptions options_;
    Ort::Env env_;
    Ort::SessionOptions session_options_;
    std::unique_ptr<Ort::Session> session_;
    Ort::MemoryInfo memory_info_;
    std::string input_name_, output_name_;
    int size_ = 640;
    std::vector<float> blob_;  // reused between calls: no per-frame allocation
    Timings timings_;
};

}  // namespace edgevlm
