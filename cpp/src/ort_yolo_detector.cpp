#include "edgevlm/ort_yolo_detector.hpp"

#include <array>
#include <chrono>
#include <filesystem>
#include <stdexcept>

#include <opencv2/imgproc.hpp>

#include "edgevlm/letterbox.hpp"

namespace edgevlm {

namespace {
using Clock = std::chrono::steady_clock;
double ms_since(Clock::time_point start) {
    return std::chrono::duration<double, std::milli>(Clock::now() - start).count();
}
}  // namespace

OrtYoloDetector::OrtYoloDetector(const DetectorOptions& options)
    : options_(options),
      env_(ORT_LOGGING_LEVEL_WARNING, "edgevlm"),
      memory_info_(Ort::MemoryInfo::CreateCpu(OrtArenaAllocator, OrtMemTypeDefault)) {
    if (!std::filesystem::exists(options.model_path))
        throw std::runtime_error("ONNX model not found: " + options.model_path);

    session_options_.SetGraphOptimizationLevel(GraphOptimizationLevel::ORT_ENABLE_ALL);
    if (options.intra_op_threads > 0) session_options_.SetIntraOpNumThreads(options.intra_op_threads);

    // std::filesystem::path::c_str() is wchar_t* on Windows and char* elsewhere, as ORT expects.
    const std::filesystem::path model_path(options.model_path);
    session_ = std::make_unique<Ort::Session>(env_, model_path.c_str(), session_options_);

    Ort::AllocatorWithDefaultOptions allocator;
    input_name_ = session_->GetInputNameAllocated(0, allocator).get();
    output_name_ = session_->GetOutputNameAllocated(0, allocator).get();

    const auto dims = session_->GetInputTypeInfo(0).GetTensorTypeAndShapeInfo().GetShape();
    size_ = (dims.size() == 4 && dims[2] > 0) ? static_cast<int>(dims[2]) : options.fallback_input_size;
    blob_.assign(static_cast<size_t>(3) * size_ * size_, 0.0f);
}

std::vector<Detection> OrtYoloDetector::detect(const cv::Mat& bgr, float conf_threshold) {
    // 1) preprocess: letterbox -> RGB -> CHW float [0,1]
    auto t0 = Clock::now();
    const Letterbox lb = Letterbox::compute(bgr.cols, bgr.rows, size_);
    cv::Mat resized;
    cv::resize(bgr, resized, cv::Size(lb.new_w, lb.new_h), 0, 0, cv::INTER_LINEAR);
    cv::Mat canvas(size_, size_, CV_8UC3, cv::Scalar(114, 114, 114));
    resized.copyTo(canvas(cv::Rect(lb.left, lb.top, lb.new_w, lb.new_h)));

    const size_t plane = static_cast<size_t>(size_) * size_;
    for (int y = 0; y < size_; ++y) {
        const cv::Vec3b* row = canvas.ptr<cv::Vec3b>(y);
        for (int x = 0; x < size_; ++x) {
            const size_t idx = static_cast<size_t>(y) * size_ + x;
            blob_[idx] = row[x][2] / 255.0f;              // R
            blob_[plane + idx] = row[x][1] / 255.0f;      // G
            blob_[2 * plane + idx] = row[x][0] / 255.0f;  // B
        }
    }
    timings_.pre_ms = ms_since(t0);

    // 2) inference
    t0 = Clock::now();
    const std::array<int64_t, 4> shape{1, 3, size_, size_};
    Ort::Value input = Ort::Value::CreateTensor<float>(memory_info_, blob_.data(), blob_.size(), shape.data(), shape.size());
    const char* in_names[] = {input_name_.c_str()};
    const char* out_names[] = {output_name_.c_str()};
    auto outputs = session_->Run(Ort::RunOptions{nullptr}, in_names, &input, 1, out_names, 1);
    timings_.infer_ms = ms_since(t0);

    // 3) postprocess: decode -> per-class NMS -> back to original-image pixels
    t0 = Clock::now();
    const auto out_shape = outputs[0].GetTensorTypeAndShapeInfo().GetShape();
    if (out_shape.size() != 3) throw std::runtime_error("Unexpected detector output rank");
    auto candidates = decode(outputs[0].GetTensorData<float>(), out_shape[1], out_shape[2],
                             options_.num_classes, conf_threshold, options_.layout);
    std::vector<Detection> result;
    for (int idx : batched_nms(candidates, options_.iou_threshold)) {
        if (static_cast<int>(result.size()) >= options_.max_detections) break;
        Detection d = candidates[idx];
        d.box = lb.unmap(d.box);
        result.push_back(d);
    }
    timings_.post_ms = ms_since(t0);
    return result;
}

}  // namespace edgevlm
