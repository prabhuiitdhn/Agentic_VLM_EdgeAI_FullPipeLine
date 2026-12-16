// edgevlm_detect: detect objects in one image with ONNX Runtime and print JSON on stdout.
//   edgevlm_detect --model m.onnx --image img.png [--conf 0.25] [--iou 0.45] [--max-det 100]
//                  [--num-classes 80] [--threads 0] [--bench 20]
// The Python side (edgevlm/detection/cpp_cli.py) parses this JSON.
#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

#include <opencv2/imgcodecs.hpp>

#include "edgevlm/ort_yolo_detector.hpp"

namespace {

struct Args {
    std::string model, image;
    float conf = 0.25f, iou = 0.45f;
    int max_det = 100, num_classes = 80, threads = 0, bench = 0;
};

bool parse(int argc, char** argv, Args& a) {
    for (int i = 1; i < argc; ++i) {
        const std::string k = argv[i];
        auto next = [&]() -> const char* { return i + 1 < argc ? argv[++i] : nullptr; };
        const char* v = nullptr;
        if (k == "--model" && (v = next())) a.model = v;
        else if (k == "--image" && (v = next())) a.image = v;
        else if (k == "--conf" && (v = next())) a.conf = std::strtof(v, nullptr);
        else if (k == "--iou" && (v = next())) a.iou = std::strtof(v, nullptr);
        else if (k == "--max-det" && (v = next())) a.max_det = std::atoi(v);
        else if (k == "--num-classes" && (v = next())) a.num_classes = std::atoi(v);
        else if (k == "--threads" && (v = next())) a.threads = std::atoi(v);
        else if (k == "--bench" && (v = next())) a.bench = std::atoi(v);
        else return false;
    }
    return !a.model.empty() && !a.image.empty();
}

}  // namespace

int main(int argc, char** argv) {
    Args args;
    if (!parse(argc, argv, args)) {
        std::cerr << "usage: edgevlm_detect --model m.onnx --image img.png [--conf F] [--iou F] [--max-det N] "
                     "[--num-classes N] [--threads N] [--bench N]\n";
        return 2;
    }
    try {
        const cv::Mat image = cv::imread(args.image);
        if (image.empty()) throw std::runtime_error("cannot read image: " + args.image);

        edgevlm::DetectorOptions opt;
        opt.model_path = args.model;
        opt.num_classes = args.num_classes;
        opt.iou_threshold = args.iou;
        opt.max_detections = args.max_det;
        opt.intra_op_threads = args.threads;
        edgevlm::OrtYoloDetector detector(opt);

        std::vector<double> totals;
        auto dets = detector.detect(image, args.conf);  // first call also warms up
        for (int i = 0; i < args.bench; ++i) {
            detector.detect(image, args.conf);
            totals.push_back(detector.last_timings().total());
        }
        const auto t = detector.last_timings();

        std::printf("{\"image\":{\"width\":%d,\"height\":%d},", image.cols, image.rows);
        std::printf("\"timings_ms\":{\"pre\":%.3f,\"infer\":%.3f,\"post\":%.3f}", t.pre_ms, t.infer_ms, t.post_ms);
        if (!totals.empty()) {
            std::sort(totals.begin(), totals.end());
            double sum = 0;
            for (double v : totals) sum += v;
            std::printf(",\"bench\":{\"runs\":%zu,\"mean_ms\":%.3f,\"p50_ms\":%.3f,\"p95_ms\":%.3f}",
                        totals.size(), sum / totals.size(), totals[totals.size() / 2],
                        totals[std::min(totals.size() - 1, static_cast<size_t>(totals.size() * 0.95))]);
        }
        std::printf(",\"detections\":[");
        for (size_t i = 0; i < dets.size(); ++i) {
            const auto& d = dets[i];
            std::printf("%s{\"class_id\":%d,\"score\":%.4f,\"bbox\":[%.2f,%.2f,%.2f,%.2f]}", i ? "," : "",
                        d.class_id, d.score, d.box.x1, d.box.y1, d.box.x2, d.box.y2);
        }
        std::printf("]}\n");
        return 0;
    } catch (const std::exception& e) {
        std::cerr << "error: " << e.what() << "\n";
        return 1;
    }
}
