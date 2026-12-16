#pragma once
// YOLO output decoding + NMS. Mirrors edgevlm/detection/postprocess.py line by line.
//   yolov8/v11: [1, 4+nc, N] or [1, N, 4+nc]   (cx,cy,w,h, class scores)
//   yolov5    : [1, N, 5+nc]                   (cx,cy,w,h, objectness, class scores)
//   nms_free  : [1, M, 6]                      (x1,y1,x2,y2, score, class)
#include <algorithm>
#include <cstdint>
#include <numeric>
#include <stdexcept>
#include <string>
#include <vector>

#include "edgevlm/types.hpp"

namespace edgevlm {

enum class OutputLayout { Auto, YoloV8, YoloV5, NmsFree };

inline float iou(const BBox& a, const BBox& b) {
    const float ix1 = std::max(a.x1, b.x1), iy1 = std::max(a.y1, b.y1);
    const float ix2 = std::min(a.x2, b.x2), iy2 = std::min(a.y2, b.y2);
    const float inter = std::max(0.0f, ix2 - ix1) * std::max(0.0f, iy2 - iy1);
    const float uni = a.area() + b.area() - inter;
    return uni > 0.0f ? inter / uni : 0.0f;
}

// Greedy NMS. Returns indices of kept detections, best score first.
inline std::vector<int> nms(const std::vector<Detection>& dets, float iou_threshold) {
    std::vector<int> order(dets.size());
    std::iota(order.begin(), order.end(), 0);
    std::stable_sort(order.begin(), order.end(), [&](int a, int b) { return dets[a].score > dets[b].score; });
    std::vector<int> keep;
    std::vector<bool> removed(dets.size(), false);
    for (size_t oi = 0; oi < order.size(); ++oi) {
        const int i = order[oi];
        if (removed[i]) continue;
        keep.push_back(i);
        for (size_t oj = oi + 1; oj < order.size(); ++oj) {
            const int j = order[oj];
            if (!removed[j] && iou(dets[i].box, dets[j].box) > iou_threshold) removed[j] = true;
        }
    }
    return keep;
}

// Per-class NMS using the "offset boxes by class" trick (same as the Python side).
inline std::vector<int> batched_nms(const std::vector<Detection>& dets, float iou_threshold) {
    float max_coord = 0.0f;
    for (const auto& d : dets) max_coord = std::max({max_coord, d.box.x1, d.box.y1, d.box.x2, d.box.y2});
    std::vector<Detection> shifted = dets;
    for (auto& d : shifted) {
        const float off = static_cast<float>(d.class_id) * (max_coord + 1.0f);
        d.box.x1 += off; d.box.y1 += off; d.box.x2 += off; d.box.y2 += off;
    }
    return nms(shifted, iou_threshold);
}

// `data` is a [1, d1, d2] float tensor (row-major). Returns detections above `conf`, in model-input pixels.
inline std::vector<Detection> decode(const float* data, int64_t d1, int64_t d2, int num_classes, float conf,
                                     OutputLayout layout = OutputLayout::Auto) {
    auto is_channels = [&](int64_t v) { return v == 4 + num_classes || v == 5 + num_classes || v == 6; };
    bool channels_first;  // true: [C, N]
    if (is_channels(d1) && !is_channels(d2)) channels_first = true;
    else if (is_channels(d1) && is_channels(d2)) channels_first = d1 < d2;
    else if (is_channels(d2)) channels_first = false;
    else channels_first = d1 < d2;
    const int64_t channels = channels_first ? d1 : d2;
    const int64_t count = channels_first ? d2 : d1;
    auto at = [&](int64_t row, int64_t ch) { return channels_first ? data[ch * count + row] : data[row * channels + ch]; };

    if (layout == OutputLayout::Auto) {
        if (channels == 4 + num_classes) layout = OutputLayout::YoloV8;
        else if (channels == 5 + num_classes) layout = OutputLayout::YoloV5;
        else if (channels == 6) layout = OutputLayout::NmsFree;
        else
            throw std::runtime_error("Cannot infer YOLO layout: " + std::to_string(channels) +
                                     " channels but num_classes=" + std::to_string(num_classes));
    }

    std::vector<Detection> out;
    for (int64_t r = 0; r < count; ++r) {
        Detection d;
        if (layout == OutputLayout::NmsFree) {
            d.score = at(r, 4);
            if (d.score < conf) continue;
            d.box = BBox{at(r, 0), at(r, 1), at(r, 2), at(r, 3)};
            d.class_id = static_cast<int>(at(r, 5));
            out.push_back(d);
            continue;
        }
        const int64_t first_cls = layout == OutputLayout::YoloV8 ? 4 : 5;
        int best = 0;
        float best_score = at(r, first_cls);
        for (int c = 1; c < num_classes; ++c) {
            const float s = at(r, first_cls + c);
            if (s > best_score) { best_score = s; best = c; }
        }
        if (layout == OutputLayout::YoloV5) best_score *= at(r, 4);
        if (best_score < conf) continue;
        const float cx = at(r, 0), cy = at(r, 1), w = at(r, 2), h = at(r, 3);
        d.box = BBox{cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2};
        d.class_id = best;
        d.score = best_score;
        out.push_back(d);
    }
    return out;
}

}  // namespace edgevlm
