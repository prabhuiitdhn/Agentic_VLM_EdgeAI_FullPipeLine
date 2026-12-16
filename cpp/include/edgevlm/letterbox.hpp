#pragma once
// Letterbox geometry. MUST match edgevlm/detection/preprocess.py (same rounding: half-to-even).
#include <algorithm>
#include <cmath>

#include "edgevlm/types.hpp"

namespace edgevlm {

struct Letterbox {
    float scale = 1.0f;
    int new_w = 0, new_h = 0;  // resized image size inside the square canvas
    int left = 0, top = 0;     // where the resized image is pasted
    int orig_w = 0, orig_h = 0;
    int size = 0;              // square canvas side

    static Letterbox compute(int w, int h, int size) {
        Letterbox lb;
        lb.orig_w = w;
        lb.orig_h = h;
        lb.size = size;
        lb.scale = std::min(static_cast<float>(size) / w, static_cast<float>(size) / h);
        lb.new_w = static_cast<int>(std::nearbyint(w * lb.scale));
        lb.new_h = static_cast<int>(std::nearbyint(h * lb.scale));
        lb.left = static_cast<int>(std::nearbyint((size - lb.new_w) / 2.0 - 0.1));
        lb.top = static_cast<int>(std::nearbyint((size - lb.new_h) / 2.0 - 0.1));
        return lb;
    }

    // model-input pixels -> original-image pixels, clipped to the image
    BBox unmap(const BBox& b) const {
        auto cx = [&](float v) { return std::min(std::max((v - left) / scale, 0.0f), static_cast<float>(orig_w)); };
        auto cy = [&](float v) { return std::min(std::max((v - top) / scale, 0.0f), static_cast<float>(orig_h)); };
        return BBox{cx(b.x1), cy(b.y1), cx(b.x2), cy(b.y2)};
    }
};

}  // namespace edgevlm
