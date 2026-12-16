#pragma once
// Plain data types. No third-party includes on purpose: this header (and letterbox.hpp,
// postprocess.hpp) compile with just a C++17 compiler, so the logic is unit-testable anywhere.
#include <algorithm>

namespace edgevlm {

struct BBox {
    float x1 = 0, y1 = 0, x2 = 0, y2 = 0;
    float width() const { return std::max(0.0f, x2 - x1); }
    float height() const { return std::max(0.0f, y2 - y1); }
    float area() const { return width() * height(); }
};

struct Detection {
    BBox box;          // pixels (model-input space after decode(), original-image space after unmap())
    int class_id = 0;
    float score = 0.0f;
};

}  // namespace edgevlm
