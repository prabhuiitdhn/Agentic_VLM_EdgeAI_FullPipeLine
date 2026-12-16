// Dependency-free unit tests for the C++ pre/post-processing logic.
// Build & run:  see cpp/README.md ("Step 1 - run the logic tests").
#include <cmath>
#include <cstdio>
#include <vector>

#include "edgevlm/letterbox.hpp"
#include "edgevlm/postprocess.hpp"

using namespace edgevlm;

static int failures = 0;
#define CHECK(cond)                                                              \
    do {                                                                         \
        if (!(cond)) { std::printf("FAIL line %d: %s\n", __LINE__, #cond); ++failures; } \
    } while (0)
static bool near(float a, float b, float eps = 1e-3f) { return std::fabs(a - b) <= eps; }

static std::vector<float> v8_tensor(int nc, int n, bool channels_first) {
    std::vector<float> t(static_cast<size_t>(4 + nc) * n, 0.0f);
    auto set = [&](int ch, int i, float v) { t[channels_first ? ch * n + i : i * (4 + nc) + ch] = v; };
    set(0, 3, 100); set(1, 3, 120); set(2, 3, 40); set(3, 3, 60);  // cx cy w h
    set(4 + 7, 3, 0.8f);
    return t;
}

int main() {
    // letterbox: 1280x720 into 640 -> scale 0.5, 640x360 content, 140px padding top/bottom (same as Python test)
    const Letterbox lb = Letterbox::compute(1280, 720, 640);
    CHECK(near(lb.scale, 0.5f) && lb.new_w == 640 && lb.new_h == 360 && lb.left == 0 && lb.top == 140);
    const BBox back = lb.unmap(BBox{80, 80, 240, 240});
    CHECK(near(back.x1, 160) && near(back.y1, 0) && near(back.x2, 480) && near(back.y2, 200));

    // decode: channels-first and channels-last give the same detection
    for (bool cf : {true, false}) {
        auto t = v8_tensor(80, 50, cf);
        auto d = cf ? decode(t.data(), 84, 50, 80, 0.25f) : decode(t.data(), 50, 84, 80, 0.25f);
        CHECK(d.size() == 1);
        if (d.size() == 1) {
            CHECK(d[0].class_id == 7 && near(d[0].score, 0.8f));
            CHECK(near(d[0].box.x1, 80) && near(d[0].box.y1, 90) && near(d[0].box.x2, 120) && near(d[0].box.y2, 150));
        }
    }

    // decode: yolov5 objectness multiplies the class score
    {
        std::vector<float> t(30 * 85, 0.0f);
        float* row = t.data() + 2 * 85;
        row[0] = 50; row[1] = 50; row[2] = 20; row[3] = 20; row[4] = 0.5f; row[5 + 3] = 0.9f;
        auto d = decode(t.data(), 30, 85, 80, 0.25f);
        CHECK(d.size() == 1 && d[0].class_id == 3 && near(d[0].score, 0.45f));
    }

    // decode: label-count mismatch throws a clear error
    {
        auto t = v8_tensor(80, 50, true);
        bool threw = false;
        try { decode(t.data(), 84, 50, 20, 0.25f); } catch (const std::runtime_error&) { threw = true; }
        CHECK(threw);
    }

    // NMS keeps the best overlapping box; batched NMS never suppresses across classes
    {
        std::vector<Detection> dets = {{BBox{0, 0, 10, 10}, 0, 0.6f}, {BBox{1, 1, 11, 11}, 0, 0.9f}, {BBox{50, 50, 60, 60}, 0, 0.8f}};
        auto keep = nms(dets, 0.5f);
        CHECK(keep.size() == 2 && keep[0] == 1 && keep[1] == 2);

        std::vector<Detection> two = {{BBox{0, 0, 10, 10}, 0, 0.9f}, {BBox{0, 0, 10, 10}, 1, 0.8f}};
        CHECK(batched_nms(two, 0.5f).size() == 2);
        two[1].class_id = 0;
        CHECK(batched_nms(two, 0.5f).size() == 1);
    }

    if (failures == 0) std::printf("ALL C++ LOGIC TESTS PASSED\n");
    return failures == 0 ? 0 : 1;
}
