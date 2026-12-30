// Ultralytics 🚀 AGPL-3.0 License - https://ultralytics.com/license

//
// Backend-agnostic pre/post-processing for the Ultralytics YOLO C++ examples.
// These free functions operate on raw float tensors + shapes, so ONNX Runtime,
// OpenVINO, or any other runtime can share the exact same logic. Header-only.

#pragma once

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <vector>

#include <opencv2/opencv.hpp>

#include "yolo_types.hpp"

namespace yolo {

// ---- Pre-processing ---------------------------------------------------------

// Letterbox (detection tasks) or center-crop (classification) a BGR image into a
// square `imgsz`, return it as RGB and set `scale` (used to map boxes back).
inline cv::Mat Preprocess(const cv::Mat& image, int imgsz, bool classify, float& scale) {
    if (classify) {
        scale = 1.0f;
        const float r = imgsz / static_cast<float>(std::min(image.cols, image.rows));
        const int rw = std::max(imgsz, static_cast<int>(std::round(image.cols * r)));
        const int rh = std::max(imgsz, static_cast<int>(std::round(image.rows * r)));
        cv::Mat resized;
        cv::resize(image, resized, cv::Size(rw, rh), 0, 0, cv::INTER_AREA);
        cv::Mat crop = resized(cv::Rect((rw - imgsz) / 2, (rh - imgsz) / 2, imgsz, imgsz)).clone();
        cv::cvtColor(crop, crop, cv::COLOR_BGR2RGB);
        return crop;
    }
    scale = std::min(imgsz / static_cast<float>(image.cols), imgsz / static_cast<float>(image.rows));
    const int new_w = std::clamp(static_cast<int>(std::round(image.cols * scale)), 1, imgsz);
    const int new_h = std::clamp(static_cast<int>(std::round(image.rows * scale)), 1, imgsz);
    cv::Mat resized;
    cv::resize(image, resized, cv::Size(new_w, new_h));
    cv::Mat out = cv::Mat::zeros(imgsz, imgsz, CV_8UC3);  // top-left letterbox, pad bottom/right
    resized.copyTo(out(cv::Rect(0, 0, new_w, new_h)));
    cv::cvtColor(out, out, cv::COLOR_BGR2RGB);
    return out;
}

// HWC uint8 (RGB) -> CHW float32 normalized to [0, 1].
inline std::vector<float> ToBlob(const cv::Mat& rgb, int imgsz) {
    const int area = imgsz * imgsz;
    std::vector<float> blob(3 * area);
    for (int h = 0; h < imgsz; ++h) {
        for (int w = 0; w < imgsz; ++w) {
            const cv::Vec3b& px = rgb.at<cv::Vec3b>(h, w);
            for (int c = 0; c < 3; ++c) blob[c * area + h * imgsz + w] = px[c] / 255.0f;
        }
    }
    return blob;
}

// ---- Task inference (for backends without a task metadata field) ------------

// Infer the task from output shapes, class-label count and input size. `num_labels`
// comes from the model metadata (e.g. OpenVINO rt_info "labels").
inline Task InferTask(const std::vector<std::vector<int64_t>>& shapes, int num_labels, int imgsz) {
    bool has_4d = false, has_non_4d = false;
    std::vector<int64_t> main;
    for (const auto& s : shapes) {
        if (s.size() == 4) has_4d = true;
        else { has_non_4d = true; if (main.empty()) main = s; }
    }
    if (has_4d && !has_non_4d) return Task::Semantic;  // single [1, nc, H, W]
    if (has_4d && has_non_4d) return Task::Segment;    // dets + proto

    if (main.size() == 2) return Task::Classify;       // [1, N]
    if (main.size() == 3) {
        const int dim1 = static_cast<int>(main[1]);
        const int dim2 = static_cast<int>(main[2]);
        if (dim1 == imgsz && dim2 == imgsz) return Task::Semantic;  // [1, H, W] class map
        if (dim2 > 0 && dim1 > dim2) {  // end2end [1, 1000, attrs]
            if (dim2 == 6) return Task::Detect;
            if (dim2 == 7) return Task::Obb;
            return Task::Pose;  // 6 + nkpt*3
        }
        const int c = dim1;  // grid [1, C, 8400]
        if (num_labels > 0 && c == 4 + num_labels) return Task::Detect;
        if (num_labels > 0 && c == 5 + num_labels) return Task::Obb;
        if (num_labels == 1 && c >= 10 && (c - 5) % 3 == 0) return Task::Pose;
        return Task::Detect;
    }
    return Task::Unknown;
}

// ---- Post-processing --------------------------------------------------------

// Read task-specific channels only for surviving predictions.
template <typename Extra>
inline std::vector<Result> DecodeBoxes(const float* data, const std::vector<int64_t>& shape, float scale,
                                       float conf_thr, float iou_thr, Task task, int tail, Extra extra) {
    std::vector<Result> results;
    if (shape.size() < 3) return results;
    const int rows = static_cast<int>(shape[1]);
    const int cols = static_cast<int>(shape[2]);
    const float inv = 1.0f / scale;

    const bool end2end = rows > cols;
    const int stride = end2end ? 1 : cols;
    auto read_box = [=](const float* p) -> cv::Rect2f {
        if (end2end && task != Task::Obb)
            return {p[0] * inv, p[1] * inv, (p[2] - p[0]) * inv, (p[3] - p[1]) * inv};
        const float w = p[2 * stride], h = p[3 * stride];
        const cv::Size2f size(w * inv, h * inv);
        // Keep OBB scaling before subtraction. Reordering it can move a pixel boundary and change NMS.
        if (task == Task::Obb) {
            const float cx = p[0] * inv, cy = p[stride] * inv;
            return {{cx - size.width * 0.5f, cy - size.height * 0.5f}, size};
        }
        return {{(p[0] - w * 0.5f) * inv, (p[stride] - h * 0.5f) * inv}, size};
    };

    if (end2end) {  // end-to-end [1, 1000, 6 + extras], already NMS'd
        if (cols < 6 + tail) return results;
        for (int i = 0; i < rows; ++i) {
            const float* p = data + i * cols;
            if (p[4] < conf_thr) continue;
            Result& r = results.emplace_back();
            r.class_id = static_cast<int>(std::lround(p[5]));
            r.confidence = p[4];
            r.box = read_box(p);
            extra(r, p + 6, 1, cols - 6);
        }
        return results;
    }

    // Grid [1, 4 + nc + extras, anchors]. Read channel-major scores directly without transposing the output.
    if (rows < 5 + tail) return results;
    const int nc = task == Task::Pose ? 1 : rows - 4 - tail;
    const int extras = rows - 4 - nc;
    std::vector<cv::Rect> boxes;
    std::vector<float> confidences;
    std::vector<int> class_ids, anchors;
    for (int i = 0; i < cols; ++i) {
        int best = 0;
        float score = data[4 * cols + i];
        for (int c = 1; c < nc; ++c) {
            const float s = data[(4 + c) * cols + i];
            if (s > score) { score = s; best = c; }
        }
        if (score < conf_thr) continue;
        // Keep the existing pixel boxes for NMS so subpixel output does not change which predictions survive.
        const cv::Rect2f box = read_box(data + i);
        boxes.emplace_back(static_cast<int>(box.x), static_cast<int>(box.y),
                           static_cast<int>(box.width), static_cast<int>(box.height));
        confidences.push_back(score);
        class_ids.push_back(best);
        anchors.push_back(i);
    }
    std::vector<int> keep;
    cv::dnn::NMSBoxesBatched(boxes, confidences, class_ids, conf_thr, iou_thr, keep);  // axis-aligned proxy for OBB
    results.reserve(keep.size());
    for (int idx : keep) {
        Result& r = results.emplace_back();
        r.class_id = class_ids[idx];
        r.confidence = confidences[idx];
        const float* p = data + anchors[idx];
        r.box = read_box(p);
        if (extras) extra(r, p + (4 + nc) * cols, cols, extras);
    }
    return results;
}

inline std::vector<Result> PostprocessDetect(const float* data, const std::vector<int64_t>& shape,
                                             float scale, float conf_thr, float iou_thr) {
    return DecodeBoxes(data, shape, scale, conf_thr, iou_thr, Task::Detect, 0, [](Result&, const float*, int, int) {});
}

inline std::vector<Result> PostprocessPose(const float* data, const std::vector<int64_t>& shape,
                                           float scale, float conf_thr, float iou_thr) {
    const float inv = 1.0f / scale;
    return DecodeBoxes(data, shape, scale, conf_thr, iou_thr, Task::Pose, 0,
                       [inv](Result& r, const float* kp, int stride, int count) {
        for (int k = 0; k < count / 3; ++k) {
            const float* p = kp + k * 3 * stride;
            r.keypoints.emplace_back(p[0] * inv, p[stride] * inv);
            r.keypoint_scores.push_back(p[2 * stride]);
        }
    });
}

inline std::vector<Result> PostprocessObb(const float* data, const std::vector<int64_t>& shape,
                                          float scale, float conf_thr, float iou_thr) {
    return DecodeBoxes(data, shape, scale, conf_thr, iou_thr, Task::Obb, 1,
                       [](Result& r, const float* angle, int, int) { r.angle = *angle; });
}

inline std::vector<Result> PostprocessSegment(const float* det, const std::vector<int64_t>& det_shape,
                                              const float* protos, const std::vector<int64_t>& proto_shape,
                                              float scale, float conf_thr, float iou_thr, int imgsz,
                                              const cv::Size& orig) {
    if (proto_shape.size() < 4) return {};
    const int pc = static_cast<int>(proto_shape[1]);
    const int mh = static_cast<int>(proto_shape[2]);
    const int mw = static_cast<int>(proto_shape[3]);
    if (pc <= 0 || mh <= 0 || mw <= 0) return {};
    cv::Mat proto_mat(pc, mh * mw, CV_32F, const_cast<float*>(protos));

    const int new_w = std::clamp(static_cast<int>(std::round(orig.width * scale)), 1, imgsz);
    const int new_h = std::clamp(static_cast<int>(std::round(orig.height * scale)), 1, imgsz);

    cv::Mat coeff(1, pc, CV_32F);
    return DecodeBoxes(det, det_shape, scale, conf_thr, iou_thr, Task::Segment, pc,
                       [&](Result& r, const float* weights, int stride, int) {
        for (int j = 0; j < pc; ++j) coeff.at<float>(0, j) = weights[j * stride];
        cv::Mat mask_flat = coeff * proto_mat;  // 1 x (mh*mw)
        cv::Mat mask = mask_flat.reshape(1, mh);  // mh x mw
        cv::Mat neg, sig;
        cv::exp(-mask, neg);
        sig = 1.0 / (1.0 + neg);
        cv::Mat full;
        cv::resize(sig, full, cv::Size(imgsz, imgsz), 0, 0, cv::INTER_LINEAR);
        cv::Mat valid = full(cv::Rect(0, 0, new_w, new_h));
        cv::Mat mask_orig;
        cv::resize(valid, mask_orig, orig, 0, 0, cv::INTER_LINEAR);
        cv::Mat binary = mask_orig > 0.5f;
        r.mask = cv::Mat::zeros(orig, CV_8U);
        const cv::Rect b = cv::Rect(r.box) & cv::Rect(0, 0, orig.width, orig.height);
        if (b.area() > 0) binary(b).copyTo(r.mask(b));
    });
}

// Semantic output is a [1, H, W] class map or [1, nc, H, W] logits.
inline void PostprocessSemantic(const float* data, const std::vector<int64_t>& shape, float scale, int imgsz,
                                const cv::Size& orig, cv::Mat& out) {
    if (shape.size() < 3) return;
    const int h = static_cast<int>(shape[shape.size() - 2]);
    const int w = static_cast<int>(shape.back());
    if (h <= 0 || w <= 0) return;
    cv::Mat class_map;
    if (shape.size() == 3) {
        cv::Mat(h, w, CV_32F, const_cast<float*>(data)).convertTo(class_map, CV_32S);
    } else {
        const int nc = static_cast<int>(shape[1]);
        if (nc <= 0) return;
        const int64_t plane = static_cast<int64_t>(h) * w;
        class_map.create(h, w, CV_32S);
        for (int y = 0; y < h; ++y) {
            for (int x = 0; x < w; ++x) {
                const int64_t idx = static_cast<int64_t>(y) * w + x;
                if (nc == 1) {
                    class_map.at<int>(y, x) = data[idx] > 0.0f ? 1 : 0;
                    continue;
                }
                int best = 0;
                float best_val = data[idx];
                for (int c = 1; c < nc; ++c) {
                    const float v = data[c * plane + idx];
                    if (v > best_val) { best_val = v; best = c; }
                }
                class_map.at<int>(y, x) = best;
            }
        }
    }
    const int new_w = std::clamp(static_cast<int>(std::round(orig.width * scale)), 1, w);
    const int new_h = std::clamp(static_cast<int>(std::round(orig.height * scale)), 1, h);
    cv::Mat valid = class_map(cv::Rect(0, 0, new_w, new_h));
    cv::resize(valid, out, orig, 0, 0, cv::INTER_NEAREST);
    (void)imgsz;
}

inline std::vector<Result> PostprocessClassify(const float* data, const std::vector<int64_t>& shape, int topk = 5) {
    if (shape.size() < 2) return {};
    const int n = static_cast<int>(shape[1]);
    if (n <= 0) return {};
    std::vector<Result> results;
    results.reserve(n);
    for (int i = 0; i < n; ++i) {
        Result r;
        r.class_id = i;
        r.confidence = data[i];
        results.push_back(r);
    }
    std::sort(results.begin(), results.end(),
              [](const Result& a, const Result& b) { return a.confidence > b.confidence; });
    if (static_cast<int>(results.size()) > topk) results.resize(topk);
    return results;
}

}  // namespace yolo
