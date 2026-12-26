// Ultralytics 🚀 AGPL-3.0 License - https://ultralytics.com/license

//
// Shared COCO class-name list for the Ultralytics YOLO C++ examples.
// Header-only fallback for models that do not carry their class names in
// metadata. Models exported by Ultralytics embed `names` directly, so prefer
// reading them from the model when available and use this only as a fallback.

#pragma once

#include <regex>
#include <string>
#include <vector>

namespace yolo {

// The 80 COCO dataset class names, in class-id order.
inline const std::vector<std::string>& CocoNames() {
    static const std::vector<std::string> names = {
        "person", "bicycle", "car", "motorcycle", "airplane", "bus", "train", "truck", "boat",
        "traffic light", "fire hydrant", "stop sign", "parking meter", "bench", "bird", "cat", "dog",
        "horse", "sheep", "cow", "elephant", "bear", "zebra", "giraffe", "backpack", "umbrella",
        "handbag", "tie", "suitcase", "frisbee", "skis", "snowboard", "sports ball", "kite",
        "baseball bat", "baseball glove", "skateboard", "surfboard", "tennis racket", "bottle",
        "wine glass", "cup", "fork", "knife", "spoon", "bowl", "banana", "apple", "sandwich", "orange",
        "broccoli", "carrot", "hot dog", "pizza", "donut", "cake", "chair", "couch", "potted plant",
        "bed", "dining table", "toilet", "tv", "laptop", "mouse", "remote", "keyboard", "cell phone",
        "microwave", "oven", "toaster", "sink", "refrigerator", "book", "clock", "vase", "scissors",
        "teddy bear", "hair drier", "toothbrush",
    };
    return names;
}

// Parse class names from a metadata dict ("{0: 'person', ...}") or JSON object ("...\"names\": {...}..."),
// falling back to CocoNames() when empty.
inline std::vector<std::string> ParseNames(const std::string& text, bool from_json = false) {
    std::string block = text;
    if (from_json) {
        const size_t pos = text.find("\"names\"");
        const size_t open = pos != std::string::npos ? text.find('{', pos) : std::string::npos;
        const size_t close = open != std::string::npos ? text.find('}', open) : std::string::npos;
        if (close == std::string::npos) return CocoNames();
        block = text.substr(open + 1, close - open - 1);
    }
    std::vector<std::string> names;
    const std::regex item("['\"]?(\\d+)['\"]?\\s*:\\s*(?:\"([^\"]*)\"|'([^']*)')");
    for (std::sregex_iterator it(block.begin(), block.end(), item), end; it != end; ++it) {
        const int idx = std::stoi((*it)[1].str());
        if (static_cast<int>(names.size()) <= idx) names.resize(idx + 1);
        names[idx] = (*it)[2].matched ? (*it)[2].str() : (*it)[3].str();
    }
    return names.empty() ? CocoNames() : names;
}

}  // namespace yolo
