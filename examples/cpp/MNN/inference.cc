// Ultralytics 🚀 AGPL-3.0 License - https://ultralytics.com/license

#include "inference.h"

#include <cstdint>
#include <memory>
#include <regex>
#include <stdexcept>

#include <MNN/Tensor.hpp>

#include "coco_names.hpp"
#include "yolo_postprocess.hpp"

namespace yolo {
namespace {

std::vector<int64_t> TensorShape(const MNN::Tensor* t) {
    const std::vector<int> dims = t->shape();
    return std::vector<int64_t>(dims.begin(), dims.end());
}

}  // namespace

Predictor::Predictor(const Config& config) : config_(config) {
    interpreter_ = MNN::Interpreter::createFromFile(config_.model_path.c_str());
    if (!interpreter_) throw std::runtime_error("Failed to load MNN model: " + config_.model_path);

    MNN::ScheduleConfig schedule;
    schedule.type = MNN_FORWARD_CPU;
    schedule.numThread = config_.threads;
    session_ = interpreter_->createSession(schedule);
    if (!session_) {
        MNN::Interpreter::destroy(interpreter_);
        interpreter_ = nullptr;
        throw std::runtime_error("Failed to create MNN session");
    }
    input_ = interpreter_->getSessionInput(session_, nullptr);
    if (!input_) {
        MNN::Interpreter::destroy(interpreter_);
        interpreter_ = nullptr;
        throw std::runtime_error("Failed to get MNN input tensor");
    }

    // Use the model's static spatial size as fallback, then parse bizCode metadata (names, imgsz, task).
    if (input_->height() > 0) imgsz_ = input_->height();
    const char* biz = interpreter_->bizCode();
    load_metadata(biz ? biz : "");

    interpreter_->resizeTensor(input_, {1, 3, imgsz_, imgsz_});
    interpreter_->resizeSession(session_);

    // Warm up to learn the output shapes, then infer the task if bizCode had none.
    std::vector<float> zeros(3 * imgsz_ * imgsz_, 0.0f);
    std::unique_ptr<MNN::Tensor> host(MNN::Tensor::create<float>({1, 3, imgsz_, imgsz_}, zeros.data(), MNN::Tensor::CAFFE));
    input_->copyFromHostTensor(host.get());
    interpreter_->runSession(session_);
    if (task_ == Task::Unknown) {
        std::vector<std::vector<int64_t>> shapes;
        for (const auto& kv : interpreter_->getSessionOutputAll(session_)) {
            // Read the logical NCHW shape from a host tensor, not the device tensor.
            std::unique_ptr<MNN::Tensor> h(new MNN::Tensor(kv.second, MNN::Tensor::CAFFE));
            shapes.push_back(TensorShape(h.get()));
        }
        task_ = InferTask(shapes, static_cast<int>(names_.size()), imgsz_);
    }
}

Predictor::~Predictor() {
    if (interpreter_) MNN::Interpreter::destroy(interpreter_);
}

void Predictor::load_metadata(const std::string& biz) {
    std::smatch m;
    if (std::regex_search(biz, m, std::regex("\"task\"\\s*:\\s*\"([^\"]+)\""))) task_ = TaskFromString(m[1]);
    if (std::regex_search(biz, m, std::regex("\"imgsz\"\\s*:\\s*\\[\\s*(\\d+)"))) imgsz_ = std::stoi(m[1]);

    names_ = ParseNames(biz, /*from_json=*/true);
}

std::vector<Result> Predictor::predict(const cv::Mat& image, cv::Mat& semantic) {
    float scale = 1.0f;
    cv::Mat input = Preprocess(image, imgsz_, task_ == Task::Classify, scale);
    std::vector<float> blob = ToBlob(input, imgsz_);

    std::unique_ptr<MNN::Tensor> host(MNN::Tensor::create<float>({1, 3, imgsz_, imgsz_}, blob.data(), MNN::Tensor::CAFFE));
    input_->copyFromHostTensor(host.get());
    interpreter_->runSession(session_);

    // Copy every output to a host NCHW tensor and collect a float pointer + shape.
    std::vector<std::shared_ptr<MNN::Tensor>> hosts;
    std::vector<std::vector<int64_t>> shapes;
    std::vector<std::vector<float>> storage;  // integer outputs (semantic class map) converted to float
    std::vector<const float*> ptrs;
    int main_idx = 0, aux_idx = -1, i = 0;
    for (const auto& kv : interpreter_->getSessionOutputAll(session_)) {
        std::shared_ptr<MNN::Tensor> h(new MNN::Tensor(kv.second, MNN::Tensor::CAFFE));
        kv.second->copyToHostTensor(h.get());
        const std::vector<int64_t> shape = TensorShape(h.get());
        hosts.push_back(h);
        shapes.push_back(shape);
        if (h->getType() == halide_type_of<uint8_t>()) {
            storage.emplace_back(h->host<uint8_t>(), h->host<uint8_t>() + h->elementSize());
            ptrs.push_back(storage.back().data());
        } else if (h->getType() == halide_type_of<int32_t>()) {
            storage.emplace_back(h->host<int32_t>(), h->host<int32_t>() + h->elementSize());
            ptrs.push_back(storage.back().data());
        } else {
            ptrs.push_back(h->host<float>());
        }
        if (shape.size() == 4) aux_idx = i;
        else main_idx = i;
        ++i;
    }
    if (ptrs.empty()) return {};
    const float* data = ptrs[main_idx];
    const std::vector<int64_t>& shp = shapes[main_idx];

    switch (task_) {
        case Task::Detect:
            return PostprocessDetect(data, shp, scale, config_.conf, config_.iou);
        case Task::Pose:
            return PostprocessPose(data, shp, scale, config_.conf, config_.iou);
        case Task::Obb:
            return PostprocessObb(data, shp, scale, config_.conf, config_.iou);
        case Task::Classify:
            return PostprocessClassify(data, shp);
        case Task::Segment: {
            if (aux_idx < 0) return {};
            return PostprocessSegment(data, shp, ptrs[aux_idx], shapes[aux_idx], scale, config_.conf, config_.iou,
                                      imgsz_, image.size());
        }
        case Task::Semantic:
            PostprocessSemantic(data, shp, scale, imgsz_, image.size(), semantic);
            return {};
        default:
            return {};
    }
}

}  // namespace yolo
