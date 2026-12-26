// Ultralytics 🚀 AGPL-3.0 License - https://ultralytics.com/license

#include "inference.h"

#include <array>
#include <filesystem>
#include <iostream>
#include <regex>

#include <cstdint>
#include <cstring>

#include "coco_names.hpp"
#include "yolo_postprocess.hpp"

namespace yolo {
namespace {

// IEEE 754 half-precision conversions (FP16 models store input/output as float16).
uint16_t FloatToHalf(float value) {
    uint32_t x;
    std::memcpy(&x, &value, sizeof(x));
    const uint32_t sign = (x >> 16) & 0x8000u;
    int32_t exponent = static_cast<int32_t>((x >> 23) & 0xffu) - 127 + 15;
    const uint32_t mantissa = x & 0x7fffffu;
    if (exponent >= 0x1f) return static_cast<uint16_t>(sign | 0x7c00u);  // overflow -> inf
    if (exponent <= 0) return static_cast<uint16_t>(sign);               // underflow -> 0
    return static_cast<uint16_t>(sign | (static_cast<uint32_t>(exponent) << 10) | (mantissa >> 13));
}

float HalfToFloat(uint16_t h) {
    const uint32_t sign = (h & 0x8000u) << 16;
    uint32_t exponent = (h >> 10) & 0x1fu;
    uint32_t mantissa = h & 0x3ffu;
    uint32_t bits;
    if (exponent == 0) {
        if (mantissa == 0) {
            bits = sign;
        } else {
            exponent = 127 - 15 + 1;
            while ((mantissa & 0x400u) == 0) { mantissa <<= 1; --exponent; }
            mantissa &= 0x3ffu;
            bits = sign | (exponent << 23) | (mantissa << 13);
        }
    } else if (exponent == 0x1f) {
        bits = sign | 0x7f800000u | (mantissa << 13);
    } else {
        bits = sign | ((exponent - 15 + 127) << 23) | (mantissa << 13);
    }
    float out;
    std::memcpy(&out, &bits, sizeof(out));
    return out;
}

// Return an output tensor as float, converting float16 or an integer class map into `storage` if needed.
const float* OutputAsFloat(const Ort::Value& value, std::vector<float>& storage) {
    auto info = value.GetTensorTypeAndShapeInfo();
    const size_t count = info.GetElementCount();
    if (info.GetElementType() == ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT16) {
        const uint16_t* half = value.GetTensorData<uint16_t>();
        storage.resize(count);
        for (size_t i = 0; i < count; ++i) storage[i] = HalfToFloat(half[i]);
        return storage.data();
    }
    if (info.GetElementType() == ONNX_TENSOR_ELEMENT_DATA_TYPE_UINT8) {
        storage.assign(value.GetTensorData<uint8_t>(), value.GetTensorData<uint8_t>() + count);
        return storage.data();
    }
    if (info.GetElementType() == ONNX_TENSOR_ELEMENT_DATA_TYPE_INT32) {
        storage.assign(value.GetTensorData<int32_t>(), value.GetTensorData<int32_t>() + count);
        return storage.data();
    }
    if (info.GetElementType() == ONNX_TENSOR_ELEMENT_DATA_TYPE_INT64) {
        storage.assign(value.GetTensorData<int64_t>(), value.GetTensorData<int64_t>() + count);
        return storage.data();
    }
    return value.GetTensorData<float>();
}

}  // namespace

Predictor::Predictor(const Config& config) : config_(config) {
    session_options_.SetGraphOptimizationLevel(GraphOptimizationLevel::ORT_ENABLE_ALL);
    session_options_.SetIntraOpNumThreads(1);
#ifdef USE_CUDA
    if (config_.cuda) {
        OrtCUDAProviderOptions cuda_options;
        cuda_options.device_id = 0;
        session_options_.AppendExecutionProvider_CUDA(cuda_options);
    }
#endif

    const std::filesystem::path model_path = std::filesystem::u8path(config_.model_path);
    session_ = new Ort::Session(env_, model_path.c_str(), session_options_);

    Ort::AllocatorWithDefaultOptions allocator;
    for (size_t i = 0; i < session_->GetInputCount(); ++i) {
        input_name_storage_.emplace_back(session_->GetInputNameAllocated(i, allocator).get());
    }
    for (size_t i = 0; i < session_->GetOutputCount(); ++i) {
        output_name_storage_.emplace_back(session_->GetOutputNameAllocated(i, allocator).get());
    }
    for (const auto& s : input_name_storage_) input_names_.push_back(s.c_str());
    for (const auto& s : output_name_storage_) output_names_.push_back(s.c_str());

    // Detect half-precision (FP16) and fallback input size from the model's input tensor info.
    if (session_->GetInputCount() > 0) {
        const Ort::TypeInfo input_type = session_->GetInputTypeInfo(0);
        const auto input_info = input_type.GetTensorTypeAndShapeInfo();
        input_fp16_ = input_info.GetElementType() == ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT16;
        const std::vector<int64_t> input_shape = input_info.GetShape();
        if (input_shape.size() == 4 && input_shape[2] > 0) imgsz_ = static_cast<int>(input_shape[2]);
    }

    load_metadata(allocator);
}

Predictor::~Predictor() { delete session_; }

void Predictor::load_metadata(Ort::AllocatorWithDefaultOptions& allocator) {
    Ort::ModelMetadata metadata = session_->GetModelMetadata();

    auto task_meta = metadata.LookupCustomMetadataMapAllocated("task", allocator);
    task_ = task_meta ? TaskFromString(task_meta.get()) : Task::Detect;

    auto imgsz_meta = metadata.LookupCustomMetadataMapAllocated("imgsz", allocator);  // e.g. "[640, 640]"
    if (imgsz_meta) {
        std::string s = imgsz_meta.get();
        std::smatch m;
        if (std::regex_search(s, m, std::regex("\\d+"))) imgsz_ = std::stoi(m.str());
    }

    auto names_meta = metadata.LookupCustomMetadataMapAllocated("names", allocator);  // "{0: 'person', ...}"
    names_ = names_meta ? ParseNames(names_meta.get()) : CocoNames();

    if (!task_meta) {
        std::vector<std::vector<int64_t>> output_shapes;
        for (size_t i = 0; i < session_->GetOutputCount(); ++i)
            output_shapes.push_back(session_->GetOutputTypeInfo(i).GetTensorTypeAndShapeInfo().GetShape());
        const Task inferred = InferTask(output_shapes, names_meta ? static_cast<int>(names_.size()) : 0, imgsz_);
        if (inferred != Task::Unknown) task_ = inferred;
    }
}

std::vector<Result> Predictor::predict(const cv::Mat& image, cv::Mat& semantic) {
    float scale = 1.0f;
    cv::Mat input = Preprocess(image, imgsz_, task_ == Task::Classify, scale);
    std::vector<float> blob = ToBlob(input, imgsz_);

    std::array<int64_t, 4> input_shape{1, 3, imgsz_, imgsz_};
    Ort::MemoryInfo memory = Ort::MemoryInfo::CreateCpu(OrtDeviceAllocator, OrtMemTypeCPU);

    // Feed FP32 directly, or convert the blob to FP16 for half-precision models.
    std::vector<uint16_t> half_blob;
    Ort::Value input_tensor{nullptr};
    if (input_fp16_) {
        half_blob.resize(blob.size());
        for (size_t i = 0; i < blob.size(); ++i) half_blob[i] = FloatToHalf(blob[i]);
        input_tensor = Ort::Value::CreateTensor(memory, half_blob.data(), half_blob.size() * sizeof(uint16_t),
                                                input_shape.data(), input_shape.size(),
                                                ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT16);
    } else {
        input_tensor = Ort::Value::CreateTensor<float>(memory, blob.data(), blob.size(),
                                                       input_shape.data(), input_shape.size());
    }

    auto outputs = session_->Run(run_options_, input_names_.data(), &input_tensor, 1,
                                 output_names_.data(), output_names_.size());

    // Primary output (2D/3D) plus the 4D proto/semantic tensor when present.
    if (outputs.empty()) return {};
    int main_idx = 0, aux_idx = -1;
    for (size_t i = 0; i < outputs.size(); ++i) {
        if (outputs[i].GetTensorTypeAndShapeInfo().GetShape().size() == 4) aux_idx = static_cast<int>(i);
        else main_idx = static_cast<int>(i);
    }
    std::vector<int64_t> shape = outputs[main_idx].GetTensorTypeAndShapeInfo().GetShape();
    std::vector<float> main_store, aux_store;  // backing storage for FP16 -> float conversion
    const float* data = OutputAsFloat(outputs[main_idx], main_store);

    switch (task_) {
        case Task::Detect:
            return PostprocessDetect(data, shape, scale, config_.conf, config_.iou);
        case Task::Pose:
            return PostprocessPose(data, shape, scale, config_.conf, config_.iou);
        case Task::Obb:
            return PostprocessObb(data, shape, scale, config_.conf, config_.iou);
        case Task::Classify:
            return PostprocessClassify(data, shape);
        case Task::Segment: {
            if (aux_idx < 0) return {};
            std::vector<int64_t> pshape = outputs[aux_idx].GetTensorTypeAndShapeInfo().GetShape();
            const float* pdata = OutputAsFloat(outputs[aux_idx], aux_store);
            return PostprocessSegment(data, shape, pdata, pshape, scale, config_.conf, config_.iou, imgsz_, image.size());
        }
        case Task::Semantic:
            PostprocessSemantic(data, shape, scale, imgsz_, image.size(), semantic);
            return {};
        default:
            std::cerr << "[yolo] task '" << TaskName(task_) << "' is not supported." << std::endl;
            return {};
    }
}

}  // namespace yolo
