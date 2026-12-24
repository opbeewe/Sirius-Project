#include "e5_embedder.h"

#include "tokenizer.h"
#include <onnxruntime_cxx_api.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <stdexcept>
#include <utility>

namespace e5 {
namespace {

std::filesystem::path model_path(const std::filesystem::path& dir) {
    for (const char* name : {"model.onnx", "tokenizer.json", "vocab.txt"}) {
        if (!std::filesystem::is_regular_file(dir / name))
            throw std::runtime_error("Missing E5 model file: " + (dir / name).string());
    }
    return dir / "model.onnx";
}

Ort::SessionOptions session_options(int threads) {
    if (threads < 1) throw std::invalid_argument("intra_op_threads must be positive");
    Ort::SessionOptions options;
    options.SetIntraOpNumThreads(threads);
    return options;
}

}  // namespace

class Embedder::Impl {
public:
    Impl(const std::filesystem::path& dir, int threads)
        : tokenizer_(dir / "vocab.txt"), env_(ORT_LOGGING_LEVEL_WARNING, "e5-small-v2"),
          session_(env_, model_path(dir).c_str(), session_options(threads)) {
        if (session_.GetInputCount() != 3 || session_.GetOutputCount() < 1)
            throw std::runtime_error("Unexpected E5 ONNX input/output count");
        Ort::AllocatorWithDefaultOptions allocator;
        for (std::size_t i = 0; i < input_names_.size(); ++i)
            input_names_[i] = session_.GetInputNameAllocated(i, allocator).get();
        auto output_name = session_.GetOutputNameAllocated(0, allocator);
        output_name_ = output_name.get();
        std::array<std::string, 3> sorted = input_names_;
        std::sort(sorted.begin(), sorted.end());
        if (sorted != std::array<std::string, 3>{"attention_mask", "input_ids", "token_type_ids"})
            throw std::runtime_error("Unexpected E5 ONNX input names");
    }

    std::vector<std::vector<float>> embed(const std::vector<std::string>& texts, const char* prefix) const {
        std::vector<std::vector<float>> result;
        result.reserve(texts.size());
        constexpr std::size_t batch_size = 32;
        for (std::size_t begin = 0; begin < texts.size(); begin += batch_size) {
            const std::size_t count = std::min(batch_size, texts.size() - begin);
            std::vector<WordPieceTokenizer::Encoded> encoded;
            encoded.reserve(count);
            std::size_t width = 0;
            for (std::size_t i = 0; i < count; ++i) {
                encoded.push_back(tokenizer_.encode(std::string(prefix) + texts[begin + i], Embedder::max_length));
                width = std::max(width, encoded.back().ids.size());
            }

            const std::array<std::int64_t, 2> shape{static_cast<std::int64_t>(count), static_cast<std::int64_t>(width)};
            std::vector<std::int64_t> ids(count * width), mask(count * width), types(count * width);
            for (std::size_t i = 0; i < count; ++i)
                for (std::size_t j = 0; j < encoded[i].ids.size(); ++j) {
                    ids[i * width + j] = encoded[i].ids[j];
                    mask[i * width + j] = 1;
                }

            auto memory = Ort::MemoryInfo::CreateCpu(OrtArenaAllocator, OrtMemTypeDefault);
            std::vector<Ort::Value> tensors;
            tensors.emplace_back(Ort::Value::CreateTensor<std::int64_t>(memory, ids.data(), ids.size(), shape.data(), shape.size()));
            tensors.emplace_back(Ort::Value::CreateTensor<std::int64_t>(memory, mask.data(), mask.size(), shape.data(), shape.size()));
            tensors.emplace_back(Ort::Value::CreateTensor<std::int64_t>(memory, types.data(), types.size(), shape.data(), shape.size()));
            std::vector<Ort::Value> ordered;
            std::array<const char*, 3> names{};
            for (std::size_t i = 0; i < input_names_.size(); ++i) {
                const auto& name = input_names_[i];
                names[i] = name.c_str();
                if (name == "input_ids") ordered.emplace_back(std::move(tensors[0]));
                else if (name == "attention_mask") ordered.emplace_back(std::move(tensors[1]));
                else ordered.emplace_back(std::move(tensors[2]));
            }
            const char* output = output_name_.c_str();
            auto outputs = session_.Run(Ort::RunOptions{nullptr}, names.data(), ordered.data(), ordered.size(), &output, 1);
            const auto info = outputs[0].GetTensorTypeAndShapeInfo();
            if (info.GetElementType() != ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT ||
                info.GetShape() != std::vector<std::int64_t>{shape[0], shape[1], static_cast<std::int64_t>(Embedder::dimension)})
                throw std::runtime_error("Expected float ONNX output shape [batch, tokens, 384]");
            const float* tokens = outputs[0].GetTensorData<float>();

            for (std::size_t i = 0; i < count; ++i) {
                std::vector<float> row(Embedder::dimension);
                std::size_t valid = 0;
                for (std::size_t j = 0; j < width; ++j) {
                    if (!mask[i * width + j]) continue;
                    ++valid;
                    const float* token = tokens + (i * width + j) * Embedder::dimension;
                    for (std::size_t k = 0; k < Embedder::dimension; ++k) row[k] += token[k];
                }
                if (!valid) throw std::runtime_error("Empty E5 attention mask");
                double norm2 = 0.0;
                for (float& value : row) {
                    value /= static_cast<float>(valid);
                    norm2 += static_cast<double>(value) * value;
                }
                if (!(norm2 > 0.0) || !std::isfinite(norm2)) throw std::runtime_error("Invalid E5 embedding norm");
                const float norm = static_cast<float>(std::sqrt(norm2));
                for (float& value : row) value /= norm;
                result.push_back(std::move(row));
            }
        }
        return result;
    }

private:
    WordPieceTokenizer tokenizer_;
    Ort::Env env_;
    mutable Ort::Session session_;
    std::array<std::string, 3> input_names_;
    std::string output_name_;
};

Embedder::Embedder(const std::filesystem::path& dir, int threads) : impl_(std::make_unique<Impl>(dir, threads)) {}
Embedder::~Embedder() = default;
Embedder::Embedder(Embedder&&) noexcept = default;
Embedder& Embedder::operator=(Embedder&&) noexcept = default;

std::vector<float> Embedder::embed_query(const std::string& text) const {
    return embed_queries({text}).front();
}

std::vector<float> Embedder::embed_passage(const std::string& text) const {
    return embed_passages({text}).front();
}

std::vector<std::vector<float>> Embedder::embed_queries(const std::vector<std::string>& texts) const {
    return impl_->embed(texts, "query: ");
}

std::vector<std::vector<float>> Embedder::embed_passages(const std::vector<std::string>& texts) const {
    return impl_->embed(texts, "passage: ");
}

}  // namespace e5
