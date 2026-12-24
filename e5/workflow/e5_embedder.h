#pragma once

#include <cstddef>
#include <filesystem>
#include <memory>
#include <string>
#include <vector>

namespace e5 {

// Reusable E5-small-v2 inference. Loads model.onnx and vocab.txt once.
// Inputs are raw UTF-8 text; the query:/passage: prefix is added automatically.
class Embedder {
public:
    static constexpr std::size_t dimension = 384;
    static constexpr std::size_t max_length = 256;

    explicit Embedder(const std::filesystem::path& model_dir, int intra_op_threads = 4);
    ~Embedder();
    Embedder(Embedder&&) noexcept;
    Embedder& operator=(Embedder&&) noexcept;
    Embedder(const Embedder&) = delete;
    Embedder& operator=(const Embedder&) = delete;

    std::vector<float> embed_query(const std::string& text) const;
    std::vector<float> embed_passage(const std::string& text) const;
    std::vector<std::vector<float>> embed_queries(const std::vector<std::string>& texts) const;
    std::vector<std::vector<float>> embed_passages(const std::vector<std::string>& texts) const;

private:
    class Impl;
    std::unique_ptr<Impl> impl_;
};

}  // namespace e5
