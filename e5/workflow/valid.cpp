#include "e5_embedder.h"
#include "../../metrics/metrics_common.h"

#include <algorithm>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

namespace fs = std::filesystem;

int main(int argc, char** argv) {
    try {
        if (argc != 4) throw std::invalid_argument("Usage: valid_cpp MODEL_DIR VALID_JSONL OUTPUT_DIR");
        const fs::path output_dir = argv[3];
        const auto queries = metrics::loadQueries(argv[2]);
        if (queries.empty()) throw std::runtime_error("No queries in validation file");

        fs::create_directories(output_dir);
        const fs::path ids_path = output_dir / "ids.txt", vectors_path = output_dir / "documents.f32";
        if (fs::exists(ids_path) || fs::exists(vectors_path) ||
            fs::exists(ids_path.string() + ".partial") || fs::exists(vectors_path.string() + ".partial"))
            throw std::runtime_error("Output files already exist in " + output_dir.string());
        e5::Embedder encoder(argv[1]);
        std::ofstream ids_out(ids_path.string() + ".partial");
        std::ofstream vectors_out(vectors_path.string() + ".partial", std::ios::binary);
        if (!ids_out || !vectors_out) throw std::runtime_error("Cannot create output files");

        constexpr std::size_t batch_size = 32;
        for (std::size_t begin = 0; begin < queries.size(); begin += batch_size) {
            const std::size_t count = std::min(batch_size, queries.size() - begin);
            std::vector<std::string> texts;
            texts.reserve(count);
            for (std::size_t i = 0; i < count; ++i) texts.push_back(queries[begin + i].question);
            const auto embeddings = encoder.embed_queries(texts);
            for (std::size_t i = 0; i < count; ++i) {
                if (embeddings[i].size() != e5::Embedder::dimension)
                    throw std::runtime_error("Unexpected E5 embedding dimension");
                ids_out << queries[begin + i].id << '\n';
                vectors_out.write(reinterpret_cast<const char*>(embeddings[i].data()),
                                  static_cast<std::streamsize>(embeddings[i].size() * sizeof(float)));
            }
            if (!ids_out || !vectors_out) throw std::runtime_error("Failed to write output");
            std::cerr << "Encoded " << begin + count << '/' << queries.size() << " queries\r";
        }
        ids_out.close();
        vectors_out.close();
        if (!ids_out || !vectors_out) throw std::runtime_error("Failed to close output");
        fs::rename(ids_path.string() + ".partial", ids_path);
        fs::rename(vectors_path.string() + ".partial", vectors_path);
        std::cerr << '\n';
        std::cout << "Wrote " << queries.size() << " embeddings of dimension 384 to " << output_dir << '\n';
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
