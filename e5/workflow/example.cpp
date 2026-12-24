#include "e5_embedder.h"

#include <filesystem>
#include <iomanip>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

namespace fs = std::filesystem;

static void print_vector(const std::vector<float>& values) {
    std::cout << '[';
    for (std::size_t i = 0; i < values.size(); ++i) {
        if (i) std::cout << ',';
        std::cout << values[i];
    }
    std::cout << ']';
}

int main(int argc, char** argv) {
    try {
        const fs::path model_dir = argc > 1 ? argv[1] : "e5/model";
        const bool print_embeddings = argc == 3 && std::string(argv[2]) == "--embeddings";
        const bool query_mode = argc == 4 && std::string(argv[2]) == "--query";
        if (argc > 4 || (argc > 2 && !print_embeddings && !query_mode))
            throw std::invalid_argument("Usage: example_cpp [model_dir] [--embeddings | --query TEXT]");

        e5::Embedder encoder(model_dir);
        std::cout << std::fixed << std::setprecision(6);
        if (query_mode) {
            print_vector(encoder.embed_query(argv[3]));
            std::cout << '\n';
            return 0;
        }

        const auto queries = encoder.embed_queries({
            "how much protein should a female eat", "summit define"
        });
        const auto passages = encoder.embed_passages({
            "As a general guideline, the CDC's average requirement of protein for women ages 19 to 70 is 46 grams per day. But, as you can see from this chart, you'll need to increase that if you're expecting or training for a marathon. Check out the chart below to see how much protein you should be eating each day.",
            "Definition of summit for English Language Learners. : 1  the highest point of a mountain : the top of a mountain. : 2  the highest level. : 3  a meeting or series of meetings between the leaders of two or more governments."
        });

        std::cout << '[';
        for (std::size_t i = 0; i < queries.size(); ++i) {
            if (i) std::cout << ',';
            std::cout << '[';
            for (std::size_t j = 0; j < passages.size(); ++j) {
                if (j) std::cout << ',';
                float score = 0.0f;
                for (std::size_t k = 0; k < e5::Embedder::dimension; ++k)
                    score += queries[i][k] * passages[j][k] * 100.0f;
                std::cout << score;
            }
            std::cout << ']';
        }
        std::cout << "]\n";
        if (print_embeddings) {
            for (const auto& vector : queries) {
                print_vector(vector);
                std::cout << '\n';
            }
            for (const auto& vector : passages) {
                print_vector(vector);
                std::cout << '\n';
            }
        }
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
