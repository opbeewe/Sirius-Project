#include "e5_embedder.h"

#include <exception>
#include <iomanip>
#include <iostream>
#include <string>
#include <vector>

int main(int argc, char** argv) {
    try {
        if (argc > 3) {
            std::cerr << "Usage: embed_example_cpp [word-or-sentence] [model_dir]\n";
            return 1;
        }

        const std::string text = argc > 1 ? argv[1] : "summit";
        const std::string model_dir = argc > 2 ? argv[2] : "e5/model";

        e5::Embedder model(model_dir);
        const std::vector<float> embedding = model.embed_query(text);

        std::cout << std::setprecision(8) << '[';
        for (std::size_t i = 0; i < embedding.size(); ++i) {
            if (i) std::cout << ',';
            std::cout << embedding[i];
        }
        std::cout << "]\n";
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
