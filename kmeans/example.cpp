// Небольшой рабочий пример: обучение, сохранение модели, разбиение на
// кластеры, поиск и загрузка сохранённой модели.
//
// Сборка:  mingw32-make example
//          или вручную:
//          g++ -std=c++17 -O3 -mavx example.cpp kmeans.cpp ..\vector_search\vsearch.cpp -o kmeans_example.exe
// Запуск:  .\kmeans_example.exe

#include "kmeans.h"

#include <cstddef>
#include <iomanip>
#include <iostream>
#include <string>
#include <utility>
#include <vector>

int main() {
    const std::string model_path = "kmeans_example_model.bin";

    // Три тематики: «кошки» около оси X, «собаки» около Y, «птицы» около Z.
    const std::vector<std::pair<std::string, std::vector<float>>> documents = {
        {"cat-1", {1.0f, 0.0f, 0.0f}},   {"cat-2", {0.99f, 0.05f, 0.0f}},
        {"cat-3", {0.97f, -0.06f, 0.02f}}, {"dog-1", {0.0f, 1.0f, 0.0f}},
        {"dog-2", {0.04f, 0.99f, 0.02f}}, {"dog-3", {-0.03f, 0.97f, 0.05f}},
        {"bird-1", {0.0f, 0.0f, 1.0f}},   {"bird-2", {0.02f, 0.01f, 0.99f}},
        {"bird-3", {-0.01f, 0.03f, 0.98f}},
    };

    kmeans::Params params;
    params.clusters = 3;
    params.max_iterations = 50;
    params.probes = 3;
    params.seed = 777;
    params.train_limit = 0;  // обучаться на всех добавленных векторах
    params.save_path = model_path;  // build() сохранит сюда центроиды и разбиение

    kmeans::Index index(params);
    for (const auto& document : documents) {
        index.add(document.first, document.second);  // можно и embedding, и vector<float>
    }
    index.build();  // обучение + автоматическое сохранение в model_path

    std::cout << "Trained: " << index.size() << " vectors, " << index.clusters()
              << " clusters, dim=" << index.dim() << '\n';
    std::cout << "Model saved to " << model_path << "\n\n";

    // Что попало в каждый кластер.
    for (std::size_t cluster = 0; cluster < index.clusters(); ++cluster) {
        std::cout << "Cluster " << cluster << " (" << index.cluster_size(cluster) << "):";
        for (const std::string& id : index.cluster_ids(cluster)) std::cout << ' ' << id;
        std::cout << '\n';
    }

    const std::vector<float> query = {1.0f, 0.0f, 0.0f};
    std::cout << "\nTop-5 for query [1, 0, 0]:\n";
    for (const Hit& hit : index.search(query, 5)) {
        std::cout << "  " << std::left << std::setw(10) << hit.id << std::right << std::fixed
                  << std::setprecision(3) << hit.score << '\n';
    }

    // Готовую модель можно открыть без повторного обучения.
    kmeans::Index loaded = kmeans::Index::from_file(model_path);
    std::cout << "\nReloaded " << model_path << ": " << loaded.size() << " vectors, "
              << loaded.clusters() << " clusters\n";
    const SearchResult same_query = loaded.search(query, 5);
    std::cout << "Best hit after reload: " << same_query.front().id << '\n';

    return 0;
}
