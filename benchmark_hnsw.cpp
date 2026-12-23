#include "hnsw/hnsw.h"
#include "brute_force/brute_force.h"
#include <chrono>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

int main(int argc, char** argv) {
    try {
        const std::filesystem::path root = argc > 1 ? argv[1] : std::filesystem::path(__FILE__).parent_path();
        const std::size_t count = argc > 2 ? std::stoull(argv[2]) : 20000;
        const std::size_t dim = argc > 3 ? std::stoull(argv[3]) : 300;
        const std::size_t queryCount = argc > 4 ? std::stoull(argv[4]) : 15;
        if (!count || !dim || !queryCount) throw std::runtime_error("count and dimension must be positive");
        std::ifstream names(root / "output/ids.txt");
        std::ifstream data(root / "output/documents.f32", std::ios::binary);
        if (!names || !data) throw std::runtime_error("input files could not be opened");

        std::vector<std::string> ids;
        std::vector<embedding> vectors;
        ids.reserve(count);
        vectors.reserve(count);
        for (std::size_t i = 0; i < count; ++i) {
            std::string id;
            std::vector<float> values(dim);
            if (!std::getline(names, id) ||
                !data.read(reinterpret_cast<char*>(values.data()), static_cast<std::streamsize>(dim * sizeof(float))))
                throw std::runtime_error("fewer input records than requested");
            ids.push_back(std::move(id));
            vectors.emplace_back(values);
        }

        hnsw::Index index;
        for (std::size_t i = 0; i < count; ++i) index.add(ids[i], vectors[i], true);
        const auto start = std::chrono::steady_clock::now();
        index.build();
        const auto finish = std::chrono::steady_clock::now();
        std::cout << "vectors=" << index.size() << " dimension=" << dim
                  << " build_ms=" << std::fixed << std::setprecision(3)
                  << std::chrono::duration<double, std::milli>(finish - start).count() << '\n';
        brute_force::Index exact;
        for (std::size_t i = 0; i < count; ++i) exact.add(ids[i], vectors[i], true);
        exact.build();
        double totalQueryMs = 0.0;
        double totalExactMs = 0.0;
        std::size_t sharedTop10 = 0;
        for (std::size_t q = 0; q < queryCount; ++q) {
            const std::size_t source = q * count / queryCount;
            const auto queryStart = std::chrono::steady_clock::now();
            const auto hits = index.search_vector(vectors[source], 10, true);
            const auto queryFinish = std::chrono::steady_clock::now();
            const double ms = std::chrono::duration<double, std::milli>(queryFinish - queryStart).count();
            totalQueryMs += ms;
            const auto exactStart = std::chrono::steady_clock::now();
            const auto exactHits = exact.search_vector(vectors[source], 10, true);
            const auto exactFinish = std::chrono::steady_clock::now();
            const double exactMs = std::chrono::duration<double, std::milli>(exactFinish - exactStart).count();
            totalExactMs += exactMs;
            std::size_t matched = 0;
            for (const auto& hit : hits) {
                for (const auto& exactHit : exactHits) {
                    if (hit.id == exactHit.id) { ++matched; break; }
                }
            }
            sharedTop10 += matched;
            std::cout << "query=" << (q + 1) << " source_id=" << ids[source]
                      << " hnsw_ms=" << ms << " brute_ms=" << exactMs
                      << " overlap_at_10=" << matched << " hits=" << hits.size();
            if (!hits.empty()) std::cout << " top_id=" << hits.front().id << " top_score=" << hits.front().score;
            std::cout << '\n';
        }
        std::cout << "queries=" << queryCount << " mean_hnsw_ms=" << totalQueryMs / queryCount
                  << " mean_brute_ms=" << totalExactMs / queryCount
                  << " recall_at_10=" << static_cast<double>(sharedTop10) / (queryCount * 10) << '\n';
    } catch (const std::exception& e) {
        std::cerr << e.what() << '\n';
        return 1;
    }
}
