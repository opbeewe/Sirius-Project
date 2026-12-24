#pragma once

// Обработка запросов поиска: выбирает метод, готовит нужные индексы, ищет и для hybrid
// объединяет выдачи bm25 и векторного поиска.

#include "index_init.h"

#include "../common/vector_index.h"

#include <cstddef>
#include <filesystem>
#include <string>

struct SearchRequest {
    std::string method;                        // bm25, brute_force, hnsw, kmeans или hybrid
    std::string query;
    int k = 0;                                 // сколько результатов вернуть
    int efSearch = 200;                        // hnsw: ширина луча
    int nprobe = 8;                            // kmeans: сколько ближайших кластеров просматривать
    std::string vectorMethod = "brute_force";  // hybrid: какой векторный индекс дополняет bm25
};

struct SearchResponse {
    std::string method;
    double ms = 0.0;    // время поиска; загрузка и построение индексов в него не входят
    SearchResult hits;  // от лучшего к худшему
};

// Reciprocal Rank Fusion двух выдач: документ получает 1 / (60 + ранг) за место в каждой
// выдаче (ранги с единицы), итоговый score — сумма. Возвращает k документов с наибольшей
// суммой. Документ, повторившийся в одной выдаче, учитывается один раз — по лучшему рангу.
SearchResult fuseRrf(const SearchResult& first, const SearchResult& second, std::size_t k);

class SearchService {
public:
    explicit SearchService(const std::filesystem::path& root) : indexes_(root) {}

    // Ищет по запросу. Нужные индексы загружаются и строятся при первом обращении;
    // время этой подготовки не входит в SearchResponse::ms.
    SearchResponse search(const SearchRequest& request);

private:
    SearchIndexes indexes_;

    SearchResult searchBm25(std::string text, int k);
    // Векторный индекс метода: при первом обращении загружает векторы и строит индекс,
    // затем применяет параметры запроса (ef_search, nprobe). Метод должен быть векторным.
    VectorIndex& prepareVector(const std::string& method, const SearchRequest& request);
};
