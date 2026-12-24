#include "hybrid.h"

#include <algorithm>
#include <limits>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

namespace hybrid {

namespace {

// Позиция документа, которого нет в выдаче: хуже любой настоящей позиции.
constexpr std::size_t kMissing = std::numeric_limits<std::size_t>::max();

// Итоговый score документа и его позиции в выдачах, начиная с 1.
struct Fused {
    float score = 0.0f;
    std::size_t bm25_rank = kMissing;
    std::size_t vector_rank = kMissing;
};

// Прибавляет каждому документу выдачи вклад weight / (rrf_k + rank) и записывает его позицию
// в поле rank. Повторный id внутри одной выдачи учитывается один раз — по первой позиции.
void add_hits(std::unordered_map<std::string, Fused>& fused, const SearchResult& hits,
              float weight, int rrf_k, std::size_t Fused::*rank) {
    for (std::size_t i = 0; i < hits.size(); ++i) {
        Fused& doc = fused[hits[i].id];
        if (doc.*rank != kMissing) continue;  // id уже встречался в этой выдаче
        doc.*rank = i + 1;
        doc.score += weight / (rrf_k + static_cast<float>(i + 1));
    }
}

// Больше score — лучше. При равном score лучше меньшая позиция в векторном поиске, при равной
// и ей — в BM25: порядок любых двух документов однозначен.
bool better(const std::pair<std::string, Fused>& a, const std::pair<std::string, Fused>& b) {
    if (a.second.score != b.second.score) return a.second.score > b.second.score;
    if (a.second.vector_rank != b.second.vector_rank) return a.second.vector_rank < b.second.vector_rank;
    return a.second.bm25_rank < b.second.bm25_rank;
}

}  // namespace

SearchResult search(
    const SearchResult& bm25,
    const SearchResult& vector,
    std::size_t k,
    int rrf_k,
    float bm25_weight,
    float vector_weight
) {
    if (rrf_k < 0) throw std::invalid_argument("hybrid::search: rrf_k must be non-negative");

    // Документы двух выдач объединяются по id, score только накапливается.
    std::unordered_map<std::string, Fused> fused;
    add_hits(fused, bm25, bm25_weight, rrf_k, &Fused::bm25_rank);
    add_hits(fused, vector, vector_weight, rrf_k, &Fused::vector_rank);

    // unordered_map не хранит порядок, поэтому top-k выбирается сортировкой.
    std::vector<std::pair<std::string, Fused>> docs(fused.begin(), fused.end());
    const std::size_t count = std::min(k, docs.size());
    std::partial_sort(docs.begin(), docs.begin() + count, docs.end(), better);

    SearchResult hits;
    hits.reserve(count);
    for (std::size_t i = 0; i < count; ++i) hits.push_back({std::move(docs[i].first), docs[i].second.score});
    return hits;
}

}  // namespace hybrid
