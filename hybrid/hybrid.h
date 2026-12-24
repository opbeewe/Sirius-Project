#pragma once

// Гибридный поиск Reciprocal Rank Fusion (RRF): объединяет две отсортированные выдачи,
// лексическую (BM25) и векторную (HNSW, KMeans или brute force), по позициям документов.
//
//   auto lexical  = bm25.search(text, 100);
//   auto semantic = hnsw.search(vector, 100);
//   SearchResult hits = hybrid::search(lexical, semantic, 10);  // от лучшего к худшему
//
// score документа — сумма по выдачам, в которых он есть:
//   bm25_weight / (rrf_k + rank_bm25) + vector_weight / (rrf_k + rank_vector)
// Позиции начинаются с 1. Исходные score выдач не используются, поэтому RRF одинаков
// для любого векторного метода.

#include <cstddef>

#include "../common/types.h"

namespace hybrid {

// Возвращает до k уникальных документов, от большего score к меньшему. Документы объединяются
// по полному строковому id. При равном score выше тот, у кого лучше позиция в векторной выдаче.
// Документ, повторившийся внутри одной выдачи, учитывается один раз — по первой позиции.
// rrf_k должен быть неотрицательным, иначе бросается std::invalid_argument.
SearchResult search(
    const SearchResult& bm25,
    const SearchResult& vector,
    std::size_t k,
    int rrf_k = 40,
    float bm25_weight = 1.0f,
    float vector_weight = 1.0f
);

}  // namespace hybrid
