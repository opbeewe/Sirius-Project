#include "search_service.h"

#include <algorithm>
#include <chrono>
#include <stdexcept>
#include <unordered_map>
#include <unordered_set>
#include <utility>

// fts.h подключается последним: он определяет макросы all, fi, se, ins, pb и делает
// using namespace std, а это мешает разбору остальных заголовков.
#include "../FullTextSearch/fts.h"

namespace {

constexpr float kRrf = 60.0f;  // константа RRF: чем меньше, тем весомее первые места

bool isVectorMethod(const std::string& method) {
    return method == "hnsw" || method == "brute_force" || method == "kmeans";
}

}  // namespace

SearchResult fuseRrf(const SearchResult& first, const SearchResult& second, std::size_t k) {
    struct Fused {
        float score = 0.0f;        // сумма 1 / (kRrf + ранг) по выдачам
        std::size_t bestRank = 0;  // лучший ранг в любой из выдач
        std::string id;
    };
    std::vector<Fused> fused;
    std::unordered_map<std::string, std::size_t> position;  // id документа → индекс в fused
    for (const SearchResult* list : {&first, &second}) {
        std::unordered_set<std::string> seen;
        for (std::size_t rank = 0; rank < list->size(); ++rank) {
            const std::string& id = (*list)[rank].id;
            if (!seen.insert(id).second) continue;
            const auto added = position.emplace(id, fused.size());
            if (added.second) fused.push_back({0.0f, rank, id});
            Fused& entry = fused[added.first->second];
            entry.score += 1.0f / (kRrf + static_cast<float>(rank + 1));
            entry.bestRank = std::min(entry.bestRank, rank);
        }
    }
    // При равной сумме выше тот, кто лучше ранжирован в одной из выдач, затем — по id.
    const auto better = [](const Fused& a, const Fused& b) {
        if (a.score != b.score) return a.score > b.score;
        if (a.bestRank != b.bestRank) return a.bestRank < b.bestRank;
        return a.id < b.id;
    };
    const std::size_t count = std::min(k, fused.size());
    std::partial_sort(fused.begin(), fused.begin() + static_cast<std::ptrdiff_t>(count), fused.end(), better);
    SearchResult hits;
    hits.reserve(count);
    for (std::size_t i = 0; i < count; ++i) hits.push_back({fused[i].id, fused[i].score});
    return hits;
}

SearchResult SearchService::searchBm25(std::string text, int k) {
    SearchResult hits;
    // FTS знает документы по номерам; во внешние id их переводит corpusIds().
    for (const auto& [doc, score] : indexes_.fts().search_scored(text, k))
        hits.push_back({indexes_.corpusIds()[static_cast<std::size_t>(doc)], score});
    return hits;
}

VectorIndex& SearchService::prepareVector(const std::string& method, const SearchRequest& request) {
    if (method == "brute_force") return indexes_.brute();
    if (method == "hnsw") {
        hnsw::Index& index = indexes_.hnsw();
        index.setEfSearch(request.efSearch);
        return index;
    }
    kmeans::Index& index = indexes_.kmeans();
    index.setProbes(static_cast<std::size_t>(request.nprobe));
    return index;
}

SearchResponse SearchService::search(const SearchRequest& request) {
    const bool hybrid = request.method == "hybrid";
    const bool withVector = request.method != "bm25";  // все методы, кроме чистого bm25
    // Векторный индекс: сам метод, а для hybrid — названный в vector_method.
    const std::string& vectorMethod = hybrid ? request.vectorMethod : request.method;
    // Метод проверяем до загрузки индексов: ошибочный запрос не должен запускать их построение.
    if (withVector && !isVectorMethod(vectorMethod))
        throw std::runtime_error(std::string(hybrid ? "unknown vector_method: " : "unknown method: ") +
                                 vectorMethod);

    // Подготовка индексов — до замера времени: загрузка и построение не входят в time_ms.
    // Для bm25 эмбеддинг не нужен, поэтому модель и векторные индексы его не трогают.
    if (!withVector || hybrid) indexes_.fts();
    VectorIndex* vectorIndex = nullptr;
    if (withVector) vectorIndex = &prepareVector(vectorMethod, request);

    SearchResult hits;
    const auto start = std::chrono::steady_clock::now();
    if (!vectorIndex) {
        hits = searchBm25(request.query, request.k);
    } else {
        // Эмбеддинг запроса считается один раз — для векторного поиска и для hybrid.
        embedding query(indexes_.model().getSentenceEmbed(request.query));
        if (query.emb.empty()) throw std::runtime_error("query embedding is empty");
        hits = vectorIndex->search_vector(query, static_cast<std::size_t>(request.k), true);
        if (hybrid) hits = fuseRrf(searchBm25(request.query, request.k), hits, static_cast<std::size_t>(request.k));
    }
    SearchResponse response;
    response.method = request.method;
    response.ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start).count();
    response.hits = std::move(hits);
    return response;
}
