#pragma once

// Поиск по эмбеддингам в графе HNSW (Malkov, Yashunin, 2016): многослойный граф,
// в котором верхние слои редкие и служат для быстрого спуска к нужной области,
// а на нижнем лежат все элементы.
//
//   hnsw::Index index(common::Multiply::Simd);  // или common::Multiply::Scalar
//   for (...) index.add(id, embedding);
//   index.build();
//   Query query{"текст запроса", query_embedding};
//   SearchResult hits = index.search(query, k);  // k самых близких, от ближнего к дальнему
//
// Поиск приближённый: чем больше Params::ef_search, тем он дольше и точнее. Со значениями
// по умолчанию recall@10 около 0.96–1.0, пока элементов тысячи. На десятках тысяч случайных
// векторов большой размерности он опускается до ~0.84 — тогда ставьте ef_search = 400
// (recall ~0.96, поиск вдвое дольше).

#include <cstddef>
#include <cstdint>
#include <random>
#include <string>
#include <vector>

#include "../common/similarity.h"
#include "../common/types.h"
#include "../common/vector_index.h"

namespace hnsw {

using common::Multiply;

// Элемент индекса и его схожесть с запросом.
struct Candidate {
    float sim;
    std::uint32_t id;

    // «Больше» значит ближе; при равной схожести ближе тот, у кого меньше id.
    friend bool operator<(const Candidate& a, const Candidate& b) {
        return a.sim < b.sim || (a.sim == b.sim && a.id > b.id);
    }
    friend bool operator>(const Candidate& a, const Candidate& b) { return b < a; }
};

class Index : public VectorIndex {
public:
    struct Params {
        int M = 32;                 // максимум соседей у вершины на слоях выше нулевого; на нулевом — 2*M
        int ef_construction = 200;  // ширина луча при вставке: больше — дольше build(), качественнее граф
        int ef_search = 200;        // ширина луча при поиске (k её не превышает): больше — дольше search(), выше recall
        int max_level = 16;         // больше столько слоёв в графе не будет
        std::uint32_t seed = 42;    // зерно генератора уровней вершин
    };

    // multiply выбирает, чем считается скалярное произведение: AVX или обычным циклом.
    explicit Index(Multiply multiply = Multiply::Simd);
    Index(Multiply multiply, const Params& params);

    void add(const std::string& id, const Embedding& embedding) override;
    void build() override;
    SearchResult search_vector(const Embedding& query, std::size_t k) const override;

    std::size_t size() const { return ids_.size(); }  // сколько элементов добавлено
    std::size_t dim() const { return dim_; }          // длина эмбеддингов; 0 у пустого индекса

private:
    // links[level] — соседи вершины на этом слое. Слоёв у вершины столько, сколько в ней списков.
    struct Node {
        std::vector<std::vector<std::uint32_t>> links;
    };

    const float* embedding_at(std::uint32_t id) const { return vectors_.data() + id * dim_; }
    float similarity(const float* query, float query_inv_norm, std::uint32_t id) const;
    int random_level();
    void insert(std::uint32_t id);
    std::uint32_t descend(const float* query, float query_inv_norm, std::uint32_t entry,
                          int from_level, int to_level, float& sim) const;
    std::vector<Candidate> search_layer(const float* query, float query_inv_norm, std::uint32_t entry,
                                        float entry_sim, std::size_t ef, int level,
                                        std::vector<std::uint64_t>& visited) const;
    std::vector<std::uint32_t> select_neighbours(const std::vector<Candidate>& candidates,
                                                 std::size_t max_count) const;

    Multiply multiply_;
    Params params_;
    double level_mult_;  // 1 / ln(M)
    std::size_t dim_ = 0;

    std::vector<std::string> ids_;
    std::vector<float> vectors_;    // эмбеддинги подряд: элемент i лежит в [i * dim_, (i + 1) * dim_)
    std::vector<float> inv_norms_;  // обратные длины эмбеддингов
    std::vector<Node> nodes_;       // граф
    std::size_t indexed_ = 0;       // сколько элементов уже вставлено в граф
    std::uint32_t entry_point_ = 0; // самая верхняя вершина графа, с неё начинается поиск
    int top_level_ = -1;            // её слой; -1, пока граф пуст
    bool built_ = false;
    std::mt19937 rng_;
};

}  // namespace hnsw
