#pragma once


#include <cstddef>
#include <cstdint>
#include <random>
#include <string>
#include <vector>
#include <unordered_set>

#include "../common/types.h"
#include "../common/vector_index.h"
#include "../vector_search/vsearch.h"

namespace hnsw {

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
    Index();
    Index(const Params &params);

    void add(const std::string& id,const embedding& embedding, bool flag);
    void build();
    void setEfSearch(int value);
    SearchResult search_vector(const embedding& query, std::size_t k, bool flag) const override;

    std::size_t size() const { return ids_.size(); }  // сколько элементов добавлено
    std::size_t dim() const { return dim_; }          // длина эмбеддингов; 0 у пустого индекса

private:
    // links[level] — соседи вершины на этом слое. Слоёв у вершины столько, сколько в ней списков.
    struct Node {
        std::vector<std::vector<std::uint32_t>> links;
    };

    int random_level();
    void insert(std::uint32_t id,bool flag);
    std::uint32_t descend(const embedding &query, std::uint32_t entry,
                          int from_level, int to_level, float& sim, bool flag) const;
    std::vector<Candidate> search_layer(const embedding& query, std::uint32_t entry,
                                        float entry_sim, std::size_t ef, int level,
                                        std::unordered_set<std::uint32_t>& visited, bool flag) const;
    std::vector<std::uint32_t> select_neighbours(const std::vector<Candidate>& candidates,
                                                 std::size_t max_count, bool flag) const;


    Params params_;
    double level_mult_;  // 1 / ln(M)
    std::size_t dim_ = 0;

    std::vector<std::string> ids_;
    std::vector<const embedding*> vectors_;    // эмбеддинги подряд: элемент i лежит в [i * dim_, (i + 1) * dim_)
    std::vector<Node> nodes_;       // граф
    std::size_t indexed_ = 0;       // сколько элементов уже вставлено в граф
    std::uint32_t entry_point_ = 0; // самая верхняя вершина графа, с неё начинается поиск
    int top_level_ = -1;            // её слой; -1, пока граф пуст
    bool built_ = false;
    std::mt19937 rng_;
};

}  // namespace hnsw

