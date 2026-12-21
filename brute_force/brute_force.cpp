#include "brute_force.h"

#include <algorithm>
#include <cstdint>
#include <functional>
#include <queue>
#include <stdexcept>
#include <utility>

namespace brute_force {

namespace {

struct Scored {
    float sim;
    std::uint32_t id;

    // «Больше» значит ближе; при равной схожести ближе тот, у кого меньше id.
    friend bool operator<(const Scored& a, const Scored& b) {
        return a.sim < b.sim || (a.sim == b.sim && a.id > b.id);
    }
    friend bool operator>(const Scored& a, const Scored& b) { return b < a; }
};

std::string dimension_error(const char* method, std::size_t got, std::size_t expected) {
    return std::string("brute_force::Index::") + method + ": embedding of dimension " +
           std::to_string(got) + ", expected " + std::to_string(expected);
}

}  // namespace

Index::Index(Multiply multiply) : multiply_(multiply) {}

void Index::add(const std::string& id, const Embedding& embedding) {
    if (embedding.empty()) throw std::invalid_argument("brute_force::Index::add: embedding is empty");
    if (dim_ == 0) {
        dim_ = embedding.size();
    } else if (embedding.size() != dim_) {
        throw std::invalid_argument(dimension_error("add", embedding.size(), dim_));
    }

    ids_.push_back(id);
    vectors_.insert(vectors_.end(), embedding.begin(), embedding.end());
    inv_norms_.push_back(common::inverse_norm(embedding.data(), dim_, multiply_));
}

void Index::build() {
    built_ = true;  // строить нечего, обратные длины посчитаны в add()
}

SearchResult Index::search_vector(const Embedding& query, std::size_t k) const {
    if (!built_) throw std::logic_error("brute_force::Index: call build() before search");
    SearchResult hits;
    if (k == 0 || ids_.empty()) return hits;
    if (query.size() != dim_) throw std::invalid_argument(dimension_error("search", query.size(), dim_));

    // Считаем схожесть с каждым элементом, держа в куче k лучших, чтобы не сортировать всё.
    const float* raw_query = query.data();
    const float query_inv_norm = common::inverse_norm(raw_query, dim_, multiply_);
    const std::size_t count = std::min(k, ids_.size());
    std::priority_queue<Scored, std::vector<Scored>, std::greater<Scored>> best;  // наверху самый далёкий из лучших
    for (std::size_t i = 0; i < ids_.size(); ++i) {
        const Scored scored{common::dot(raw_query, vectors_.data() + i * dim_, dim_, multiply_) * query_inv_norm *
                                inv_norms_[i],
                            static_cast<std::uint32_t>(i)};
        if (best.size() < count || best.top() < scored) {  // худший из лучших дальше нового
            best.push(scored);
            if (best.size() > count) best.pop();  // самый далёкий вылетает
        }
    }

    hits.reserve(count);
    for (; !best.empty(); best.pop()) hits.push_back({ids_[best.top().id], best.top().sim});
    std::reverse(hits.begin(), hits.end());  // куча выдаёт от далёкого к ближнему
    return hits;
}

}  // namespace brute_force
