#include "hnsw.h"

#include <algorithm>
#include <cmath>
#include <functional>
#include <queue>
#include <stdexcept>
#include <utility>

namespace hnsw {

namespace {

// visited — битовое поле по одному биту на вершину: 1 значит, что вершина уже посчитана.
std::vector<std::uint64_t> new_visited(std::size_t count) {
    return std::vector<std::uint64_t>((count + 63) / 64, 0);
}
bool is_visited(const std::vector<std::uint64_t>& visited, std::uint32_t id) {
    return (visited[id >> 6] >> (id & 63)) & 1;
}
void mark_visited(std::vector<std::uint64_t>& visited, std::uint32_t id) {
    visited[id >> 6] |= std::uint64_t{1} << (id & 63);
}

std::string dimension_error(const char* method, std::size_t got, std::size_t expected) {
    return std::string("hnsw::Index::") + method + ": embedding of dimension " + std::to_string(got) +
           ", expected " + std::to_string(expected);
}

// Сортирует кандидатов от ближнего к дальнему.
void sort_by_similarity(std::vector<Candidate>& candidates) {
    std::sort(candidates.begin(), candidates.end(), std::greater<Candidate>{});
}

}  // namespace

Index::Index(Multiply multiply) : Index(multiply, Params()) {}

Index::Index(Multiply multiply, const Params& params)
    : multiply_(multiply), params_(params), rng_(params.seed) {
    if (params_.M < 2 || params_.ef_construction < 1 || params_.ef_search < 1 || params_.max_level < 1) {
        throw std::invalid_argument("hnsw::Index: M must be >= 2, ef_construction, ef_search and max_level >= 1");
    }
    level_mult_ = 1.0 / std::log(params_.M);
}

void Index::add(const std::string& id, const Embedding& embedding) {
    if (embedding.empty()) throw std::invalid_argument("hnsw::Index::add: embedding is empty");
    if (dim_ == 0) {
        dim_ = embedding.size();
    } else if (embedding.size() != dim_) {
        throw std::invalid_argument(dimension_error("add", embedding.size(), dim_));
    }

    const auto index = static_cast<std::uint32_t>(ids_.size());
    ids_.push_back(id);
    vectors_.insert(vectors_.end(), embedding.begin(), embedding.end());
    inv_norms_.push_back(common::inverse_norm(embedding.data(), dim_, multiply_));
    nodes_.emplace_back();
    if (built_) {  // граф уже построен — вставляем вершину сразу
        insert(index);
        ++indexed_;
    }
}

void Index::build() {
    for (; indexed_ < nodes_.size(); ++indexed_) insert(static_cast<std::uint32_t>(indexed_));
    built_ = true;
}

SearchResult Index::search_vector(const Embedding& query, std::size_t k) const {
    if (!built_) throw std::logic_error("hnsw::Index: call build() before search");
    SearchResult hits;
    if (k == 0 || nodes_.empty()) return hits;
    if (query.size() != dim_) throw std::invalid_argument(dimension_error("search", query.size(), dim_));

    const float* raw_query = query.data();
    const float query_inv_norm = common::inverse_norm(raw_query, dim_, multiply_);
    const std::size_t ef = std::max(static_cast<std::size_t>(params_.ef_search), k);

    std::vector<Candidate> found;
    if (nodes_.size() <= ef) {
        // Луч покрывает весь индекс — считаем всё подряд, результат получается точным.
        found.reserve(nodes_.size());
        for (std::size_t id = 0; id < nodes_.size(); ++id) {
            found.push_back({similarity(raw_query, query_inv_norm, static_cast<std::uint32_t>(id)),
                             static_cast<std::uint32_t>(id)});
        }
        sort_by_similarity(found);
    } else {
        std::vector<std::uint64_t> visited = new_visited(nodes_.size());
        // Спускаемся с верхнего слоя к лучшей точке входа и ищем на нулевом.
        float sim = similarity(raw_query, query_inv_norm, entry_point_);
        const std::uint32_t entry = descend(raw_query, query_inv_norm, entry_point_, top_level_, 0, sim);
        found = search_layer(raw_query, query_inv_norm, entry, sim, ef, 0, visited);
    }

    const std::size_t count = std::min(k, found.size());
    hits.reserve(count);
    for (std::size_t i = 0; i < count; ++i) hits.push_back({ids_[found[i].id], found[i].sim});
    return hits;
}

float Index::similarity(const float* query, float query_inv_norm, std::uint32_t id) const {
    return common::dot(query, embedding_at(id), dim_, multiply_) * query_inv_norm * inv_norms_[id];
}

// Уровень вершины случаен: чем выше, тем реже. Вершина уровня l попадает в слои 0..l,
// поэтому слой l встречается примерно в M раз реже слоя l - 1.
int Index::random_level() {
    std::uniform_real_distribution<double> uniform(0.0, 1.0);
    const int level = static_cast<int>(-std::log(1.0 - uniform(rng_)) * level_mult_);
    return std::min(level, params_.max_level - 1);
}

// Вставляет вершину id в граф: выбирает ей уровень, спускается от точки входа до этого уровня
// и связывает с ближайшими вершинами на каждом слое.
void Index::insert(std::uint32_t id) {
    const int level = random_level();
    nodes_[id].links.resize(level + 1);
    if (top_level_ < 0) {  // первая вершина — просто точка входа
        entry_point_ = id;
        top_level_ = level;
        return;
    }

    const float* query = embedding_at(id);
    const float query_inv_norm = inv_norms_[id];
    std::vector<std::uint64_t> visited = new_visited(nodes_.size());
    float sim = similarity(query, query_inv_norm, entry_point_);
    std::uint32_t entry = descend(query, query_inv_norm, entry_point_, top_level_, level, sim);

    for (int current = std::min(level, top_level_); current >= 0; --current) {
        std::fill(visited.begin(), visited.end(), 0);  // связи на каждом слое свои
        const std::vector<Candidate> found =
            search_layer(query, query_inv_norm, entry, sim, static_cast<std::size_t>(params_.ef_construction),
                         current, visited);
        const std::vector<std::uint32_t> neighbours =
            select_neighbours(found, static_cast<std::size_t>(params_.M));
        nodes_[id].links[current] = neighbours;

        const std::size_t max_links = current == 0 ? 2 * static_cast<std::size_t>(params_.M)
                                                   : static_cast<std::size_t>(params_.M);
        for (std::uint32_t neighbour : neighbours) {
            std::vector<std::uint32_t>& links = nodes_[neighbour].links[current];
            links.push_back(id);
            if (links.size() <= max_links) continue;
            // У соседа стало слишком много связей — оставляем ему самые полезные.
            std::vector<Candidate> candidates;
            candidates.reserve(links.size());
            for (std::uint32_t link : links) {
                candidates.push_back({similarity(embedding_at(neighbour), inv_norms_[neighbour], link), link});
            }
            links = select_neighbours(candidates, max_links);
        }
        entry = found.front().id;  // на слой ниже заходим с лучшей из найденных здесь
        sim = found.front().sim;
    }
    if (level > top_level_) {  // новая вершина выше всех — теперь поиск начинается с неё
        entry_point_ = id;
        top_level_ = level;
    }
}

// Жадный спуск по слоям от from_level до to_level + 1: пока у вершины есть сосед ближе неё самой,
// переходим к нему. Возвращает вершину, с которой надо продолжать на to_level.
std::uint32_t Index::descend(const float* query, float query_inv_norm, std::uint32_t entry,
                             int from_level, int to_level, float& sim) const {
    for (int level = from_level; level > to_level; --level) {
        bool improved = true;
        while (improved) {
            improved = false;
            for (std::uint32_t neighbour : nodes_[entry].links[level]) {
                const float neighbour_sim = similarity(query, query_inv_norm, neighbour);
                if (neighbour_sim > sim) {
                    sim = neighbour_sim;
                    entry = neighbour;
                    improved = true;
                }
            }
        }
    }
    return entry;
}

// Поиск на одном слое лучом ширины ef: начиная с entry расширяет множество найденных вершин,
// пока ближайший ещё не развёрнутый кандидат лучше худшего из найденных.
// Возвращает не более ef вершин — от ближней к дальней.
std::vector<Candidate> Index::search_layer(const float* query, float query_inv_norm, std::uint32_t entry,
                                           float entry_sim, std::size_t ef, int level,
                                           std::vector<std::uint64_t>& visited) const {
    // found — все найденные (их не больше ef): наверху самый далёкий.
    // candidates — те, чьи соседи ещё не просмотрены: наверху самый близкий.
    std::priority_queue<Candidate, std::vector<Candidate>, std::greater<Candidate>> found;
    std::priority_queue<Candidate> candidates;
    candidates.push({entry_sim, entry});
    found.push({entry_sim, entry});
    mark_visited(visited, entry);

    while (!candidates.empty()) {
        const Candidate current = candidates.top();
        candidates.pop();
        // Самый близкий кандидат дальше худшего из найденных — лучше уже не будет.
        if (current.sim < found.top().sim) break;

        for (std::uint32_t neighbour : nodes_[current.id].links[level]) {
            if (is_visited(visited, neighbour)) continue;
            mark_visited(visited, neighbour);
            const float neighbour_sim = similarity(query, query_inv_norm, neighbour);
            if (found.size() < ef || neighbour_sim > found.top().sim) {
                candidates.push({neighbour_sim, neighbour});
                found.push({neighbour_sim, neighbour});
                if (found.size() > ef) found.pop();  // самый далёкий вылетает
            }
        }
    }

    std::vector<Candidate> result;
    result.reserve(found.size());
    for (; !found.empty(); found.pop()) result.push_back(found.top());
    sort_by_similarity(result);
    return result;
}

// Выбирает из кандидатов не больше max_count соседей. Кандидат пропускается, если он ближе
// к какому-нибудь уже выбранному соседу, чем к вершине, для которой отбираем (её схожесть
// лежит в Candidate::sim): такая связь лишняя, а граф без неё связнее (эвристика из статьи о HNSW).
// Если выбрано меньше max_count, добираем самыми близкими из пропущенных.
std::vector<std::uint32_t> Index::select_neighbours(const std::vector<Candidate>& candidates,
                                                    std::size_t max_count) const {
    std::vector<Candidate> sorted = candidates;
    sort_by_similarity(sorted);

    std::vector<std::uint32_t> selected;
    std::vector<std::uint32_t> skipped;
    selected.reserve(max_count);
    for (const Candidate& candidate : sorted) {
        if (selected.size() == max_count) break;
        bool closer_to_selected = false;
        for (std::uint32_t id : selected) {
            if (similarity(embedding_at(id), inv_norms_[id], candidate.id) > candidate.sim) {
                closer_to_selected = true;
                break;
            }
        }
        (closer_to_selected ? skipped : selected).push_back(candidate.id);
    }
    for (std::uint32_t id : skipped) {
        if (selected.size() == max_count) break;
        selected.push_back(id);
    }
    return selected;
}

}  // namespace hnsw
