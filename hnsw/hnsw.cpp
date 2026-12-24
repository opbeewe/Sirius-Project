#include "hnsw.h"
#include "../vector_search/vsearch.h"
#include <algorithm>
#include <chrono>
#include <cstdlib>
#include <iostream>
#include <cmath>
#include <functional>
#include <fstream>
#include <limits>
#include <queue>
#include <stdexcept>
#include <utility>

namespace hnsw {

namespace {

std::string dimension_error(const char* method, std::size_t got, std::size_t expected) {
    return std::string("hnsw::Index::") + method + ": embedding of dimension " + std::to_string(got) +
           ", expected " + std::to_string(expected);
}

// Сортирует кандидатов от ближнего к дальнему.
void sort_by_similarity(std::vector<Candidate>& candidates) {
    std::sort(candidates.begin(), candidates.end(), std::greater<Candidate>{});
}

}  // namespace

Index::Index() : Index(Params()) {}

Index::Index(const Params& params)
    :  params_(params), rng_(params.seed) {
    if (params_.M < 2 || params_.ef_construction < 1 || params_.ef_search < 1 || params_.max_level < 1) {
        throw std::invalid_argument("hnsw::Index: M must be >= 2, ef_construction, ef_search and max_level >= 1");
    }
    level_mult_ = 1.0 / std::log(params_.M);
}

void Index::initialize(const std::filesystem::path& dir, std::size_t dimension) {
    if (dimension == 0 || dimension > std::numeric_limits<std::size_t>::max() / sizeof(float))
        throw std::invalid_argument("HNSW: invalid dimension");

    std::ifstream ids(dir / "ids.txt");
    std::ifstream data(dir / "documents.f32", std::ios::binary);
    if (!ids || !data) throw std::runtime_error("HNSW: cannot open vectors in " + dir.string());

    const auto bytes = dimension * sizeof(float);
    const auto size = std::filesystem::file_size(dir / "documents.f32");
    if (!size || size % bytes || size / bytes > std::numeric_limits<std::uint32_t>::max())
        throw std::runtime_error("HNSW: invalid documents.f32 size");

    // add() сохраняет указатели. Резервируем память до первой вставки.
    Index next(params_);
    next.storage_ = std::make_shared<std::vector<embedding>>();
    next.storage_->reserve(size / bytes);
    std::vector<float> row(dimension);
    std::string id;
    while (std::getline(ids, id)) {
        if (!id.empty() && id.back() == '\r') id.pop_back();
        if (id.empty()) throw std::runtime_error("HNSW: empty document ID");
        if (!data.read(reinterpret_cast<char*>(row.data()), bytes))
            throw std::runtime_error("HNSW: missing vectors or wrong dimension");
        next.storage_->emplace_back(row);
        next.add(id, next.storage_->back(), true);
    }
    if (ids.bad() || next.size() != size / bytes)
        throw std::runtime_error("HNSW: ID count does not match vector count");

    next.build();
    *this = std::move(next);
}

SearchResult Index::search(const embedding& query, std::size_t k) const {
    return search_vector(query, k, true);
}

SearchResult Index::search(const std::vector<float>& query, std::size_t k) const {
    return search(embedding(query), k);
}

void Index::add(const std::string& id, const embedding& embed, bool flag) {
    if (embed.emb.empty()) throw std::invalid_argument("hnsw::Index::add: embedding is empty");
    if (dim_ == 0) {
        dim_ = embed.emb.size();
    } else if (embed.emb.size() != dim_) {
        throw std::invalid_argument(dimension_error("add", embed.emb.size(), dim_));
    }

    const auto index = static_cast<std::uint32_t>(ids_.size());
    ids_.push_back(id);
    const embedding* ans = &embed;
    vectors_.push_back(ans);
    nodes_.emplace_back();
    if (built_) {  // граф уже построен — вставляем вершину сразу
        insert(index,flag);
        ++indexed_;
    }
}

void Index::setEfSearch(int value) {
    if (value < 1) throw std::invalid_argument("ef_search must be positive");
    params_.ef_search = value;
}

void Index::build() {
    const char* setting = std::getenv("HNSW_PROGRESS_INTERVAL_SEC");
    const long interval_seconds = setting ? std::strtol(setting, nullptr, 10) : 0;
    const auto interval = std::chrono::seconds(interval_seconds > 0 ? interval_seconds : 0);
    auto next_report = std::chrono::steady_clock::now() + interval;
    for (; indexed_ < nodes_.size(); ++indexed_) {
        insert(static_cast<std::uint32_t>(indexed_), true);
        if (interval_seconds > 0 && (indexed_ & 1023) == 0) {
            const auto now = std::chrono::steady_clock::now();
            if (now >= next_report) {
                std::cerr << "HNSW progress: " << (indexed_ + 1) << '/' << nodes_.size()
                          << " (" << 100.0 * (indexed_ + 1) / nodes_.size() << "%)\n";
                next_report = now + interval;
            }
        }
    }
    built_ = true;
    if (interval_seconds > 0) std::cerr << "HNSW progress: " << indexed_ << '/' << nodes_.size() << " (100%)\n";
}

SearchResult Index::search_vector(const embedding& query, std::size_t k, bool flag) const {
    if (!built_) throw std::logic_error("hnsw::Index: call build() before search");
    SearchResult hits;
    if (k == 0 || nodes_.empty()) return hits;
    if (query.emb.size() != dim_) throw std::invalid_argument(dimension_error("search", query.emb.size(), dim_));


    const std::size_t ef = std::max(static_cast<std::size_t>(params_.ef_search), k);

    std::vector<Candidate> found;
    if (nodes_.size() <= ef) {
        // Луч покрывает весь индекс — считаем всё подряд, результат получается точным.
        found.reserve(nodes_.size());
        for (std::size_t id = 0; id < nodes_.size(); ++id) {
            found.push_back({ query.similarity_opt(*vectors_[id]),static_cast<std::uint32_t>(id)});
        }
        sort_by_similarity(found);
    } else {
        std::unordered_set<std::uint32_t> visited;
        // Спускаемся с верхнего слоя к лучшей точке входа и ищем на нулевом.
        float sim = vectors_[entry_point_]->similarity_opt(query);
        const std::uint32_t entry = descend(query, entry_point_, top_level_, 0, sim,flag);
        found = search_layer(query, entry, sim, ef, 0, visited,flag);
    }

    const std::size_t count = std::min(k, found.size());
    hits.reserve(count);
    for (std::size_t i = 0; i < count; ++i) hits.push_back({ids_[found[i].id], found[i].sim});
    return hits;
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
void Index::insert(std::uint32_t id, bool flag) {
    const int level = random_level();
    nodes_[id].links.resize(level + 1);
    if (top_level_ < 0) {  // первая вершина — просто точка входа
        entry_point_ = id;
        top_level_ = level;
        return;
    }

    std::unordered_set<std::uint32_t> visited;
    float sim = vectors_[id]->similarity(*vectors_[entry_point_],flag);
    std::uint32_t entry = descend(*vectors_[id],entry_point_, top_level_, level, sim,flag);

    for (int current = std::min(level, top_level_); current >= 0; --current) {
        visited.clear();  // связи на каждом слое свои
        const std::vector<Candidate> found =
            search_layer(*vectors_[id],entry, sim, static_cast<std::size_t>(params_.ef_construction),
                         current, visited,flag);
        const std::vector<std::uint32_t> neighbours =
            select_neighbours(found, static_cast<std::size_t>(params_.M),flag);
        nodes_[id].links[current] = neighbours;

        const std::size_t max_links = current == 0 ? 2 * static_cast<std::size_t>(params_.M)
                                                   : static_cast<std::size_t>(params_.M);
        for (std::uint32_t neighbour : neighbours) {
            std::vector<std::uint32_t>& links = nodes_[neighbour].links[current];
            links.push_back(id);
            if (links.size() <= max_links) continue;
            // При переполнении оставляем самые близкие связи. Это сокращает
            // обратное обновление до линейного прохода по списку соседей.
            std::vector<Candidate> candidates;
            candidates.reserve(links.size());
            for (std::uint32_t link : links) {
                candidates.push_back({vectors_[neighbour]->similarity(*vectors_[link], flag), link});
            }
            std::nth_element(candidates.begin(), candidates.begin() + max_links,
                             candidates.end(), std::greater<Candidate>{});
            links.clear();
            for (std::size_t i = 0; i < max_links; ++i) links.push_back(candidates[i].id);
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
std::uint32_t Index::descend(const embedding&query, std::uint32_t entry,
                             int from_level, int to_level, float& sim, bool flag) const {
    for (int level = from_level; level > to_level; --level) {
        bool improved = true;
        while (improved) {
            improved = false;
            for (std::uint32_t neighbour : nodes_[entry].links[level]) {
                const float neighbour_sim = vectors_[neighbour]->similarity(query,flag);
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
std::vector<Candidate> Index::search_layer(const embedding &query, uint32_t entry,
                                           float entry_sim, std::size_t ef, int level,
                                           std::unordered_set<std::uint32_t>& visited, bool flag) const {
    // found — все найденные (их не больше ef): наверху самый далёкий.
    // candidates — те, чьи соседи ещё не просмотрены: наверху самый близкий.
    std::priority_queue<Candidate, std::vector<Candidate>, std::greater<Candidate>> found;
    std::priority_queue<Candidate> candidates;
    candidates.push({entry_sim, entry});
    found.push({entry_sim, entry});
    visited.insert(entry);

    while (!candidates.empty()) {
        const Candidate current = candidates.top();
        candidates.pop();
        // Самый близкий кандидат дальше худшего из найденных — лучше уже не будет.
        if (current.sim < found.top().sim) break;

        for (std::uint32_t neighbour : nodes_[current.id].links[level]) {
            if (!visited.insert(neighbour).second) continue;
            const float neighbour_sim = vectors_[neighbour]->similarity(query,flag);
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
                                                    std::size_t max_count, bool flag) const {

    std::vector<std::uint32_t> selected;
    std::vector<std::uint32_t> skipped;
    selected.reserve(max_count);
    for (const Candidate& candidate : candidates) {
        if (selected.size() == max_count) break;
        bool closer_to_selected = false;
        for (std::uint32_t id : selected) {
            if (vectors_[id]->similarity(*vectors_[candidate.id], flag) > candidate.sim) {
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

