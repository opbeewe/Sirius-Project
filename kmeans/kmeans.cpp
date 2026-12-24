#include "kmeans.h"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <functional>
#include <limits>
#include <numeric>
#include <queue>
#include <random>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace kmeans {

namespace {

// ── Общие вспомогательные функции ──────────────────────────────────────────

std::string dimension_error(const char* method, std::size_t got, std::size_t expected) {
    return std::string("kmeans::Index::") + method + ": embedding of dimension " +
           std::to_string(got) + ", expected " + std::to_string(expected);
}

// Кандидат в ответе. «Больше» значит ближе; при равной близости ближе тот,
// у кого меньше индекс (так же, как в brute_force и hnsw).
struct Scored {
    float sim;
    std::uint32_t id;

    friend bool operator<(const Scored& a, const Scored& b) {
        return a.sim < b.sim || (a.sim == b.sim && a.id > b.id);
    }
    friend bool operator>(const Scored& a, const Scored& b) { return b < a; }
};

// Строгий порядок «лучше — раньше»: по убыванию близости, затем по возрастанию id.
bool better(const Scored& a, const Scored& b) {
    return a.sim > b.sim || (a.sim == b.sim && a.id < b.id);
}

// Нормализованная копия эмбеддинга. embedding сам обновляет len только в
// конструкторе, поэтому после изменения emb собираем объект заново.
embedding normalized_copy(const embedding& source) {
    const std::vector<float>& values = source.emb;
    double norm2 = 0.0;
    for (float value : values) norm2 += static_cast<double>(value) * value;
    if (!(norm2 > 0.0)) return embedding(values);

    const float inverse_norm = static_cast<float>(1.0 / std::sqrt(norm2));
    std::vector<float> unit(values.size());
    for (std::size_t i = 0; i < values.size(); ++i) unit[i] = values[i] * inverse_norm;
    return embedding(unit);
}

// Центроид — нормированное среднее векторов кластера.
embedding normalized_mean(const embedding& sum, std::size_t count) {
    std::vector<float> mean = sum.emb;
    const float inverse_count = 1.0f / static_cast<float>(count);
    double norm2 = 0.0;
    for (float& value : mean) {
        value *= inverse_count;
        norm2 += static_cast<double>(value) * value;
    }
    if (norm2 > 0.0) {
        const float inverse_norm = static_cast<float>(1.0 / std::sqrt(norm2));
        for (float& value : mean) value *= inverse_norm;
    }
    return embedding(mean);
}

// Номер ближайшего центроида; близость в best_similarity (если указатель не nullptr).
std::size_t closest_centroid(const embedding& point,
                             const std::vector<embedding>& centroids,
                             float* best_similarity = nullptr) {
    std::size_t best = 0;
    float similarity = point.similarity_opt(centroids[0]);
    for (std::size_t c = 1; c < centroids.size(); ++c) {
        const float candidate = point.similarity_opt(centroids[c]);
        if (candidate > similarity) {
            similarity = candidate;
            best = c;
        }
    }
    if (best_similarity != nullptr) *best_similarity = similarity;
    return best;
}

std::vector<embedding> zero_embeddings(std::size_t count, std::size_t dim) {
    std::vector<embedding> result;
    result.reserve(count);
    for (std::size_t c = 0; c < count; ++c) result.emplace_back(std::vector<float>(dim, 0.0f));
    return result;
}

// ── Обучение ───────────────────────────────────────────────────────────────

std::vector<std::uint32_t> training_sample(std::size_t n, std::size_t cluster_count,
                                           std::size_t train_limit, std::mt19937& rng) {
    std::vector<std::uint32_t> sample(n);
    std::iota(sample.begin(), sample.end(), std::uint32_t{0});
    if (train_limit == 0 || train_limit >= n) return sample;

    // Кластеров не может быть больше, чем точек обучения.
    const std::size_t keep = std::max(train_limit, cluster_count);
    if (keep < n) {
        std::shuffle(sample.begin(), sample.end(), rng);
        sample.resize(keep);
    }
    return sample;
}

// K-means++: первый центроид — случайная точка, каждый следующий выбирается
// с вероятностью, пропорциональной квадрату расстояния до ближайшего из уже
// выбранных центроидов.
std::vector<embedding> initial_centroids(const std::vector<embedding>& vectors,
                                         const std::vector<std::uint32_t>& sample,
                                         std::size_t cluster_count, std::mt19937& rng) {
    const std::size_t train_size = sample.size();
    std::uniform_int_distribution<std::size_t> pick(0, train_size - 1);

    std::vector<embedding> centroids;
    centroids.reserve(cluster_count);
    centroids.push_back(vectors[sample[pick(rng)]]);

    // nearest[j] — максимальная близость точки sample[j] к уже выбранным центроидам.
    std::vector<float> nearest(train_size);
    for (std::size_t j = 0; j < train_size; ++j) {
        nearest[j] = vectors[sample[j]].similarity_opt(centroids.back());
    }

    std::vector<double> weights(train_size);
    for (std::size_t c = 1; c < cluster_count; ++c) {
        double total = 0.0;
        for (std::size_t j = 0; j < train_size; ++j) {
            const float distance = std::max(0.0f, 1.0f - nearest[j]);
            weights[j] = static_cast<double>(distance) * distance;
            total += weights[j];
        }

        std::size_t chosen = train_size - 1;
        if (total > 0.0) {
            std::uniform_real_distribution<double> distribution(0.0, total);
            const double target = distribution(rng);
            double accumulated = 0.0;
            for (std::size_t j = 0; j < train_size; ++j) {
                accumulated += weights[j];
                if (accumulated >= target) {
                    chosen = j;
                    break;
                }
            }
        } else {
            // Все оставшиеся точки совпадают с уже выбранными.
            chosen = pick(rng);
        }

        centroids.push_back(vectors[sample[chosen]]);
        const embedding& added = centroids.back();
        for (std::size_t j = 0; j < train_size; ++j) {
            const float similarity = vectors[sample[j]].similarity_opt(added);
            if (similarity > nearest[j]) nearest[j] = similarity;
        }
    }
    return centroids;
}

// Итерации k-means на обучающей подвыборке. centroids — начальные центроиды,
// возвращаются обновлённые. В labels (размер n) записываются метки обучающих
// точек; остальные метки выставит assign_all_points().
std::vector<embedding> train_centroids(const std::vector<embedding>& vectors,
                                       const std::vector<std::uint32_t>& sample,
                                       std::vector<embedding> centroids,
                                       std::size_t max_iterations,
                                       std::mt19937& rng,
                                       std::vector<std::uint32_t>& labels) {
    const std::size_t dim = vectors.front().emb.size();
    const std::size_t cluster_count = centroids.size();
    const std::size_t train_size = sample.size();

    labels.assign(vectors.size(), std::numeric_limits<std::uint32_t>::max());
    const std::size_t stop_threshold = std::max<std::size_t>(
        1, static_cast<std::size_t>(0.001 * static_cast<double>(train_size)));

    std::vector<std::size_t> counts(cluster_count);
    std::vector<float> assigned_similarity(train_size);
    std::vector<char> reseeded(train_size);

    for (std::size_t iteration = 0; iteration < max_iterations; ++iteration) {
        // Суммы копим через embedding::add_opt — AVX-сложение из vector_search.
        // add_opt не обновляет len, но она нужна только готовому центроиду,
        // который собирается заново в normalized_mean().
        std::vector<embedding> sums = zero_embeddings(cluster_count, dim);
        counts.assign(cluster_count, 0);
        std::size_t changed = 0;

        for (std::size_t j = 0; j < train_size; ++j) {
            const std::uint32_t index = sample[j];
            float similarity = 0.0f;
            const std::size_t cluster = closest_centroid(vectors[index], centroids, &similarity);

            if (labels[index] != static_cast<std::uint32_t>(cluster)) ++changed;
            labels[index] = static_cast<std::uint32_t>(cluster);
            assigned_similarity[j] = similarity;
            ++counts[cluster];
            sums[cluster].add_opt(vectors[index]);
        }

        // Обновляем центроиды; пустой кластер забирает самую далёкую из ещё
        // не использованных точек обучения.
        std::fill(reseeded.begin(), reseeded.end(), 0);
        for (std::size_t c = 0; c < cluster_count; ++c) {
            if (counts[c] != 0) {
                centroids[c] = normalized_mean(sums[c], counts[c]);
                continue;
            }
            std::size_t farthest = train_size;
            float farthest_similarity = 0.0f;
            for (std::size_t j = 0; j < train_size; ++j) {
                if (reseeded[j] != 0) continue;
                if (farthest == train_size || assigned_similarity[j] < farthest_similarity) {
                    farthest = j;
                    farthest_similarity = assigned_similarity[j];
                }
            }
            if (farthest == train_size) {
                farthest = std::uniform_int_distribution<std::size_t>(0, train_size - 1)(rng);
            }
            reseeded[farthest] = 1;
            centroids[c] = vectors[sample[farthest]];
        }

        if (changed < stop_threshold) break;
    }

    return centroids;
}

void assign_all_points(const std::vector<embedding>& vectors,
                       const std::vector<embedding>& centroids,
                       std::vector<std::uint32_t>& labels) {
    labels.resize(vectors.size());
    for (std::size_t i = 0; i < vectors.size(); ++i) {
        labels[i] = static_cast<std::uint32_t>(closest_centroid(vectors[i], centroids));
    }
}

// Группы храним подряд (CSR): векторы кластера лежат в order_ диапазоном
// [offsets_[c], offsets_[c + 1]), поэтому поиск обходит их без разрывов.
void build_groups(const std::vector<std::uint32_t>& labels, std::size_t cluster_count,
                  std::vector<std::uint32_t>& order, std::vector<std::size_t>& offsets) {
    std::vector<std::size_t> sizes(cluster_count, 0);
    for (std::uint32_t label : labels) ++sizes[label];

    offsets.assign(cluster_count + 1, 0);
    for (std::size_t c = 0; c < cluster_count; ++c) offsets[c + 1] = offsets[c] + sizes[c];

    order.resize(labels.size());
    std::vector<std::size_t> next(offsets.begin(), offsets.end() - 1);
    for (std::size_t i = 0; i < labels.size(); ++i) {
        const std::uint32_t label = labels[i];
        order[next[label]++] = static_cast<std::uint32_t>(i);
    }
}

// ── Сериализация модели ────────────────────────────────────────────────────
//
// Бинарный формат (числа — фиксированной ширины, в родном порядке байт):
//   "KMEANS01"   — сигнатура (8 байт)
//   uint64       — dim, n, число центроидов
//   uint64       — params.clusters, max_iterations, probes, seed, train_limit
//   n раз        — id: uint64 длина + байты строки
//   n * dim      — float32, нормализованные векторы
//   clusters*dim — float32, центроиды
//   n            — uint32, номер кластера каждого вектора
//   clusters+1   — uint64, границы групп (offsets)
//   n            — uint32, порядок векторов в группах (order)

constexpr char kModelMagic[8] = {'K', 'M', 'E', 'A', 'N', 'S', '0', '1'};
constexpr std::uint64_t kMaxIdLength = 1ull << 30;

template <typename T>
void write_pod(std::ostream& out, const T& value) {
    out.write(reinterpret_cast<const char*>(&value), static_cast<std::streamsize>(sizeof(T)));
}

template <typename T>
bool read_pod(std::istream& in, T& value) {
    return static_cast<bool>(
        in.read(reinterpret_cast<char*>(&value), static_cast<std::streamsize>(sizeof(T))));
}

void write_embeddings(std::ostream& out, const std::vector<embedding>& values) {
    for (const embedding& value : values) {
        if (value.emb.empty()) continue;
        out.write(reinterpret_cast<const char*>(value.emb.data()),
                  static_cast<std::streamsize>(value.emb.size() * sizeof(float)));
    }
}

bool read_embeddings(std::istream& in, std::size_t count, std::size_t dim,
                     std::vector<embedding>& values) {
    values.clear();
    values.reserve(count);
    std::vector<float> buffer(dim);
    const std::streamsize bytes = static_cast<std::streamsize>(dim * sizeof(float));
    for (std::size_t i = 0; i < count; ++i) {
        if (bytes > 0 && !in.read(reinterpret_cast<char*>(buffer.data()), bytes)) return false;
        values.emplace_back(buffer);
    }
    return true;
}

void write_ids(std::ostream& out, const std::vector<std::string>& ids) {
    for (const std::string& id : ids) {
        write_pod(out, static_cast<std::uint64_t>(id.size()));
        if (!id.empty()) out.write(id.data(), static_cast<std::streamsize>(id.size()));
    }
}

bool read_ids(std::istream& in, std::size_t count, std::vector<std::string>& ids) {
    ids.clear();
    ids.reserve(count);
    for (std::size_t i = 0; i < count; ++i) {
        std::uint64_t length = 0;
        if (!read_pod(in, length) || length > kMaxIdLength) return false;
        std::string id(static_cast<std::size_t>(length), '\0');
        if (length > 0 && !in.read(id.data(), static_cast<std::streamsize>(length))) return false;
        ids.push_back(std::move(id));
    }
    return true;
}

}  // namespace

// ── Index: конструкторы и изменение набора ─────────────────────────────────

Index::Index() : Index(Params{}) {}

Index::Index(const Params& params) : params_(params) {
    if (params_.clusters == 0) {
        throw std::invalid_argument("kmeans::Index: clusters must be >= 1");
    }
    if (params_.max_iterations == 0) {
        throw std::invalid_argument("kmeans::Index: max_iterations must be >= 1");
    }
    if (params_.probes == 0) {
        throw std::invalid_argument("kmeans::Index: probes must be >= 1");
    }
}

Index::Index(std::size_t clusters, std::size_t max_iterations, std::size_t probes,
             std::uint32_t seed)
    : Index(Params{clusters, max_iterations, probes, seed}) {}

void Index::initialize(const std::filesystem::path& dir, std::size_t dimension) {
    if (!dimension || dimension > std::numeric_limits<std::size_t>::max() / sizeof(float))
        throw std::invalid_argument("KMeans: invalid dimension");

    std::ifstream ids(dir / "ids.txt");
    std::ifstream data(dir / "documents.f32", std::ios::binary);
    if (!ids || !data) throw std::runtime_error("KMeans: cannot open vectors in " + dir.string());

    const auto bytes = dimension * sizeof(float);
    const auto size = std::filesystem::file_size(dir / "documents.f32");
    if (!size || size % bytes || size / bytes > std::numeric_limits<std::uint32_t>::max())
        throw std::runtime_error("KMeans: invalid documents.f32 size");

    Index next(params_);
    next.ids_.reserve(size / bytes);
    next.vectors_.reserve(size / bytes);
    std::vector<float> row(dimension);
    std::string id;
    while (std::getline(ids, id)) {
        if (!id.empty() && id.back() == '\r') id.pop_back();
        if (id.empty()) throw std::runtime_error("KMeans: empty document ID");
        if (!data.read(reinterpret_cast<char*>(row.data()), bytes))
            throw std::runtime_error("KMeans: missing vectors or wrong dimension");
        next.add(id, row);
    }
    if (ids.bad() || next.size() != size / bytes)
        throw std::runtime_error("KMeans: ID count does not match vector count");

    next.build();
    *this = std::move(next);
}

void Index::invalidate() {
    built_ = false;
    centroids_.clear();
    labels_.clear();
    order_.clear();
    offsets_.clear();
}

void Index::add(const std::string& id, const embedding& vector, bool) {
    if (vector.emb.empty()) {
        throw std::invalid_argument("kmeans::Index::add: embedding is empty");
    }
    if (dim_ == 0) {
        dim_ = vector.emb.size();
    } else if (vector.emb.size() != dim_) {
        throw std::invalid_argument(dimension_error("add", vector.emb.size(), dim_));
    }

    ids_.push_back(id);
    // K-means считает косинусную близость, поэтому храним единичные векторы.
    vectors_.push_back(normalized_copy(vector));
    invalidate();  // набор изменился — старые центроиды и группы больше не годятся
}

void Index::add(const std::string& id, const std::vector<float>& values, bool flag) {
    add(id, embedding(values), flag);
}

// ── Index: обучение ────────────────────────────────────────────────────────

void Index::build() {
    invalidate();

    if (vectors_.empty()) {
        offsets_.assign(1, 0);  // пустой индекс: 0 кластеров, пустая группа
        built_ = true;
        if (!params_.save_path.empty()) save();
        return;
    }

    const std::size_t n = vectors_.size();
    const std::size_t cluster_count = std::min(params_.clusters, n);
    std::mt19937 rng(params_.seed);

    const std::vector<std::uint32_t> sample =
        training_sample(n, cluster_count, params_.train_limit, rng);
    centroids_ = initial_centroids(vectors_, sample, cluster_count, rng);
    centroids_ = train_centroids(vectors_, sample, std::move(centroids_),
                                 params_.max_iterations, rng, labels_);

    assign_all_points(vectors_, centroids_, labels_);
    build_groups(labels_, cluster_count, order_, offsets_);

    built_ = true;
    // После обучения модель сохраняется в params().save_path (по умолчанию —
    // kmeans_model.bin); пустая строка отключает автосохранение.
    if (!params_.save_path.empty()) save();
}

// ── Index: доступ к результатам обучения ───────────────────────────────────

void Index::check_cluster(std::size_t cluster) const {
    if (cluster >= centroids_.size()) {
        throw std::out_of_range("kmeans::Index: cluster index " + std::to_string(cluster) +
                                " is out of range");
    }
}

const embedding& Index::centroid(std::size_t cluster) const {
    check_cluster(cluster);
    return centroids_[cluster];
}

std::size_t Index::cluster_size(std::size_t cluster) const {
    check_cluster(cluster);
    return offsets_[cluster + 1] - offsets_[cluster];
}

std::vector<std::uint32_t> Index::cluster_members(std::size_t cluster) const {
    check_cluster(cluster);
    return std::vector<std::uint32_t>(
        order_.begin() + static_cast<std::ptrdiff_t>(offsets_[cluster]),
        order_.begin() + static_cast<std::ptrdiff_t>(offsets_[cluster + 1]));
}

std::vector<std::string> Index::cluster_ids(std::size_t cluster) const {
    check_cluster(cluster);
    std::vector<std::string> result;
    result.reserve(cluster_size(cluster));
    for (std::size_t pos = offsets_[cluster]; pos < offsets_[cluster + 1]; ++pos) {
        result.push_back(ids_[order_[pos]]);
    }
    return result;
}

std::uint32_t Index::cluster_of(std::size_t vector_index) const {
    if (vector_index >= labels_.size()) {
        throw std::out_of_range("kmeans::Index: vector index " + std::to_string(vector_index) +
                                " is out of range");
    }
    return labels_[vector_index];
}

// ── Index: поиск ───────────────────────────────────────────────────────────

SearchResult Index::search(const embedding& query, std::size_t k, bool flag) const {
    return search_vector(query, k, flag);
}

SearchResult Index::search(const std::vector<float>& query, std::size_t k, bool flag) const {
    return search_vector(embedding(query), k, flag);
}

SearchResult Index::search_vector(const embedding& query, std::size_t k, bool flag) const {
    if (!built_) throw std::logic_error("kmeans::Index: call build() before search");
    SearchResult hits;
    if (k == 0 || vectors_.empty()) return hits;
    if (query.emb.empty()) {
        throw std::invalid_argument("kmeans::Index::search_vector: query embedding is empty");
    }
    if (query.emb.size() != dim_) {
        throw std::invalid_argument(dimension_error("search_vector", query.emb.size(), dim_));
    }

    // 1. cntner ближайших к запросу центроидов.
    const std::size_t cluster_count = centroids_.size();
    const std::size_t probe_count = std::min(params_.probes, cluster_count);
    std::vector<Scored> centroid_order(cluster_count);
    for (std::size_t c = 0; c < cluster_count; ++c) {
        centroid_order[c] = {query.similarity(centroids_[c], flag), static_cast<std::uint32_t>(c)};
    }
    std::partial_sort(centroid_order.begin(), centroid_order.begin() + probe_count,
                      centroid_order.end(), better);

    // 2. Точный top-k среди векторов выбранных кластеров.
    const std::size_t count = std::min(k, vectors_.size());
    std::priority_queue<Scored, std::vector<Scored>, std::greater<Scored>> best;
    for (std::size_t p = 0; p < probe_count; ++p) {
        const std::uint32_t cluster = centroid_order[p].id;
        for (std::size_t pos = offsets_[cluster]; pos < offsets_[cluster + 1]; ++pos) {
            const std::uint32_t index = order_[pos];
            const Scored scored{query.similarity(vectors_[index], flag), index};
            if (best.size() < count || best.top() < scored) {
                best.push(scored);
                if (best.size() > count) best.pop();
            }
        }
    }

    hits.reserve(best.size());
    for (; !best.empty(); best.pop()) {
        hits.push_back({ids_[best.top().id], best.top().sim});
    }
    std::reverse(hits.begin(), hits.end());  // куча выдаёт от далёкого к ближнему
    return hits;
}

// ── Index: сохранение и загрузка ───────────────────────────────────────────

void Index::save(const std::string& path) const {
    if (!built_) throw std::logic_error("kmeans::Index::save: call build() before save");
    if (path.empty()) throw std::invalid_argument("kmeans::Index::save: path is empty");

    std::ofstream out(path, std::ios::binary | std::ios::trunc);
    if (!out) throw std::runtime_error("kmeans::Index::save: cannot open " + path);

    out.write(kModelMagic, static_cast<std::streamsize>(sizeof(kModelMagic)));
    write_pod(out, static_cast<std::uint64_t>(dim_));
    write_pod(out, static_cast<std::uint64_t>(ids_.size()));
    write_pod(out, static_cast<std::uint64_t>(centroids_.size()));
    write_pod(out, static_cast<std::uint64_t>(params_.clusters));
    write_pod(out, static_cast<std::uint64_t>(params_.max_iterations));
    write_pod(out, static_cast<std::uint64_t>(params_.probes));
    write_pod(out, static_cast<std::uint64_t>(params_.seed));
    write_pod(out, static_cast<std::uint64_t>(params_.train_limit));

    write_ids(out, ids_);
    write_embeddings(out, vectors_);
    write_embeddings(out, centroids_);
    if (!labels_.empty()) {
        out.write(reinterpret_cast<const char*>(labels_.data()),
                  static_cast<std::streamsize>(labels_.size() * sizeof(std::uint32_t)));
    }
    for (std::size_t value : offsets_) write_pod(out, static_cast<std::uint64_t>(value));
    if (!order_.empty()) {
        out.write(reinterpret_cast<const char*>(order_.data()),
                  static_cast<std::streamsize>(order_.size() * sizeof(std::uint32_t)));
    }

    out.flush();
    if (!out) throw std::runtime_error("kmeans::Index::save: failed to write " + path);
}

bool Index::load(const std::string& path) {
    std::ifstream in(path, std::ios::binary);
    if (!in) return false;

    char magic[sizeof(kModelMagic)];
    if (!in.read(magic, static_cast<std::streamsize>(sizeof(magic))) ||
        std::memcmp(magic, kModelMagic, sizeof(kModelMagic)) != 0) {
        return false;
    }

    std::uint64_t dim = 0;
    std::uint64_t n = 0;
    std::uint64_t cluster_count = 0;
    std::uint64_t requested_clusters = 0;
    std::uint64_t max_iterations = 0;
    std::uint64_t probes = 0;
    std::uint64_t seed = 0;
    std::uint64_t train_limit = 0;
    if (!read_pod(in, dim) || !read_pod(in, n) || !read_pod(in, cluster_count) ||
        !read_pod(in, requested_clusters) || !read_pod(in, max_iterations) ||
        !read_pod(in, probes) || !read_pod(in, seed) || !read_pod(in, train_limit)) {
        return false;
    }

    if (requested_clusters == 0 || max_iterations == 0 || probes == 0 ||
        seed > std::numeric_limits<std::uint32_t>::max() ||
        n > std::numeric_limits<std::uint32_t>::max()) {
        return false;
    }
    if (n == 0) {
        if (dim != 0 || cluster_count != 0) return false;
    } else if (dim == 0 || cluster_count == 0 || cluster_count > n ||
               cluster_count > requested_clusters) {
        return false;
    }

    const std::size_t vector_count = static_cast<std::size_t>(n);
    const std::size_t centroid_count = static_cast<std::size_t>(cluster_count);
    const std::size_t vector_dim = static_cast<std::size_t>(dim);

    std::vector<std::string> ids;
    std::vector<embedding> vectors;
    std::vector<embedding> centroids;
    if (!read_ids(in, vector_count, ids) ||
        !read_embeddings(in, vector_count, vector_dim, vectors) ||
        !read_embeddings(in, centroid_count, vector_dim, centroids)) {
        return false;
    }

    std::vector<std::uint32_t> labels(vector_count);
    if (!labels.empty() &&
        !in.read(reinterpret_cast<char*>(labels.data()),
                 static_cast<std::streamsize>(labels.size() * sizeof(std::uint32_t)))) {
        return false;
    }
    for (std::uint32_t label : labels) {
        if (label >= cluster_count) return false;
    }

    std::vector<std::size_t> offsets(centroid_count + 1, 0);
    for (std::size_t i = 0; i < offsets.size(); ++i) {
        std::uint64_t value = 0;
        if (!read_pod(in, value) || value > n) return false;
        offsets[i] = static_cast<std::size_t>(value);
    }
    if (offsets.front() != 0 || offsets.back() != vector_count) return false;
    for (std::size_t i = 0; i < centroid_count; ++i) {
        if (offsets[i] > offsets[i + 1]) return false;
    }

    std::vector<std::uint32_t> order(vector_count);
    if (!order.empty() &&
        !in.read(reinterpret_cast<char*>(order.data()),
                 static_cast<std::streamsize>(order.size() * sizeof(std::uint32_t)))) {
        return false;
    }
    std::vector<char> seen(vector_count, 0);
    for (std::uint32_t index : order) {
        if (index >= vector_count || seen[index] != 0) return false;
        seen[index] = 1;
    }
    for (std::size_t c = 0; c < centroid_count; ++c) {
        for (std::size_t pos = offsets[c]; pos < offsets[c + 1]; ++pos) {
            if (labels[order[pos]] != c) return false;
        }
    }

    Params parsed;
    parsed.clusters = static_cast<std::size_t>(requested_clusters);
    parsed.max_iterations = static_cast<std::size_t>(max_iterations);
    parsed.probes = static_cast<std::size_t>(probes);
    parsed.seed = static_cast<std::uint32_t>(seed);
    parsed.train_limit = static_cast<std::size_t>(train_limit);
    parsed.save_path = path;

    params_ = std::move(parsed);
    dim_ = vector_dim;
    ids_ = std::move(ids);
    vectors_ = std::move(vectors);
    centroids_ = std::move(centroids);
    labels_ = std::move(labels);
    order_ = std::move(order);
    offsets_ = std::move(offsets);
    built_ = true;
    return true;
}

Index Index::from_file(const std::string& path) {
    Index index;
    if (!index.load(path)) {
        throw std::runtime_error("kmeans::Index::from_file: cannot load model from " + path);
    }
    return index;
}

}  // namespace kmeans

void kmeans::Index::setProbes(std::size_t probes) {
    if (probes == 0) throw std::invalid_argument("nprobe must be positive");
    params_.probes = probes;
}
