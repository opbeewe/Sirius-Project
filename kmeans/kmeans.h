#pragma once

// KMeans — приближённый поиск по косинусной близости на k-means.
//
// Индекс реализует VectorIndex из common и работает с embedding из
// vector_search: его similarity_opt (AVX), similarity(..., flag) и add_opt.
//
// Быстрый старт:
//   kmeans::Index index(kmeans::Params{64, 20, 8});   // clusters, итерации, probes
//   index.add("doc-1", embedding(values));
//   index.add("doc-2", std::vector<float>{...});
//   index.build();                                    // обучение + сохранение модели
//   SearchResult hits = index.search(query, 10);       // Hit{id, score}, ближние первыми
//
// Модель по умолчанию сохраняется в kmeans_model.bin (params().save_path) и
// загружается без повторного обучения:
//   kmeans::Index loaded = kmeans::Index::from_file("kmeans_model.bin");
//
// Результаты обучения: clusters(), centroid(), cluster_size(),
// cluster_members(), cluster_ids(), cluster_of(). Подробности — README.md и USAGE.md.

#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <string>
#include <vector>

#include "../common/types.h"
#include "../common/vector_index.h"
#include "../vector_search/vsearch.h"

namespace kmeans {

// Путь по умолчанию, куда build() сохраняет обученную модель.
inline constexpr const char* kDefaultModelPath = "kmeans_model.bin";

class Index : public VectorIndex {
public:
    struct Params {
        std::size_t clusters = 256;         // сколько центроидов строит k-means
        std::size_t max_iterations = 20;   // максимум итераций обучения
        std::size_t probes = 32;            // сколько ближайших кластеров смотреть при поиске
        std::uint32_t seed = 456711;       // зерно инициализации (сборка воспроизводима)
        std::size_t train_limit = 200000;  // размер подвыборки; 0 — учиться на всех
        // build() сохраняет модель по этому пути; пустая строка отключает сохранение.
        std::string save_path = kDefaultModelPath;
    };

    Index();
    explicit Index(const Params& params);
    Index(std::size_t clusters, std::size_t max_iterations = 20,
          std::size_t probes = 32, std::uint32_t seed = 456711);

    // Читает ids.txt и documents.f32, обучает индекс и учитывает params().save_path.
    // Для E5 размерность равна 384, для FastText передайте размерность модели.
    void initialize(const std::filesystem::path& dir, std::size_t dimension = 384);

    // ── VectorIndex / Searcher ──────────────────────────────────────────────
    // flag у add не используется: нормализация копии вектора не зависит от
    // способа вычисления близости.
    void add(const std::string& id, const embedding& vector, bool flag = true) override;
    void build() override;  // в конце сохраняет модель в params().save_path
    // flag == true — embedding::similarity_opt (AVX), false — similarity_base.
    SearchResult search_vector(const embedding& query, std::size_t k, bool flag = true) const override;

    using VectorIndex::search;  // search(const Query&, k, flag) из common

    // Удобные перегрузки: можно передавать embedding, vector<float> и не писать flag.
    SearchResult search(const embedding& query, std::size_t k, bool flag = true) const;
    SearchResult search(const std::vector<float>& query, std::size_t k, bool flag = true) const;
    void add(const std::string& id, const std::vector<float>& values, bool flag = true);

    // ── Сохранение и загрузка обученной модели ──────────────────────────────
    // Модель содержит параметры, id, векторы, центроиды и разбиение на кластеры.
    // После успешного load() индекс сразу готов к search().
    void save(const std::string& path) const;  // бросает std::runtime_error при ошибке записи
    void save() const { save(params_.save_path); }
    // false — файл не прочитан (нет файла/повреждён); индекс при этом не меняется.
    bool load(const std::string& path);
    // То же, что load(), но бросает std::runtime_error вместо возврата false.
    static Index from_file(const std::string& path);

    // ── Состояние и результаты обучения ────────────────────────────────────
    std::size_t size() const noexcept { return ids_.size(); }  // сколько векторов добавлено
    std::size_t dim() const noexcept { return dim_; }          // длина эмбеддингов; 0 у пустого индекса
    std::size_t clusters() const noexcept { return centroids_.size(); }
    bool built() const noexcept { return built_; }
    const Params& params() const noexcept { return params_; }
    void setProbes(std::size_t probes);

    const std::vector<std::string>& ids() const noexcept { return ids_; }
    const std::vector<embedding>& centroids() const noexcept { return centroids_; }
    const embedding& centroid(std::size_t cluster) const;
    std::size_t cluster_size(std::size_t cluster) const;
    // Номера векторов кластера (индексы в ids()); порядок — порядок добавления.
    std::vector<std::uint32_t> cluster_members(std::size_t cluster) const;
    std::vector<std::string> cluster_ids(std::size_t cluster) const;
    std::uint32_t cluster_of(std::size_t vector_index) const;

private:
    void invalidate();
    void check_cluster(std::size_t cluster) const;

    Params params_;
    std::size_t dim_ = 0;

    std::vector<std::string> ids_;
    std::vector<embedding> vectors_;     // нормализованные копии добавленных векторов
    std::vector<embedding> centroids_;   // центроиды после build()
    std::vector<std::uint32_t> labels_;  // номер кластера каждого вектора
    std::vector<std::uint32_t> order_;   // индексы векторов, сгруппированные по кластерам
    std::vector<std::size_t> offsets_;   // кластер c — order_[offsets_[c]..offsets_[c + 1])
    bool built_ = false;
};

// Короткий псевдоним: kmeans::Params вместо kmeans::Index::Params.
using Params = Index::Params;

}  // namespace kmeans
