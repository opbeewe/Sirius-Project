#pragma once

// Модуль инициализации сервиса: загрузка корпуса, лемм и векторов, построение индексов.
//
// Всё готовится при первом обращении, а не при старте программы: пока не было запросов
// по bm25, полнотекстовый индекс не строится; пока не было векторных запросов, не
// читаются векторы и не строятся HNSW, brute_force и KMeans. Модель KMeans берётся
// готовой, если она обучена по этому корпусу и с теми же параметрами; иначе обучается
// и сохраняется. Методы рассчитаны на вызовы из одного потока.

#include "../brute_force/brute_force.h"
#include "../fasttext/FastTextWrapper.h"
#include "../hnsw/hnsw.h"
#include "../kmeans/kmeans.h"

#include <filesystem>
#include <memory>
#include <string>
#include <vector>

struct FTS;

class SearchIndexes {
public:
    explicit SearchIndexes(std::filesystem::path root);
    ~SearchIndexes();

    // Модель fastText: по ней считаются эмбеддинги запросов, её размерность — у векторов корпуса.
    FastTextWrapper& model();
    // Полнотекстовый индекс: загружает корпус и леммы, строит индекс.
    FTS& fts();
    // Внешние id документов корпуса; документ с номером i в FTS — это corpusIds()[i].
    const std::vector<std::string>& corpusIds() const { return corpusIds_; }

    hnsw::Index& hnsw();
    brute_force::Index& brute();
    kmeans::Index& kmeans();

private:
    std::filesystem::path root_;

    std::unique_ptr<FastTextWrapper> model_;
    std::unique_ptr<FTS> fts_;
    std::vector<std::string> corpusIds_;
    std::unique_ptr<hnsw::Index> hnsw_;
    std::unique_ptr<brute_force::Index> brute_;
    std::unique_ptr<kmeans::Index> kmeans_;

    bool vectorsLoaded_ = false;
    std::vector<std::string> ids_;
    std::vector<embedding> vectors_;  // HNSW и brute_force хранят указатели на эти векторы

    void loadCorpus();
    void loadLemmas(const std::filesystem::path& path);
    void loadVectors();
};
