#include "index_init.h"

#include <cmath>
#include <fstream>
#include <iostream>
#include <stdexcept>

#include "../metrics/metrics_common.h"
// fts.h подключается последним: он определяет макросы all, fi, se, ins, pb и делает
// using namespace std, а это мешает разбору остальных заголовков.
#include "../FullTextSearch/fts.h"

namespace {

using metrics::json::Value;

// Косинусная близость: у двух нулевых векторов равна 1, у нулевого с ненулевым — 0.
// embedding::similarity сюда не годится: он прибавляет 0.00001 к квадратам длин и
// заметно искажает близость коротких векторов.
double cosine(const std::vector<float>& a, const std::vector<float>& b) {
    double dot = 0.0, normA = 0.0, normB = 0.0;
    for (std::size_t i = 0; i < a.size(); ++i) {
        dot += static_cast<double>(a[i]) * b[i];
        normA += static_cast<double>(a[i]) * a[i];
        normB += static_cast<double>(b[i]) * b[i];
    }
    if (!(normA > 0.0) && !(normB > 0.0)) return 1.0;
    if (!(normA > 0.0) || !(normB > 0.0)) return 0.0;
    return dot / std::sqrt(normA * normB);
}

// Модель подходит, если она обучена по тем же векторам в том же порядке и с теми же
// параметрами обучения. probes не сверяем: при поиске его задаёт сам запрос.
bool kmeansModelMatches(const kmeans::Index& index, const std::vector<std::string>& ids,
                        const std::vector<embedding>& vectors, const kmeans::Params& params) {
    const kmeans::Params& saved = index.params();
    if (index.size() != ids.size() || index.ids() != ids) return false;
    if (saved.clusters != params.clusters || saved.max_iterations != params.max_iterations ||
        saved.seed != params.seed || saved.train_limit != params.train_limit) {
        return false;
    }
    const std::vector<embedding>& stored = index.vectors();
    if (stored.size() != vectors.size() || index.dim() != vectors.front().emb.size()) return false;
    // В модели лежат нормированные копии векторов корпуса, их направления должны совпасть.
    for (std::size_t i = 0; i < vectors.size(); ++i)
        if (cosine(vectors[i].emb, stored[i].emb) < 0.9999) return false;
    return true;
}

}  // namespace

SearchIndexes::SearchIndexes(std::filesystem::path root) : root_(std::move(root)) {}

// Деструктор и конструктор — здесь, а не в заголовке: в заголовке FTS объявлен лишь
// вперёд, а unique_ptr<FTS> для сборки и разрушения требует полного типа.
SearchIndexes::~SearchIndexes() = default;

FastTextWrapper& SearchIndexes::model() {
    if (!model_) {
        const auto start = metrics::Clock::now();
        const auto path = root_ / "fasttext_model.bin";
        std::cerr << "Loading FastText model " << path.string() << '\n';
        model_ = std::make_unique<FastTextWrapper>(path.string());
        if (!model_->isLoaded()) {
            model_.reset();
            throw std::runtime_error("FastText model failed to load");
        }
        std::cerr << "FastText model ready (" << metrics::secondsSince(start) << " s)\n";
    }
    return *model_;
}

// Заполняет corpusIds_ и глобальные titles, sections, docs, n, по которым строит индекс FTS::build().
void SearchIndexes::loadCorpus() {
    // Очистка на случай, когда предыдущая попытка загрузки оборвалась посередине.
    corpusIds_.clear();
    titles.clear();
    sections.clear();
    docs.clear();
    const auto path = root_ / "KILT-ready/KILT/documents.jsonl";
    metrics::readJsonl(path.string(), [&](const Value& doc) {
        const Value* id = doc.find("_id");
        if (!id) id = doc.find("id");
        const Value* body = doc.find("text");
        if (!id || !body || !id->is(Value::Type::String) || !body->is(Value::Type::String))
            throw std::runtime_error("invalid corpus document");
        const Value* title = doc.find("title");
        const Value* section = doc.find("section");
        corpusIds_.push_back(id->string);
        titles.push_back(title && title->is(Value::Type::String) ? title->string : "");
        sections.push_back(section && section->is(Value::Type::String) ? section->string : "");
        docs.push_back(body->string);
    });
    n = static_cast<int>(docs.size());
    if (!n) throw std::runtime_error("corpus is empty");
}

void SearchIndexes::loadLemmas(const std::filesystem::path& path) {
    std::ifstream in(path);
    if (!in) throw std::runtime_error("lemma dictionary could not be opened: " + path.string());
    lemmas.clear();
    std::string base, form;
    while (in >> base >> form) {
        if (base.compare(0, 3, "\xEF\xBB\xBF") == 0) base.erase(0, 3);  // BOM в первой строке
        lemmas[form] = base;
    }
    if (lemmas.empty()) throw std::runtime_error("lemma dictionary is empty: " + path.string());
}

FTS& SearchIndexes::fts() {
    if (fts_) return *fts_;
    const auto start = metrics::Clock::now();
    std::cerr << "Loading corpus " << (root_ / "KILT-ready/KILT/documents.jsonl").string() << '\n';
    loadCorpus();
    loadLemmas(root_ / "FullTextSearch/lemmatization-en.txt");
    auto fts = std::make_unique<FTS>();
    fts->build();
    fts_ = std::move(fts);
    std::cerr << "FTS index ready: " << corpusIds_.size() << " documents ("
              << metrics::secondsSince(start) << " s)\n";
    return *fts_;
}

void SearchIndexes::loadVectors() {
    if (vectorsLoaded_) return;
    const auto idPath = root_ / "output/ids.txt";
    const auto dataPath = root_ / "output/documents.f32";
    std::ifstream names(idPath);
    std::ifstream data(dataPath, std::ios::binary);
    if (!names || !data)
        throw std::runtime_error("vector data files could not be opened: " + idPath.string() + ", " +
                                 dataPath.string());
    const auto dim = static_cast<std::size_t>(model().getDimension());
    if (!dim) throw std::runtime_error("FastText dimension is zero");
    const auto start = metrics::Clock::now();
    std::cerr << "Loading vectors " << idPath.string() << '\n';
    std::string id;
    std::vector<std::string> ids;
    std::vector<embedding> vectors;
    while (std::getline(names, id)) {
        std::vector<float> row(dim);
        if (!data.read(reinterpret_cast<char*>(row.data()),
                       static_cast<std::streamsize>(dim * sizeof(float))))
            throw std::runtime_error("vector data ends before ids");
        ids.push_back(id);
        vectors.emplace_back(row);
    }
    if (ids.empty()) throw std::runtime_error("vector index is empty");
    ids_ = std::move(ids);
    vectors_ = std::move(vectors);
    vectorsLoaded_ = true;
    std::cerr << "Loaded " << ids_.size() << " vectors (" << metrics::secondsSince(start) << " s)\n";
}

hnsw::Index& SearchIndexes::hnsw() {
    if (hnsw_) return *hnsw_;
    loadVectors();
    const auto start = metrics::Clock::now();
    std::cerr << "Building HNSW index (" << ids_.size() << " vectors)...\n";
    auto index = std::make_unique<hnsw::Index>();
    for (std::size_t i = 0; i < ids_.size(); ++i) index->add(ids_[i], vectors_[i], true);
    index->build();
    hnsw_ = std::move(index);
    std::cerr << "HNSW index ready (" << metrics::secondsSince(start) << " s)\n";
    return *hnsw_;
}

brute_force::Index& SearchIndexes::brute() {
    if (brute_) return *brute_;
    loadVectors();
    auto index = std::make_unique<brute_force::Index>();
    for (std::size_t i = 0; i < ids_.size(); ++i) index->add(ids_[i], vectors_[i], true);
    index->build();
    brute_ = std::move(index);
    return *brute_;
}

kmeans::Index& SearchIndexes::kmeans() {
    if (kmeans_) return *kmeans_;
    loadVectors();
    kmeans::Params params;  // по умолчанию: 256 кластеров, 20 итераций, подвыборка из 200000 векторов
    const auto path = root_ / "kmeans_model.bin";
    params.save_path = path.string();
    const auto start = metrics::Clock::now();
    auto index = std::make_unique<kmeans::Index>(params);
    if (index->load(params.save_path) && kmeansModelMatches(*index, ids_, vectors_, params)) {
        std::cerr << "KMeans model loaded from " << params.save_path << " ("
                  << metrics::secondsSince(start) << " s)\n";
    } else {
        std::cerr << "KMeans model " << params.save_path
                  << " is missing or does not match the corpus and parameters; training on "
                  << ids_.size() << " vectors...\n";
        index = std::make_unique<kmeans::Index>(params);  // неподходящая модель осталась загруженной
        for (std::size_t i = 0; i < ids_.size(); ++i) index->add(ids_[i], vectors_[i], true);
        try {
            index->build();  // сохраняет обученную модель в params.save_path
        } catch (const std::runtime_error& e) {
            // Обучение прошло, а записать модель не вышло (например, каталог только для чтения):
            // индексом можно пользоваться, но при следующем запуске он обучится заново.
            if (!index->built()) throw;
            std::cerr << "KMeans model not saved: " << e.what() << '\n';
        }
        std::cerr << "KMeans model trained and saved to " << params.save_path << " ("
                  << metrics::secondsSince(start) << " s)\n";
    }
    kmeans_ = std::move(index);
    return *kmeans_;
}
