#include "brute_force/brute_force.h"
#include "hnsw/hnsw.h"
#include "kmeans/kmeans.h"
#include "fasttext/FastTextWrapper.h"
#include "FullTextSearch/fts.h"
#include "metrics/metrics_common.h"
#include <algorithm>
#include <chrono>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <memory>
#include <sstream>
#include <stdexcept>
#include <thread>

namespace fs = std::filesystem;
using Clock = std::chrono::steady_clock;

static std::string escape(const std::string& value) {
    std::string out = "\"";
    for (unsigned char c : value) {
        switch (c) {
            case '"': out += "\\\""; break;
            case '\\': out += "\\\\"; break;
            case '\n': out += "\\n"; break;
            case '\r': out += "\\r"; break;
            case '\t': out += "\\t"; break;
            default:
                if (c < 0x20) { const char* hex = "0123456789abcdef"; out += "\\u00"; out += hex[c >> 4]; out += hex[c & 15]; }
                else out += static_cast<char>(c);
        }
    }
    return out + '"';
}

static int positiveInt(const metrics::json::Value& root, const char* name, int fallback = 0) {
    const auto* v = root.find(name);
    if (!v) { if (fallback > 0) return fallback; throw std::runtime_error(std::string("missing field: ") + name); }
    if (!v->is(metrics::json::Value::Type::Number) || !std::isfinite(v->number) ||
        v->number < 1 || v->number > 1000000 || std::floor(v->number) != v->number)
        throw std::runtime_error(std::string("invalid positive integer: ") + name);
    return static_cast<int>(v->number);
}

static std::string requiredString(const metrics::json::Value& root, const char* name) {
    const auto* v = root.find(name);
    if (!v || !v->is(metrics::json::Value::Type::String))
        throw std::runtime_error(std::string("missing or invalid string: ") + name);
    return v->string;
}

static std::string response(const std::string& method, double ms, const SearchResult& hits) {
    std::ostringstream out;
    out << "{\"method\":" << escape(method) << ",\"time_ms\":" << ms << ",\"results\":[";
    for (std::size_t i = 0; i < hits.size(); ++i) {
        if (i) out << ',';
        out << "{\"id\":" << escape(hits[i].id) << ",\"score\":" << hits[i].score << '}';
    }
    return out.str() + "]}";
}

static std::string errorResponse(const std::string& message) {
    return "{\"error\":" + escape(message) + '}';
}

class SearchService {
public:
    explicit SearchService(const fs::path& root)
        : model((root / "fasttext_model.bin").string()), hnsw(), brute() {
        if (!model.isLoaded()) throw std::runtime_error("FastText model failed to load");
        loadVectors(root / "output/ids.txt", root / "output/documents.f32");
        loadCorpus(root / "KILT-ready/KILT/documents.jsonl");
        loadLemmas(root / "FullTextSearch/lemmatization-en.txt");
        fts.build();
        std::cerr << "Indexes ready\n";
    }

    std::string handle(const std::string& line) {
        auto request = metrics::json::Parser(line).parse();
        if (!request.is(metrics::json::Value::Type::Object)) throw std::runtime_error("request must be an object");
        std::string method = requiredString(request, "method");
        std::string text = requiredString(request, "query");
        int k = positiveInt(request, "k");
        SearchResult hits;
        auto start = Clock::now();
        if (method == "bm25") hits = searchBm25(text, k);
        else {
            auto vector = model.getSentenceEmbed(text);
            if (vector.empty()) throw std::runtime_error("query embedding is empty");
            embedding emb(vector);
            if (method == "hnsw") {
                hnsw.setEfSearch(positiveInt(request, "ef_search", 200));
                hits = hnsw.search_vector(emb, k, true);
            } else if (method == "brute_force") {
                hits = brute.search_vector(emb, k, true);
            } else if (method == "kmeans") {
                kmeans.setProbes(positiveInt(request, "nprobe", 8));
                hits = kmeans.search_vector(emb, k, true);
            }
            else throw std::runtime_error("unknown method: " + method);
        }
        std::sort(hits.begin(), hits.end(), [](const Hit& a, const Hit& b) { return a.score > b.score; });
        double ms = std::chrono::duration<double, std::milli>(Clock::now() - start).count();
        return response(method, ms, hits);
    }

private:
    FastTextWrapper model;
    std::vector<std::string> ids;
    std::vector<embedding> vectors;
    std::vector<std::string> corpusIds;
    hnsw::Index hnsw;
    brute_force::Index brute;
    kmeans::Index kmeans;
    FTS fts;

    void loadVectors(const fs::path& idPath, const fs::path& dataPath) {
        std::ifstream names(idPath);
        std::ifstream data(dataPath, std::ios::binary);
        if (!names || !data) throw std::runtime_error("vector data files could not be opened");
        std::string id;
        const auto dim = static_cast<std::size_t>(model.getDimension());
        if (!dim) throw std::runtime_error("FastText dimension is zero");
        while (std::getline(names, id)) {
            std::vector<float> row(dim);
            if (!data.read(reinterpret_cast<char*>(row.data()), static_cast<std::streamsize>(dim * sizeof(float))))
                throw std::runtime_error("vector data ends before ids");
            ids.push_back(id);
            vectors.emplace_back(row);
        }
        if (ids.empty()) throw std::runtime_error("vector index is empty");
        for (std::size_t i = 0; i < ids.size(); ++i) {
            hnsw.add(ids[i], vectors[i], true);
            brute.add(ids[i], vectors[i], true);
            kmeans.add(ids[i], vectors[i], true);
        }
        hnsw.build();
        brute.build();
        kmeans.build();
        std::cerr << "Vector index size: " << ids.size() << '\n';
    }

    void loadCorpus(const fs::path& path) {
        metrics::readJsonl(path.string(), [&](const metrics::json::Value& doc) {
            const auto* id = doc.find("_id");
            if (!id) id = doc.find("id");
            const auto* body = doc.find("text");
            if (!id || !body || !id->is(metrics::json::Value::Type::String) ||
                !body->is(metrics::json::Value::Type::String)) throw std::runtime_error("invalid corpus document");
            const auto* title = doc.find("title");
            const auto* section = doc.find("section");
            corpusIds.push_back(id->string);
            titles.push_back(title && title->is(metrics::json::Value::Type::String) ? title->string : "");
            sections.push_back(section && section->is(metrics::json::Value::Type::String) ? section->string : "");
            docs.push_back(body->string);
        });
        n = static_cast<int>(docs.size());
        if (!n) throw std::runtime_error("corpus is empty");
    }

    void loadLemmas(const fs::path& path) {
        std::ifstream in(path);
        if (!in) throw std::runtime_error("lemma dictionary could not be opened");
        std::string base, form;
        while (in >> base >> form) lemmas[form] = base;
    }

    SearchResult searchBm25(std::string text, int k) {
        auto terms = fts.adapt(text, true);
        std::vector<float> ts(n), ss(n), ps(fts.pinfo.size());
        fts.tidx.score(terms, fts.k1, fts.b, ts, fts.title_weight);
        fts.sidx.score(terms, fts.k1, fts.b, ss, fts.section_weight);
        fts.idx.score(terms, fts.k1, fts.b, ps, fts.text_weight);
        SearchResult hits;
        for (std::size_t i = 0; i < ps.size(); ++i) {
            int doc = fts.pinfo[i].first;
            float score = ps[i] + ts[doc] + ss[doc];
            if (fts.intro[doc] && score > eps) score += fts.intro_bonus;
            if (score > 0) hits.push_back({corpusIds[doc], score});
        }
        std::size_t count = std::min(hits.size(), static_cast<std::size_t>(k));
        std::partial_sort(hits.begin(), hits.begin() + count, hits.end(),
                          [](const Hit& a, const Hit& b) { return a.score > b.score; });
        hits.resize(count);
        return hits;
    }
};

int main(int argc, char** argv) {
    try {
        fs::path root = argc > 1 ? fs::path(argv[1]) : fs::path(__FILE__).parent_path();
        SearchService service(root);
        std::string line;
        while (true) {
            if (!std::getline(std::cin, line)) {
                std::cin.clear();
                std::this_thread::sleep_for(std::chrono::milliseconds(100));
                continue;
            }
            try { std::cout << service.handle(line) << std::endl; }
            catch (const std::exception& e) { std::cerr << e.what() << '\n'; std::cout << errorResponse(e.what()) << std::endl; }
        }
    } catch (const std::exception& e) {
        std::cerr << "Startup error: " << e.what() << '\n';
        return 1;
    }
}



