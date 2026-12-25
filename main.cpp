#include "brute_force/brute_force.h"
#include "hnsw/hnsw.h"
#include "kmeans/kmeans.h"
#include "e5/workflow/e5_embedder.h"
#include "fasttext/FastTextWrapper.h"
#include "FullTextSearch/fts.h"
#include "hybrid/hybrid.h"
#include "metrics/metrics_common.h"
#include <algorithm>
#include <chrono>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <sstream>
#include <stdexcept>

namespace fs = std::filesystem;
using namespace std;
using Json = metrics::json::Value;

static string escape(const string& value) {
    string out = "\"";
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

static int positiveInt(const Json& root, const char* name, int fallback = 0) {
    const auto* v = root.find(name);
    if (!v) { if (fallback > 0) return fallback; throw runtime_error(string("missing field: ") + name); }
    if (!v->is(Json::Type::Number) || !isfinite(v->number) ||
        v->number < 1 || v->number > 1000000 || floor(v->number) != v->number)
        throw runtime_error(string("invalid positive integer: ") + name);
    return static_cast<int>(v->number);
}

static string requiredString(const Json& root, const char* name) {
    const auto* v = root.find(name);
    if (!v || !v->is(Json::Type::String))
        throw runtime_error(string("missing or invalid string: ") + name);
    return v->string;
}

static string response(const string& method, double ms, const SearchResult& hits) {
    ostringstream out;
    out << "{\"method\":" << escape(method) << ",\"time_ms\":" << ms << ",\"results\":[";
    for (size_t i = 0; i < hits.size(); ++i) {
        if (i) out << ',';
        out << "{\"id\":" << escape(hits[i].id) << ",\"score\":" << hits[i].score << '}';
    }
    return out.str() + "]}";
}

static embedding embed(const fs::path& root, const string& model, const string& text) {
    if (model == "e5") {
        static e5::Embedder encoder(root / "e5/model");
        return embedding(encoder.embed_query(text));
    }
    static FastTextWrapper encoder((root / "fasttext_model.bin").string());
    if (!encoder.isLoaded()) throw runtime_error("Cannot load FastText");
    return embedding(encoder.getSentenceEmbed(text));
}

// One model per process. HNSW and brute force keep pointers to these vectors.
static void initialize(VectorIndex& index, const fs::path& dir, size_t dim) {
    static vector<pair<string, embedding>> docsById;
    if (docsById.empty()) {
        ifstream names(dir / "ids.txt");
        ifstream data(dir / "documents.f32", ios::binary);
        if (!names || !data) throw runtime_error("Cannot open vectors in " + dir.string());
        vector<pair<string, embedding>> rows;
        vector<float> row(dim);
        string id;
        while (getline(names, id)) {
            if (!data.read(reinterpret_cast<char*>(row.data()), dim * sizeof(float)))
                throw runtime_error("Missing vectors or incorrect dimension");
            rows.emplace_back(id, row);
        }
        if (rows.empty() || data.peek() != EOF) throw runtime_error("Vector count mismatch");
        docsById.swap(rows);
    }
    for (const auto& doc : docsById) index.add(doc.first, doc.second, true);
    index.build();
}

static SearchResult bm25(const fs::path& root, string text, int k) {
    static FTS fts;
    static vector<string> ids;
    if (ids.empty()) {
        docs.clear();
        titles.clear();
        sections.clear();
        vector<string> keys;
        ifstream dict(root / "FullTextSearch/lemmatization-en.txt");
        if (!dict) throw runtime_error("Cannot open lemma dictionary");
        string base, form;
        while (dict >> base >> form) {
            if (base.compare(0, 3, "\xEF\xBB\xBF") == 0) base.erase(0, 3);
            lemmas[form] = base;
        }
        auto path = root / "data/documents.jsonl";
        if (!fs::exists(path)) path = root / "KILT-ready/KILT/documents.jsonl";
        metrics::readJsonl(path.string(), [&](const Json& doc) {
            keys.push_back(requiredString(doc, doc.find("_id") ? "_id" : "id"));
            docs.push_back(requiredString(doc, "text"));
            titles.push_back(doc.find("title") ? doc.find("title")->string : "");
            sections.push_back(doc.find("section") ? doc.find("section")->string : "");
        });
        n = keys.size();
        if (!n) throw runtime_error("Empty corpus");
        fts.build();
        ids.swap(keys);
    }

    // FTS::search returns only positions. The UI also needs scores.
    auto terms = fts.adapt(text, true);
    vector<float> scores(fts.pinfo.size());
    fts.idx.score(terms, fts.k1, fts.b, fts.title_weight, fts.section_weight, fts.text_weight, scores);
    vector<pair<int, float>> ranked;
    for (size_t i = 0; i < scores.size(); ++i) {
        int doc = fts.pinfo[i].first;
        if (scores[i] > eps) ranked.emplace_back(doc, scores[i] + (fts.intro[doc] ? fts.intro_bonus : 0));
    }
    k = min(k, int(ranked.size()));
    partial_sort(ranked.begin(), ranked.begin() + k, ranked.end(), cmp);
    SearchResult hits;
    for (int i = 0; i < k; ++i) hits.push_back({ids[ranked[i].first], ranked[i].second});
    return hits;
}

static SearchResult vectorSearch(const Json& req, const string& method, const fs::path& root,
                                 const string& model, const string& text, int k) {
    if (method != "hnsw" && method != "kmeans" && method != "brute_force")
        throw runtime_error("Unknown method: " + method);

    auto query = embed(root, model, text);
    auto dir = root / (model == "e5" ? "e5/documents" : "output");
    if (method == "hnsw") {
        static hnsw::Index graph;
        graph.setEfSearch(positiveInt(req, "ef_search", 200));
        if (!graph.size()) initialize(graph, dir, query.emb.size());
        return graph.search_vector(query, k, true);
    }
    if (method == "kmeans") {
        kmeans::Params params;
        params.save_path.clear();
        static kmeans::Index clusters(params);
        clusters.setProbes(positiveInt(req, "nprobe", 8));
        if (!clusters.size()) initialize(clusters, dir, query.emb.size());
        return clusters.search_vector(query, k, true);
    }
    static brute_force::Index brute;
    if (!brute.size()) initialize(brute, dir, query.emb.size());
    return brute.search_vector(query, k, true);
}

static SearchResult search(const Json& req, const string& method, const fs::path& root, const string& model) {
    auto text = requiredString(req, "query");
    int k = positiveInt(req, "k");
    if (method == "bm25") return bm25(root, text, k);
    if (method == "hybrid") {
        auto vectorMethod = requiredString(req, "vector_method");
        if (vectorMethod != "hnsw" && vectorMethod != "kmeans" && vectorMethod != "brute_force")
            throw runtime_error("Unknown vector method: " + vectorMethod);
        auto lexical = bm25(root, text, 100);
        auto semantic = vectorSearch(req, vectorMethod, root, model, text, 100);
        return hybrid::search(lexical, semantic, k, 40, 1.0f, 1.0f);
    }
    return vectorSearch(req, method, root, model, text, k);
}

static string handle(const string& line, const fs::path& root, const string& model) {
    auto req = metrics::json::Parser(line).parse();
    auto method = requiredString(req, "method");
    auto start = metrics::Clock::now();
    auto hits = search(req, method, root, model);
    return response(method, metrics::secondsSince(start) * 1000, hits);
}

int main(int argc, char** argv) {
    fs::path root = argc > 1 ? fs::path(argv[1]) : fs::path(__FILE__).parent_path();
    string model = argc > 2 ? argv[2] : "fasttext";
    if (model != "e5" && model != "fasttext") {
        cerr << "Usage: search ROOT [e5|fasttext]\n";
        return 1;
    }
    string line;
    while (getline(cin, line)) {
        try { cout << handle(line, root, model) << endl; }
        catch (const exception& e) { cout << "{\"error\":" << escape(e.what()) << '}' << endl; }
    }
}
