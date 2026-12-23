#pragma once
#include "../vector_search/vsearch.h"
#include <cstddef>
#include <string>
#include <vector>





struct Document {
    std::string id;
    std::string text;
};

struct Query {
    std::string text;
    embedding embedding;
};

struct Hit {
    std::string id;
    float score;
};

using SearchResult = std::vector<Hit>;

class Searcher {
public:
    virtual ~Searcher() = default;
    virtual SearchResult search(const Query& query, std::size_t k,bool flag) const = 0;
};
