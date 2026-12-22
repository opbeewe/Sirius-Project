#pragma once

#include "types.h"

class VectorIndex : public Searcher {
public:
    virtual void add(const std::string& id, const embedding& embedding) = 0;
    virtual void build() = 0;
    virtual SearchResult search_vector(const embedding& query, std::size_t k) const = 0;

    SearchResult search(const Query& query, std::size_t k) const final {
        return search_vector(query.embedding, k);
    }
};
