#pragma once

// Точный поиск полным перебором: схожесть считается с каждым эмбеддингом индекса,
// результат — ровно k самых близких.
//
//   brute_force::Index index(common::Multiply::Simd);  // или common::Multiply::Scalar
//   for (...) index.add(id, embedding);
//   index.build();
//   Query query{"текст запроса", query_embedding};
//   SearchResult hits = index.search(query, k);  // k самых близких, от ближнего к дальнему

#include <cstddef>
#include <string>
#include <vector>

#include "../common/types.h"
#include "../common/vector_index.h"
#include "../vector_search/vsearch.h"

namespace brute_force {


class Index : public VectorIndex {
public:
    // multiply выбирает, чем считается скалярное произведение: AVX или обычным циклом.
    explicit Index();

    void add(const std::string& id, const embedding& embedding, bool flag);
    void build() override;
    SearchResult search_vector(const embedding& query, std::size_t k, bool flag) const override;

    std::size_t size() const { return ids_.size(); }  // сколько элементов добавлено
    std::size_t dim() const { return dim_; }          // длина эмбеддингов; 0 у пустого индекса

private:
    std::size_t dim_ = 0;

    std::vector<std::string> ids_;
    std::vector<const embedding*> vectors_;    // эмбеддинги подряд: элемент i лежит в [i * dim_, (i + 1) * dim_)
    bool built_ = false;
};

}  // namespace brute_force
