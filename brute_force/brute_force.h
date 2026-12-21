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

#include "../common/similarity.h"
#include "../common/types.h"
#include "../common/vector_index.h"

namespace brute_force {

using common::Multiply;

class Index : public VectorIndex {
public:
    // multiply выбирает, чем считается скалярное произведение: AVX или обычным циклом.
    explicit Index(Multiply multiply = Multiply::Simd);

    void add(const std::string& id, const Embedding& embedding) override;
    void build() override;
    SearchResult search_vector(const Embedding& query, std::size_t k) const override;

    std::size_t size() const { return ids_.size(); }  // сколько элементов добавлено
    std::size_t dim() const { return dim_; }          // длина эмбеддингов; 0 у пустого индекса

private:
    Multiply multiply_;
    std::size_t dim_ = 0;

    std::vector<std::string> ids_;
    std::vector<float> vectors_;    // эмбеддинги подряд: элемент i лежит в [i * dim_, (i + 1) * dim_)
    std::vector<float> inv_norms_;  // обратные длины эмбеддингов
    bool built_ = false;
};

}  // namespace brute_force
