#ifndef SYS_H
#define SYS_H
#include<vector>
#include<string>
#include<immintrin.h>

float hsum_avx(__m256 v);

class embedding {
public:
    std::vector<float> emb;
    float len;
    embedding(const std::vector<float>& a);
    float similarity_opt(const embedding& a) const;
    float similarity_base(const embedding& a) const;
    float similarity(const embedding& b,bool flag) const;
    void add_opt(const embedding& b);
    void add(const embedding& b);
};

#endif
