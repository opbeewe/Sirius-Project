#ifndef SYS_H
#define SYS_H
#include<vector>
#include<string>
#include< immintrin.h >

float hsum_avx(__m256 v);
class embedding {
public:
    std::vector<float> emb;
    float len;
    embedding(std::vector<float>& a);
    embedding();
    float similarity_opt(embedding& a);
    float similarity(embedding& a);
    void add_opt(embedding& b);
    void add(embedding& b);
};
class document {
public:
    int ind;
    embedding embed_doc;
    document(std::vector<float>& a);
    document();
    float similarity_doc(document& a);
    float similarity_embed(embedding& a);
};
float find_max_similar_stupid(embedding& a, std::vector<document>& b);
void similar_sorted_documents(embedding& a, std::vector<document>& b, std::vector<std::pair<float, uint32_t>>& ans);
class Hnsw {
public:
    struct Node {
    public:
        document doc;
        std::vector<Node*> neighbour;
        Node(document& doc1);
    };
    std::vector<std::vector<Node*>> gr;
    std::vector<int> sz;
    int M;
    int Bmcoef;
    int mxlevel;
    Hnsw(int m, int bmcoef, int mxlevel1);

    std::vector<std::pair<float, Node*>> beamsearch(document& v, int level);
    std::vector<float> get_k_greedy(document& v, int k);
    std::vector<float> get_k_beam(document& v, int k);
    void Diversity_heuristic_balance(Node* v);
    void insert(document& a);
};
std::vector<float> similar_sorted(document& a, std::vector<document>& b, int k);

#endif
