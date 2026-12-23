#include "brute_force/brute_force.h"
#include "hnsw/hnsw.h"
#include<fstream>
#include<string>
#include"fasttext/FastTextWrapper.h"
#include<iostream>
#include<iomanip>


class fullsearch {
    std::vector<embedding> storage;
    std::vector<std::string> ids;
    hnsw::Index hnsw;
    brute_force::Index brute_force;
    void build(std::string &path_ids, std::string &path_vectors, size_t dim) {
        std::ifstream file_ids(path_ids);
        std::ifstream file_f32(path_vectors,std::ios::binary);
        std::string line;
        if (!file_f32.is_open()) {
            std::cerr << "Error opening file!" << std::endl;
            return;
        }
        if (!file_ids.is_open()) {
            std::cerr << "Error opening file!" << std::endl;
            return;
        }
        while (std::getline(file_ids, line)) {  // читает строку целиком
            ids.push_back(line);
        }
        for (size_t i = 0; i < ids.size(); ++i) {
            std::vector<float> embed;
            for (size_t j = 0; j < dim;j++) {
                float value;
                file_f32.read(reinterpret_cast<char*>(&value), sizeof(value));
                embed.push_back(value);
                if (file_f32.fail()) {
                    std::cerr << "Failed to read float!" << std::endl;
                }
            }
            embedding a(embed);
            storage.push_back(a);
        }
    }
};



int main() {

    std::string path_ids = "C:/Users/dante/CLionProjects/Sirius_Rag/Sirius-Project/output/ids.txt";
    std::string path_v = "C:/Users/dante/CLionProjects/Sirius_Rag/Sirius-Project/output/documents.f32";

    return 0;
}
