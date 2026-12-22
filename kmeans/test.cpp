#include "kmeans.h"
#include <iostream>

int main() {
    vector<vector<float>> vectors = {
        {1.0f, 0.0f, 0.0f},
        {0.9f, 0.1f, 0.0f},
        {0.8f, 0.2f, 0.0f},
        {0.0f, 1.0f, 0.0f},
        {0.0f, 0.9f, 0.1f},
        {0.0f, 0.8f, 0.2f},
        {0.0f, 0.0f, 1.0f},
        {0.1f, 0.0f, 0.9f},
        {0.2f, 0.0f, 0.8f},
        {0.5f, 0.5f, 0.0f},
    };

    // kmeans(data, clusters, max_iter, n_neighbors_clusters, n_results, flag)
    // flag = 0: fit + save.txt
    // flag = 1: load save.txt (если нет Ч fit + save)
    kmeans model(vectors, 3, 20, 2, 5, 0);

    vector<float> query = {1.0f, 0.0f, 0.0f};
    vector<int> result = model.get(query);

    for (int idx : result) {
        cout << idx << "\n";
    }
}