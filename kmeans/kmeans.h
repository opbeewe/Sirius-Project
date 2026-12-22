#pragma once

#include <iostream>
#include <set>
#include <algorithm>
#include <random>
#include <unordered_map>
#include <queue>
#include <vector>
#include <string>
// #include "similarity.h"
#include "../common/similarity.h" 
using namespace std;

struct kmeans {
    vector<vector<float>> v;
    vector<int> cl;
    vector<vector<float>> c;
    int cntcl;
    int mxfit;
    int cntner;
    int cntbl;
    mt19937 g;
    int n;
    int m;
    vector<vector<pair<float, int>>> nr;
    vector<vector<int>> group;
    common::Multiply mul;

    // flag: 1 — ÷èòàòü èç save.txt (åñëè ôàéëà íåò/áèòûé — fit + save),
    //       0 — âñåãäà fit + save
    kmeans(vector<vector<float>> v1, int cntcl, int mxfit, int cntner, int cntbl, int flag = 0);

    void normalize(vector<float>& a);
    float dist(const vector<float>& a, const vector<float>& b) const;
    void fit();
    vector<int> get(vector<float> a);

    // persistence
    void save(const string& path) const;
    bool load(const string& path);
};
