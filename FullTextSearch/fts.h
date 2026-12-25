#pragma once
#include "../common/types.h"

#include <iostream>
#include <iomanip>
#include <numeric>
#include <string>
#include <vector>
#include <cmath>
#include <set>
#include <algorithm>
#include <stack>
#include <queue>
#include <map>
#include <climits>
#include <functional>
#include <deque>
#include <bitset>
#include <unordered_set>
#include <cstdlib>
#include <sstream>
#include <unordered_map>
#include <fstream>
#include <cstdint>

using namespace std;

typedef unsigned int ull;
typedef float ld;
typedef string str;
typedef pair<int, int> pll;
typedef pair<float, float> pld;

#define all(x) x.begin(), x.end()
#define allr(x) x.rbegin(), x.rend()
#define vec vector
#define fi first
#define se second
#define ins insert
#define pb push_back

const int inf = INT_MAX;
const int mod = 1e9 + 7;
const float eps = 1e-6f;

extern int n;
extern vec<str> titles, sections, docs;
extern unordered_map<str, str> lemmas;

void load();
void print(vec<pll>& a);
bool cmp(pair<int, float>& a, pair<int, float>& b);

struct Node {
    str s;
    vec<pair<char, int>> nxt;
    bool end = false;
};

struct Posting {
    int id, off, tcnt, scnt, pcnt;
};

struct Index {
    unordered_map<str, vec<Posting>> ind;
    vec<uint8_t> pos;
    vec<int> lens;
    int sz = 0;
    float avg = 0;
    void put_vint(int x);
    int get_vint(int& ptr);
    vec<pll> phrase(str& s);
    void score(vec<str>& q, float k1, float b, float tw, float sw, float pw, vec<float>& res);
};

struct FTS {
    Index idx;
    vec<pll> pinfo;
    vec<char> intro;
    vec<Node> tree;
    float k1 = 1.6f, b = 0.175f;
    float title_weight = 5.5f, section_weight = 1.0f, text_weight = 1.0f, intro_bonus = 8.5f;
    void add(const str& w);
    void compress();
    void dfs(int v, int pos, int i, int err, const str& w, str& cur, str& ans, int& mx);
    str fix(str& w);
    vec<str> adapt(str& text, bool is_q = false);
    void build();
    vec<str> ids;
    void initialize(const str& corpus, const str& dictionary = "FullTextSearch/lemmatization-en.txt");
    SearchResult search(str query, int k);
    vec<pair<int, float>> rank(str query, int k);
};

void run();