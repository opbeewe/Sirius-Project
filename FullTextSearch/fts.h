#pragma once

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

using namespace std;

typedef long long ll;
typedef unsigned long long ull;
typedef long double ld;
typedef string str;
typedef pair<ll, ll> pll;
typedef pair<ld, ld> pld;

#define all(x) x.begin(), x.end()
#define allr(x) x.rbegin(), x.rend()
#define vec vector
#define fi first
#define se second
#define ins insert
#define pb push_back

const ll inf = LLONG_MAX;
const ll mod = 1e9 + 7;
const ld eps = 1e-9;

extern ll n;
extern vec<str> docs;
extern unordered_map<str, str> lemmas;

void load();
void print(vec<ll>& a);
bool cmp(pair<ll, ld>& a, pair<ll, ld>& b);

struct Node {
    unordered_map<char, ll> nxt;
    bool end = false;
};

struct FTS {
    unordered_map<str, vec<pair<ll, vec<ll>>>> ind;
    vec<Node> tree;
    vec<ll> lens;
    ld avg = 0;
    ld k1 = 1.2, b = 0.75;
    void add(const str& w);
    void dfs(ll v, ll i, ll err, const str& w, str& cur, str& ans, ll& mx);
    str fix(str& w);
    vec<str> adapt(str& text, bool is_q = false);
    void build();
    vec<pll> get_phrase(str& phrase);
    vec<ll> search(str& query);
};

void do_fts();
