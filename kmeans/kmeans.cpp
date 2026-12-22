#include "kmeans.h"
#include <fstream>
#include <cstring>

namespace {
    void operator += (vector<float>& a, vector<float>& b) {
        for (int i = 0; i < (int) a.size(); i++) {
            a[i] += b[i];
        }
    }
    void operator /= (vector<float>& a, float b) {
        for (auto& i : a) {
            i /= b;
        }
    }
}

kmeans::kmeans(vector<vector<float>> v1, int cntcl, int mxfit, int cntner, int cntbl, int flag)
    : v(v1), cntcl(cntcl), mxfit(mxfit), cntner(cntner), cntbl(cntbl),
      mul(common::Multiply::Scalar) {
    for (auto& i : v) {
        normalize(i);
    }
    g = mt19937(456711);
    n = (int) v.size();
    m = (int) v[0].size();
    cl.resize(n);
    c.resize(cntcl, vector<float>(m, 0));

    if (flag == 1 && load("save.txt")) {
        // загрузились, fit не нужен
    } else {
        fit();
        save("save.txt");
    }
}

void kmeans::normalize(vector<float>& a) {
    float inv = common::inverse_norm(a.data(), a.size(), mul);
    if (inv == 0.0f) return;
    for (auto& i : a) i *= inv;
}

float kmeans::dist(const vector<float>& a, const vector<float>& b) const {
    return 1.0f - common::dot(a.data(), b.data(), a.size(), mul);
}

void kmeans::fit() {
    // ... без изменений, как было ...
    vector<int> cntcol(cntcl, 0);
    for (int i = 0; i < n; i++) {
        cl[i] = g() % cntcl;
        cntcol[cl[i]]++;
        c[cl[i]] += v[i];
    }
    for (int i = 0; i < cntcl; i++) {
        if (cntcol[i] == 0) {
            c[i] = v[g() % n];
            normalize(c[i]);
            continue;
        }
        c[i] /= (float) cntcol[i];
        normalize(c[i]);
    }
    vector<int> clnw(n, -1);
    for (int t = 0; t < mxfit; t++) {
        for (int pos = 0; pos < n; pos++) {
            int best = -1;
            float d = 0;
            for (int i = 0; i < cntcl; i++) {
                float td = dist(v[pos], c[i]);
                if (best == -1 || td < d) {
                    d = td;
                    best = i;
                }
            }
            clnw[pos] = best;
        }
        swap(cl, clnw);
        cntcol.assign(cntcl, 0);
        c.assign(cntcl, vector<float>(m, 0));
        for (int i = 0; i < n; i++) {
            cntcol[cl[i]]++;
            c[cl[i]] += v[i];
        }
        for (int i = 0; i < cntcl; i++) {
            if (cntcol[i] == 0) {
                c[i] = v[g() % n];
                normalize(c[i]);
                continue;
            }
            c[i] /= (float) cntcol[i];
            normalize(c[i]);
        }
    }
    nr.resize(cntcl);
    for (auto& i : nr) {
        i.reserve(cntcl);
    }
    for (int i = 0; i < cntcl; i++) {
        for (int j = 0; j < i; j++) {
            float td = dist(c[i], c[j]);
            nr[i].push_back({td, j});
            nr[j].push_back({td, i});
        }
        nr[i].push_back({0, i});
    }
    for (auto& i : nr) {
        sort(i.begin(), i.end());
        i.resize(min((int) i.size(), cntner));
    }
    group.resize(cntcl);
    for (int i = 0; i < cntcl; i++) {
        group[i].reserve(cntcol[i]);
    }
    for (int i = 0; i < n; i++) {
        group[cl[i]].push_back(i);
    }
}

vector<int> kmeans::get(vector<float> a) {
    normalize(a);
    priority_queue<pair<float, int>> ans;
    float dst = 1e35;
    int best = -1;
    for (int i = 0; i < cntcl; i++) {
        float td = dist(c[i], a);
        if (dst > td) {
            dst = td;
            best = i;
        }
    }
    if (best == -1) return {};
    for (auto i : nr[best]) {
        for (auto ind : group[i.second]) {
            pair<float, int> td = {dist(a, v[ind]), ind};
            ans.push(td);
            if ((int) ans.size() > cntbl) {
                ans.pop();
            }
        }
    }
    vector<int> answ;
    answ.reserve((int) ans.size());
    while (!ans.empty()) {
        answ.push_back(ans.top().second);
        ans.pop();
    }
    reverse(answ.begin(), answ.end());
    return answ;
}

// ─────────────────────────────────────────────────────────────
// save / load
// Бинарный формат:
//   "KMC1" | n | m | cntcl | cntner | c[cntcl][m] | nr[cntcl] | group[cntcl]
// ─────────────────────────────────────────────────────────────
void kmeans::save(const string& path) const {
    ofstream f(path, ios::binary);
    if (!f) return;

    f.write("KMC1", 4);
    f.write((const char*) &n,     4);
    f.write((const char*) &m,     4);
    f.write((const char*) &cntcl, 4);
    f.write((const char*) &cntner, 4);

    // c: cntcl * m floats
    for (const auto& ci : c)
        f.write((const char*) ci.data(), m * sizeof(float));

    // nr: for each i in [0, cntcl): size (int) + size * (float, int)
    for (const auto& nri : nr) {
        int sz = (int) nri.size();
        f.write((const char*) &sz, 4);
        for (const auto& p : nri) {
            f.write((const char*) &p.first,  sizeof(float));
            f.write((const char*) &p.second, sizeof(int));
        }
    }

    // group: for each i in [0, cntcl): size (int) + size * int
    for (const auto& gi : group) {
        int sz = (int) gi.size();
        f.write((const char*) &sz, 4);
        if (sz > 0)
            f.write((const char*) gi.data(), sz * sizeof(int));
    }
}

bool kmeans::load(const string& path) {
    ifstream f(path, ios::binary);
    if (!f) return false;

    char magic[4];
    if (!f.read(magic, 4)) return false;
    if (memcmp(magic, "KMC1", 4) != 0) return false;

    int fn, fm, fc, fnr;
    if (!f.read((char*) &fn,  4)) return false;
    if (!f.read((char*) &fm,  4)) return false;
    if (!f.read((char*) &fc,  4)) return false;
    if (!f.read((char*) &fnr, 4)) return false;

    // проверяем, что параметры совпадают с текущими
    if (fn != n || fm != m || fc != cntcl || fnr != cntner) return false;

    c.assign(cntcl, vector<float>(m));
    for (auto& ci : c) {
        if (!f.read((char*) ci.data(), m * sizeof(float))) return false;
    }

    nr.assign(cntcl, {});
    for (int i = 0; i < cntcl; i++) {
        int sz;
        if (!f.read((char*) &sz, 4)) return false;
        nr[i].resize(sz);
        for (int j = 0; j < sz; j++) {
            if (!f.read((char*) &nr[i][j].first,  sizeof(float))) return false;
            if (!f.read((char*) &nr[i][j].second, sizeof(int)))   return false;
        }
    }

    group.assign(cntcl, {});
    for (int i = 0; i < cntcl; i++) {
        int sz;
        if (!f.read((char*) &sz, 4)) return false;
        group[i].resize(sz);
        if (sz > 0 && !f.read((char*) group[i].data(), sz * sizeof(int)))
            return false;
    }

    return true;
}
