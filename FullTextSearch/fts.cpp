#include "fts.h"

int n;
vec<str> docs;
unordered_map<str, str> lemmas;

void load() {
    ifstream fin("lemmatization-en.txt");
    str base, form;
    while (fin >> base >> form) {
        if (base != form)
            lemmas[form] = base;
    }
}

void print(vec<int>& a) {
    for (auto x : a)
        cout << x << '\n';
    cout << '\n';
}

bool cmp(pair<int, float>& a, pair<int, float>& b) {
    if (abs(a.second - b.second) > eps)
        return a.second > b.second;
    return a.first < b.first;
}

void FTS::add(const str& w) {
    int v = 0;
    for (char c : w) {
        int nxt_v = -1;
        for (auto& p : tree[v].nxt) {
            if (p.fi == c) {
                nxt_v = p.se;
                break;
            }
        }
        if (nxt_v == -1) {
            nxt_v = tree.size();
            tree[v].nxt.pb({c, nxt_v});
            tree.pb(Node());
        }
        v = nxt_v;
    }
    tree[v].end = true;
}

void FTS::dfs(int v, int i, int err, const str& w, str& cur, str& ans, int& mx) {
    int len = w.size();
    if (i == len && tree[v].end) {
        int freq = ind[cur].size();
        if (freq > mx) {
            mx = freq;
            ans = cur;
        }
    }
    if (i < len && err == 0) {
        dfs(v, i + 1, 1, w, cur, ans, mx);
    }
    for (auto& p : tree[v].nxt) {
        char ch = p.fi;
        int u = p.se;
        cur.pb(ch);
        if (i < len) {
            if (ch == w[i])
                dfs(u, i + 1, err, w, cur, ans, mx);
            else if (err == 0)
                dfs(u, i + 1, 1, w, cur, ans, mx);
        }
        if (err == 0) {
            dfs(u, i, 1, w, cur, ans, mx);
        }
        cur.pop_back();
    }
}

str FTS::fix(str& w) {
    if (ind.count(w) || w.size() < 2)
        return w;
    str ans = w, cur = "";
    int mx = -1;
    dfs(0, 0, 0, w, cur, ans, mx);
    return ans;
}

vec<str> FTS::adapt(str& text, bool is_q) {
    vec<str> res;
    str now, phrase;
    bool flag = false;
    text += ' ';
    for (char c : text) {
        if (c >= 'A' && c <= 'Z')
            c += 32;
        if ((c >= 'a' && c <= 'z') || (c >= '0' && c <= '9'))
            now += c;
        else {
            if (!now.empty()) {
                str w = now;
                auto it = lemmas.find(now);
                if (it != lemmas.end())
                    w = it->second;
                if (is_q)
                    w = fix(w);
                if (flag) {
                    if (!phrase.empty())
                        phrase += " ";
                    phrase += w;
                }
                else
                    res.pb(w);
                now = "";
            }
            if (is_q && c == '"') {
                if (flag && !phrase.empty())
                    res.pb(phrase);
                phrase = "";
                flag = !flag;
            }
        }
    }
    if (flag && !phrase.empty())
        res.pb(phrase);
    text.pop_back();
    return res;
}

void FTS::build() {
    lens.resize(n);
    double sum_len = 0;
    tree.assign(1, Node());
    for (int i = 0; i < n; i++) {
        unordered_map<str, vec<int>> pos;
        vec<str> doc = adapt(docs[i], false);
        lens[i] = doc.size();
        sum_len += lens[i];
        for (int j = 0; j < (int)doc.size(); j++)
            pos[doc[j]].pb(j);
        for (auto& p : pos) {
            ind[p.fi].pb({i, move(p.se)});
        }
    }
    for (auto& p : ind) {
        add(p.fi);
    }
    avg = (float)(sum_len / n);
    docs.clear();
    docs.shrink_to_fit();
    tree.shrink_to_fit();
    for (auto& node : tree) {
        node.nxt.shrink_to_fit();
    }
    for (auto& p : ind) {
        p.se.shrink_to_fit();
        for (auto& doc_pair : p.se) {
            doc_pair.se.shrink_to_fit();
        }
    }
}

vec<pll> FTS::get_phrase(str& phrase) {
    vec<str> words;
    stringstream ss(phrase);
    str w;
    while (ss >> w)
        words.pb(w);
    if (words.empty() || !ind.count(words[0]))
        return {};
    vec<pll> res;
    for (auto& p : ind[words[0]]) {
        int id = p.fi;
        vec<int>& first_pos = p.se;
        vec<int> ids;
        bool ok = true;
        for (int k = 1; k < (int)words.size(); k++) {
            if (!ind.count(words[k])) {
                ok = false;
                break;
            }
            auto& v = ind[words[k]];
            int l = 0, r = (int)v.size() - 1, idx = -1;
            while (l <= r) {
                int m = (l + r) / 2;
                if (v[m].fi == id) {
                    idx = m;
                    break;
                }
                if (v[m].fi < id)
                    l = m + 1;
                else
                    r = m - 1;
            }
            if (idx == -1) {
                ok = false;
                break;
            }
            ids.pb(idx);
        }
        if (!ok)
            continue;
        int cnt = 0;
        for (int st : first_pos) {
            bool match = true;
            for (int k = 0; k < (int)ids.size(); k++) {
                auto& v = ind[words[k + 1]][ids[k]].se;
                if (!binary_search(all(v), st + k + 1)) {
                    match = false;
                    break;
                }
            }
            if (match)
                cnt++;
        }
        if (cnt > 0)
            res.pb({id, cnt});
    }
    return res;
}

vec<int> FTS::search(str& query) {
    vec<str> q = adapt(query, true);
    lemmas.clear();
    lemmas.rehash(0);
    vec<pair<int, float>> score(n);
    for (int i = 0; i < n; i++) {
        score[i] = {i, 0.0f};
    }
    for (auto& w : q) {
        if (w.find(' ') == str::npos) {
            if (!ind.count(w)) continue;
            int df = ind[w].size();
            float idf = log((n - df + 0.5f) / (df + 0.5f) + 1.0f);
            for (auto& p : ind[w]) {
                int id = p.fi;
                int tf = p.se.size();
                score[id].se += idf * (tf * (k1 + 1.0f)) / (tf + k1 * (1.0f - b + b * lens[id] / avg));
            }
        }
        else {
            vec<pll> matches = get_phrase(w);
            if (matches.empty()) continue;
            int df = matches.size();
            float idf = log((n - df + 0.5f) / (df + 0.5f) + 1.0f);
            for (auto& p : matches) {
                int id = p.fi;
                int tf = p.se;
                score[id].se += idf * (tf * (k1 + 1.0f)) / (tf + k1 * (1.0f - b + b * lens[id] / avg));
            }
        }
    }
    sort(all(score), cmp);
    vec<int> res(n);
    for (int i = 0; i < n; i++)
        res[i] = score[i].fi;
    return res;
}

void do_fts() {
    load();
    cin >> n;
    cin.ignore();
    docs.resize(n);
    for (int i = 0; i < n; i++) {
        getline(cin, docs[i]);
    }
    FTS fts;
    fts.build();
    str q;
    getline(cin, q);
    vec<int> res = fts.search(q);
    print(res);
}
