#include "fts.h"

int n;
vec<str> titles, sections, docs;
unordered_map<str, str> lemmas;

void load() {
    ifstream fin("lemmatization-en.txt");
    str base, form;
    while (fin >> base >> form) {
        if (base != form)
            lemmas[form] = base;
    }
}

void print(vec<pll>& a) {
    for (auto x : a)
        cout << x.fi << ':' << x.se << '\n';
    cout << '\n';
}

bool cmp(pair<int, float>& a, pair<int, float>& b) {
    if (abs(a.se - b.se) > eps)
        return a.se > b.se;
    return a.fi < b.fi;
}

vec<pll> Index::phrase(str& s) {
    vec<str> words;
    stringstream ss(s);
    str w;
    while (ss >> w)
        words.pb(w);
    if (words.empty() || !ind.count(words[0]))
        return {};
    vec<pll> res;
    for (auto& p : ind[words[0]]) {
        int id = p.id;
        vec<int> ids;
        bool ok = true;
        for (int k = 1; k < words.size(); k++) {
            if (!ind.count(words[k])) {
                ok = false;
                break;
            }
            auto& v = ind[words[k]];
            int l = 0, r = v.size() - 1, idx = -1;
            while (l <= r) {
                int m = (l + r) / 2;
                if (v[m].id == id) {
                    idx = m;
                    break;
                }
                if (v[m].id < id)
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
        for (int i = p.off; i < p.off + p.cnt; i++) {
            int st = pos[i];
            bool match = true;
            for (int k = 0; k < ids.size(); k++) {
                auto& post = ind[words[k + 1]][ids[k]];
                if (!binary_search(pos.begin() + post.off, pos.begin() + post.off + post.cnt, st + k + 1)) {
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

void Index::score(vec<str>& q, float k1, float b, vec<float>& res, float wgt) {
    for (auto& w : q) {
        if (w.find(' ') == str::npos) {
            if (!ind.count(w)) continue;
            int df = ind[w].size();
            float idf = log((sz - df + 0.5f) / (df + 0.5f) + 1.0f);
            for (auto& p : ind[w]) {
                int id = p.id;
                int tf = p.cnt;
                res[id] += wgt * idf * (tf * (k1 + 1.0f)) / (tf + k1 * (1.0f - b + b * lens[id] / avg));
            }
        }
        else {
            vec<pll> matches = phrase(w);
            if (matches.empty()) continue;
            int df = matches.size();
            float idf = log((sz - df + 0.5f) / (df + 0.5f) + 1.0f);
            for (auto& p : matches) {
                int id = p.fi;
                int tf = p.se;
                res[id] += wgt * idf * (tf * (k1 + 1.0f)) / (tf + k1 * (1.0f - b + b * lens[id] / avg));
            }
        }
    }
}

void FTS::add(const str& w) {
    int v = 0;
    for (char c : w) {
        int to = -1;
        for (auto& p : tree[v].nxt) {
            if (p.fi == c) {
                to = p.se;
                break;
            }
        }
        if (to == -1) {
            to = tree.size();
            tree[v].nxt.pb({c, to});
            tree.pb(Node());
        }
        v = to;
    }
    tree[v].end = true;
}

void FTS::dfs(int v, int i, int err, const str& w, str& cur, str& ans, int& mx) {
    int len = w.size();
    if (i == len && tree[v].end) {
        int freq = tidx.ind[cur].size() + sidx.ind[cur].size() + didx.ind[cur].size();
        if (freq > mx) {
            mx = freq;
            ans = cur;
        }
    }
    if (i < len && err == 0)
        dfs(v, i + 1, 1, w, cur, ans, mx);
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
        if (err == 0)
            dfs(u, i, 1, w, cur, ans, mx);
        cur.pop_back();
    }
}

str FTS::fix(str& w) {
    if (tidx.ind.count(w) || sidx.ind.count(w) || didx.ind.count(w) || w.size() < 2)
        return w;
    str ans = w, cur = "";
    int mx = -1;
    dfs(0, 0, 0, w, cur, ans, mx);
    return ans;
}

vec<str> FTS::adapt(str& text, bool is_q) {
    static const unordered_set<str> stop = {
        "the", "a", "an", "of", "in", "on", "at", "to", "for",
        "is", "was", "were", "are", "by", "with", "as", "from",
        "and", "or", "that", "this", "it"
    };
    vec<str> res;
    str now, p;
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
                if (lemmas.count(now))
                    w = lemmas[now];
                if (flag) {
                    if (!p.empty())
                        p += " ";
                    p += w;
                }
                else if (!stop.count(w)) {
                    if (is_q && w.size() >= 6)
                        w = fix(w);
                    res.pb(w);
                }
                now = "";
            }
            if (is_q && c == '"') {
                if (flag && !p.empty())
                    res.pb(p);
                p = "";
                flag = !flag;
            }
        }
    }
    if (flag && !p.empty())
        res.pb(p);
    text.pop_back();
    return res;
}

void FTS::fill(Index& idx, vec<str>& items, unordered_set<str>& vocab) {
    int m = items.size();
    idx.sz = m;
    idx.lens.resize(m);
    double sum = 0;
    for (int i = 0; i < m; i++) {
        unordered_map<str, vec<int>> cur;
        vec<str> doc = adapt(items[i], false);
        items[i].clear();
        items[i].shrink_to_fit();
        idx.lens[i] = doc.size();
        sum += idx.lens[i];
        for (int j = 0; j < (int)doc.size(); j++)
            cur[doc[j]].pb(j);
        for (auto& p : cur) {
            int off = idx.pos.size();
            idx.pos.insert(idx.pos.end(), all(p.se));
            idx.ind[p.fi].pb({i, off, (int)p.se.size()});
            vocab.ins(p.fi);
        }
    }
    items.clear();
    items.shrink_to_fit();
    idx.pos.shrink_to_fit();
    for (auto& p : idx.ind)
        p.se.shrink_to_fit();
    idx.avg = (m > 0 && sum > 0) ? (float)(sum / m) : 1.0f;
}

void FTS::build() {
    tree.assign(1, Node());
    unordered_set<str> vocab;
    intro.resize(n);
    for (int i = 0; i < n; i++)
        intro[i] = sections[i].empty();
    fill(tidx, titles, vocab);
    fill(sidx, sections, vocab);
    vec<str> paras;
    rng.resize(n);
    for (int i = 0; i < n; i++) {
        int st = paras.size();
        stringstream ss(docs[i]);
        str line;
        int id = 0;
        while (getline(ss, line)) {
            if (line.empty()) continue;
            paras.pb(move(line));
            pinfo.pb({i, id++});
        }
        rng[i] = {st, (int)paras.size()};
    }
    pinfo.shrink_to_fit();
    fill(didx, docs, vocab);
    fill(idx, paras, vocab);
    for (const auto& w : vocab)
        add(w);
    tree.shrink_to_fit();
    for (auto& node : tree)
        node.nxt.shrink_to_fit();
}

vec<pll> FTS::search(str& query, int k) {
    vec<str> q = adapt(query, true);
    vec<float> ts(n, 0.0f), ss(n, 0.0f), ds(n, 0.0f);
    tidx.score(q, k1, b, ts, title_weight);
    sidx.score(q, k1, b, ss, section_weight);
    didx.score(q, k1, b, ds, text_weight);
    vec<pair<int, float>> dt(n);
    for (int i = 0; i < n; i++) {
        float sc = ts[i] + ss[i] + ds[i];
        if (intro[i] && sc > eps)
            sc += intro_bonus;
        dt[i] = {i, sc};
    }
    int td = min(n, max(k * 5, 50));
    partial_sort(dt.begin(), dt.begin() + td, dt.end(), cmp);

    int m = pinfo.size();
    vec<float> ps(m, 0.0f);
    idx.score(q, k1, b, ps, text_weight);
    vec<pair<int, float>> tot;
    for (int i = 0; i < td; i++) {
        int id = dt[i].fi;
        for (int j = rng[id].fi; j < rng[id].se; j++) {
            float sc = ts[id] + ss[id] + ps[j];
            if (intro[id] && sc > eps)
                sc += intro_bonus;
            tot.pb({j, sc});
        }
    }
    k = min(k, (int)tot.size());
    partial_sort(tot.begin(), tot.begin() + k, tot.end(), cmp);
    vec<pll> res(k);
    for (int i = 0; i < k; i++)
        res[i] = pinfo[tot[i].fi];
    return res;
}

void run() {
    load();
    cin >> n;
    cin.ignore();
    titles.resize(n);
    sections.resize(n);
    docs.resize(n);
    for (int i = 0; i < n; i++) {
        getline(cin, titles[i]);
        getline(cin, sections[i]);
        getline(cin, docs[i]);
    }
    FTS fts;
    fts.build();
    str q;
    getline(cin, q);
    int k;
    cin >> k;
    vec<pll> res = fts.search(q, k);
    print(res);
}