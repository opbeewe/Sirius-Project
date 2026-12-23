#include "fts.h"

int n;
vec<str> titles, sections, docs;
unordered_map<str, str> lemmas;

void load() {
    ifstream fin("lemmatization-en.txt");
    str base, form;
    while (fin >> base >> form)
        if (base != form)
            lemmas[form] = base;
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

void Index::score(vec<str>& q, float k1, float b, vec<float>& res) {
    for (auto& w : q) {
        if (w.find(' ') == str::npos) {
            if (!ind.count(w)) continue;
            int df = ind[w].size();
            float idf = log((sz - df + 0.5f) / (df + 0.5f) + 1.0f);
            for (auto& p : ind[w]) {
                int id = p.id;
                int tf = p.cnt;
                res[id] += idf * (tf * (k1 + 1.0f)) / (tf + k1 * (1.0f - b + b * lens[id] / avg));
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
                res[id] += idf * (tf * (k1 + 1.0f)) / (tf + k1 * (1.0f - b + b * lens[id] / avg));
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
        int freq = didx.ind[cur].size();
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
    if (didx.ind.count(w) || w.size() < 2)
        return w;
    str ans = w, cur = "";
    int mx = -1;
    dfs(0, 0, 0, w, cur, ans, mx);
    return ans;
}

vec<str> FTS::adapt(str& text, bool is_q) {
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
                if (is_q)
                    w = fix(w);
                if (flag) {
                    if (!p.empty())
                        p += " ";
                    p += w;
                }
                else
                    res.pb(w);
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
    vec<str> d(n), paras;
    rng.resize(n);
    for (int i = 0; i < n; i++) {
        d[i] = titles[i] + " " + sections[i] + " " + docs[i];
        int st = paras.size();
        stringstream ss(docs[i]);
        str line;
        int id = 0;
        while (getline(ss, line)) {
            if (line.empty()) continue;
            paras.pb(titles[i] + " " + sections[i] + " " + line);
            pinfo.pb({i, id++});
        }
        rng[i] = {st, (int)paras.size()};
        titles[i].clear();
        titles[i].shrink_to_fit();
        sections[i].clear();
        sections[i].shrink_to_fit();
        docs[i].clear();
        docs[i].shrink_to_fit();
    }
    titles.clear();
    titles.shrink_to_fit();
    sections.clear();
    sections.shrink_to_fit();
    docs.clear();
    docs.shrink_to_fit();
    pinfo.shrink_to_fit();
    fill(didx, d, vocab);
    fill(idx, paras, vocab);
    for (const auto& w : vocab)
        add(w);
    tree.shrink_to_fit();
    for (auto& node : tree)
        node.nxt.shrink_to_fit();
}

vec<pll> FTS::search(str& query, int k) {
    vec<str> q = adapt(query, true);
    vec<float> ds(n, 0.0f);
    didx.score(q, k1, b, ds);
    vec<pair<int, float>> dt(n);
    for (int i = 0; i < n; i++)
        dt[i] = {i, ds[i]};
    int td = min(n, max(k * 5, 50));
    partial_sort(dt.begin(), dt.begin() + td, dt.end(), cmp);
    int m = pinfo.size();
    vec<float> ps(m, 0.0f);
    idx.score(q, k1, b, ps);
    vec<pair<int, float>> tot;
    for (int i = 0; i < td; i++) {
        int id = dt[i].fi;
        for (int j = rng[id].fi; j < rng[id].se; j++)
            tot.pb({j, ps[j]});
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
