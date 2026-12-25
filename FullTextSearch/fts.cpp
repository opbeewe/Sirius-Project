#include "../metrics/metrics_common.h"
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

void Index::put_vint(int x) {
    uint32_t u = x;
    while (u >= 128) {
        pos.pb((u & 127) | 128);
        u >>= 7;
    }
    pos.pb(u);
}

int Index::get_vint(int& ptr) {
    uint32_t res = 0;
    int sh = 0;
    while (true) {
        uint8_t b = pos[ptr++];
        res |= (uint32_t)(b & 127) << sh;
        if (!(b & 128)) break;
        sh += 7;
    }
    return res;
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
        for (int k = 1; k < (int)words.size(); k++) {
            if (!ind.count(words[k])) {
                ok = false;
                break;
            }
            auto& v = ind[words[k]];
            int l = 0, r = (int)v.size() - 1, idx = -1;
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
        int m = ids.size();
        vec<int> ptrs(m), cur_p(m, 0), rem(m);
        for (int k = 0; k < m; k++) {
            auto& post = ind[words[k + 1]][ids[k]];
            ptrs[k] = post.off;
            rem[k] = post.tcnt + post.scnt + post.pcnt;
        }
        int cnt = 0, tot0 = p.tcnt + p.scnt + p.pcnt, ptr0 = p.off, st = 0;
        for (int i = 0; i < tot0; i++) {
            st += get_vint(ptr0);
            bool match = true;
            for (int k = 0; k < m; k++) {
                int target = st + k + 1;
                while (rem[k] > 0 && cur_p[k] < target) {
                    cur_p[k] += get_vint(ptrs[k]);
                    rem[k]--;
                }
                if (cur_p[k] != target) {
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

void Index::score(vec<str>& q, float k1, float b, float tw, float sw, float pw, vec<float>& res) {
    for (auto& w : q) {
        if (w.find(' ') == str::npos) {
            if (!ind.count(w)) continue;
            int df = ind[w].size();
            float idf = log(1.0f + (sz - df + 0.5f) / (df + 0.5f));
            for (auto& p : ind[w]) {
                int id = p.id;
                float tf = tw * p.tcnt + sw * p.scnt + pw * p.pcnt;
                res[id] += idf * (tf * (k1 + 1.0f)) / (tf + k1 * (1.0f - b + b * lens[id] / avg));
            }
        }
        else {
            vec<pll> matches = phrase(w);
            if (matches.empty()) continue;
            int df = matches.size();
            float idf = log(1.0f + (sz - df + 0.5f) / (df + 0.5f));
            for (auto& p : matches) {
                int id = p.fi;
                float tf = pw * p.se;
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
            tree[to].s = str(1, c);
        }
        v = to;
    }
    tree[v].end = true;
}

void FTS::compress() {
    vec<Node> nt(1);
    vec<int> st = {0}, mp(tree.size(), -1);
    mp[0] = 0;
    while (!st.empty()) {
        int v = st.back(); st.pop_back();
        int nv = mp[v];
        for (auto& p : tree[v].nxt) {
            int u = p.se;
            str edge = tree[u].s;
            while (!tree[u].end && tree[u].nxt.size() == 1) {
                u = tree[u].nxt[0].se;
                edge += tree[u].s;
            }
            int nu = nt.size();
            nt.pb(Node());
            nt[nu].s = move(edge);
            nt[nu].end = tree[u].end;
            nt[nv].nxt.pb({p.fi, nu});
            mp[u] = nu;
            st.pb(u);
        }
        nt[nv].nxt.shrink_to_fit();
    }
    tree = move(nt);
}

void FTS::dfs(int v, int pos, int i, int err, const str& w, str& cur, str& ans, int& mx) {
    int len = w.size(), slen = tree[v].s.size();
    if (pos == slen) {
        if (i == len && tree[v].end) {
            int freq = idx.ind[cur].size();
            if (freq > mx) {
                mx = freq;
                ans = cur;
            }
        }
        if (i < len && err == 0)
            dfs(v, pos, i + 1, 1, w, cur, ans, mx);
        for (auto& p : tree[v].nxt) {
            int u = p.se;
            char ch = tree[u].s[0];
            cur.pb(ch);
            if (i < len) {
                if (ch == w[i])
                    dfs(u, 1, i + 1, err, w, cur, ans, mx);
                else if (err == 0)
                    dfs(u, 1, i + 1, 1, w, cur, ans, mx);
            }
            if (err == 0)
                dfs(u, 1, i, 1, w, cur, ans, mx);
            cur.pop_back();
        }
    }
    else {
        if (i < len && err == 0)
            dfs(v, pos, i + 1, 1, w, cur, ans, mx);
        char ch = tree[v].s[pos];
        cur.pb(ch);
        if (i < len) {
            if (ch == w[i])
                dfs(v, pos + 1, i + 1, err, w, cur, ans, mx);
            else if (err == 0)
                dfs(v, pos + 1, i + 1, 1, w, cur, ans, mx);
        }
        if (err == 0)
            dfs(v, pos + 1, i, 1, w, cur, ans, mx);
        cur.pop_back();
    }
}
str FTS::fix(str& w) {
    if (idx.ind.count(w) || w.size() < 2)
        return w;
    str ans = w, cur = "";
    int mx = -1;
    dfs(0, 0, 0, 0, w, cur, ans, mx);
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

void FTS::build() {
    tree.assign(1, Node());
    unordered_set<str> vocab;
    intro.resize(n);
    double sum = 0;
    for (int i = 0; i < n; i++) {
        intro[i] = sections[i].empty();
        vec<str> tw = adapt(titles[i], false);
        vec<str> sw = adapt(sections[i], false);
        titles[i].clear(); titles[i].shrink_to_fit();
        sections[i].clear(); sections[i].shrink_to_fit();
        stringstream ss(docs[i]);
        str line;
        int id = 0;
        while (getline(ss, line)) {
            if (line.empty()) continue;
            vec<str> pw = adapt(line, false);
            int pid = pinfo.size();
            pinfo.pb({i, id++});
            int dl = (int)tw.size() + (int)sw.size() + (int)pw.size();
            idx.lens.pb(dl);
            sum += dl;
            unordered_map<str, vec<int>> cur;
            unordered_map<str, int> tc, sc, pc;
            int p_off = 0;
            for (const auto& w : tw) { cur[w].pb(p_off++); tc[w]++; }
            p_off++;
            for (const auto& w : sw) { cur[w].pb(p_off++); sc[w]++; }
            p_off++;
            for (const auto& w : pw) { cur[w].pb(p_off++); pc[w]++; }
            for (auto& kv : cur) {
                int off = idx.pos.size(), prev = 0;
                for (int p_val : kv.se) {
                    idx.put_vint(p_val - prev);
                    prev = p_val;
                }
                idx.ind[kv.fi].pb({pid, off, tc[kv.fi], sc[kv.fi], pc[kv.fi]});
                vocab.ins(kv.fi);
            }
        }
        docs[i].clear(); docs[i].shrink_to_fit();
    }
    titles.clear(); titles.shrink_to_fit();
    sections.clear(); sections.shrink_to_fit();
    docs.clear(); docs.shrink_to_fit();
    pinfo.shrink_to_fit();
    idx.lens.shrink_to_fit();
    idx.pos.shrink_to_fit();
    for (auto& p : idx.ind)
        p.se.shrink_to_fit();
    idx.sz = pinfo.size();
    idx.avg = (idx.sz > 0 && sum > 0) ? (float)(sum / idx.sz) : 1.0f;
    for (const auto& w : vocab)
        add(w);
    compress();
}

void FTS::initialize(const str& corpus, const str& dictionary) {
    if (!ids.empty()) throw logic_error("FTS already initialized");
    ifstream in(dictionary);
    if (!in) throw runtime_error("Cannot open " + dictionary);
    lemmas.clear();
    str base, form;
    while (in >> base >> form) {
        if (base.compare(0, 3, "\xEF\xBB\xBF") == 0) base.erase(0, 3);
        lemmas[form] = base;
    }
    if (lemmas.empty()) throw runtime_error("Empty lemma dictionary");
    titles.clear();
    sections.clear();
    docs.clear();
    vec<str> keys;
    using Value = metrics::json::Value;
    metrics::readJsonl(corpus, [&](const Value& doc) {
        const auto* id = doc.find("_id");
        if (!id) id = doc.find("id");
        const auto* text = doc.find("text");
        if (!id || !id->is(Value::Type::String) || !text || !text->is(Value::Type::String))
            throw runtime_error("Expected id and text in corpus");
        keys.pb(id->string);
        titles.pb(doc.find("title") ? doc.find("title")->string : "");
        sections.pb(doc.find("section") ? doc.find("section")->string : "");
        docs.pb(text->string);
    });
    n = keys.size();
    if (!n) throw runtime_error("Empty corpus");
    build();
    ids.swap(keys);
}

vec<pair<int, float>> FTS::rank(str query, int k) {
    if (k <= 0) return {};
    vec<str> q = adapt(query, true);
    int m = pinfo.size();
    vec<float> ps(m, 0.0f);
    idx.score(q, k1, b, title_weight, section_weight, text_weight, ps);
    vec<pair<int, float>> tot;
    for (int i = 0; i < m; i++) {
        float sc = ps[i];
        if (sc <= eps) 
            continue;
        int doc = pinfo[i].first;
        if (intro[doc]) sc += intro_bonus;
        if (!tot.empty() && pinfo[tot.back().first].first == doc) {
            if (sc > tot.back().second)
                tot.back() = {i, sc};
        } 
        else
            tot.emplace_back(i, sc);
    }
    k = min(k, (int)tot.size());
    partial_sort(tot.begin(), tot.begin() + k, tot.end(), cmp);
    tot.resize(k);
    return tot;
}

SearchResult FTS::search(str query, int k) {
    if (ids.empty()) throw logic_error("Call FTS::initialize first");
    SearchResult hits;
    for (auto [pid, score] : rank(query, k)) {
        int doc = pinfo[pid].first;
        hits.push_back({ids[doc], score});
    }
    return hits;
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
    vec<pll> res;
    for (auto hit : fts.rank(q, k)) res.pb(fts.pinfo[hit.first]);
    print(res);
}