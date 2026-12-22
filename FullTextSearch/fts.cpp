#include "fts.h"

ll n;
vec<str> docs;
unordered_map<str, str> lemmas;

void load() {
    ifstream fin("lemmatization-en.txt");
    str base, form;
    while (fin >> base >> form) {
        lemmas[form] = base;
    }
}

void print(vec<ll>& a) {
    for (auto x : a)
        cout << x << '\n';
    cout << '\n';
}

bool cmp(pair<ll, ld>& a, pair<ll, ld>& b) {
    if (abs(a.second - b.second) > eps)
        return a.second > b.second;
    return a.first < b.first;
}

void FTS::add(const str& w) {
    ll v = 0;
    for (char c : w) {
        if (!tree[v].nxt.count(c)) {
            tree[v].nxt[c] = tree.size();
            tree.pb(Node());
        }
        v = tree[v].nxt[c];
    }
    tree[v].end = true;
}

void FTS::dfs(ll v, ll i, ll err, const str& w, str& cur, str& ans, ll& mx) {
    ll len = w.size();
    if (i == len && tree[v].end) {
        ll freq = ind[cur].size();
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
        ll u = p.se;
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
    ll mx = -1;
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
                if (lemmas.count(now))
                    w = lemmas[now];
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
    avg = 0;
    tree.assign(1, Node());
    for (ll i = 0; i < n; i++) {
        unordered_map<str, vec<ll>> pos;
        vec<str> doc = adapt(docs[i], false);
        lens[i] = doc.size();
        avg += lens[i];
        for (ll j = 0; j < (ll)doc.size(); j++)
            pos[doc[j]].pb(j);
        for (auto& p : pos) {
            ind[p.fi].pb({i, p.se});
        }
    }
    for (auto& p : ind) {
        add(p.fi);
    }
    avg /= n;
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
        ll id = p.fi;
        vec<ll>& first_pos = p.se;
        vec<ll> ids;
        bool ok = true;
        for (ll k = 1; k < (ll)words.size(); k++) {
            if (!ind.count(words[k])) {
                ok = false;
                break;
            }
            auto& v = ind[words[k]];
            ll l = 0, r = (ll)v.size() - 1, idx = -1;
            while (l <= r) {
                ll m = (l + r) / 2;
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
        ll cnt = 0;
        for (ll st : first_pos) {
            bool match = true;
            for (ll k = 0; k < (ll)ids.size(); k++) {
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

vec<ll> FTS::search(str& query) {
    vec<str> q = adapt(query, true);
    vec<pair<ll, ld>> score(n);
    for (int i = 0; i < n; i++) {
        score[i] = {i, 0.0};
    }
    for (auto& w : q) {
        if (w.find(' ') == str::npos) {
            if (!ind.count(w)) continue;
            ll df = ind[w].size();
            ld idf = log((n - df + 0.5) / (df + 0.5) + 1);
            for (auto& p : ind[w]) {
                ll id = p.fi;
                ll tf = p.se.size();
                score[id].se += idf * (tf * (k1 + 1)) / (tf + k1 * (1 - b + b * lens[id] / avg));
            }
        }
        else {
            vec<pll> matches = get_phrase(w);
            if (matches.empty()) continue;
            ll df = matches.size();
            ld idf = log((n - df + 0.5) / (df + 0.5) + 1);
            for (auto& p : matches) {
                ll id = p.fi;
                ll tf = p.se;
                score[id].se += idf * (tf * (k1 + 1)) / (tf + k1 * (1 - b + b * lens[id] / avg));
            }
        }
    }
    sort(all(score), cmp);
    vec<ll> res(n);
    for (int i = 0; i < n; i++)
        res[i] = score[i].fi;
    return res;
}

void do_fts() {
    load();
    cin >> n;
    cin.ignore();
    docs.resize(n);
    for (ll i = 0; i < n; i++) {
        getline(cin, docs[i]);
    }
    FTS fts;
    fts.build();
    str q;
    getline(cin, q);
    vec<ll> res = fts.search(q);
    print(res);
}
