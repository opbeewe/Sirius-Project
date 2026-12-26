#include<math.h>
#include<string>
#include<vector>
#include<algorithm>
#include< immintrin.h >
#include<iostream>

#include <chrono>
#include<set>
#include <cstdint>
#include<random>
const int sz = 300;
#define all(a) a.begin(), a.end()
std::mt19937 rnd(std::random_device{}());

float hsum_avx(__m256 v) {

	__m128 lo = _mm256_castps256_ps128(v);
	__m128 hi = _mm256_extractf128_ps(v, 1);
	__m128 sum = _mm_add_ps(lo, hi);
	__m128 shuf = _mm_movehdup_ps(sum);
	__m128 sums = _mm_add_ps(sum, shuf);
	shuf = _mm_movehl_ps(shuf, sums);
	sums = _mm_add_ss(sums, shuf);
	return _mm_cvtss_f32(sums);
}
class embedding {
public:
	std::vector<float> emb;
	float len = 0.00001;
	embedding(std::vector<float>& a) {
		emb = a;
		for (float& i : a) {
			len += i * i;
		}
		len = sqrt(len);
	}
	embedding() {

		emb.assign(sz, 0.f);
	}
	float similarity_opt(embedding& a) {
		__m256 sum = _mm256_setzero_ps();
		if (a.emb.size() != emb.size()) {
			throw std::runtime_error("embeddings of different lens");
		}
		for (size_t i = 0; i + 7 < emb.size(); i += 8) {
			__m256 x = _mm256_loadu_ps(&a.emb[i]);
			__m256 y = _mm256_loadu_ps(&emb[i]);
			__m256 z = _mm256_mul_ps(x, y);
			sum = _mm256_add_ps(sum, z);
		}
		float ans = hsum_avx(sum);
		for (size_t i = emb.size() - emb.size() % 8; i < emb.size(); i++) {
			ans += emb[i] * a.emb[i];
		}
		return ans/(a.len*len);
	}
	float similarity(embedding& a) {

		if (a.emb.size() != emb.size()) {
			throw std::runtime_error("embeddings of different lens");
		}
		float ans = 0;
		for (size_t i = 0; i < emb.size(); i++) {
			ans += emb[i] * a.emb[i];
		}
		return ans/(a.len * len);
	}

	void add_opt(embedding& b) {
		if (b.emb.size() != emb.size()) {
			throw std::runtime_error("embeddings of different lens");
		}
		float buf[8];
		for (size_t i = 0; i + 7 < emb.size(); i += 8) {
			__m256 y = _mm256_loadu_ps(&emb[i]);
			y = _mm256_add_ps(y, _mm256_loadu_ps(&b.emb[i]));

			_mm256_store_ps(buf, y);
			emb[i] = buf[0];
			emb[i + 1] = buf[1];
			emb[i + 2] = buf[2];
			emb[i + 3] = buf[3];
			emb[i + 4] = buf[4];
			emb[i + 5] = buf[5];
			emb[i + 6] = buf[6];
			emb[i + 7] = buf[7];
		}
		for (size_t i = emb.size() - emb.size() % 8; i < emb.size(); i++) {
			emb[i] += b.emb[i];
		}
	}
	void add(embedding& b) {
		if (b.emb.size() != emb.size()) {
			throw std::runtime_error("embeddings of different lens");
		}
		for (uint32_t i = 0; i < emb.size(); i++) {
			emb[i] += b.emb[i];
		}
	}

};
class document {
public:
	std::string text;
	std::string title;
	std::string wiki_url;
	int ind;
	embedding embed_doc;
	document(std::vector<float>& a) {
		embed_doc.emb = a;
		wiki_url = "";
		text = "";
		title = "";
		ind = (rnd());
	}
	document() {
		wiki_url = "";
		text = "";
		title = "";
		ind = rnd();
		float len = 0.000001;
		for (uint32_t i = 0; i < embed_doc.emb.size(); i++) {
			embed_doc.emb[i] = (float)(rnd() % 1000000) - 500000;
			len += embed_doc.emb[i] * embed_doc.emb[i];
		}
		embed_doc.len = sqrt(len);
	}
	float similarity_doc(document& a) {
		
		return embed_doc.similarity_opt(a.embed_doc);
	}
	float similarity_embed(embedding& a) {
		return embed_doc.similarity_opt(a);
	}
};
float find_max_similar_stupid(embedding& a, std::vector<document>& b) {
	uint32_t ind = 0;
	float mx = -1;
	for (uint32_t i = 0; i < b.size(); i++) {
		if (b[i].embed_doc.emb.size() != a.emb.size()) {
			throw std::runtime_error("embeddings of different lens");
		}
		float sim = b[i].similarity_embed(a);
		if (ind == 0 || sim > mx) {
			ind = b[i].ind;
			mx = sim;
		}
	}
	return mx;
}
void similar_sorted_documents(embedding& a, std::vector<document>& b, std::vector<std::pair<float, uint32_t>>& ans) {
	for (document& i : b) {
		if (i.embed_doc.emb.size() != a.emb.size()) {
			throw std::runtime_error("embeddings of different lens");
		}
		ans.push_back({ i.similarity_embed(a),i.ind });
	}
	sort(ans.begin(), ans.end());
}


class Hnsw {
public:
	struct Node {
	public:
		document doc;
		std::vector<Node*> neighbour;
		Node(document& doc1) {
			doc = doc1;
		}
	};
	
	std::vector<std::vector<Node*>> gr;
	std::vector<int> sz;
	int M;
	int Bmcoef;
	int mxlevel;
	Hnsw(int m, int bmcoef, int mxlevel1) {
		M = m;
		Bmcoef = bmcoef;
		mxlevel = mxlevel1;
		gr.resize(mxlevel);
		sz.resize(mxlevel);
	}

	std::vector<std::pair<float,Node*>> beamsearch(document &v, int level) {
		auto cmp = [&](const std::pair<float, Node*>& a, const std::pair<float, Node*>& b) {
			return a.first < b.first;
		};
		auto cmp1 = [&](const std::pair<float, Node*>& a, const std::pair<float, Node*>& b) {
			return a.first > b.first;
			};
		Node* ans = gr[level][0];
		float metric = v.similarity_doc(ans->doc);
		std::set<std::pair<float, Node*>, decltype(cmp1)> cand(cmp1);
		std::set<Node*> past;
		std::set<std::pair<float, Node*>, decltype(cmp)> beam(cmp);

        beam.insert({ metric,ans });
		cand.insert({ metric,ans });

		while (!cand.empty()) {
			auto [w,u] = *cand.begin();
			cand.erase(cand.begin());
			if (past.contains(u)) {
				continue;
			}
			else {
				past.insert(u);
			}
			
			for (Node*& nei : u->neighbour) {
				float dist = (nei->doc.similarity_doc(v));
				if (nei == u) {
					continue;
				}
				if (beam.size() < Bmcoef) {
					beam.insert({ dist,nei });
					cand.insert({dist,nei});
				}
				else {
					auto [weight, uold] = *beam.begin();

					if (weight < dist) {
						past.insert(uold);
						beam.erase(beam.begin());
						beam.insert({ dist,nei });
						cand.insert({ dist,nei});
					}
				}
			}
			
		}
		std::vector<std::pair<float, Node*>> ansb;
		ansb.reserve(beam.size());
		for (auto i : beam) {
			ansb.push_back(i);
		}
		reverse(all(ansb));
		return ansb;
	}
	std::vector<float> get_k_greedy(document &v, int k) {
		auto cmp = [&](const std::pair<float, Node*>& a, const std::pair<float, Node*>& b) {
			return a.first > b.first;
			};
		
		std::vector<std::pair<float, Node*>> best;
		for (int i = mxlevel - 1; i > 0; i--) {
			if (gr[i].empty()) {
				continue;
			}
			Node* u = gr[i][0];
			float ans = v.similarity_doc(u->doc);
			while (true) {
				float ne = -1;
				Node* cand = nullptr;
				for (Node*& nei : u->neighbour) {
					float dist = (nei->doc.similarity_doc(v));
					if (dist>ans) {
						cand = nei;
						ans = dist;
					}
				}
				if (!cand) {
					break;
				}
				else {
					u = cand;
				}
			}
			best.push_back({ans,u});
		}
		
		std::vector<std::pair<float,Node*>> best0 = beamsearch(v, 0);
		std::vector<std::pair<float, Node*>> final(best0.size() + best.size());
		sort(all(best), cmp);
		
		merge(all(best0), all(best), final.begin(), cmp);
		if (final.size() > k) {
			final.resize(k);
		}
		std::vector<float> res;
		for (auto [u, i] : final) {
			res.push_back(u);
		}
		return res;
	}
	std::vector<float> get_k_beam(document& v, int k) {
		auto cmp = [&](const std::pair<float, Node*>& a, const std::pair<float, Node*>& b) {
			return a.first < b.first;
			};
		auto cmp1 = [&](const std::pair<float, Node*>& a, const std::pair<float, Node*>& b) {
			return a.first > b.first;
			};
		std::set<std::pair<float, Node*>, decltype(cmp)> beam(cmp);
		for (int i = mxlevel - 1; i > 0; i--) {
			if (gr[i].empty()) {
				continue;
			}
			Node* ans = gr[i][0];
			float metric = v.similarity_doc(ans->doc);
			std::set<std::pair<float, Node*>, decltype(cmp1)> cand(cmp1);
			std::set<Node*> past;
			cand.insert({ metric,ans });
			while (!cand.empty()) {
				auto [w, u] = *cand.begin();
				cand.erase(cand.begin());
				if (past.contains(u)) {
					continue;
				}
				else {
					past.insert(u);
				}
				for (Node*& nei : u->neighbour) {
					float dist = (nei->doc.similarity_doc(v));
					if (nei == u) {
						continue;
					}
					if (beam.size() < k) {
						beam.insert({ dist,nei });
						cand.insert({ dist,nei });
					}
					else {
						auto [weight, uold] = *beam.begin();
						if (weight < dist) {
							past.insert(uold);
							beam.erase(beam.begin());
							beam.insert({ dist,nei });
							cand.insert({ dist,nei });
						}
					}
				}

			}
			
		}
		std::vector<float> ansb;
		ansb.reserve(beam.size());
		for (auto i : beam) {

			ansb.push_back(i.first);
		}
		reverse(all(ansb));
		return ansb;

	}
	void Diversity_heuristic_balance(Node* v) {
		auto cmp = [&](const std::pair<float, Node*>& a, const std::pair<float, Node*>& b) {
			return a.first > b.first;
			};

		std::vector<std::pair<float, Node*>> best;
		for (auto& i : v->neighbour) {
			best.push_back({ v->doc.similarity_doc(i->doc),i });
		}
		v->neighbour.clear();
		sort(all(best),cmp );
		if (best.size() > M) {
			best.resize(M);
		}
		for (auto [w, i] : best) {
			v->neighbour.push_back(i);
		}
	}
	void insert(document &a) {
		int level = 1;
		while (true) {
			if (rnd() % 100000 < 60000) {
				level++;
			}
			else {
				break;
			}
		}
		level = std::min(level, mxlevel);
		for (int i = 0; i < level; i++) {
			Node* v = new Node(a);
			sz[i]++;
			if (gr[i].empty()) {
				gr[i].push_back(v);
				int k = 0;
			}
			else {
				std::vector<std::pair<float, Node*>> ne_neighbours = beamsearch(a,i);
				if (ne_neighbours.size() > M) {
					ne_neighbours.resize(M);
				}
				for (auto &[w,j] : ne_neighbours) {
					v->neighbour.push_back(j);
					j->neighbour.push_back(v);
					
				}
				for (auto &[w, j] : ne_neighbours) {
					Diversity_heuristic_balance(j);

				}
			}
		}
	

	}

};

std::vector<float> similar_sorted(document &a, std::vector<document>& b,int k) {
	std::vector<float> ans;
	for (document& i : b) {
		ans.push_back(a.similarity_doc(i));
	}
	sort(ans.begin(), ans.end());
	reverse(all(ans));
	ans.resize(k);
	return ans;
}
void check_values_embedding_func(document& a, document& b) {
	std::cout << a.embed_doc.similarity(b.embed_doc) << " " << a.embed_doc.similarity_opt(b.embed_doc) << '\n';
}
void bench_mark_embedding_functions() {
	int col = 200000;
	std::pair<int, int> ans1{ 0,0 };
	auto start = std::chrono::steady_clock::now();
	float ans = 0;
	int time1 = 0;
	for (int i = 0; i < col; i++) {
		document a;
		document b;
		auto start = std::chrono::steady_clock::now();
		a.embed_doc.add(b.embed_doc);
		auto end = std::chrono::steady_clock::now();
		auto duration = std::chrono::duration_cast<std::chrono::microseconds>(end - start);
		time1 += duration.count();
		for (auto& i : a.embed_doc.emb) {
			ans += i;
		}

	}
	int time2 = 0;
	
	for (int i = 0; i < col; i++) {
		document a;
		document b;
		auto start = std::chrono::steady_clock::now();
		a.embed_doc.add_opt(b.embed_doc);
		auto end = std::chrono::steady_clock::now();
		auto duration = std::chrono::duration_cast<std::chrono::microseconds>(end - start);
		time2 += duration.count();
		for (auto& i : a.embed_doc.emb) {
			ans += i;
		}
		
	}

	ans1.first = time1;
	ans1.second = time2;
	std::cout << ans1.first << " " << ans1.second << '\n';
	std::cout << "OPTIMIZATION " << ans1.first / (ans1.second + 1) << '\n';
}
void test_hnsw_eps(int cnt_test, int len) {
	std::vector<document> t(len);
	Hnsw search(32, 64, 15);
	int j = 0;
	for (auto& i : t) {
		search.insert(i);
		std::cout << j++<< '\n';
	}
	
	for (int i = 0; i < cnt_test; i++) {
		document c;
		
		std::vector<float> v2 = search.get_k_beam(c, 20);
		std::vector<float> v1 = similar_sorted(c,t, 20);
		for (auto i : v2) {
			std::cout << i << " ";
		}
		std::cout << '\n';
		for (auto i : v1) {
			std::cout << i << " ";
		}
		std::cout << '\n' << '\n';
	}
	
}
void test_hnsw_speed(int cnt_test,int len) {
	std::vector<document> t(len);
	Hnsw search(16, 32, 15);
	auto start = std::chrono::steady_clock::now();
	for (auto& i : t) {
		search.insert(i);

	}
	auto end = std::chrono::steady_clock::now();
	auto duration_build = std::chrono::duration_cast<std::chrono::microseconds>(end - start);

	int d_stupid = 0;
	int d_hnsw = 0;
	float ans = 0;
	
	for (int i = 0; i < cnt_test; i++) {
		document c;
		auto start1 = std::chrono::steady_clock::now();
		std::vector<float> b =similar_sorted(c, t, 10);
		auto end1 = std::chrono::steady_clock::now();
		auto duration1 = std::chrono::duration_cast<std::chrono::microseconds>(end1 - start1);
		

		auto start2 = std::chrono::steady_clock::now();
		std::vector<float> a = search.get_k_beam(c, 10);
		auto end2 = std::chrono::steady_clock::now();
		auto duration2 = std::chrono::duration_cast<std::chrono::microseconds>(end2 - start2);

		ans += a[0];
		ans += b[0];
		d_hnsw += duration2.count();
		d_stupid += duration1.count();
	}
	std::cout << ans << '\n';
	std::cout << "Hnsw " << (float)d_hnsw/cnt_test<< "  Stupid " << (float)d_stupid/cnt_test<< '\n';
	std::cout << "Optimize " <<  (d_stupid)/(d_hnsw+1);
}
int main()
{
	test_hnsw_eps(100, 10000);
	test_hnsw_speed(100,10000);
	
	return 0;
}
