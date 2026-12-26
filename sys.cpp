#include"sys.h"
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
using namespace std;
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
embedding::embedding() {
	emb.assign(sz, 0.f);
	len = 0.000001;
}
 embedding::embedding(std::vector<float>& a) {
		emb = a;
		len = 0.00001;
		for (float& i : a) {
			len += i * i;
		}
		len = sqrt(len);
 }
 
 float embedding::similarity_opt(embedding& a) {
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
		return ans / (a.len * len);
 }

	float embedding::similarity(embedding& a) {

		if (a.emb.size() != emb.size()) {
			throw std::runtime_error("embeddings of different lens");
		}
		float ans = 0;
		for (size_t i = 0; i < emb.size(); i++) {
			ans += emb[i] * a.emb[i];
		}
		return ans / (a.len * len);
	}

	void embedding::add_opt(embedding& b) {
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
	void embedding::add(embedding& b) {
		if (b.emb.size() != emb.size()) {
			throw std::runtime_error("embeddings of different lens");
		}
		for (uint32_t i = 0; i < emb.size(); i++) {
			emb[i] += b.emb[i];
		}
	}
document::document(std::vector<float>& a) {
		embed_doc.emb = a;
		ind = (rnd());
	}
document::document() {
		ind = rnd();
		float len = 0.000001;
		for (uint32_t i = 0; i < embed_doc.emb.size(); i++) {
			embed_doc.emb[i] = (float)(rnd() % 1000000) - 500000;
			len += embed_doc.emb[i] * embed_doc.emb[i];
		}
		embed_doc.len = sqrt(len);
	}
	float document::similarity_doc(document& a) {
		return embed_doc.similarity_opt(a.embed_doc);
	}
	float document::similarity_embed(embedding& a) {
		return embed_doc.similarity_opt(a);
	}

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

Hnsw:: Node::Node(document& doc1) {
			doc = doc1;
}
Hnsw::Hnsw(int m, int bmcoef, int mxlevel1) {
		M = m;
		Bmcoef = bmcoef;
		mxlevel = mxlevel1;
		gr.resize(mxlevel);
		sz.resize(mxlevel);
}

std::vector < std::pair<float, Hnsw:: Node* >> Hnsw::beamsearch(document& v, int level) {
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
				if (beam.size() < Bmcoef) {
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
		std::vector<std::pair<float, Node*>> ansb;
		ansb.reserve(beam.size());
		for (auto i : beam) {
			ansb.push_back(i);
		}
		reverse(all(ansb));
		return ansb;
	}
	std::vector<float> Hnsw::get_k_greedy(document& v, int k) {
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
					if (dist > ans) {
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
			best.push_back({ ans,u });
		}

		std::vector<std::pair<float, Node*>> best0 = beamsearch(v, 0);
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
	std::vector<float> Hnsw::get_k_beam(document& v, int k) {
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
	void Hnsw::Diversity_heuristic_balance(Node* v) {
		auto cmp = [&](const std::pair<float, Node*>& a, const std::pair<float, Node*>& b) {
			return a.first > b.first;
			};

		std::vector<std::pair<float, Node*>> best;
		for (auto& i : v->neighbour) {
			best.push_back({ v->doc.similarity_doc(i->doc),i });
		}
		v->neighbour.clear();
		sort(all(best), cmp);
		if (best.size() > M) {
			best.resize(M);
		}
		for (auto [w, i] : best) {
			v->neighbour.push_back(i);
		}
	}
	void Hnsw::insert(document& a) {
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
				std::vector<std::pair<float, Node*>> ne_neighbours = beamsearch(a, i);
				if (ne_neighbours.size() > M) {
					ne_neighbours.resize(M);
				}
				for (auto& [w, j] : ne_neighbours) {
					v->neighbour.push_back(j);
					j->neighbour.push_back(v);

				}
				for (auto& [w, j] : ne_neighbours) {
					Diversity_heuristic_balance(j);

				}
			}
		}


	}

std::vector<float> similar_sorted(document& a, std::vector<document>& b, int k) {
	std::vector<float> ans;
	for (document& i : b) {
		ans.push_back(a.similarity_doc(i));
	}
	sort(ans.begin(), ans.end());
	reverse(all(ans));
	ans.resize(k);
	return ans;
}
