#include"vsearch.h"
#include<math.h>
#include<string>
#include<vector>
#include<algorithm>
#include<immintrin.h>
#include <chrono>
#include<set>
#include <cstdint>
#include<random>
#include<stdexcept>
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

 embedding::embedding(const std::vector<float>& a){
		emb = a;
		len = 0.00001;
		for (float i : a) {
			len += i * i;
		}
		len = sqrt(len);
 }

 float embedding::similarity_opt(const embedding& a) const{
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

	float embedding::similarity_base(const embedding& a) const{

		if (a.emb.size() != emb.size()) {
			throw std::runtime_error("embeddings of different lens");
		}
		float ans = 0;
		for (size_t i = 0; i < emb.size(); i++) {
			ans += emb[i] * a.emb[i];
		}
		return ans / (a.len * len);
	}
    float embedding::similarity(const embedding& b, bool flag) const {
	      if (flag){
		      return similarity_opt(b);
	      }
	      return similarity_base(b);
    }
	void embedding::add_opt(const embedding& b){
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
	void embedding::add(const embedding& b) {
		if (b.emb.size() != emb.size()) {
			throw std::runtime_error("embeddings of different lens");
		}
		for (uint32_t i = 0; i < emb.size(); i++) {
			emb[i] += b.emb[i];
		}
	}
