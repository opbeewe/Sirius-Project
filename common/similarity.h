#pragma once

// Скалярное произведение двумя способами: обычным циклом и на AVX-инструкциях.
// Это similarity() и similarity_opt() из vector_search/vsearch.cpp в общем виде,
// ими пользуются и hnsw/, и brute_force/.
//
// AVX разрешается только внутри помеченных функций, поэтому флаг -mavx не нужен,
// а на процессоре без AVX Multiply::Simd считает так же, как Multiply::Scalar.

#include <cmath>
#include <cstddef>

// SIMD-вариант можно выключить целиком, собрав проект с -DSIMILARITY_NO_AVX.
#if defined(SIMILARITY_NO_AVX)
#  define SIMILARITY_HAS_AVX 0
#elif defined(__x86_64__) || defined(__i386__) || defined(_M_X64) || defined(_M_IX86)
#  define SIMILARITY_HAS_AVX 1
#  include <immintrin.h>
#else
#  define SIMILARITY_HAS_AVX 0
#endif

// Так функция в GCC и Clang получает право использовать AVX-инструкции; MSVC разрешает их всегда.
#if SIMILARITY_HAS_AVX && !defined(_MSC_VER)
#  define SIMILARITY_AVX_FUNCTION [[gnu::target("avx")]]
#else
#  define SIMILARITY_AVX_FUNCTION
#endif

namespace common {

// Чем вычисляется умножение в скалярном произведении.
enum class Multiply {
    Scalar,  // обычный цикл: одно умножение за шаг
    Simd     // AVX: восемь умножений за одну инструкцию
};

// Есть ли на процессоре AVX. Если его нет, Multiply::Simd работает как Multiply::Scalar.
inline bool simd_supported();

// Скалярное произведение векторов длины dim.
inline float dot(const float* a, const float* b, std::size_t dim, Multiply mode);

// Обратная длина вектора, 1 / |a|. Для нулевого вектора — 0.
inline float inverse_norm(const float* a, std::size_t dim, Multiply mode);

// ---------------- реализация ----------------

namespace detail {

#if SIMILARITY_HAS_AVX

// Сумма восьми чисел в регистре.
SIMILARITY_AVX_FUNCTION inline float horizontal_sum_avx(__m256 value) {
    const __m128 low = _mm256_castps256_ps128(value);
    const __m128 high = _mm256_extractf128_ps(value, 1);
    __m128 sums = _mm_add_ps(low, high);                                 // 0+4, 1+5, 2+6, 3+7
    __m128 pairs = _mm_shuffle_ps(sums, sums, _MM_SHUFFLE(1, 0, 3, 2));  // 1+5, 0+4, 3+7, 2+6
    sums = _mm_add_ps(sums, pairs);                                      // 0+1+4+5, -, 2+3+6+7, -
    pairs = _mm_shuffle_ps(sums, sums, _MM_SHUFFLE(2, 3, 0, 1));         // 2+3+6+7, -, 0+1+4+5, -
    sums = _mm_add_ps(sums, pairs);
    return _mm_cvtss_f32(sums);
}

SIMILARITY_AVX_FUNCTION inline float dot_avx(const float* a, const float* b, std::size_t dim) {
    __m256 sum0 = _mm256_setzero_ps();
    __m256 sum1 = _mm256_setzero_ps();
    __m256 sum2 = _mm256_setzero_ps();
    __m256 sum3 = _mm256_setzero_ps();
    std::size_t i = 0;
    // Четыре независимых аккумулятора: сложение не ждёт результата предыдущего.
    for (; i + 32 <= dim; i += 32) {
        sum0 = _mm256_add_ps(sum0, _mm256_mul_ps(_mm256_loadu_ps(a + i), _mm256_loadu_ps(b + i)));
        sum1 = _mm256_add_ps(sum1, _mm256_mul_ps(_mm256_loadu_ps(a + i + 8), _mm256_loadu_ps(b + i + 8)));
        sum2 = _mm256_add_ps(sum2, _mm256_mul_ps(_mm256_loadu_ps(a + i + 16), _mm256_loadu_ps(b + i + 16)));
        sum3 = _mm256_add_ps(sum3, _mm256_mul_ps(_mm256_loadu_ps(a + i + 24), _mm256_loadu_ps(b + i + 24)));
    }
    for (; i + 8 <= dim; i += 8) {
        sum0 = _mm256_add_ps(sum0, _mm256_mul_ps(_mm256_loadu_ps(a + i), _mm256_loadu_ps(b + i)));
    }
    const __m256 sums = _mm256_add_ps(_mm256_add_ps(sum0, sum1), _mm256_add_ps(sum2, sum3));
    float sum = horizontal_sum_avx(sums);
    for (; i < dim; ++i) sum += a[i] * b[i];  // хвост, не поместившийся в регистры
    return sum;
}

#endif  // SIMILARITY_HAS_AVX

inline float dot_scalar(const float* a, const float* b, std::size_t dim) {
    float sum = 0.0f;
    for (std::size_t i = 0; i < dim; ++i) sum += a[i] * b[i];
    return sum;
}

}  // namespace detail

inline bool simd_supported() {
#if SIMILARITY_HAS_AVX
#  if defined(_MSC_VER)
    static const bool value = [] {
        int registers[4];
        __cpuid(registers, 1);
        const bool avx = (registers[2] & (1 << 28)) != 0;      // процессор умеет AVX
        const bool osxsave = (registers[2] & (1 << 27)) != 0;  // ОС сохраняет регистры при переключении задач
        return avx && osxsave && (_xgetbv(0) & 0x06) == 0x06;
    }();
#  else
    static const bool value = __builtin_cpu_supports("avx") != 0;
#  endif
    return value;
#else
    return false;
#endif
}

inline float dot(const float* a, const float* b, std::size_t dim, Multiply mode) {
#if SIMILARITY_HAS_AVX
    if (mode == Multiply::Simd && simd_supported()) return detail::dot_avx(a, b, dim);
#else
    (void)mode;  // SIMD недоступен — остаётся только обычный цикл
#endif
    return detail::dot_scalar(a, b, dim);
}

inline float inverse_norm(const float* a, std::size_t dim, Multiply mode) {
    const float norm = std::sqrt(dot(a, a, dim, mode));
    return norm > 0.0f ? 1.0f / norm : 0.0f;
}

}  // namespace common

#undef SIMILARITY_AVX_FUNCTION
#undef SIMILARITY_HAS_AVX
