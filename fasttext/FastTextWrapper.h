#ifndef FASTTEXT_WRAPPER_H
#define FASTTEXT_WRAPPER_H

#include "src/fasttext.h"
#include <vector>
#include <string>

class FastTextWrapper {
private:
    fasttext::FastText model;
    int dim;
    bool loaded;

public:
    // Конструктор автоматически загружает модель
    FastTextWrapper(const std::string& modelPath = "fasttext_model.bin");

    // Проверка, успешно ли загружена модель
    bool isLoaded() const;

    // Получение вектора слова
    std::vector<float> getEmbed(const std::string& word) const;

    // Размерность векторов
    int getDimension() const;
};

#endif
