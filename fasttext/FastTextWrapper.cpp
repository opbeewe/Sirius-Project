#include "FastTextWrapper.h"
#include <iostream>
#include <sstream>

FastTextWrapper::FastTextWrapper(const std::string& modelPath)
    : dim(0), loaded(false) {
    try {
        model.loadModel(modelPath);
        dim = model.getDimension();
        loaded = true;
    } catch (const std::exception& e) {
        std::cerr << "Ошибка загрузки модели: " << e.what() << std::endl;
    }
}

bool FastTextWrapper::isLoaded() const {
    return loaded;
}

std::vector<float> FastTextWrapper::getEmbed(const std::string& word) const {
    if (!loaded) {
        return {};
    }
    fasttext::Vector vec(dim);
    model.getWordVector(vec, word);

    std::vector<float> result(dim);
    for (int i = 0; i < dim; ++i) {
        result[i] = vec[i];
    }
    return result;
}

std::vector<float> FastTextWrapper::getSentenceEmbed(const std::string& sentence) const {
    if (!loaded) {
        return {};
    }
    // Сумма векторов слов; слова разделяются пробельными символами
    std::vector<float> sum(dim, 0.0f);
    std::istringstream stream(sentence);
    std::string word;
    int count = 0;
    while (stream >> word) {
        const std::vector<float> embed = getEmbed(word);
        for (int i = 0; i < dim; ++i) {
            sum[i] += embed[i];
        }
        ++count;
    }

    // Если слов нет, остаётся нулевой вектор
    if (count > 0) {
        for (int i = 0; i < dim; ++i) {
            sum[i] /= count;
        }
    }
    return sum;
}

int FastTextWrapper::getDimension() const {
    return dim;
}
