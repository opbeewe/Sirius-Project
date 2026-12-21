#include "FastTextWrapper.h"

#include <cstddef>
#include <iostream>
#include <sstream>
#include <string>
#include <vector>

namespace {

// Разбивает строку на слова по пробельным символам
std::vector<std::string> splitWords(const std::string& line) {
    std::istringstream stream(line);
    std::vector<std::string> words;
    std::string word;
    while (stream >> word) {
        words.push_back(word);
    }
    return words;
}

// Выводит вектор слова одной строкой: "слово: [v1, v2, ...]"
void printEmbed(const std::string& word, const std::vector<float>& embed) {
    std::cout << word << ": [";
    for (std::size_t i = 0; i < embed.size(); ++i) {
        if (i > 0) {
            std::cout << ", ";
        }
        std::cout << embed[i];
    }
    std::cout << "]" << std::endl;
}

// Для каждого слова получает эмбеддинг через обёртку и выводит его
void printEmbeds(const FastTextWrapper& wrapper, const std::vector<std::string>& words) {
    for (const std::string& word : words) {
        printEmbed(word, wrapper.getEmbed(word));
    }
}

void printUsage(const char* program) {
    std::cerr << "Использование:\n"
              << "  " << program << " [-m модель.bin] слово [слово ...]\n"
              << "  " << program << " [-m модель.bin]    (слова вводятся с клавиатуры)\n"
              << "По умолчанию используется модель fasttext_model.bin" << std::endl;
}

} // namespace

int main(int argc, char** argv) {
    std::string modelPath = "fasttext_model.bin";
    std::vector<std::string> words;

    // -m задаёт путь к модели, остальные аргументы — это слова
    for (int i = 1; i < argc; ++i) {
        std::string arg = argv[i];
        if (arg == "-m") {
            if (i + 1 >= argc) {
                std::cerr << "После -m не указан путь к модели" << std::endl;
                printUsage(argv[0]);
                return 1;
            }
            modelPath = argv[++i];
        } else if (arg == "-h" || arg == "--help") {
            printUsage(argv[0]);
            return 0;
        } else {
            words.push_back(arg);
        }
    }

    std::cerr << "Загрузка модели " << modelPath << "..." << std::endl;
    FastTextWrapper wrapper(modelPath);
    // Причина ошибки уже выведена конструктором обёртки
    if (!wrapper.isLoaded()) {
        return 1;
    }
    std::cerr << "Модель загружена, размерность вектора: " << wrapper.getDimension() << std::endl;

    if (!words.empty()) {
        // Слова переданы аргументами командной строки
        printEmbeds(wrapper, words);
    } else {
        // Слова вводятся со стандартного ввода по строке, Ctrl+D завершает работу
        std::cerr << "Введите слова (по одному в строке, Ctrl+D — выход):" << std::endl;
        std::string line;
        while (std::getline(std::cin, line)) {
            printEmbeds(wrapper, splitWords(line));
        }
    }

    return 0;
}
