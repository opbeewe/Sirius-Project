#include "FastTextWrapper.h"

#include <cstddef>
#include <iostream>
#include <sstream>
#include <string>
#include <vector>

#ifdef _WIN32
#ifndef NOMINMAX
#define NOMINMAX
#endif
#define WIN32_LEAN_AND_MEAN
#include <windows.h>
#endif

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

#ifdef _WIN32
// В Windows консоль по умолчанию работает в кодировке CP866 или CP1251, а не в UTF-8: русский текст
// выводился бы кракозябрами, а введённые слова не совпали бы со словарём модели. На время работы
// программы переключает консоль в UTF-8, при выходе возвращает прежние кодировки.
class ConsoleUtf8 {
public:
    ConsoleUtf8()
        : inputCodePage(GetConsoleCP()), outputCodePage(GetConsoleOutputCP()) {
        SetConsoleCP(CP_UTF8);
        SetConsoleOutputCP(CP_UTF8);
    }

    ~ConsoleUtf8() {
        SetConsoleCP(inputCodePage);
        SetConsoleOutputCP(outputCodePage);
    }

private:
    UINT inputCodePage;
    UINT outputCodePage;
};

// Аргументы командной строки приходят в системной (ANSI) кодировке, а модель хранит слова в UTF-8
std::string ansiToUtf8(const std::string& line) {
    const int wideLength = MultiByteToWideChar(CP_ACP, 0, line.c_str(), -1, nullptr, 0);
    std::wstring wide(wideLength, L'\0');
    MultiByteToWideChar(CP_ACP, 0, line.c_str(), -1, &wide[0], wideLength);

    const int utf8Length =
        WideCharToMultiByte(CP_UTF8, 0, wide.c_str(), -1, nullptr, 0, nullptr, nullptr);
    std::string utf8(utf8Length, '\0');
    WideCharToMultiByte(CP_UTF8, 0, wide.c_str(), -1, &utf8[0], utf8Length, nullptr, nullptr);
    return utf8.c_str(); // без завершающего нуля
}
#endif

// Возвращает аргументы командной строки, в любой ОС — в UTF-8
std::vector<std::string> getArgs(int argc, char** argv) {
    std::vector<std::string> args;
    for (int i = 0; i < argc; ++i) {
#ifdef _WIN32
        args.push_back(ansiToUtf8(argv[i]));
#else
        args.push_back(argv[i]);
#endif
    }
    return args;
}

// Описывает клавиши, которыми завершается ввод: в консоли Windows это Ctrl+Z и Enter,
// в терминале Linux и в Git Bash — Ctrl+D
const char* eofKeys() {
#ifdef _WIN32
    DWORD mode;
    if (GetConsoleMode(GetStdHandle(STD_INPUT_HANDLE), &mode)) {
        return "Ctrl+Z, Enter";
    }
#endif
    return "Ctrl+D";
}

void printUsage(const char* program) {
    std::cerr << "Использование:\n"
              << "  " << program << " [-m модель.bin] слово [слово ...]\n"
              << "  " << program << " [-m модель.bin]    (слова вводятся с клавиатуры)\n"
              << "По умолчанию используется модель fasttext_model.bin" << std::endl;
}

} // namespace

int main(int argc, char** argv) {
#ifdef _WIN32
    const ConsoleUtf8 consoleUtf8;
#endif
    const std::vector<std::string> args = getArgs(argc, argv);
    std::string modelPath = "fasttext_model.bin";
    std::vector<std::string> words;

    // -m задаёт путь к модели, остальные аргументы — это слова
    for (std::size_t i = 1; i < args.size(); ++i) {
        const std::string& arg = args[i];
        if (arg == "-m") {
            if (i + 1 >= args.size()) {
                std::cerr << "После -m не указан путь к модели" << std::endl;
                printUsage(args[0].c_str());
                return 1;
            }
            modelPath = args[++i];
        } else if (arg == "-h" || arg == "--help") {
            printUsage(args[0].c_str());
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
        // Слова вводятся со стандартного ввода по строке, конец файла завершает работу
        std::cerr << "Введите слова (по одному в строке, " << eofKeys() << " — выход):" << std::endl;
        std::string line;
        while (std::getline(std::cin, line)) {
            printEmbeds(wrapper, splitWords(line));
        }
    }

    return 0;
}
