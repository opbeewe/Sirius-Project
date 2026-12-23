// Общий код программ оценки в metrics/: разбор JSON, чтение valid.jsonl и сами метрики.
// Каждая программа (main.cpp - полнотекстовый поиск, metrics_vector_search.cpp - векторный)
// подключает заголовок и добавляет своё: загрузку данных и запуск поиска.

#pragma once

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstdlib>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <stdexcept>
#include <string>
#include <unordered_set>
#include <utility>
#include <vector>

#ifdef _WIN32
#ifndef NOMINMAX
#define NOMINMAX
#endif
#define WIN32_LEAN_AND_MEAN
#include <windows.h>  // нужен классу ConsoleUtf8 в конце файла; подключается только вне namespace
#endif

namespace metrics {


// Сколько результатов запроса проверяем
constexpr std::size_t kTop = 10;

// ---------- Минимальный JSON-парсер ----------
// Внешних библиотек в проекте нет, поэтому jsonl разбирается собственным парсером.

namespace json {

struct Value {
    enum class Type { Null, Boolean, Number, String, Array, Object };

    Type type = Type::Null;
    bool boolean = false;
    double number = 0.0;
    std::string string;
    std::vector<Value> items;                            // элементы массива
    std::vector<std::pair<std::string, Value>> members;  // поля объекта в порядке следования

    bool is(Type expected) const { return type == expected; }

    // Значение поля объекта по имени; nullptr, если поля нет
    const Value* find(const std::string& key) const {
        if (type != Type::Object) {
            return nullptr;
        }
        for (const auto& [name, value] : members) {
            if (name == key) {
                return &value;
            }
        }
        return nullptr;
    }
};

// Добавляет кодовый знак Unicode в строку в кодировке UTF-8
inline void appendUtf8(std::string& out, std::uint32_t codePoint) {
    if (codePoint < 0x80) {
        out += static_cast<char>(codePoint);
    } else if (codePoint < 0x800) {
        out += static_cast<char>(0xC0 | (codePoint >> 6));
        out += static_cast<char>(0x80 | (codePoint & 0x3F));
    } else if (codePoint < 0x10000) {
        out += static_cast<char>(0xE0 | (codePoint >> 12));
        out += static_cast<char>(0x80 | ((codePoint >> 6) & 0x3F));
        out += static_cast<char>(0x80 | (codePoint & 0x3F));
    } else {
        out += static_cast<char>(0xF0 | (codePoint >> 18));
        out += static_cast<char>(0x80 | ((codePoint >> 12) & 0x3F));
        out += static_cast<char>(0x80 | ((codePoint >> 6) & 0x3F));
        out += static_cast<char>(0x80 | (codePoint & 0x3F));
    }
}

class Parser {
public:
    explicit Parser(const std::string& text) : text_(text) {}

    // Разбирает ровно одно значение; после него разрешены только пробельные символы
    Value parse() {
        Value value = parseValue();
        skipSpaces();
        if (pos_ != text_.size()) {
            fail("после значения найден лишний текст");
        }
        return value;
    }

private:
    [[noreturn]] void fail(const std::string& message) const {
        throw std::runtime_error(message + " (позиция " + std::to_string(pos_) + ")");
    }

    void skipSpaces() {
        while (pos_ < text_.size() && (text_[pos_] == ' ' || text_[pos_] == '\t' || text_[pos_] == '\n' ||
                                       text_[pos_] == '\r')) {
            ++pos_;
        }
    }

    char peek() const {
        if (pos_ == text_.size()) {
            fail("неожиданный конец строки");
        }
        return text_[pos_];
    }

    // Съедает символ, если следующий символ строки совпал с ожидаемым
    bool consume(char expected) {
        if (pos_ < text_.size() && text_[pos_] == expected) {
            ++pos_;
            return true;
        }
        return false;
    }

    void expect(char expected) {
        if (!consume(expected)) {
            fail(std::string("ожидался символ '") + expected + "'");
        }
    }

    Value parseValue() {
        skipSpaces();
        switch (peek()) {
            case '{':
                return parseObject();
            case '[':
                return parseArray();
            case '"':
                return parseString();
            case 't':
                return parseLiteral(Value::Type::Boolean, "true");
            case 'f':
                return parseLiteral(Value::Type::Boolean, "false");
            case 'n':
                return parseLiteral(Value::Type::Null, "null");
            default:
                return parseNumber();
        }
    }

    Value parseObject() {
        ++pos_;  // '{'
        Value value;
        value.type = Value::Type::Object;
        skipSpaces();
        if (consume('}')) {
            return value;
        }
        while (true) {
            skipSpaces();
            std::string name = parseString().string;
            skipSpaces();
            expect(':');
            value.members.emplace_back(std::move(name), parseValue());
            skipSpaces();
            if (consume('}')) {
                return value;
            }
            expect(',');
        }
    }

    Value parseArray() {
        ++pos_;  // '['
        Value value;
        value.type = Value::Type::Array;
        skipSpaces();
        if (consume(']')) {
            return value;
        }
        while (true) {
            value.items.push_back(parseValue());
            skipSpaces();
            if (consume(']')) {
                return value;
            }
            expect(',');
        }
    }

    Value parseString() {
        expect('"');
        Value value;
        value.type = Value::Type::String;
        while (true) {
            if (pos_ == text_.size()) {
                fail("незакрытая строка");
            }
            const char c = text_[pos_++];
            if (c == '"') {
                return value;
            }
            if (c != '\\') {
                value.string += c;
            } else {
                parseEscape(value.string);
            }
        }
    }

    void parseEscape(std::string& out) {
        if (pos_ == text_.size()) {
            fail("незавершённая escape-последовательность");
        }
        const char escaped = text_[pos_++];
        switch (escaped) {
            case '"':
            case '\\':
            case '/':
                out += escaped;
                return;
            case 'b':
                out += '\b';
                return;
            case 'f':
                out += '\f';
                return;
            case 'n':
                out += '\n';
                return;
            case 'r':
                out += '\r';
                return;
            case 't':
                out += '\t';
                return;
            case 'u':
                appendUtf8(out, parseCodePoint());
                return;
            default:
                fail("неизвестная escape-последовательность");
        }
    }

    // Читает кодовый знак после \u: четыре шестнадцатеричные цифры, для суррогатной пары - ещё четыре
    std::uint32_t parseCodePoint() {
        const std::uint32_t first = parseHex4();
        if (first < 0xD800 || first > 0xDBFF) {
            return first;  // не старший суррогат
        }
        if (text_.compare(pos_, 2, "\\u") != 0) {
            fail("после старшего суррогата нет младшего");
        }
        pos_ += 2;
        const std::uint32_t second = parseHex4();
        if (second < 0xDC00 || second > 0xDFFF) {
            fail("некорректный младший суррогат");
        }
        return 0x10000 + ((first - 0xD800) << 10) + (second - 0xDC00);
    }

    std::uint32_t parseHex4() {
        std::uint32_t value = 0;
        for (int digit = 0; digit < 4; ++digit) {
            const char c = peek();
            if (c >= '0' && c <= '9') {
                value = value * 16 + static_cast<std::uint32_t>(c - '0');
            } else if (c >= 'a' && c <= 'f') {
                value = value * 16 + static_cast<std::uint32_t>(c - 'a' + 10);
            } else if (c >= 'A' && c <= 'F') {
                value = value * 16 + static_cast<std::uint32_t>(c - 'A' + 10);
            } else {
                fail("в \\u ожидались шестнадцатеричные цифры");
            }
            ++pos_;
        }
        return value;
    }

    Value parseNumber() {
        const char first = peek();
        if (first != '-' && (first < '0' || first > '9')) {
            fail("неизвестное значение");
        }
        char* end = nullptr;
        const double number = std::strtod(text_.c_str() + pos_, &end);
        pos_ = static_cast<std::size_t>(end - text_.c_str());
        Value value;
        value.type = Value::Type::Number;
        value.number = number;
        return value;
    }

    Value parseLiteral(Value::Type type, const char* literal) {
        const std::size_t length = type == Value::Type::Null ? 4 : (literal[0] == 't' ? 4 : 5);
        if (text_.compare(pos_, length, literal) != 0) {
            fail("неизвестное значение");
        }
        pos_ += length;
        Value value;
        value.type = type;
        value.boolean = type == Value::Type::Boolean && literal[0] == 't';
        return value;
    }

    const std::string& text_;
    std::size_t pos_ = 0;
};

}  // namespace json

// Читает непустые строки jsonl-файла и передаёт разобранный JSON обработчику.
// Ошибки разбора и обработчика дополняются именем файла и номером строки.
template <typename Handler>
void readJsonl(const std::string& path, Handler handle) {
    std::ifstream in(path);
    if (!in) {
        throw std::runtime_error("не удалось открыть файл " + path);
    }
    std::string line;
    std::size_t number = 0;
    while (std::getline(in, line)) {
        ++number;
        if (line.find_first_not_of(" \t\r\n") == std::string::npos) {
            continue;
        }
        try {
            handle(json::Parser(line).parse());
        } catch (const std::runtime_error& e) {
            throw std::runtime_error(path + ", строка " + std::to_string(number) + ": " + e.what());
        }
    }
}

// ---------- valid.jsonl ----------

struct Query {
    std::string id;
    std::string question;
    std::vector<std::string> positiveIds;
};

inline std::vector<Query> loadQueries(const std::string& path) {
    std::vector<Query> queries;
    readJsonl(path, [&](const json::Value& item) {
        const json::Value* question = item.find("question");
        const json::Value* positives = item.find("positive_ids");
        if (question == nullptr || !question->is(json::Value::Type::String) || positives == nullptr ||
            !positives->is(json::Value::Type::Array)) {
            throw std::runtime_error("ожидался запрос с полем question (строка) и positive_ids (массив)");
        }
        Query query;
        const json::Value* id = item.find("id");
        query.id = id != nullptr && id->is(json::Value::Type::String) ? id->string : std::to_string(queries.size() + 1);
        query.question = question->string;
        for (const json::Value& positive : positives->items) {
            if (!positive.is(json::Value::Type::String)) {
                throw std::runtime_error("positive_ids должен содержать строки");
            }
            query.positiveIds.push_back(positive.string);
        }
        queries.push_back(std::move(query));
    });
    return queries;
}

// ---------- Метрики ----------

struct Metrics {
    std::size_t queries = 0;         // сколько запросов учтено
    std::size_t hit1 = 0;            // в скольких запросах правильный документ оказался первым
    std::size_t hit5 = 0;            // ... в первых пяти
    std::size_t hit10 = 0;           // ... в первых десяти
    double reciprocalRankSum = 0.0;  // сумма 1/ранг первого правильного документа
    double recallSum = 0.0;          // сумма долей найденных правильных документов
};

// Учитывает результаты одного запроса: top - результаты поиска начиная с лучшего, positives - все правильные
// документы запроса. Проверяются только первые kTop результатов; если поиск вернул повторяющиеся
// идентификаторы, каждый правильный документ всё равно считается один раз.
inline void update(Metrics& metrics, const std::vector<std::string>& top, const std::unordered_set<std::string>& positives) {
    std::size_t firstRank = 0;  // ранг (с единицы) первого правильного документа
    std::size_t found = 0;      // сколько правильных документов в топе
    std::unordered_set<std::string> counted;  // правильные документы, уже учтённые в found
    for (std::size_t i = 0; i < top.size() && i < kTop; ++i) {
        if (positives.count(top[i]) > 0 && counted.insert(top[i]).second) {
            if (firstRank == 0) {
                firstRank = i + 1;
            }
            ++found;
        }
    }

    ++metrics.queries;
    if (firstRank > 0) {
        ++metrics.hit10;
        if (firstRank <= 5) {
            ++metrics.hit5;
        }
        if (firstRank == 1) {
            ++metrics.hit1;
        }
        metrics.reciprocalRankSum += 1.0 / static_cast<double>(firstRank);
    }
    metrics.recallSum += static_cast<double>(found) / static_cast<double>(positives.size());
}

inline void printMetrics(const Metrics& metrics) {
    const double count = static_cast<double>(metrics.queries);
    std::cout << "Запросов: " << metrics.queries << "\n\n" << std::fixed << std::setprecision(4)
              << "Hit@1:     " << metrics.hit1 / count << '\n'
              << "Hit@5:     " << metrics.hit5 / count << '\n'
              << "Hit@10:    " << metrics.hit10 / count << '\n'
              << "MRR@10:    " << metrics.reciprocalRankSum / count << '\n'
              << "Recall@10: " << metrics.recallSum / count << std::endl;
}

// ---------- Вспомогательное ----------

inline std::string join(const std::vector<std::string>& parts) {
    std::string result;
    for (std::size_t i = 0; i < parts.size(); ++i) {
        if (i > 0) {
            result += ',';
        }
        result += parts[i];
    }
    return result;
}

using Clock = std::chrono::steady_clock;

inline double secondsSince(Clock::time_point start) {
    return std::chrono::duration<double>(Clock::now() - start).count();
}

inline std::size_t parseCount(const std::string& text) {
    if (!text.empty() && std::all_of(text.begin(), text.end(), [](char c) { return c >= '0' && c <= '9'; })) {
        try {
            return std::stoull(text);
        } catch (const std::exception&) {
            // Слишком большое число - сообщение формируется ниже
        }
    }
    throw std::runtime_error("ожидалось неотрицательное целое число, получено \"" + text + "\"");
}

// ---------- Консоль ----------

// Сообщения программ записаны в UTF-8, а консоль Windows по умолчанию работает в кодировке CP866 или CP1251:
// без переключения русский текст выводился бы кракозябрами. Объект создаётся в начале main() и живёт до
// выхода из программы - при уничтожении консоль получает прежнюю кодировку.
#ifdef _WIN32
class ConsoleUtf8 {
public:
    ConsoleUtf8() : codePage_(GetConsoleOutputCP()) { SetConsoleOutputCP(CP_UTF8); }

    ~ConsoleUtf8() { SetConsoleOutputCP(codePage_); }

private:
    unsigned int codePage_;
};
#else
struct ConsoleUtf8 {};  // терминал Linux и так работает в UTF-8
#endif

}  // namespace metrics
