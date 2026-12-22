// Оценка полнотекстового поиска из FullTextSearch на размеченной выборке.
//
// Программа строит индекс по корпусу документов, для каждого вопроса из valid.jsonl выполняет поиск
// и сверяет первые 10 результатов с правильными ответами (positive_ids) по идентификатору документа:
//   Hit@1, Hit@5, Hit@10  - доля запросов, где правильный документ есть среди первых 1, 5 или 10;
//   MRR@10                - среднее 1/ранг первого правильного документа (0, если его нет в первых 10);
//   Recall@10             - средняя доля правильных документов, попавших в первые 10.
//
// Сборка и запуск (из корня репозитория):
//   g++ -std=c++17 -O2 -o metrics/metrics_app metrics/main.cpp FullTextSearch/fts.cpp
//   ./metrics/metrics_app metrics/documents.jsonl        # valid.jsonl и словарь лемм берутся по умолчанию
//   ./metrics/metrics_app metrics/documents.jsonl metrics/valid.jsonl --limit 100 --dump results.tsv
//
// Нужны два входных файла:
//   documents.jsonl (корпус) - тексты документов, среди которых идёт поиск; одна строка на документ:
//                  {"id": "39:1", "text": "текст документа"} (поле _id тоже принимается; остальные поля,
//                  например title, не используются);
//   valid.jsonl   - вопросы с правильными ответами (question, positive_ids); по умолчанию metrics/valid.jsonl.

#include "../FullTextSearch/fts.h"

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstdlib>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

namespace {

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
void appendUtf8(std::string& out, std::uint32_t codePoint) {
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

// ---------- Загрузка данных ----------

// Номер документа в корпусе совпадает с его номером в docs, по которому его возвращает поиск
struct Corpus {
    std::vector<std::string> ids;                          // ids[i] - идентификатор документа с номером i
    std::vector<std::string> texts;                        // texts[i] - его текст
    std::unordered_map<std::string, std::size_t> indexOf;  // идентификатор -> номер документа
};

Corpus loadCorpus(const std::string& path) {
    Corpus corpus;
    std::size_t duplicates = 0;
    readJsonl(path, [&](const json::Value& doc) {
        if (doc.find("question") != nullptr || doc.find("positive_ids") != nullptr) {
            throw std::runtime_error(
                "это файл с вопросами (valid.jsonl), он и так используется по умолчанию; первым аргументом нужен "
                "корпус - файл с текстами документов");
        }
        const json::Value* id = doc.find("_id");
        if (id == nullptr) {
            id = doc.find("id");
        }
        const json::Value* text = doc.find("text");
        if (id == nullptr || !id->is(json::Value::Type::String) || text == nullptr ||
            !text->is(json::Value::Type::String)) {
            throw std::runtime_error("ожидался документ со строковыми полями _id и text");
        }
        if (corpus.indexOf.count(id->string) > 0) {
            ++duplicates;
            return;
        }
        corpus.indexOf[id->string] = corpus.ids.size();
        corpus.ids.push_back(id->string);
        corpus.texts.push_back(text->string);
    });
    if (corpus.ids.empty()) {
        throw std::runtime_error("в файле " + path + " нет документов");
    }
    if (duplicates > 0) {
        std::cerr << "Предупреждение: пропущено документов с повторяющимся _id: " << duplicates << std::endl;
    }
    return corpus;
}

struct Query {
    std::string id;
    std::string question;
    std::vector<std::string> positiveIds;
};

std::vector<Query> loadQueries(const std::string& path) {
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

// Загружает словарь лемм (две колонки: базовая форма и словоформа) в lemmas для fts.cpp.
// load() из fts.cpp делает то же самое, но ищет файл только в текущем каталоге.
void loadLemmas(const std::string& path) {
    std::ifstream in(path);
    if (!in) {
        throw std::runtime_error("не удалось открыть словарь лемм " + path);
    }
    std::string base, form;
    while (in >> base >> form) {
        if (base.compare(0, 3, "\xEF\xBB\xBF") == 0) {  // метка BOM в начале файла прилипает к первой базовой форме
            base.erase(0, 3);
        }
        lemmas[form] = base;
    }
    if (lemmas.empty()) {
        throw std::runtime_error("словарь лемм пуст: " + path);
    }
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

// Учитывает результаты одного запроса; top - первые kTop идентификаторов без повторов
void update(Metrics& metrics, const std::vector<std::string>& top, const std::unordered_set<std::string>& positives) {
    std::size_t firstRank = 0;  // ранг (с единицы) первого правильного документа
    std::size_t found = 0;      // сколько правильных документов в топе
    for (std::size_t i = 0; i < top.size(); ++i) {
        if (positives.count(top[i]) > 0) {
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

void printMetrics(const Metrics& metrics) {
    const double count = static_cast<double>(metrics.queries);
    std::cout << "Запросов: " << metrics.queries << "\n\n" << std::fixed << std::setprecision(4)
              << "Hit@1:     " << metrics.hit1 / count << '\n'
              << "Hit@5:     " << metrics.hit5 / count << '\n'
              << "Hit@10:    " << metrics.hit10 / count << '\n'
              << "MRR@10:    " << metrics.reciprocalRankSum / count << '\n'
              << "Recall@10: " << metrics.recallSum / count << std::endl;
}

// ---------- Параметры запуска ----------

struct Options {
    std::string corpusPath;                                           // корпус
    std::string validPath = "metrics/valid.jsonl";                    // вопросы с правильными ответами
    std::string lemmasPath = "FullTextSearch/lemmatization-en.txt";   // словарь лемм
    std::string dumpPath;                                             // если задан - файл с топ-10 каждого запроса
    std::size_t limit = 0;                                            // 0 - все запросы
};

void printUsage(const char* program) {
    std::cerr << "Использование:\n"
                 "  "
              << program
              << " <corpus.jsonl> [valid.jsonl] [--lemmas файл] [--limit N] [--dump файл]\n"
                 "\n"
                 "Оценивает поиск из FullTextSearch по вопросам из valid.jsonl:\n"
                 "Hit@1, Hit@5, Hit@10, MRR@10, Recall@10.\n"
                 "\n"
                 "corpus.jsonl - документ на строку: {\"_id\": \"2382869:3\", \"text\": \"текст документа\"}\n"
                 "  --lemmas файл  словарь лемм (по умолчанию FullTextSearch/lemmatization-en.txt)\n"
                 "  --limit N      оценить только первые N запросов\n"
                 "  --dump файл    записать топ-10 по каждому запросу (TSV: id, правильные id, топ-10, вопрос)\n"
              << std::endl;
}

std::size_t parseCount(const std::string& text) {
    if (!text.empty() && std::all_of(text.begin(), text.end(), [](char c) { return c >= '0' && c <= '9'; })) {
        try {
            return std::stoull(text);
        } catch (const std::exception&) {
            // Слишком большое число - сообщение формируется ниже
        }
    }
    throw std::runtime_error("ожидалось неотрицательное целое число, получено \"" + text + "\"");
}

Options parseOptions(int argc, char** argv) {
    Options options;
    std::vector<std::string> positional;
    for (int i = 1; i < argc; ++i) {
        const std::string arg = argv[i];
        // Значение опции - следующий аргумент
        const auto value = [&]() -> std::string {
            if (i + 1 >= argc) {
                throw std::runtime_error("после " + arg + " не указано значение");
            }
            return argv[++i];
        };
        if (arg == "--lemmas") {
            options.lemmasPath = value();
        } else if (arg == "--limit") {
            options.limit = parseCount(value());
        } else if (arg == "--dump") {
            options.dumpPath = value();
        } else if (!arg.empty() && arg[0] == '-') {
            throw std::runtime_error("неизвестная опция " + arg);
        } else {
            positional.push_back(arg);
        }
    }
    if (positional.size() > 2) {
        throw std::runtime_error("лишний аргумент " + positional[2]);
    }
    if (positional.empty()) {
        throw std::runtime_error("не указан corpus.jsonl");
    }
    options.corpusPath = positional[0];
    if (positional.size() == 2) {
        options.validPath = positional[1];
    }
    return options;
}

std::string join(const std::vector<std::string>& parts) {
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

double secondsSince(Clock::time_point start) {
    return std::chrono::duration<double>(Clock::now() - start).count();
}

}  // namespace

int main(int argc, char** argv) {
    for (int i = 1; i < argc; ++i) {
        if (std::string(argv[i]) == "-h" || std::string(argv[i]) == "--help") {
            printUsage(argv[0]);
            return 0;
        }
    }

    std::cerr << std::fixed << std::setprecision(1);
    try {
        const Options options = parseOptions(argc, argv);

        std::cerr << "Загрузка корпуса " << options.corpusPath << "..." << std::endl;
        Clock::time_point start = Clock::now();
        Corpus corpus = loadCorpus(options.corpusPath);
        std::cerr << "Документов: " << corpus.ids.size() << " (" << secondsSince(start) << " с)" << std::endl;

        // FTS строит индекс и ищет по глобальным n и docs, поэтому отдаём корпус ему
        n = static_cast<int>(corpus.texts.size());
        docs = std::move(corpus.texts);
        loadLemmas(options.lemmasPath);

        start = Clock::now();
        // Индекс намеренно не освобождается: удаление миллионов мелких векторов занимает десятки секунд,
        // а при выходе из программы эту память всё равно вернёт операционная система
        FTS& fts = *new FTS();
        fts.build();
        std::cerr << "Индекс построен за " << secondsSince(start) << " с" << std::endl;

        std::vector<Query> queries = loadQueries(options.validPath);
        if (options.limit > 0 && options.limit < queries.size()) {
            queries.resize(options.limit);
        }

        std::ofstream dump;
        if (!options.dumpPath.empty()) {
            dump.open(options.dumpPath);
            if (!dump) {
                throw std::runtime_error("не удалось создать файл " + options.dumpPath);
            }
        }

        Metrics metrics;
        std::size_t skipped = 0;  // запросы без правильных ответов
        std::size_t unknown = 0;  // правильные документы, которых нет в корпусе
        start = Clock::now();
        for (const Query& query : queries) {
            const std::unordered_set<std::string> positives(query.positiveIds.begin(), query.positiveIds.end());
            if (positives.empty()) {
                ++skipped;
                continue;
            }
            for (const std::string& id : positives) {
                if (corpus.indexOf.count(id) == 0) {
                    ++unknown;
                }
            }

            std::string text = query.question;  // search принимает неконстантную ссылку
            const std::vector<int> ranking = fts.search(text, 10);
            std::vector<std::string> top;
            for (std::size_t i = 0; i < std::min(kTop, ranking.size()); ++i) {
                top.push_back(corpus.ids[ranking[i]]);
            }
            update(metrics, top, positives);
            if (dump.is_open()) {
                dump << query.id << '\t' << join(query.positiveIds) << '\t' << join(top) << '\t' << query.question
                     << '\n';
            }
        }
        if (unknown > 0) {
            std::cerr << "Предупреждение: правильных документов, которых нет в корпусе: " << unknown << std::endl;
        }
        if (skipped > 0) {
            std::cerr << "Предупреждение: пропущено запросов без positive_ids: " << skipped << std::endl;
        }
        std::cerr << "Поиск выполнен за " << secondsSince(start) << " с" << std::endl;

        if (metrics.queries == 0) {
            throw std::runtime_error("нет запросов для оценки");
        }
        printMetrics(metrics);
    } catch (const std::exception& e) {
        std::cerr << "Ошибка: " << e.what() << std::endl;
        return 1;
    }
    return 0;
}
