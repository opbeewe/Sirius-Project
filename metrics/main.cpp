// Оценка полнотекстового поиска из FullTextSearch на размеченной выборке.
//
// Программа строит индекс по корпусу документов, для каждого вопроса из valid.jsonl выполняет поиск
// и сверяет первые 10 результатов с правильными ответами (positive_ids) по идентификатору документа:
//   Hit@1, Hit@5, Hit@10  - доля запросов, где правильный документ есть среди первых 1, 5 или 10;
//   MRR@10                - среднее 1/ранг первого правильного документа (0, если его нет в первых 10);
//   Recall@10             - средняя доля правильных документов, попавших в первые 10.
//
// Сборка и запуск - через Makefile в корне репозитория (Windows: make или mingw32-make, Linux: make):
//   make                                                     собрать metrics/metrics_app
//   make run                                                 запустить на metrics/documents.jsonl
//   make run ARGS="--limit 100 --dump results.tsv"           первые 100 вопросов и файл с топ-10 каждого
// Вручную: g++ -std=c++17 -O2 -o metrics/metrics_app metrics/main.cpp FullTextSearch/fts.cpp
//   и ./metrics/metrics_app metrics/documents.jsonl [metrics/valid.jsonl] [опции] - словарь лемм и valid.jsonl
//   берутся по умолчанию.
//
// Нужны два входных файла:
//   documents.jsonl (корпус) - тексты документов, среди которых идёт поиск; одна строка на документ:
//                  {"id": "39:1", "text": "текст документа"} (поле _id тоже принимается; остальные поля,
//                  например title, не используются);
//   valid.jsonl   - вопросы с правильными ответами (question, positive_ids); по умолчанию metrics/valid.jsonl.
//
// Разбор JSON, чтение valid.jsonl и расчёт метрик общие для программ оценки и лежат в metrics_common.h.

#include "metrics_common.h"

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

using namespace metrics;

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

}  // namespace

int main(int argc, char** argv) {
    const ConsoleUtf8 console;  // русский текст в консоли Windows

    for (int i = 1; i < argc; ++i) {
        if (std::string(argv[i]) == "-h" || std::string(argv[i]) == "--help") {
            printUsage(argv[0]);
            return 0;
        }
    }

    std::cerr << std::fixed << std::setprecision(1);
    try {
        const Options options = parseOptions(argc, argv);

        // Всё, что может закончиться ошибкой, проверяется до построения индекса - оно занимает минуты
        std::ofstream dump;
        if (!options.dumpPath.empty()) {
            dump.open(options.dumpPath);
            if (!dump) {
                throw std::runtime_error("не удалось создать файл " + options.dumpPath);
            }
        }
        std::vector<Query> queries = loadQueries(options.validPath);
        if (options.limit > 0 && options.limit < queries.size()) {
            queries.resize(options.limit);
        }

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
