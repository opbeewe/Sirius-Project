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

struct Corpus {
    std::vector<std::string> ids;
    std::vector<std::string> titles;
    std::vector<std::string> sections;
    std::vector<std::string> texts;
    std::unordered_map<std::string, std::size_t> indexOf;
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
        const json::Value* title = doc.find("title");
        const json::Value* section = doc.find("section");

        corpus.indexOf[id->string] = corpus.ids.size();
        corpus.ids.push_back(id->string);
        corpus.titles.push_back((title != nullptr && title->is(json::Value::Type::String)) ? title->string : "");
        corpus.sections.push_back((section != nullptr && section->is(json::Value::Type::String)) ? section->string : "");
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

void loadLemmas(const std::string& path) {
    std::ifstream in(path);
    if (!in) {
        throw std::runtime_error("не удалось открыть словарь лемм " + path);
    }
    std::string base, form;
    while (in >> base >> form) {
        if (base.compare(0, 3, "\xEF\xBB\xBF") == 0) {
            base.erase(0, 3);
        }
        lemmas[form] = base;
    }
    if (lemmas.empty()) {
        throw std::runtime_error("словарь лемм пуст: " + path);
    }
}

struct Options {
    std::string corpusPath;
    std::string validPath = "metrics/valid.jsonl";
    std::string lemmasPath = "FullTextSearch/lemmatization-en.txt";
    std::string dumpPath;
    std::size_t limit = 0;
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
        }
    }
    throw std::runtime_error("ожидалось неотрицательное целое число, получено \"" + text + "\"");
}

Options parseOptions(int argc, char** argv) {
    Options options;
    std::vector<std::string> positional;
    for (int i = 1; i < argc; ++i) {
        const std::string arg = argv[i];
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
    const ConsoleUtf8 console;

    for (int i = 1; i < argc; ++i) {
        if (std::string(argv[i]) == "-h" || std::string(argv[i]) == "--help") {
            printUsage(argv[0]);
            return 0;
        }
    }

    std::cerr << std::fixed << std::setprecision(1);
    try {
        const Options options = parseOptions(argc, argv);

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

        n = static_cast<int>(corpus.texts.size());
        titles = std::move(corpus.titles);
        sections = std::move(corpus.sections);
        docs = std::move(corpus.texts);
        loadLemmas(options.lemmasPath);

        start = Clock::now();
        FTS& fts = *new FTS();
        fts.build();
        std::cerr << "Индекс построен за " << secondsSince(start) << " с" << std::endl;

        Metrics metrics;
        std::size_t skipped = 0;
        std::size_t unknown = 0;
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

            std::string text = query.question;
            const vec<pll> ranking = fts.search(text, 50);
            std::vector<std::string> top;
            std::unordered_set<int> seen_docs;
            for (const auto& match : ranking) {
                int doc_id = match.first;
                if (seen_docs.insert(doc_id).second) {
                    top.push_back(corpus.ids[doc_id]);
                    if (top.size() == kTop) {
                        break;
                    }
                }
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
        return 0;
    } catch (const std::exception& error) {
        std::cerr << "Ошибка: " << error.what() << std::endl;
        return 1;
    }
}
