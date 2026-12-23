// Оценка векторного поиска (brute_force/ и hnsw/) на размеченной выборке.
//
// Программа строит индекс по готовым векторам документов, для каждого вопроса из valid.jsonl ищет
// 10 ближайших векторов и сверяет их с правильными ответами (positive_ids) по идентификатору документа:
//   Hit@1, Hit@5, Hit@10  - доля запросов, где правильный документ есть среди первых 1, 5 или 10;
//   MRR@10                - среднее 1/ранг первого правильного документа (0, если его нет в первых 10);
//   Recall@10             - средняя доля правильных документов, попавших в первые 10.
//
// brute_force ищет точным перебором, hnsw - приближённо по графу; при --method all считается ещё и
// доля результатов hnsw, совпадающая с точным поиском.
//
// Сборка и запуск (из корня репозитория; программе нужна библиотека fastText, поэтому - через make):
//   make run                           или make run ARGS="--method hnsw"
//
// Тексты документов не нужны - нужны векторы в формате, который выдаёт tools/convert.cpp:
//   metrics/vectors/ids.txt        идентификатор на строку
//   metrics/vectors/documents.f32  векторы float32 подряд, по dim чисел на каждую строку ids.txt
// Вектор каждого вопроса считается из поля question valid.jsonl через fastText - как среднее векторов слов
// (FastTextWrapper::getSentenceEmbed). Модель fasttext_model.bin ищется в корне репозитория или в fasttext/.

#include "metrics_common.h"

#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <iterator>
#include <limits>
#include <memory>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

#include "../brute_force/brute_force.h"
#include "../common/vector_index.h"
#include "../hnsw/hnsw.h"
// fastText подключается как сторонний каталог (флаг -isystem в Makefile): предупреждения из его заголовков не наши
#include <FastTextWrapper.h>

namespace {

// Query из common/types.h (текст и эмбеддинг запроса) и metrics::Query (вопрос из valid.jsonl) называются
// одинаково, поэтому общий код metrics подключается выборочно, а тип вопроса пишется с уточнением
using Embedding = std::vector<float>;
using metrics::Clock;
using metrics::join;
using metrics::kTop;
using metrics::loadQueries;
using metrics::Metrics;
using metrics::parseCount;
using metrics::printMetrics;
using metrics::secondsSince;
using metrics::update;

// Сколько векторов читается из файла за один раз
constexpr std::size_t kChunk = 4096;

// ---------- Чтение векторов ----------

namespace fs = std::filesystem;

// Набор векторов в формате tools/convert.cpp: ids.txt (идентификатор на строку) и файл *.f32 с векторами
// float32 подряд - по dim чисел на каждую строку ids.txt (dim определяется по размеру файла).
// Векторы в память целиком не загружаются, а читаются из файла по частям: на двух миллионах документов
// это порядка 2,5 ГБ.
class VectorSet {
public:
    explicit VectorSet(const std::string& directory);

    const std::vector<std::string>& ids() const { return ids_; }
    std::size_t dim() const { return dim_; }
    std::size_t size() const { return ids_.size(); }
    const std::string& path() const { return path_; }  // файл с векторами

    // Читает не более count следующих векторов в buffer (dim() * count чисел) и возвращает, сколько прочитано
    std::size_t read(float* buffer, std::size_t count);

private:
    std::vector<std::string> ids_;
    std::size_t dim_ = 0;
    std::string path_;  // файл с векторами - для сообщений об ошибках
    std::ifstream file_;
};

// Файл с векторами в каталоге: documents.f32, а если его нет - единственный файл *.f32
fs::path findVectorsFile(const fs::path& directory) {
    const fs::path preferred = directory / "documents.f32";
    if (fs::exists(preferred)) {
        return preferred;
    }
    std::vector<fs::path> found;
    for (const fs::path& entry : fs::directory_iterator(directory)) {
        if (fs::is_regular_file(entry) && entry.extension() == ".f32") {
            found.push_back(entry);
        }
    }
    if (found.size() != 1) {
        throw std::runtime_error("в каталоге " + directory.string() + " ожидался один файл *.f32, найдено " +
                                 std::to_string(found.size()));
    }
    return found.front();
}

VectorSet::VectorSet(const std::string& directory) {
    static_assert(sizeof(float) == 4, "векторы хранятся как float32");
    if (!fs::is_directory(directory)) {
        throw std::runtime_error("каталог с векторами не найден: " + directory);
    }
    std::ifstream idFile(fs::path(directory) / "ids.txt");
    if (!idFile) {
        throw std::runtime_error("в каталоге " + directory + " нет ids.txt");
    }
    std::string line;
    while (std::getline(idFile, line)) {
        if (!line.empty() && line.back() == '\r') {
            line.pop_back();
        }
        if (!line.empty()) {
            ids_.push_back(line);
        }
    }
    if (ids_.empty()) {
        throw std::runtime_error("ids.txt в каталоге " + directory + " пуст");
    }

    path_ = findVectorsFile(directory).string();
    file_.open(path_, std::ios::binary);
    if (!file_) {
        throw std::runtime_error("не удалось открыть файл " + path_);
    }
    file_.seekg(0, std::ios::end);
    const auto end = file_.tellg();
    if (end < 0) {
        throw std::runtime_error("не удалось определить размер файла " + path_);
    }
    file_.seekg(0, std::ios::beg);
    const auto bytes = static_cast<std::uintmax_t>(end);
    const std::uintmax_t rows = ids_.size() * sizeof(float);
    if (bytes % rows != 0) {
        throw std::runtime_error("размер файла " + path_ + " не кратен числу строк в ids.txt (" +
                                 std::to_string(ids_.size()) + ")");
    }
    dim_ = static_cast<std::size_t>(bytes / rows);
    if (dim_ == 0) {
        throw std::runtime_error("файл векторов пуст: " + path_);
    }
}

std::size_t VectorSet::read(float* buffer, std::size_t count) {
    const std::size_t vectorBytes = dim_ * sizeof(float);
    file_.read(reinterpret_cast<char*>(buffer), static_cast<std::streamsize>(count * vectorBytes));
    const std::size_t bytes = static_cast<std::size_t>(file_.gcount());
    if (file_.bad() || bytes % vectorBytes != 0) {
        throw std::runtime_error("ошибка чтения векторов из " + path_);
    }
    return bytes / vectorBytes;
}

// Читает все векторы набора в память - так имеет смысл делать только для небольших наборов, например вопросов
std::vector<Embedding> readAll(VectorSet& set) {
    std::vector<Embedding> vectors;
    vectors.reserve(set.size());
    std::vector<float> buffer(kChunk * set.dim());
    while (true) {
        const std::size_t count = set.read(buffer.data(), kChunk);
        for (std::size_t i = 0; i < count; ++i) {
            const auto from = static_cast<std::ptrdiff_t>(i * set.dim());
            vectors.emplace_back(buffer.begin() + from, buffer.begin() + from + static_cast<std::ptrdiff_t>(set.dim()));
        }
        if (count < kChunk) {
            break;
        }
    }
    if (vectors.size() != set.size()) {
        throw std::runtime_error("из файла " + set.path() + " прочитано " + std::to_string(vectors.size()) +
                                 " векторов, а в ids.txt " + std::to_string(set.size()) + " строк");
    }
    return vectors;
}

// Векторы вопросов и их идентификаторы
struct QueryVectors {
    std::vector<std::string> ids;
    std::vector<Embedding> vectors;
    std::size_t dim = 0;
};

// Читает векторы вопросов либо из каталога в формате tools/convert.cpp (ids.txt + documents.f32), либо прямо
// из JSON-файла вида {"id": [числа, ...], ...} - из такого файла конвертер и делает ids.txt + documents.f32.
// JSON читается целиком, поэтому годится только для небольшого файла - вопросов, но не документов.
QueryVectors loadQueryVectors(const std::string& path) {
    if (fs::is_directory(path)) {
        VectorSet set(path);
        return {set.ids(), readAll(set), set.dim()};
    }

    std::ifstream in(path, std::ios::binary);
    if (!in) {
        throw std::runtime_error("не удалось открыть файл с векторами вопросов " + path);
    }
    const std::string text((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());
    const metrics::json::Value root = metrics::json::Parser(text).parse();
    if (!root.is(metrics::json::Value::Type::Object) || root.members.empty()) {
        throw std::runtime_error("в файле " + path + " ожидался объект вида {\"id\": [числа, ...], ...}");
    }
    QueryVectors result;
    for (const auto& [id, numbers] : root.members) {
        if (!numbers.is(metrics::json::Value::Type::Array) || numbers.items.empty()) {
            throw std::runtime_error("в файле " + path + " у идентификатора \"" + id +
                                     "\" ожидался непустой массив чисел");
        }
        Embedding vector;
        vector.reserve(numbers.items.size());
        for (const metrics::json::Value& number : numbers.items) {
            if (!number.is(metrics::json::Value::Type::Number)) {
                throw std::runtime_error("в файле " + path + " у идентификатора \"" + id + "\" ожидался массив чисел");
            }
            vector.push_back(static_cast<float>(number.number));
        }
        if (result.dim == 0) {
            result.dim = vector.size();
        } else if (vector.size() != result.dim) {
            throw std::runtime_error("в файле " + path + " у идентификатора \"" + id + "\" вектор длины " +
                                     std::to_string(vector.size()) + ", а у первого " + std::to_string(result.dim));
        }
        result.ids.push_back(id);
        result.vectors.push_back(std::move(vector));
    }
    return result;
}

// Модель fastText: fasttext_model.bin в корне репозитория или в fasttext/
std::string defaultModelPath() {
    for (const char* candidate : {"fasttext_model.bin", "fasttext/fasttext_model.bin"}) {
        if (fs::exists(candidate)) {
            return candidate;
        }
    }
    throw std::runtime_error("не найдена модель fastText: положите fasttext_model.bin в корень репозитория или в fasttext/ "
                             "либо задайте --model");
}

// Считает вектор каждого вопроса через fastText - среднее векторов слов (FastTextWrapper::getSentenceEmbed).
// Модель занимает несколько гигабайт, поэтому загружается и освобождается здесь, до построения индекса.
QueryVectors embedQueries(const std::vector<metrics::Query>& queries, const std::string& modelPath) {
    std::cerr << "Загрузка модели fastText " << modelPath << "..." << std::endl;
    const FastTextWrapper fastText(modelPath);  // причина ошибки загрузки уже выведена конструктором
    if (!fastText.isLoaded()) {
        throw std::runtime_error("не удалось загрузить модель fastText " + modelPath);
    }
    QueryVectors result;
    result.dim = static_cast<std::size_t>(fastText.getDimension());
    std::size_t unknown = 0;  // вопросы, в которых модель не знает ни одного слова
    for (const metrics::Query& query : queries) {
        result.ids.push_back(query.id);
        result.vectors.push_back(fastText.getSentenceEmbed(query.question));
        const Embedding& vector = result.vectors.back();
        if (std::none_of(vector.begin(), vector.end(), [](float x) { return x != 0.0f; })) {
            ++unknown;
        }
    }
    if (unknown > 0) {
        std::cerr << "Предупреждение: в " << unknown << " вопросах модель не знает ни одного слова, их векторы нулевые"
                  << std::endl;
    }
    return result;
}

// Добавляет в индекс все векторы документов из каталога. Нужные идентификаторы (wanted) по пути
// отмечаются в found - так проще узнать, что все правильные документы есть в наборе.
void addDocuments(VectorIndex& index, const std::string& directory, const std::unordered_set<std::string>& wanted,
                  std::unordered_set<std::string>& found, std::vector<embedding>& stored) {
    VectorSet documents(directory);
    std::cerr << "Документов: " << documents.size() << ", размерность " << documents.dim() << std::endl;
    std::vector<float> buffer(kChunk * documents.dim());
    stored.reserve(documents.size());
    std::size_t done = 0;
    while (true) {
        const std::size_t count = documents.read(buffer.data(), kChunk);
        for (std::size_t i = 0; i < count; ++i) {
            const std::string& id = documents.ids()[done + i];
            const auto from = static_cast<std::ptrdiff_t>(i * documents.dim());
            stored.emplace_back(Embedding(buffer.begin() + from,
                                          buffer.begin() + from + static_cast<std::ptrdiff_t>(documents.dim())));
            index.add(id, stored.back(), true);
            if (wanted.count(id) > 0) {
                found.insert(id);
            }
        }
        done += count;
        if (count < kChunk) {
            break;
        }
    }
    if (done != documents.size()) {
        throw std::runtime_error("из файла " + documents.path() + " прочитано " + std::to_string(done) +
                                 " векторов, а в ids.txt " + std::to_string(documents.size()) + " строк");
    }
}

// ---------- Оценка ----------

// Создаёт пустой индекс выбранного метода
std::unique_ptr<VectorIndex> createIndex(const std::string& method, const hnsw::Index::Params& params) {
    if (method == "brute-force") {
        return std::make_unique<brute_force::Index>();
    }
    return std::make_unique<hnsw::Index>(params);
}

// Доля результатов приближённого поиска, совпадающая с точным
double agreement(const std::vector<std::vector<std::string>>& approximate,
                 const std::vector<std::vector<std::string>>& exact) {
    std::size_t same = 0;
    std::size_t total = 0;
    for (std::size_t i = 0; i < approximate.size() && i < exact.size(); ++i) {
        const std::unordered_set<std::string> top(exact[i].begin(), exact[i].end());
        total += top.size();
        const std::unordered_set<std::string> retrieved(approximate[i].begin(), approximate[i].end());
        for (const std::string& id : retrieved) {
            if (top.count(id) > 0) {
                ++same;
            }
        }
    }
    return total > 0 ? static_cast<double>(same) / static_cast<double>(total) : 0.0;
}

// ---------- Параметры запуска ----------

struct Options {
    std::string docsDirectory = "metrics/vectors";           // векторы документов
    std::string queriesPath;  // готовые векторы вопросов вместо fastText; пусто - считать через fastText
    std::string modelPath;    // модель fastText; пусто - fasttext_model.bin в корне репозитория или в fasttext/
    std::string validPath = "metrics/valid.jsonl";           // вопросы с правильными ответами
    std::vector<std::string> methods = {"brute-force", "hnsw"};
    std::size_t limit = 0;  // 0 - все запросы
    hnsw::Index::Params hnsw;
    std::string dumpPath;  // если задан - файл с топ-10 по каждому запросу и методу
};

void printUsage(const char* program) {
    std::cerr << "Использование:\n"
                 "  "
              << program
              << " [--docs каталог] [--model файл] [--valid файл] [--method имя]\n"
                 "    [--queries путь] [--limit N] [--M N] [--ef-construction N] [--ef-search N] [--dump файл]\n"
                 "\n"
                 "Оценивает векторный поиск из brute_force/ и hnsw/ по вопросам из valid.jsonl:\n"
                 "Hit@1, Hit@5, Hit@10, MRR@10, Recall@10.\n"
                 "\n"
                 "  --docs каталог        векторы документов: ids.txt + documents.f32 (результат tools/convert.cpp);\n"
                 "                        по умолчанию metrics/vectors\n"
                 "  --model файл          модель fastText, из неё считаются векторы вопросов (среднее векторов слов);\n"
                 "                        по умолчанию fasttext_model.bin в корне репозитория или в fasttext/\n"
                 "  --valid файл          вопросы с правильными ответами; по умолчанию metrics/valid.jsonl\n"
                 "  --method имя          brute-force, hnsw или all (по умолчанию all)\n"
                 "  --limit N             оценить только первые N запросов\n"
                 "  --M N                 параметр M индекса hnsw (по умолчанию 32)\n"
                 "  --ef-construction N   ширина луча при построении hnsw (по умолчанию 200)\n"
                 "  --ef-search N         ширина луча при поиске hnsw (по умолчанию 200)\n"
                 "  --queries путь        готовые векторы вопросов вместо fastText: JSON-файл вида {\"id\": [числа, ...]}\n"
                 "                        или каталог ids.txt + documents.f32\n"
                 "  --dump файл           записать топ-10 по каждому запросу (TSV: метод, id, правильные id, топ-10, вопрос)\n"
              << std::endl;
}

int parseHnswInt(const std::string& value) {
    const std::size_t number = parseCount(value);
    if (number > static_cast<std::size_t>(std::numeric_limits<int>::max())) {
        throw std::runtime_error("слишком большое число: " + value);
    }
    return static_cast<int>(number);
}

Options parseOptions(int argc, char** argv) {
    Options options;
    for (int i = 1; i < argc; ++i) {
        const std::string arg = argv[i];
        // Значение опции - следующий аргумент
        const auto value = [&]() -> std::string {
            if (i + 1 >= argc) {
                throw std::runtime_error("после " + arg + " не указано значение");
            }
            return argv[++i];
        };
        if (arg == "--docs") {
            options.docsDirectory = value();
        } else if (arg == "--queries") {
            options.queriesPath = value();
        } else if (arg == "--model") {
            options.modelPath = value();
        } else if (arg == "--valid") {
            options.validPath = value();
        } else if (arg == "--method") {
            const std::string method = value();
            if (method != "all" && method != "brute-force" && method != "hnsw") {
                throw std::runtime_error("неизвестный метод \"" + method + "\", ожидалось brute-force, hnsw или all");
            }
            if (method == "all") {
                options.methods = {"brute-force", "hnsw"};
            } else {
                options.methods = {method};
            }
        } else if (arg == "--limit") {
            options.limit = parseCount(value());
        } else if (arg == "--M") {
            options.hnsw.M = parseHnswInt(value());
        } else if (arg == "--ef-construction") {
            options.hnsw.ef_construction = parseHnswInt(value());
        } else if (arg == "--ef-search") {
            options.hnsw.ef_search = parseHnswInt(value());
        } else if (arg == "--dump") {
            options.dumpPath = value();
        } else if (!arg.empty() && arg[0] == '-') {
            throw std::runtime_error("неизвестная опция " + arg);
        } else {
            throw std::runtime_error("лишний аргумент " + arg);
        }
    }
    if (options.modelPath.empty() && options.queriesPath.empty()) {
        options.modelPath = defaultModelPath();
    }
    return options;
}

}  // namespace

int main(int argc, char** argv) {
    const metrics::ConsoleUtf8 console;  // русский текст в консоли Windows

    for (int i = 1; i < argc; ++i) {
        if (std::string(argv[i]) == "-h" || std::string(argv[i]) == "--help") {
            printUsage(argv[0]);
            return 0;
        }
    }

    std::cerr << std::fixed << std::setprecision(1);
    try {
        const Options options = parseOptions(argc, argv);

        std::vector<metrics::Query> queries = loadQueries(options.validPath);
        if (options.limit > 0 && options.limit < queries.size()) {
            queries.resize(options.limit);
        }

        // Векторы вопросов: считаются из поля question через fastText, если не заданы готовые (--queries)
        QueryVectors querySet;
        if (options.queriesPath.empty()) {
            querySet = embedQueries(queries, options.modelPath);
        } else {
            querySet = loadQueryVectors(options.queriesPath);
        }
        std::cerr << "Вопросов: " << queries.size() << ", векторов вопросов: " << querySet.ids.size() << ", размерность "
                  << querySet.dim << std::endl;
        std::unordered_map<std::string, std::size_t> vectorOf;
        for (std::size_t i = 0; i < querySet.ids.size(); ++i) {
            vectorOf[querySet.ids[i]] = i;
        }

        // Для каждого вопроса - его вектор и правильные документы. Вопросы без правильных ответов оценить
        // нельзя, поэтому они не учитываются; отдельно запоминаются вопросы без вектора
        std::vector<std::size_t> queryVector(queries.size());
        std::vector<std::unordered_set<std::string>> positives(queries.size());
        std::vector<std::size_t> evaluated;  // номера вопросов, которые попадут в метрики
        std::unordered_set<std::string> allPositives;
        std::size_t vectorless = 0;
        std::string examples;
        for (std::size_t i = 0; i < queries.size(); ++i) {
            positives[i].insert(queries[i].positiveIds.begin(), queries[i].positiveIds.end());
            if (positives[i].empty()) {
                continue;
            }
            allPositives.insert(positives[i].begin(), positives[i].end());
            evaluated.push_back(i);
            const auto found = vectorOf.find(queries[i].id);
            if (found == vectorOf.end()) {
                ++vectorless;
                if (vectorless <= 3) {
                    examples += " " + queries[i].id;
                }
            } else {
                queryVector[i] = found->second;
            }
        }
        if (evaluated.empty()) {
            throw std::runtime_error("в файле " + options.validPath + " нет вопросов с positive_ids");
        }
        if (vectorless > 0) {
            throw std::runtime_error("нет векторов для " + std::to_string(vectorless) + " вопросов из " +
                                     options.validPath + ", например:" + examples);
        }
        if (evaluated.size() < queries.size()) {
            std::cerr << "Предупреждение: пропущено вопросов без positive_ids: " << queries.size() - evaluated.size()
                      << std::endl;
        }
        // Схожесть считается только у векторов одной размерности - проверяем до долгой загрузки документов
        {
            const VectorSet documents(options.docsDirectory);
            if (documents.dim() != querySet.dim) {
                throw std::runtime_error("размерность векторов документов (" + std::to_string(documents.dim()) +
                                         ") отличается от векторов вопросов (" + std::to_string(querySet.dim) + ")");
            }
        }

        std::ofstream dump;
        if (!options.dumpPath.empty()) {
            dump.open(options.dumpPath);
            if (!dump) {
                throw std::runtime_error("не удалось создать файл " + options.dumpPath);
            }
        }

        std::unordered_set<std::string> present;  // правильные документы, встретившиеся среди векторов
        std::vector<std::vector<std::string>> exactTops;  // результаты brute_force - с ними сравнивается hnsw
        for (const std::string& method : options.methods) {
            std::cerr << "Метод " << method << ": загрузка векторов..." << std::endl;
            Clock::time_point start = Clock::now();
            std::unique_ptr<VectorIndex> index = createIndex(method, options.hnsw);
            std::vector<embedding> stored;
            addDocuments(*index, options.docsDirectory, allPositives, present, stored);
            index->build();
            const double buildSeconds = secondsSince(start);

            Metrics totals;
            std::vector<std::vector<std::string>> tops;
            start = Clock::now();
            for (const std::size_t i : evaluated) {
                std::vector<std::string> top;
                for (const Hit& hit : index->search_vector(embedding(querySet.vectors[queryVector[i]]), kTop, true)) {
                    top.push_back(hit.id);
                }
                update(totals, top, positives[i]);
                tops.push_back(top);
                if (dump.is_open()) {
                    dump << method << '\t' << queries[i].id << '\t' << join(queries[i].positiveIds) << '\t'
                         << join(top) << '\t' << queries[i].question << '\n';
                }
            }
            const double searchSeconds = secondsSince(start);

            std::cout << "Метод: " << (method == "brute-force" ? "brute_force" : method) << '\n'
                      << std::fixed << std::setprecision(1) << "Индекс построен за " << buildSeconds
                      << " с, поиск " << evaluated.size() << " запросов за " << searchSeconds << " с\n";
            printMetrics(totals);
            // Совпадение с точным поиском имеет смысл, только когда оба метода обработали одни и те же вопросы
            if (method == "hnsw" && exactTops.size() == tops.size() && !exactTops.empty()) {
                std::cout << "Совпадение с brute_force@10: " << std::fixed << std::setprecision(4)
                          << agreement(tops, exactTops) << '\n';
            }
            std::cout << '\n';
            if (method == "brute-force") {
                exactTops = tops;
            }
        }

        std::size_t unknown = 0;
        for (const std::string& id : allPositives) {
            if (present.count(id) == 0) {
                ++unknown;
            }
        }
        if (unknown > 0) {
            std::cerr << "Предупреждение: правильных документов, которых нет среди векторов: " << unknown
                      << std::endl;
        }
    } catch (const std::exception& e) {
        std::cerr << "Ошибка: " << e.what() << std::endl;
        return 1;
    }
    return 0;
}
