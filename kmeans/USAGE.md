# KMeans: как пользоваться

Короткая шпаргалка. Полное описание API — в [README.md](README.md).

## 1. Где это лежит и как собрать

```powershell
cd C:\Users\женя\Desktop\deepseek\Sirius-Project-main\KMeans
```

Самый быстрый способ убедиться, что всё работает, — запустить готовый пример:

```powershell
mingw32-make example
```

Без make:

```powershell
g++ -std=c++17 -O3 -mavx example.cpp kmeans.cpp ..\vector_search\vsearch.cpp -o kmeans_example.exe
.\kmeans_example.exe
```

Пример обучит индекс на девяти документах, сохранит модель в
`kmeans_example_model.bin`, покажет состав кластеров и ответит на запрос.

> Флаги обязательны: `-std=c++17 -O3 -mavx`. Без `-mavx` не соберётся
> `vector_search/vsearch.cpp`, без оптимизации (`-O2`/`-O3`) на старом MinGW
> GCC 8.1 он падает в `embedding::similarity_opt`.

## 2. Свои данные: add → build → search

```cpp
#include "kmeans.h"

#include <iostream>
#include <string>
#include <vector>

int main() {
    kmeans::Params params;
    params.clusters = 3;                  // на сколько кластеров делить
    params.probes = 2;                    // сколько кластеров смотреть при поиске
    params.save_path = "my_model.bin";    // build() сохранит модель сюда

    kmeans::Index index(params);

    index.add("doc-1", std::vector<float>{1.0f, 0.0f, 0.0f});
    index.add("doc-2", std::vector<float>{0.9f, 0.1f, 0.0f});
    index.add("doc-3", std::vector<float>{0.0f, 1.0f, 0.0f});
    index.add("doc-4", std::vector<float>{0.0f, 0.0f, 1.0f});
    // Можно передать и embedding из vector_search/vsearch.h:
    // index.add("doc-5", embedding(std::vector<float>{0.1f, 0.0f, 0.9f}));

    index.build();  // обучить и автоматически сохранить my_model.bin

    std::cout << "clusters: " << index.clusters() << '\n';
    for (const Hit& hit : index.search(std::vector<float>{1.0f, 0.0f, 0.0f}, 2)) {
        std::cout << hit.id << "  " << hit.score << '\n';  // score: больше — ближе
    }
}
```

Порядок обязателен: сначала все `add(...)`, затем `build()`, затем `search(...)`.
После `add()` нельзя искать без нового `build()`.

Собрать этот файл (пусть он называется `my_app.cpp`):

```powershell
g++ -std=c++17 -O3 -mavx my_app.cpp kmeans.cpp ..\vector_search\vsearch.cpp -o app.exe
.\app.exe
```

После `build()` в текущей папке появится `my_model.bin` (или файл из
`params.save_path`; пустая строка отключает сохранение).

## 3. Открыть сохранённую модель без обучения

```cpp
kmeans::Index index = kmeans::Index::from_file("my_model.bin");
SearchResult hits = index.search(query, 10);  // индекс уже готов к поиску
```

Либо с проверкой без исключения:

```cpp
kmeans::Index index;
if (!index.load("my_model.bin")) {
    std::cerr << "модель не найдена или повреждена\n";
}
```

`load()` возвращает `false`, если файл не прочитан, и не меняет индекс.
После успешного `load()` его `params().save_path` указывает на этот файл.

## 4. Посмотреть, что получилось после обучения

```cpp
std::cout << "векторов: " << index.size()
          << ", размерность: " << index.dim()
          << ", кластеров: " << index.clusters() << '\n';

for (std::size_t c = 0; c < index.clusters(); ++c) {
    std::cout << "кластер " << c << " (размер " << index.cluster_size(c) << "):";
    for (const std::string& id : index.cluster_ids(c)) std::cout << ' ' << id;
    std::cout << '\n';
}

const embedding& center = index.centroid(0);         // центроид кластера 0
std::uint32_t c = index.cluster_of(0);               // кластер вектора №0
std::vector<std::uint32_t> members = index.cluster_members(0);  // номера векторов
```

В файл модели `build()` сохраняет именно это разбиение: параметры, id,
нормализованные векторы, центроиды, номер кластера каждого вектора и состав
групп. Проверка сохранения/загрузки есть в `test.cpp`.

## 5. Полезные команды

```powershell
mingw32-make              # собрать все exe
mingw32-make run          # юнит-проверки (ALL CHECKS PASSED)
mingw32-make benchmark    # точность и скорость (app.exe)
mingw32-make example      # наглядный пример (kmeans_example.exe)
mingw32-make clean        # удалить собранные exe

g++ -std=c++17 -O3 -mavx test.cpp kmeans.cpp ..\vector_search\vsearch.cpp -o kmeans_test.exe
.\kmeans_test.exe

g++ -std=c++17 -O3 -mavx C.cpp kmeans.cpp ..\vector_search\vsearch.cpp -o app.exe
.\app.exe 20000 64 100 32 4
```

Аргументы бенчмарка: `n m Q cntcl cntner [model_path]` — число векторов,
размерность, число запросов, число кластеров, сколько кластеров смотреть при
поиске, файл модели. Больше `cntner` → выше точность и меньше ускорение.

## 6. Если что-то не так

- **`No such file or directory: vsearch.cpp`** — команда запущена не из папки
  `KMeans`; перейдите в неё (`cd ...\Sirius-Project-main\KMeans`).
- **`target specific option mismatch` / падение сразу после запуска** — забыт
  `-mavx` или сборка идёт без оптимизации; используйте `-O3 -mavx`.
- **`call build() before search`** — после `add()` или загрузки нужно вызвать
  `build()` (для `from_file()`/`load()` это не требуется).
- **`embedding is empty` / `different dimension`** — у вектора нет координат или
  его размерность не совпадает с уже добавленными.
- **Не появился файл модели** — проверьте, что `params.save_path` не пустой и
  что запуск был из ожидаемой папки; `build()` пишет файл относительно текущей папки.
- **Старый `save.txt`** — теперь модель называется `kmeans_model.bin` (путь
  настраивается в `Params::save_path`).
