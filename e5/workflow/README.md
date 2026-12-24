# E5-small-v2

Здесь лежит сценарий работы с предобученной
[intfloat/e5-small-v2](https://huggingface.co/intfloat/e5-small-v2).
В текущем эксперименте модель не дообучается: скрипт загружает её и генерирует
эмбеддинги для C++-бенчмарка.

Исходные файлы находятся в `../../metrics/documents.jsonl` (2 089 846 документов)
и `../../metrics/valid.jsonl` (1000 вопросов). Копировать их в эту папку не нужно.
Скрипт находит их относительно своего расположения, поэтому его можно вызвать
из любого каталога.

## Подготовка и генерация

Зависимости установлены в локальное окружение `e5/workflow/.venv`:
PyTorch 2.16.0+cpu, `sentence-transformers` 6.3.0 и их зависимости. Запуск
из корня проекта:

```sh
e5/workflow/.venv/bin/python e5/workflow/generate_e5.py --download-only
e5/workflow/.venv/bin/python e5/workflow/generate_e5.py --batch-size 128
```

Первый вызов сохраняет модель в `e5/workflow/model` и не требует GPU.
Второй загружает её из этой папки и генерирует батчами на GPU. Для документов
используется `passage: ` + `text`, для вопросов — `query: ` + `question`.
`model.max_seq_length=256`, векторы имеют размерность 384, формат `float32`
и L2-нормализацию.

На этой машине GPU нет; установленная CPU-сборка PyTorch подходит для загрузки
модели и проверки кода. CPU-режим запускается с `--device cpu`, но полный корпус
обрабатывается существенно дольше. Для быстрого полного прогона используйте
машину с GPU и PyTorch с соответствующей версией CUDA. На другой машине создайте окружение,
установите подходящую сборку PyTorch, затем выполните
`python -m pip install -r e5/workflow/requirements.txt`.

Результат записывается в корне проекта:

```text
e5/
├── documents/
│   ├── ids.txt
│   └── documents.f32
└── queries/
    ├── ids.txt
    └── documents.f32
```

Идентификаторы и векторы записываются в исходном порядке. Кодирование идёт
батчами по 128, запись на диск — блоками по 32 батча. Размер файла документов на текущем корпусе
будет 3 210 003 456 байт. Если генерация прервалась, повторите команду
с `--resume`. Когда документы уже готовы, а вопросы ещё нет, используйте
`--kind queries`. Для короткой проверки укажите `--limit 10` и отдельный
`--output`.

## Оценка

Из корня проекта:

```sh
make metrics/metrics_vector_app
/usr/bin/time -v -o e5/e5_time.log \
  ./metrics/metrics_vector_app --docs e5/documents \
  --queries e5/queries --valid metrics/valid.jsonl \
  --method all > e5/e5_metrics.txt \
  2> e5/e5_run.log
/usr/bin/time -v -o e5/fasttext_time.log \
  ./metrics/metrics_vector_app --docs metrics/vectors --valid metrics/valid.jsonl \
  --method all > e5/fasttext_metrics.txt \
  2> e5/fasttext_run.log
```

В файлах `*_metrics.txt` находятся Hit@1/5/10, MRR@10, Recall@10 и время
поиска для Brute Force и HNSW. Пик памяти процесса — строка
`Maximum resident set size (kbytes)` в `*_time.log`. Для отдельного пика
каждого метода запустите `--method brute-force` и `--method hnsw` по одному.
Время генерации E5 не входит во время поиска C++.

Ранее полученный FastText Brute Force (`../../metrics/brute_force_metrics.txt`):
Hit@1 0.0470, Hit@5 0.1120, Hit@10 0.1670, MRR@10 0.0788,
Recall@10 0.1587; поиск 1000 запросов 1400.1 с. Время и память следует
сравнивать по новым прогонам на одной машине.

Для отдельного эксперимента с заголовком и разделом:

```sh
e5/workflow/.venv/bin/python e5/workflow/generate_e5.py \
  --output e5/workflow/output_title --doc-fields title-section-text
```

## C++ версия примера

`e5_embedder.h` и `e5_embedder.cpp` предоставляют библиотечный класс
`e5::Embedder`. Он загружает модель один раз и предоставляет методы
`embed_query`, `embed_passage`, `embed_queries`, `embed_passages` для UTF-8
текстов. Методы сами добавляют `query: ` или `passage: `, ограничивают вход
256 токенами, выполняют mean pooling по `attention_mask` и L2-нормализацию.
Каждый результат — `std::vector<float>` из 384 элементов; пакетные методы
возвращают векторы в порядке входных текстов. Пакеты внутри обрабатываются
частями по 32 текста. Пустой пакет возвращает пустой результат.

```cpp
#include "e5_embedder.h"

e5::Embedder model("e5/model");
std::vector<float> query = model.embed_query("summit define");
std::vector<std::vector<float>> passages = model.embed_passages({"a mountain summit", "a meeting"});
```

`make -C e5/workflow` собирает `libe5.a`. Подключите каталог `e5/workflow`
к заголовкам, затем при линковке укажите `libe5.a`, `libonnxruntime`, `libicuuc`
и `libicudata`. Флаги и локальные пути показаны в `Makefile`.
Например, из корня проекта для своего `app.cpp`:

```sh
g++ -std=c++17 app.cpp -I e5/workflow e5/workflow/libe5.a \
  -L e5/runtime/lib -Wl,-rpath,"$PWD/e5/runtime/lib" \
  -lonnxruntime -l:libicuuc.so.74 -l:libicudata.so.74 -o app
```

`example.cpp` выполняет инференс готовой ONNX-модели через эту библиотеку.
Четыре текста из `example.py` кодируются с префиксами `query: ` и `passage: `,
ограничением 256 токенов, mean pooling по `attention_mask` и L2-нормализацией.
Размерность результата — 384. `--embeddings` печатает компоненты векторов.

`embed_example.cpp` — короткий пример для одного слова или предложения.
Он вызывает `model.embed_query(text)` и печатает эмбеддинг в виде массива:

```sh
make -C e5/workflow embed_example_cpp
e5/workflow/embed_example_cpp "summit"
e5/workflow/embed_example_cpp "what is the summit of this mountain"
```

В этих командах текст обрабатывается как запрос. Для текста документа в своём
коде используйте `model.embed_passage(text)`.

Готовые ONNX-файлы сохраняются в `e5/model/`, рядом с векторами запросов и
документов. Локальный ONNX Runtime C++ SDK находится в `e5/runtime/`, а
заголовки ICU — в `e5/icu-dev/`. На этой машине динамические библиотеки ICU
версии 74 установлены в системе. Из корня проекта:

```sh
make -C e5/workflow download
make -C e5/workflow
e5/workflow/example_cpp e5/model --embeddings
e5/workflow/example_cpp e5/model --query "summit define"
e5/workflow/valid_cpp e5/model metrics/valid.jsonl e5/validation_cpp
```

На другой машине можно указать собственные `ONNXRUNTIME_DIR`, `ICU_PREFIX`
и `ICU_LIBS` при сборке.

`download` скачивает готовые `model.onnx`, `tokenizer.json` и `vocab.txt`
из репозитория `intfloat/e5-small-v2`; конвертация модели не нужна.
`make run-e5` из корня проекта или `make -C e5/workflow run` собирает
библиотеку и все C++ примеры, запускает их на слове и предложении, а затем
кодирует 1000 вопросов из `metrics/valid.jsonl`. Результаты каждого запуска
пишутся в отдельный каталог `e5/runs/run.*`: `word.json`, `sentence.json`,
`scores.json` и `validation/` с векторами вопросов. Существующие запуски
не перезаписываются.
Режим `--query` автоматически добавляет `query: ` и печатает один нормализованный
вектор из 384 чисел. `valid_cpp` кодирует все вопросы из `valid.jsonl` пакетами
по 32 и сохраняет `ids.txt` и `documents.f32` в отдельный каталог. Каталог
вывода не должен содержать файлы с этими именами; существующие результаты
программа не перезаписывает. Токенизатор читает `vocab.txt`, выполняет
Unicode-нормализацию BERT и WordPiece. `tokenizer.json` хранится рядом с ними
для проверки состава модели.

Проверка на `metrics/valid.jsonl` (1000 вопросов) дала максимальную разницу
компоненты между C++ и ранее сохранёнными Python-векторами `3.54e-7`; порядок
идентификаторов совпал. Предварительные метрики точного поиска по 1 274 880
готовым на момент проверки векторам документов записаны в
`e5/validation_cpp/partial_retrieval_report.json`. Полный результат поиска
можно получить после завершения генерации всех документов; частичные файлы
в `e5/documents/` при этой проверке не изменялись.
