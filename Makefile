# Оценка качества полнотекстового поиска (metrics/main.cpp + FullTextSearch/fts.cpp).
#
# Программе нужны два файла: документы (среди которых ищем) и вопросы с правильными ответами.
#   metrics/documents.jsonl  документы, сверка результатов идёт по полю id
#   metrics/valid.jsonl      вопросы (question) и правильные id (positive_ids)
#
#   make                             собрать metrics/metrics_app
#   make run                         запустить на metrics/documents.jsonl
#   make run CORPUS=путь/к.jsonl     другой корпус
#   make run ARGS="--limit 100"      дополнительные опции программы
#   make clean                       удалить бинарник
#
# Работает в Windows (MinGW-w64 g++, запускать через make или mingw32-make — из Git Bash,
# cmd или PowerShell) и в Linux. Те же команды можно запускать и из папки metrics/ -
# там лежит Makefile, который передаёт цели этому файлу.

CXX      := g++
CXXFLAGS := -std=c++17 -O2 -g -Wall -Wextra
LDFLAGS  :=
APP      := metrics/metrics_app
CORPUS   ?= metrics/documents.jsonl
ARGS     ?=

ifeq ($(OS),Windows_NT)
APP     := metrics/metrics_app.exe
# exe не зависит от DLL MinGW (libstdc++-6.dll и др.), поэтому запускается и на других машинах
LDFLAGS := -static
endif

# make выполняет команды либо через sh (Git Bash, MSYS2), либо через cmd.exe (cmd, PowerShell,
# а также make из состава FPC в любой оболочке). Отличаем их по «echo $$PATH»:
# sh подставит значение переменной, cmd.exe напечатает текст как есть. Пустой ответ (make 3.82
# с флагом -n не выполняет команды) тоже относим к cmd.exe.
ifeq (,$(filter-out $$PATH,$(shell echo $$PATH)))
# cmd.exe печатает сообщение, когда удалять нечего, поэтому удаляем только существующее. Путь пишется
# с обратными слэшами: для del прямая черта в пути (metrics/metrics_app.exe) выглядит как ключ команды
CLEAN   := if exist $(subst /,\,$(APP)) del /q /f $(subst /,\,$(APP))
RUN     :=
else
CLEAN   := rm -f $(APP)
RUN     := ./
endif

$(APP): metrics/main.cpp metrics/metrics_common.h FullTextSearch/fts.cpp FullTextSearch/fts.h
	$(CXX) $(CXXFLAGS) $(LDFLAGS) metrics/main.cpp FullTextSearch/fts.cpp -o $@

.PHONY: run clean
run: $(APP)
	$(RUN)$(APP) $(CORPUS) $(ARGS)

clean:
	-$(CLEAN)
	rm -rf build $(VECTOR_APP)

# Оценка векторного поиска
VECTOR_APP := metrics/metrics_vector_app
FASTTEXT_SRC := $(filter-out fasttext/src/main.cc,$(wildcard fasttext/src/*.cc))
FASTTEXT_HDR := $(wildcard fasttext/src/*.h)
FASTTEXT_OBJ := $(patsubst fasttext/src/%.cc,build/fasttext/%.o,$(FASTTEXT_SRC))
FASTTEXT_LIB := build/fasttext/libfasttext.a
WRAPPER_OBJ := build/fasttext/FastTextWrapper.o

$(VECTOR_APP): metrics/metrics_vector_search.cpp metrics/metrics_common.h \
               brute_force/brute_force.cpp brute_force/brute_force.h hnsw/hnsw.cpp hnsw/hnsw.h \
               common/types.h common/vector_index.h fasttext/FastTextWrapper.h $(FASTTEXT_LIB) $(WRAPPER_OBJ)
	$(CXX) $(CXXFLAGS) -mavx -isystem fasttext -pthread metrics/metrics_vector_search.cpp brute_force/brute_force.cpp \
	    hnsw/hnsw.cpp vector_search/vsearch.cpp $(WRAPPER_OBJ) -Lbuild/fasttext -lfasttext -o $@

build/fasttext/%.o: fasttext/src/%.cc $(FASTTEXT_HDR)
	@mkdir -p $(dir $@)
	$(CXX) -std=c++17 -O2 -pthread -c $< -o $@

$(FASTTEXT_LIB): $(FASTTEXT_OBJ)
	@mkdir -p $(dir $@)
	ar rcs $@ $^

$(WRAPPER_OBJ): fasttext/FastTextWrapper.cpp fasttext/FastTextWrapper.h $(FASTTEXT_HDR)
	@mkdir -p $(dir $@)
	$(CXX) -std=c++17 -O2 -pthread -c $< -o $@

.PHONY: run-vector run-brute-force test-vector
run-vector: $(VECTOR_APP)
	./$(VECTOR_APP) $(ARGS)

run-brute-force: $(VECTOR_APP)
	./$(VECTOR_APP) $(ARGS) --method brute-force

test-vector: $(VECTOR_APP)
	python3 metrics/test_vector_search.py

.PHONY: build-e5 run-e5
build-e5:
	$(MAKE) -C e5/workflow all

run-e5:
	$(MAKE) -C e5/workflow run
