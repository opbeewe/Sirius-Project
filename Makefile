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
