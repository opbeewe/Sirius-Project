# Оценка метрик полнотекстового поиска (metrics/main.cpp + FullTextSearch/fts.cpp).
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

CXX      := g++
CXXFLAGS := -std=c++17 -O2 -g -Wall -Wextra
APP      := metrics/metrics_app
CORPUS   ?= metrics/documents.jsonl
ARGS     ?=

$(APP): metrics/main.cpp FullTextSearch/fts.cpp FullTextSearch/fts.h
	$(CXX) $(CXXFLAGS) metrics/main.cpp FullTextSearch/fts.cpp -o $@

.PHONY: run clean
run: $(APP)
	./$(APP) $(CORPUS) $(ARGS)

clean:
	rm -f $(APP)
