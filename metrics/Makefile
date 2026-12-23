# Метрики собираются и запускаются корневым Makefile - в нём все пути заданы от корня репозитория.
# Этот файл только передаёт ему цели, чтобы те же команды работали и при запуске из папки metrics/:
#   make                             собрать metrics/metrics_app
#   make run                         запустить на metrics/documents.jsonl
#   make run ARGS="--limit 100"      дополнительные опции программы
#   make clean

# Просто make - то же, что в корне
.PHONY: all
all:
	@$(MAKE) --no-print-directory -C ..

# Любая другая цель выполняется корневым Makefile; переменные из командной строки
# (CORPUS=..., ARGS=...) он получает автоматически
%:
	@$(MAKE) --no-print-directory -C .. $@
