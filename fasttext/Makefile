# Обёртка над fastText (main.cpp + FastTextWrapper.cpp + библиотека из src/).
# Программа выводит векторы слов по готовой модели fasttext_model.bin.
#
# Работает в Windows (MinGW-w64 g++, запускать через make или mingw32-make — из Git Bash,
# cmd или PowerShell) и в Linux. Объектные файлы лежат в build/.
#
#   make                              собрать app.exe (в Linux — app)
#   make -j8                          то же, но параллельно
#   make run                          запустить, слова вводятся с клавиатуры
#   make run WORDS="слово1 слово2"    запустить, передав слова аргументами
#   make run MODEL=путь/к/модели.bin  другая модель (по умолчанию fasttext_model.bin)
#   make clean                        удалить app.exe и build/
#
# При изменении заголовков пересобирается только то, что от них зависит.

CXX      := g++
CXXFLAGS := -std=c++17 -O2 -g -pthread
LDFLAGS  :=
INCLUDES := -I. -Isrc
APP      := app
MODEL    ?= fasttext_model.bin
WORDS    ?=
BUILDDIR := build

# Компилирует один исходник в build/ и попутно записывает его зависимости от заголовков (-MMD)
COMPILE := $(CXX) $(CXXFLAGS) $(INCLUDES) -MMD -MP -c

# Библиотека fastText — все src/*.cc, кроме src/main.cc (это их собственная утилита командной строки).
# subst приводит пути к виду src/..., потому что wildcard в Windows выдаёт их с обратными слэшами
LIB_SRCS := $(filter-out src/main.cc,$(subst \,/,$(wildcard src/*.cc)))
LIB_OBJS := $(patsubst src/%.cc,$(BUILDDIR)/%.o,$(LIB_SRCS))

# Файлы самой программы
APP_SRCS := main.cpp FastTextWrapper.cpp
APP_OBJS := $(addprefix $(BUILDDIR)/,$(APP_SRCS:.cpp=.o))

OBJS := $(LIB_OBJS) $(APP_OBJS)
DEPS := $(OBJS:.o=.d)

ifeq ($(OS),Windows_NT)
APP     := app.exe
# exe не зависит от DLL MinGW (libstdc++-6.dll и др.), поэтому запускается и на других машинах
LDFLAGS := -static
endif

# make выполняет команды либо через sh (Git Bash, MSYS2), либо через cmd.exe (cmd, PowerShell,
# а также make из состава FPC в любой оболочке). Отличаем их по «echo $$PATH»:
# sh подставит значение переменной, cmd.exe напечатает текст как есть. Пустой ответ (make 3.82
# с флагом -n не выполняет команды) тоже относим к cmd.exe.
ifeq (,$(filter-out $$PATH,$(shell echo $$PATH)))
# cmd.exe печатает сообщение, когда удалять нечего, поэтому удаляем только существующее
CLEAN_APP   := if exist $(APP) del /q /f $(APP)
CLEAN_BUILD := if exist $(BUILDDIR) rmdir /s /q $(BUILDDIR)
MKDIR       := mkdir
RUN         :=
else
CLEAN_APP   := rm -f $(APP)
CLEAN_BUILD := rm -rf $(BUILDDIR)
MKDIR       := mkdir -p
RUN         := ./
endif

$(APP): $(OBJS)
	$(CXX) $(CXXFLAGS) $(LDFLAGS) $^ -o $@

# Правила для объектов заданы явно, а не общим шаблоном build/%.o: src/%.cc, иначе для build/main.o
# нашёлся бы src/main.cc из библиотеки вместо main.cpp проекта
$(APP_OBJS): $(BUILDDIR)/%.o: %.cpp | $(BUILDDIR)
	$(COMPILE) $< -o $@

$(LIB_OBJS): $(BUILDDIR)/%.o: src/%.cc | $(BUILDDIR)
	$(COMPILE) $< -o $@

$(BUILDDIR):
	$(MKDIR) $@

.PHONY: run clean
run: $(APP)
	$(RUN)$(APP) -m $(MODEL) $(WORDS)

clean:
	-$(CLEAN_APP)
	-$(CLEAN_BUILD)

# Зависимости от заголовков записывает сам компилятор (-MMD)
-include $(DEPS)
