CXX ?= g++
ONNXRUNTIME_DIR ?= ../runtime
ICU_PREFIX ?= ../icu-dev/usr
ICU_CFLAGS ?= -I$(ICU_PREFIX)/include
ICU_LIBS ?= -l:libicuuc.so.74 -l:libicudata.so.74
MODEL_DIR := ../model

.PHONY: all download run
all: libe5.a example_cpp embed_example_cpp valid_cpp

$(MODEL_DIR):
	mkdir -p $@

$(MODEL_DIR)/model.onnx: | $(MODEL_DIR)
	curl -fL --retry 3 --continue-at - -o $@.partial https://huggingface.co/intfloat/e5-small-v2/resolve/main/model.onnx
	mv $@.partial $@

$(MODEL_DIR)/tokenizer.json: | $(MODEL_DIR)
	curl -fL --retry 3 --continue-at - -o $@.partial https://huggingface.co/intfloat/e5-small-v2/resolve/main/tokenizer.json
	mv $@.partial $@

$(MODEL_DIR)/vocab.txt: | $(MODEL_DIR)
	curl -fL --retry 3 --continue-at - -o $@.partial https://huggingface.co/intfloat/e5-small-v2/resolve/main/vocab.txt
	mv $@.partial $@

download: $(MODEL_DIR)/model.onnx $(MODEL_DIR)/tokenizer.json $(MODEL_DIR)/vocab.txt

e5_embedder.o: e5_embedder.cpp e5_embedder.h tokenizer.h
	$(CXX) -std=c++17 -O2 -Wall -Wextra -I$(ONNXRUNTIME_DIR)/include $(ICU_CFLAGS) -c $< -o $@

libe5.a: e5_embedder.o
	ar rcs $@ $^

example_cpp: example.cpp e5_embedder.h libe5.a
	$(CXX) -std=c++17 -O2 -Wall -Wextra example.cpp libe5.a \
	  -L$(ONNXRUNTIME_DIR)/lib -Wl,-rpath,$(abspath $(ONNXRUNTIME_DIR)/lib) -lonnxruntime $(ICU_LIBS) -o $@

embed_example_cpp: embed_example.cpp e5_embedder.h libe5.a
	$(CXX) -std=c++17 -O2 -Wall -Wextra embed_example.cpp libe5.a \
	  -L$(ONNXRUNTIME_DIR)/lib -Wl,-rpath,$(abspath $(ONNXRUNTIME_DIR)/lib) -lonnxruntime $(ICU_LIBS) -o $@

valid_cpp: valid.cpp e5_embedder.h ../../metrics/metrics_common.h libe5.a
	$(CXX) -std=c++17 -O2 -Wall -Wextra valid.cpp libe5.a \
	  -L$(ONNXRUNTIME_DIR)/lib -Wl,-rpath,$(abspath $(ONNXRUNTIME_DIR)/lib) -lonnxruntime $(ICU_LIBS) -o $@

run: all download
	@set -e; \
	  mkdir -p ../runs; \
	  run_dir=$$(mktemp -d ../runs/run.XXXXXX); \
	  ./example_cpp $(MODEL_DIR) > "$$run_dir/scores.json"; \
	  ./embed_example_cpp "summit" $(MODEL_DIR) > "$$run_dir/word.json"; \
	  ./embed_example_cpp "what is the summit of this mountain" $(MODEL_DIR) > "$$run_dir/sentence.json"; \
	  ./valid_cpp $(MODEL_DIR) ../../metrics/valid.jsonl "$$run_dir/validation"; \
	  printf 'E5 run completed: %s\n' "$$run_dir"
