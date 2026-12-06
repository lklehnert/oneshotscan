SHELL := /bin/sh
.DEFAULT_GOAL := all
.DELETE_ON_ERROR:

BUILD_DIR ?= .build
BUILD_DIR := $(abspath $(BUILD_DIR))
MODEL_DIR ?= $(BUILD_DIR)/models
PYTHON ?= python3.12
TRAIN_PYTHON ?= $(BUILD_DIR)/venv/bin/python
TRAIN_SAMPLES ?= 64
TRAIN_EPOCHS ?= 1
TRAIN_DEVICE ?= auto
JOBS ?= 2

TARGET := x86_64-unknown-linux-gnu
REVISION := $(shell git rev-parse HEAD 2>/dev/null | cut -c1-10)
DATE := $(shell git show -s --format=%cs HEAD 2>/dev/null || date -u +%F)
RUST_TARGET := $(BUILD_DIR)/cargo
CUDA_WORKER := $(BUILD_DIR)/cuda-worker
NATIVE := $(BUILD_DIR)/native
NATIVE_STAMP := $(NATIVE)/.ready
BUILD_ID := $(BUILD_DIR)/build-$(REVISION)-$(DATE)
TRAIN_CONFIG := $(BUILD_DIR)/train-$(TRAIN_SAMPLES)-$(TRAIN_EPOCHS)-$(TRAIN_DEVICE)
MODELS := $(MODEL_DIR)/uvdoc.onnx $(MODEL_DIR)/mbd.onnx
TRAIN_OUTPUTS := $(MODELS) $(MODEL_DIR)/training.json
TRAIN_REQUIREMENTS := tools/training-requirements.txt tools/training-torch-requirements.txt
TRAIN_SOURCES := $(wildcard tools/train*.py) tools/export-models.py $(TRAIN_REQUIREMENTS)
RUST_SOURCES := $(shell find src -name '*.rs' -type f) build.rs Cargo.toml Cargo.lock Makefile tools/check-static.sh

# Deliberately isolate the native pkg-config lookup from system shared OpenCV.
NATIVE_ENV = PKG_CONFIG_LIBDIR="$(NATIVE)/opencv/lib/pkgconfig" \
	OPENCV4_STATIC=1 ORT_LIB_LOCATION="$(NATIVE)/ort/lib" \
	CARGO_TARGET_DIR="$(RUST_TARGET)"
STATIC_ENV = $(NATIVE_ENV) CARGO_TARGET_X86_64_UNKNOWN_LINUX_GNU_RUSTFLAGS="-C target-feature=+crt-static"

.PHONY: all train test check-native
all: oneshotscan

train: $(TRAIN_OUTPUTS)

$(BUILD_DIR)/venv/.ready: $(TRAIN_REQUIREMENTS)
	$(PYTHON) -m venv "$(BUILD_DIR)/venv"
	"$(BUILD_DIR)/venv/bin/python" -m pip install -r tools/training-torch-requirements.txt
	"$(BUILD_DIR)/venv/bin/python" -m pip install -r tools/training-requirements.txt
	touch "$@"

$(TRAIN_CONFIG):
	mkdir -p "$(BUILD_DIR)"
	rm -f "$(BUILD_DIR)"/train-*-*-*
	touch "$@"

$(TRAIN_OUTPUTS) &: $(TRAIN_SOURCES) $(TRAIN_CONFIG)
	$(if $(filter $(BUILD_DIR)/venv/bin/python,$(TRAIN_PYTHON)),$(MAKE) "$(BUILD_DIR)/venv/.ready",:)
	"$(TRAIN_PYTHON)" tools/train-models.py --cache "$(BUILD_DIR)/training-data" \
	  --output "$(MODEL_DIR)" --samples "$(TRAIN_SAMPLES)" --epochs "$(TRAIN_EPOCHS)" --device "$(TRAIN_DEVICE)"
	test -s "$(MODEL_DIR)/uvdoc.onnx" && test -s "$(MODEL_DIR)/mbd.onnx" && test -s "$(MODEL_DIR)/training.json"

$(NATIVE_STAMP): tools/native.py
	"$(PYTHON)" "$<" "$(NATIVE)" "$(JOBS)" --target "$(TARGET)"
	touch "$@"

$(BUILD_ID):
	mkdir -p "$(BUILD_DIR)"
	rm -f "$(BUILD_DIR)"/build-*-????-??-??
	touch "$@"

$(CUDA_WORKER): $(RUST_SOURCES) $(NATIVE_STAMP) $(BUILD_ID)
	$(NATIVE_ENV) CARGO_TARGET_X86_64_UNKNOWN_LINUX_GNU_RUSTFLAGS="-C target-feature=-crt-static" \
	  ONESHOTSCAN_BUILD_ID="$(REVISION) $(DATE)" \
	  cargo build --locked --release --target "$(TARGET)" --jobs "$(JOBS)" --no-default-features --features cuda-worker
	cp "$(RUST_TARGET)/$(TARGET)/release/oneshotscan" "$@.tmp"
	mv "$@.tmp" "$@"

oneshotscan: $(RUST_SOURCES) $(TRAIN_OUTPUTS) $(NATIVE_STAMP) $(BUILD_ID) $(CUDA_WORKER)
	$(STATIC_ENV) ONESHOTSCAN_MODEL_DIR="$(abspath $(MODEL_DIR))" ONESHOTSCAN_CUDA_WORKER="$(CUDA_WORKER)" \
	  ONESHOTSCAN_BUILD_ID="$(REVISION) $(DATE)" \
	  cargo build --locked --release --target "$(TARGET)" --jobs "$(JOBS)" --features embedded-cuda-worker
	cp "$(RUST_TARGET)/$(TARGET)/release/oneshotscan" "$@.tmp"
	sh tools/check-static.sh "$@.tmp"
	mv "$@.tmp" "$@"

check-native: $(NATIVE_STAMP)

test: $(NATIVE_STAMP)
	cargo fmt --check
	$(STATIC_ENV) cargo clippy --locked --no-default-features --all-targets --target "$(TARGET)" --jobs "$(JOBS)" -- -D warnings
	$(STATIC_ENV) cargo test --locked --no-default-features --target "$(TARGET)" --jobs "$(JOBS)"
