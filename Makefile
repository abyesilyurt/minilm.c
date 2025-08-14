# ---- Config ----
CC      := clang
BUILD   := build
TARGET  := $(BUILD)/example

INCLUDES := -I include -I src -I src/tokenizer
CFLAGS  := -std=c11 -g -O3 -ffast-math -march=native -mtune=native -ffp-contract=fast -fsanitize=address $(INCLUDES)
LDFLAGS := -fsanitize=address
LDLIBS  :=

# macOS Accelerate (keeps your original -framework Accelerate)
UNAME_S := $(shell uname -s)
ifeq ($(UNAME_S),Darwin)
  LDLIBS += -framework Accelerate
endif

# ---- Sources ----
SRCS := $(filter-out src/%_test.c src/tokenizer/%_test.c,$(wildcard src/*.c) $(wildcard src/tokenizer/*.c)) example.c

# Object files in build/, mirroring subdirs
OBJS := $(patsubst %.c,$(BUILD)/%.o,$(SRCS))

# ---- Rules ----
.PHONY: all run clean

all: $(TARGET)

$(TARGET): $(OBJS) | $(BUILD)
	$(CC) $(LDFLAGS) $^ -o $@ $(LDLIBS)

# Compile C to objects under build/, create subdirs as needed
$(BUILD)/%.o: %.c | $(BUILD)
	@mkdir -p $(dir $@)
	$(CC) $(CFLAGS) -c $< -o $@

$(BUILD):
	@mkdir -p $(BUILD)

run: $(TARGET)
	time ./$(TARGET)

clean:
	rm -rf $(BUILD)
