# src/packer/module.mk - the self-extracting packer (SPEC ch.13).
#
#   make build/pack build/unpack        host tools (any host)
#   make build/packer/stage1.bin        the real stub (stage 1 + boot-coded
#                                       stage 2) for linux/x86-64; needs an
#                                       x86-64 ELF compiler: native on
#                                       linux/x86-64, else clang --target
#   make build/packer/stage1_probe.bin  probe stub (writes image to stdout)
#   make packer                         all of the above
#
# Packing the program: scripts/pack_build.sh does all of it on the test host
# (gcc 13 + GNU ld 2.42, no lld) and logs to build/pk/pack_build.log:
#   1. link with -Wl,-Map=prog.map (objects with -ffunction-sections)
#   2. build/pack sstrip prog prog.s; build/pack gnuorder prog.s prog.map order.txt
#      gcc ... -Wl,--verbose > ld.txt   (the default script of this link)
#      build/pack ldscript ld.txt order.txt prog.ld [--split]; relink -Wl,-T,prog.ld
#   3. strip -s -R .comment -R .note.*; build/pack sstrip    (image <= 4 MiB)
#   4. build/pack pack build/packer/stage1.bin prog.stripped packed [--nosplit]
#   5. cut form: build/pack cut packed decomp_bin (or the program's own
#      rewrite of header fields 1 and 2); build/unpack is the reference.
# Encoder split (w070): the Makefile's rule of $(BUILD)/reforge (SPLIT=1) does it under LTO:
# `pack encx` on the LTRANS object finds the sections only the entry functions reach, objcopy renames
# them .encx.*, the --split script collects them in the last segment, and
#   build/pack guard prog prog.map --allow-to <entry sections>
# checks the result (exit 0 clean, 1 violations listed, 2 error).  A package packed --nosplit gets
# its split later with `pack resplit` (scripts/bundle.py comp9 does that).

# PACKER_BOOT_SEARCH: passes of the boot-model search when building
# stage1.bin (0 = use the spec's list; 1 pass ~30 s, gains ~30 B).

PACKER_SRCS := $(wildcard src/packer/*.cpp)
PACKER_OBJS := $(patsubst src/%.cpp,$(BUILD)/obj/%.o,$(PACKER_SRCS))
PACKER_HDRS := $(wildcard src/packer/*.h)
PACKER_BOOT_SEARCH ?= 1
# Model profile of the stub (recorded in the package): max (the full spec
# model, slow unpack), fast (18 contexts, ~2x faster, +1.8% stream) or quick
# (lean path, ~10x faster than max, +10% stream).
PACKER_PROFILE ?= max

ifeq ($(shell uname -sm),Linux x86_64)
  PACKER_STUB_CXX ?= $(shell command -v clang++ >/dev/null 2>&1 && echo clang++ || echo g++)
  PACKER_HARNESS_CXX ?= $(CXX)
else
  PACKER_STUB_CXX ?= clang++ --target=x86_64-unknown-linux-gnu
  ifeq ($(shell uname -s),Darwin)
    PACKER_HARNESS_CXX ?= clang++ -arch x86_64
  endif
endif
PACKER_STUB_COMMON := -std=c++17 -ffreestanding -fno-exceptions -fno-rtti \
  -fno-asynchronous-unwind-tables -fno-unwind-tables -fno-stack-protector \
  -fcf-protection=none -fno-pic -fno-pie -mcmodel=small -fno-jump-tables \
  -fno-threadsafe-statics -nostdlib -DPACKER_STUB -Isrc -Wall
# PACKER_STUB_OPT: code generation of stage 2 (size vs unpack speed; the
# stream is identical for all choices).  Alternatives measured by
# scripts/pack_build.sh: "-O2", and for gcc "-Oz -DPACKER_STUB_FAST" (only
# the per-bit functions at -O2).
ifneq ($(findstring clang,$(PACKER_STUB_CXX)),)
  PACKER_STUB_OPT ?= -Oz -fno-unroll-loops -fno-vectorize -fno-slp-vectorize
else
  # GCC 13.3: 167 bytes less boot-coded stage 2 on the max profile.
  PACKER_STUB_OPT ?= -Oz -fno-tree-vectorize -fno-unroll-loops -fno-tree-loop-distribute-patterns -fno-if-conversion -fno-schedule-insns2
endif
PACKER_PROFILE_ID = $(if $(filter quick,$(PACKER_PROFILE)),2,$(if $(filter fast,$(PACKER_PROFILE)),1,$(if $(filter legacy,$(PACKER_PROFILE)),0,3)))
PACKER_STUB_FLAGS ?= $(PACKER_STUB_COMMON) $(PACKER_STUB_OPT) -DPACKER_STUB_PROFILE=$(PACKER_PROFILE_ID)
# Can we produce x86-64 ELF objects at all?  (evaluated once per make run)
PACKER_STUB_OK := $(shell echo 'int x;' | $(PACKER_STUB_CXX) -x c++ -c - -o /dev/null >/dev/null 2>&1 && echo 1)

_packer_saved_goal := $(.DEFAULT_GOAL)

$(BUILD)/pack: src/packer/tools/pack_main.cpp $(PACKER_OBJS)
	$(CXX) $(CPPFLAGS) $(CXXFLAGS) $^ -o $@ $(LDFLAGS) $(LDLIBS)

$(BUILD)/unpack: src/packer/tools/unpack_main.cpp $(PACKER_OBJS)
	$(CXX) $(CPPFLAGS) $(CXXFLAGS) $^ -o $@ $(LDFLAGS) $(LDLIBS)

$(BUILD)/packer/stub1.o: src/packer/stub/stub1.S src/packer/stub/stub1_decode.inc
	@mkdir -p $(dir $@)
	$(PACKER_STUB_CXX) -c $< -o $@

$(BUILD)/packer/stub2.o: src/packer/stub/stub2.cpp $(PACKER_HDRS) src/packer/module.mk
	@mkdir -p $(dir $@)
	$(PACKER_STUB_CXX) $(PACKER_STUB_FLAGS) -c $< -o $@

$(BUILD)/packer/stub2_probe.o: src/packer/stub/stub2.cpp $(PACKER_HDRS) src/packer/module.mk
	@mkdir -p $(dir $@)
	$(PACKER_STUB_CXX) $(PACKER_STUB_FLAGS) -DSTUB2_PROBE -c $< -o $@

$(BUILD)/packer/stage1.bin: $(BUILD)/pack $(BUILD)/packer/stub1.o $(BUILD)/packer/stub2.o
	$(ISA_CHECK) $(BUILD)/packer/stub1.o $(BUILD)/packer/stub2.o
	$(BUILD)/pack stub $(BUILD)/packer/stub1.o $(BUILD)/packer/stub2.o $@ \
	  --search $(PACKER_BOOT_SEARCH) --flat $(BUILD)/packer/stage2.bin --models $(BUILD)/packer/models.bin \
	  --profile $(PACKER_PROFILE)

# The probe stub uses the shipped stub's model list (it is a test build).
$(BUILD)/packer/stage1_probe.bin: $(BUILD)/pack $(BUILD)/packer/stub1.o $(BUILD)/packer/stub2_probe.o
	$(BUILD)/pack stub $(BUILD)/packer/stub1.o $(BUILD)/packer/stub2_probe.o $@ --search 0 \
	  --profile $(PACKER_PROFILE)

$(BUILD)/packer/boot_harness: src/packer/stub/boot_harness.S src/packer/stub/boot_harness_main.cpp \
                              src/packer/stub/stub1_decode.inc src/packer/boot_cm.h
	@mkdir -p $(dir $@)
	$(PACKER_HARNESS_CXX) -O1 -std=c++17 -Isrc -Isrc/packer/stub src/packer/stub/boot_harness.S \
	  src/packer/stub/boot_harness_main.cpp -o $@

# macOS only: an x86-64 build of the reference unpacker, run under Rosetta
# by tests/packer_stub.cpp to check that a package made on this host decodes
# bit-identically on x86-64 with the stub's AVX2 mixer (Rosetta runs AVX2).
$(BUILD)/packer/unpack_x86: src/packer/tools/unpack_main.cpp $(PACKER_SRCS) $(PACKER_HDRS)
	@mkdir -p $(dir $@)
	clang++ -arch x86_64 -mavx2 -O2 -std=c++17 -Isrc $(PACKER_SRCS) src/packer/tools/unpack_main.cpp -o $@

PACKER_STUB_TARGETS := $(if $(PACKER_STUB_OK),$(BUILD)/packer/stage1.bin $(BUILD)/packer/stage1_probe.bin)
PACKER_TEST_EXTRA := $(BUILD)/pack $(BUILD)/unpack $(PACKER_STUB_TARGETS) \
                     $(if $(PACKER_HARNESS_CXX),$(BUILD)/packer/boot_harness) \
                     $(if $(filter Darwin,$(shell uname -s)),$(BUILD)/packer/unpack_x86)

.PHONY: packer
packer: $(PACKER_TEST_EXTRA)

# Tests read these files (and skip what is missing); the generic test rule
# uses $< and explicit objects, so extra prerequisites are harmless.
$(BUILD)/tests/packer_roundtrip: $(PACKER_TEST_EXTRA)
$(BUILD)/tests/packer_stub: $(PACKER_TEST_EXTRA)

# Do not let this fragment's rules become the default goal of the Makefile.
.DEFAULT_GOAL := $(_packer_saved_goal)
