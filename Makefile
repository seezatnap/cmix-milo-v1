# Makefile - reforge
#
#   make                 build/reforge: src/main.cpp + the core modules (coder
#                        predictor models dict integ) + the optional model
#                        modules in INTEG_WITH
#   make INTEG_WITH="fxcm ppmd"   link only these optional modules (the binary
#                        then runs without the others; see src/integ/integ.h)
#   make test            build and run every tests/<module>_*.cpp (except
#                        *_bench.cpp), one binary per file; a test that does
#                        not compile or fails is reported, the others still run
#   make test T=coder    only tests/coder*.cpp
#   make bench           build/coder_loop_bench (bare-loop throughput)
#   make benches         build (not run) every tests/*_bench.cpp
#   make clean
#
# Modules: every src/<m>/*.cpp is compiled to build/obj/<m>/*.o.  A module may
# ship src/<m>/module.mk to declare
#   DEPS_<m>     := other modules its tests (and objects) need, e.g. coder
#   CXXFLAGS_<m> := extra compile flags for its translation units
# A test tests/<m>_<name>_test.cpp links the objects of <m> and DEPS_<m>.

# The default goal is the program, whatever rules the fragments below define
# first (encx-list, module.mk targets).
.DEFAULT_GOAL := all

# Environment overrides are inspected before module settings append their defaults.
PGO_BUILD_VARS := ARCH OPT COLD_OPT CXXFLAGS CPPFLAGS LDFLAGS LDLIBS LTO LINK_ORDER SPLIT INTEG_WITH MODULES STATS COLD_MODULES COLD_FILES O2_FILES DERIVE HELPER_MODES SHIP_EXCLUDE
PGO_EXTERNAL_CONFIG := $(strip $(foreach v,$(PGO_BUILD_VARS),$(if $(filter environment,$(origin $(v))),$(v))))


CXX      ?= c++
UNAME_M  := $(shell uname -m)
ifeq ($(shell uname -s -m),Linux x86_64)
  # Focal's native GCC 9 predates -Oz and the x86-64-v3 spelling, and its
  # LTO driver names saved partitions differently. Keep a native source-build
  # path; the GCC 13 release retains its measured split, flags and feedback.
  ifneq ($(filter 9.%,$(shell $(CXX) -dumpfullversion 2>/dev/null)),)
    ARCH ?= -march=haswell
    COLD_OPT ?= -Os
    SPLIT ?= 0
    PACKER_STUB_CXX ?= $(CXX)
    PACKER_STUB_OPT ?= -Os -fno-tree-vectorize -fno-unroll-loops -fno-tree-loop-distribute-patterns -fno-if-conversion -fno-schedule-insns2
  endif
endif
ifeq ($(UNAME_M),x86_64)
  ARCH   ?= -march=x86-64-v3
else
  ARCH   ?= -mcpu=native
endif
# -ffp-contract=off: no implicit FMA contraction, so the same source gives the
# same floating-point results on arm64 (dev) and x86-64 (test host).  Units
# that want FMA use it explicitly.
OPT      ?= -O3
# COLD_OPT: code generation of the cold units (COLD_MODULES, COLD_FILES, main.cpp and the
# cold files named in src/fxcm/module.mk and src/models/module.mk).  -Oz (w028): against
# -Os, clang arm64 takes 62 KB (11%) off these units' __TEXT (lower inlining limits, no
# unrolling, the machine outliner: 9 KB of it), gcc x86-64 4 KB.  No arithmetic changes
# (-ffp-contract=off, no fast-math at any level): archives byte-identical; instructions
# +0.1% at T0 size.  The per-byte cold files stay -Os (fxcm_parse, models/model_byte,
# model_parse, page_contexts: set in their module.mk).
# w044: -Oz is the default now that the packed x86 program is what counts (A and B terms):
# packed -1,154 B on top of LTO (S15v ship steps, gcc 13), archives byte-identical.
COLD_OPT ?= -Oz
CXXFLAGS ?= $(OPT) $(ARCH) -std=c++17 -ffp-contract=off -fno-math-errno -Wall -Wextra \
            -Wno-unused-parameter -DNDEBUG
CPPFLAGS += -Isrc -MMD -MP
LDFLAGS  ?=
LDLIBS   ?= -lm
# Static size counts (Hutter score = output + program + weights + dictionary):
# let the linker drop unreferenced code and data (much of src/pages and the
# dictionary derivation is not reachable from the generic mode).
# Measured on the x86 host (gcc 13, byte-identical output): no stack
# protector -12 KB, no thread-safe statics / fortify -4 KB, no CET -8 KB.
CXXFLAGS += -fno-stack-protector -fno-threadsafe-statics -U_FORTIFY_SOURCE \
            -fno-exceptions -fno-rtti -fno-asynchronous-unwind-tables -fno-unwind-tables \
            -fvisibility=hidden -fvisibility-inlines-hidden
ifeq ($(UNAME_M),x86_64)
  CXXFLAGS += -fcf-protection=none
endif
ifeq ($(shell uname -s),Darwin)
  LDFLAGS += -Wl,-dead_strip
else
  CXXFLAGS += -ffunction-sections -fdata-sections
  # libstdc++'s std::__throw_* calls (unreachable under -fno-exceptions use) become in-place traps:
  # no argument setup, no message strings, no PLT imports (src/throw_stubs.h; no-op on libc++)
  CXXFLAGS += -include $(abspath src/throw_stubs.h)
  LDFLAGS += -Wl,--gc-sections
  # position-dependent executable and lean ELF metadata: smaller code and a
  # better packed size (x86 host; pack_build.sh's LDX)
  CXXFLAGS += -fno-pie
  LDFLAGS += -no-pie -Wl,-z,norelro -Wl,--build-id=none -Wl,--hash-style=gnu -Wl,-O1 -Wl,--as-needed
  # LTO (w044, gcc only): whole-program inlining and dead-code removal across the modules.
  # Measured on S15v (Modal, gcc 13 x86-64, HEAD 7b54170): stripped 684,120 -> 626,920 B,
  # packed 219,704 -> 208,936 B; S15 and S15v archives byte-identical (no arithmetic changes:
  # -ffp-contract=off, no fast-math anywhere).  The per-file -O levels travel with each
  # function; across an -O3 / -Os(-Oz) boundary gcc inlines only what is small (a size callee
  # into a speed caller when the code shrinks, a speed callee into a size caller when it is
  # cheap at run time), so the hot paths keep their -O3 code.  One partition:
  # the whole program in one LTRANS unit (deterministic, no jobserver: gcc 13's parallel
  # LTRANS crashed under make -j4).  LTO=0 turns it off (scripts/gccsize attributes bytes to
  # objects through the link map, which LTRANS objects hide: measure with LTO=0 there).
  LTO ?= 1
  ifneq ($(LTO),0)
    ifneq ($(shell $(CXX) --version 2>/dev/null | grep -c -E 'GCC|Free Software'),0)
      CXXFLAGS += -flto -flto-partition=one
    endif
  endif
  # function order of the link (rule of $(BUILD)/reforge below; GNU ld + -ffunction-sections)
  LINK_ORDER ?= 1
  ifneq ($(LINK_ORDER),0)
    LINK_ORDER_ON := 1
    # encoder split (w070; needs LTO with gcc: the split is computed on the LTRANS object):
    # compressor-only code in the last segment, cut from archive9.  SPLIT=0 turns it off.
    SPLIT ?= 1
    ifneq ($(SPLIT),0)
      ifneq ($(LTO),0)
        ifneq ($(shell $(CXX) --version 2>/dev/null | grep -c -E 'GCC|Free Software'),0)
          SPLIT_ON := 1
        endif
      endif
    endif
  endif
endif
# ISA guard (w282): on linux/x86-64 every link of the program and of the packer stub checks the
# disassembly (src/packer/tools/isa_guard.sh, objdump) and fails the build on AVX-512 (EVEX, zmm,
# mask registers), AVX-VNNI ({vex} forms, vpdp*) or reciprocal estimates (rcpps rcpss rsqrtps
# rsqrtss: vendor-specific bits desynchronise the decoder on another CPU).  Build time only: no
# shipped byte changes.  ISA_GUARD=0 skips it (does not change the code: PGO stays on).
ISA_GUARD ?= 1
ifeq ($(shell uname -sm)$(ISA_GUARD),Linux x86_641)
  ISA_CHECK = sh $(abspath src/packer/tools/isa_guard.sh)
else
  ISA_CHECK = :
endif

BUILD    := build

# ---- integration (src/integ) ------------------------------------------------
# Optional model modules.  Each one listed is compiled, linked and enabled in
# src/integ through -DINTEG_HAVE_<M>; leave one out if it does not build.
# The transformer is "tf tfdriver" (engine + ch.11 driver); the driver also
# needs "census" and "ppmd" (DEPS_tfdriver in src/tfdriver/module.mk); "pages"
# is a core module (the enwik9 pipeline, src/pipeline, needs it).
INTEG_WITH ?= fxcm ppmd semcache census tf tfdriver
INTEG_DEF_fxcm     := -DINTEG_HAVE_FXCM
INTEG_DEF_ppmd     := -DINTEG_HAVE_PPMD
INTEG_DEF_tf       := -DINTEG_HAVE_TF
INTEG_DEF_semcache := -DINTEG_HAVE_SEMCACHE
INTEG_DEF_tfdriver := -DINTEG_HAVE_TFDRIVER
INTEG_DEFS := $(foreach m,$(INTEG_WITH),$(INTEG_DEF_$(m)))
MODULES  ?= coder predictor models dict pages pipeline integ $(INTEG_WITH)

# Per-module flags (a src/<m>/module.mk may add more).  Determinism: the
# predictor, transformer, PPMd and SEMCACHE need -ffp-contract=off (global
# above) and must never see -ffast-math.
CXXFLAGS_integ     := $(INTEG_DEFS)
# Statistics lines of REFORGE_VERBOSE (integ::Pred::PrintStats: predictor, sizing, setup, models,
# fxcm, ppmd, tf, bithead, semcache): off in the shipping program (w064: packed -1,240 B, counted
# twice in the score); STATS=1 prints them.  The other verbose lines (transforms, zones, coded bits)
# stay: scripts/hillclimb reads them.
STATS ?= 0
ifeq ($(STATS),0)
  CXXFLAGS_integ += -DINTEG_NO_STATS
endif
CXXFLAGS_predictor := -fno-fast-math
CXXFLAGS_tf        := -fno-fast-math
CXXFLAGS_ppmd      := -fno-fast-math
# semcache at -O2 (w020): -O3 adds 2.5 KB of text; SEMCACHE runs once per byte and only with the
# transformer on
CXXFLAGS_semcache  := -fno-fast-math -O2
CXXFLAGS_dict      := -Isrc/dict
DEPS_integ         := coder predictor models dict pages pipeline census $(INTEG_WITH)
DEPS_pipeline      := coder dict pages census

-include $(wildcard src/*/module.mk)

# Objects and tests depend on the Makefile and every module.mk (w028): these hold the
# compile flags, and without this make did not see a flag change, so an incremental build
# kept stale objects.  Flags given on the make command line are still not tracked: use a
# fresh BUILD directory for those.
MK_DEPS := $(firstword $(MAKEFILE_LIST)) $(wildcard src/*/module.mk)

# Static size counts in the Hutter score: modules off the per-bit path are
# compiled for size (the coding loop itself is instantiated in src/integ,
# which stays -O3).  After the module fragments, which may set these flags.
COLD_MODULES ?= pages census dict coder tfdriver pipeline
$(foreach m,$(COLD_MODULES),$(eval CXXFLAGS_$(m) += $(COLD_OPT)))
# Cold files of hot modules (per-file $(COLD_OPT), owners' lists).
COLD_FILES ?= predictor/predictor_init predictor/bit_head_init predictor/sigmoid \
              ppmd/ppmd_cold ppmd/ppmd_page \
              integ/pred integ/generic_enc integ/generic_dec integ/enwik_enc integ/enwik_dec \
              pipeline/pipeline pipeline/pipeline_enc \
              tf/tf_container tf/tf_pack tf/tf_w6
# (w020: tf_container / tf_pack run once when the weights are loaded; w242: so does tf_w6, the w6
# container decoder: -Oz there is 1.9 KB packed smaller than #pragma GCC optimize("Oz") and costs no time
# that matters (decode ~30 s on the M4 at -O2/-Os, ~50 s at -Oz, once per run); bit_head
# runs every bit once BITLSTM is enabled, so it lives in O2_FILES below)
# (integ: the coding loop is instantiated only in integ/run_hot.cpp, the
# per-bit adapters are in integ/sources_models.cpp and stay -O3)
# gcc only (measured on the x86 host, speed not checked on hot code): no
# alignment padding in the cold files
ifneq ($(shell $(CXX) --version 2>/dev/null | grep -c -E 'GCC|Free Software'),0)
  COLD_ALIGN := -falign-functions=1 -falign-jumps=1 -falign-loops=1 -falign-labels=1
endif
$(foreach f,$(COLD_FILES),$(eval $(BUILD)/obj/$(f).o: CXXFLAGS_FILE += $(COLD_ALIGN)))
$(foreach m,$(COLD_MODULES),$(eval CXXFLAGS_$(m) += $(COLD_ALIGN)))
$(foreach f,$(COLD_FILES),$(eval $(BUILD)/obj/$(f).o: CXXFLAGS_FILE += $(COLD_OPT)))
# Files of hot modules at -O2 (w064): ppmd/ppmd.cpp takes 0.45% of the -e time (gprof, S15v corpus,
# transformer on) and its -O3 extras are ~4 KB of code: packed -1,107 B (S15v, Modal).  The
# transformer (tf_engine ~40% of the time, tf_kernels ~26%), fxcm and the predictor stay -O3.
O2_FILES ?= ppmd/ppmd predictor/bit_head tf/tf_engine
$(foreach f,$(O2_FILES),$(eval $(BUILD)/obj/$(f).o: CXXFLAGS_FILE += -O2))
# The encode/decode loop instantiates branches for several coder paths.
# Size optimization reduces their duplication while preserving the adapters.
$(BUILD)/obj/integ/run_hot.o: CXXFLAGS_FILE += $(COLD_OPT)
# No exceptions / RTTI / unwind tables anywhere (every module and test
# builds this way; the default build is the shipping "noeh" set of
# scripts/pack_build.sh).
NOEH_FLAGS := -fno-exceptions -fno-rtti -fno-asynchronous-unwind-tables -fno-unwind-tables
# Dictionary derivation (dict/derive.cpp, ~110-150 KB) is reached only from
# the -e compressor path (main.cpp CompressE, when no word list is given);
# the generic mode and the decompressor never call it.  DERIVE=0 builds the
# stub instead (-e then needs a dictionary file).
# enwik page-form only. The usual build keeps generic containers and -g/-u.
ENWIK_ONLY ?= 0
ifeq ($(ENWIK_ONLY),1)
  CXXFLAGS_MAIN += -DREFORGE_ENWIK_ONLY
  $(BUILD)/obj/integ/enwik_enc.o $(BUILD)/obj/integ/enwik_dec.o: CXXFLAGS_FILE += -DREFORGE_ENWIK_ONLY
endif
DERIVE ?= 1
ifeq ($(DERIVE),0)
  CXXFLAGS_dict += -DDICT_NO_DERIVE
endif
# Compressor-only translation units (informational: the split itself is computed from the
# reference graph of the linked program, see ENCX_ENTRIES and src/packer/encx.cpp).
ENCX_FILES := integ/generic_enc integ/enwik_enc pipeline/pipeline_enc dict/derive \
              dict/wrt_enc dict/isbn_enc dict/rules_enc dict/article_enc dict/hint_codec \
              pages/enc_xml pages/enc_form pages/enc_order pages/enc_residual \
              census/census_split census/census_lineenc census/census_legacy_enc
encx-list:
	@echo $(foreach f,$(ENCX_FILES),$(BUILD)/obj/$(f).o)
# -c/-C/-d/-D raw coder-stream helpers (stub predictor): HELPER_MODES=1
HELPER_MODES ?= 0
ifneq ($(HELPER_MODES),0)
  CXXFLAGS_MAIN += -DREFORGE_HELPER_MODES
else
  SHIP_EXCLUDE_HELPERS := coder/stub_predictor coder/generic
endif
CXXFLAGS_MAIN += $(COLD_OPT)
# Not part of the shipping binary (tools / experiment code; tests still link them).
SHIP_EXCLUDE ?= predictor/bit_head_tools predictor/sem_lab tf/tf_pack_write tf/tf_tools \
                pages/enc_residual $(SHIP_EXCLUDE_HELPERS)

mod_srcs  = $(wildcard src/$(1)/*.cpp)
mod_objs  = $(patsubst src/%.cpp,$(BUILD)/obj/%.o,$(call mod_srcs,$(1)))
test_mod  = $(firstword $(subst _, ,$(1)))
test_mods = $(sort $(call test_mod,$(1)) $(DEPS_$(call test_mod,$(1))))
test_objs = $(foreach m,$(call test_mods,$(1)),$(call mod_objs,$(m)))

MAIN_OBJS := $(filter-out $(foreach f,$(SHIP_EXCLUDE),$(BUILD)/obj/$(f).o),\
               $(foreach m,$(MODULES),$(call mod_objs,$(m)))) $(BUILD)/obj/main.o

# Build-only GCC feedback for the measured per-bit and transformer translation units.
# Checked-in counters refer to this exact dependency set. Other configurations keep
# the regular build; PGO=use explicitly requests a strict profile compatibility check.
PGO ?= auto
PGO_HOT := integ/run_hot integ/pred integ/sources_models fxcm/fxcm ppmd/ppmd predictor/predictor predictor/mixer predictor/end_stage predictor/bit_head predictor/stages tf/tf_engine tf/tf_kernels tfdriver/tfdriver semcache/semcache
PGO_OBJS := $(addprefix $(BUILD)/obj/,$(addsuffix .o,$(PGO_HOT)))
PGO_MODE := $(PGO)
ifeq ($(PGO),auto)
  PGO_MODE := off
  ifeq ($(shell uname -s -m),Linux x86_64)
    ifeq ($(shell $(CXX) -dumpfullversion 2>/dev/null),13.3.0)
      ifeq ($(strip $(PGO_EXTERNAL_CONFIG) $(filter-out BUILD=% CXX=% PACKER_STUB_CXX=% PGO=auto ISA_GUARD=%,$(MAKEOVERRIDES))),)
        PGO_DEPS := $(sort $(wildcard src/*.h src/*/*.h src/*/*.inc src/*/*.mk) $(addprefix src/,$(addsuffix .cpp,$(PGO_HOT))))
        PGO_SOURCE_SHA := $(firstword $(shell { sed '/[p]go-source-digest/d' Makefile && cat $(PGO_DEPS); } | sha256sum))
        ifeq ($(PGO_SOURCE_SHA),b762bc445e2cdd0c77bb42f64e0a3f1c415bcd235f2ade298f827fb121e3fcef) # pgo-source-digest
          PGO_MODE := use
        else
          $(info GCC feedback disabled: profiled source inputs changed)
        endif
      endif
    endif
  endif
endif
ifneq ($(filter generate use,$(PGO_MODE)),)
  ifeq ($(PGO_MODE),generate)
    ifeq ($(strip $(PROFILE_DIR)),)
      $(error generating GCC feedback requires PROFILE_DIR)
    endif
    PGO_FLAGS := -fprofile-generate=$(abspath $(PROFILE_DIR))
  else
    PROFILE_DIR := $(abspath $(BUILD)/gcda)
    $(PGO_OBJS): $(BUILD)/gcda.ready
$(BUILD)/gcda.ready: src/pgo_profile.tar.gz.b64
	@mkdir -p $(PROFILE_DIR)
	@base64 -d < $< > $@.tar.gz
	@tar -xzf $@.tar.gz -C $(PROFILE_DIR)
	@rm -f $@.tar.gz
	@touch $@
    PGO_FLAGS := -fprofile-use=$(abspath $(PROFILE_DIR)) -Werror=missing-profile -Werror=coverage-mismatch -fno-unroll-loops -fno-peel-loops
  endif
  # GCC keys the profile of a file-local function (static, anonymous namespace, lambda) on the dump
  # name of its object, which contains the build directory.  The profile job builds in build-job, so
  # every other BUILD used to fail with "profile for function ... not found" (-Werror=missing-profile).
  # The dump directory and the profile prefix are pinned to that name; nothing is written there.
  PGO_FLAGS += -fprofile-prefix-path=$(abspath build-job/obj)
  $(PGO_OBJS): CPPFLAGS += $(PGO_FLAGS) -dumpdir build-job/obj/$(dir $*)
endif

# An edit to one profiled source can switch every hot object to the ordinary
# compile flags. Track that transition for incremental builds, even on untouched TUs.
ifeq ($(shell uname -s -m),Linux x86_64)
  ifeq ($(shell $(CXX) -dumpfullversion 2>/dev/null),13.3.0)
    PGO_STAMP := $(BUILD)/obj/pgo-mode.$(PGO_MODE)
    $(PGO_OBJS): $(PGO_STAMP)
$(PGO_STAMP):
	@mkdir -p $(dir $@)
	@rm -f $(BUILD)/obj/pgo-mode.*
	@touch $@
  endif
endif

.PHONY: all test bench benches clean roundtrip encx-list
all: $(BUILD)/reforge

# Function order (w064, GNU ld only): the program is linked twice.  Pass 1 writes the link map
# and ld's default script; `pack gnuorder` chains the .text input sections greedily by shared
# 4-grams of their address-transformed code (src/packer/symorder.cpp), `pack ldscript` puts
# that order at the head of .text in a copy of the default script, and pass 2 links with it.
# The code of every function is the same in both passes (same objects, same LTRANS: only the
# addresses differ), so no coded bit changes.  Measured (S15v ship steps, gcc 13 x86-64, LTO):
# packed 204,716 -> 203,390 B.  LINK_ORDER=0: one plain link.
# Encoder split (w070, SPLIT=1 by default with gcc LTO + GNU ld; SPLIT=0 turns it off): archive9
# carries the packed program cut at the start of the compressor-only segment (SPEC ch.13: the
# packed stream is one sequential code, so its first K bytes decode the image up to Nd and the
# compressor-only rest decodes to zeros).  Link steps:
#   p0  the LTO link with -save-temps (run in $(BUILD)), which keeps the one LTRANS object
#       ($@.p0.ltrans0.ltrans.o: real code, one input section per function and data object
#       through -ffunction-sections -fdata-sections) and ld's default script (--verbose)
#   `pack encx`: the sections that only the entry functions reach (exact reference graph of the
#       object's relocations, src/packer/encx.cpp); objcopy renames them .encx.<name>
#   p1  plain link of the renamed object with the --split script (.encoder_only, the last
#       file-backed PT_LOAD) and a map; `pack gnuorder` orders .text and the block
#   final: plain link with the ordered --split script; `pack guard` checks the image (no
#       reference into the block except to the entries; a violation fails the build)
# A plain link of the LTRANS object is the LTO link (.text/.rodata/.data byte for byte, measured;
# only the order of .dynstr differs), so no coded bit changes.  Entries: the top-level
# compressors, -e (CompressE in main.cpp) and -g (integ::Compress); `pack encx` fails the build
# if one is missing (inlined: mark it noinline).
ifeq ($(ENWIK_ONLY),1)
  ENCX_ENTRIES ?= _ZN12_GLOBAL__N_110UnpackDictEPKcS1_,_ZN12_GLOBAL__N_19CompressEEPKcS1_S1_
endif
ENCX_ENTRIES ?= _ZN12_GLOBAL__N_110UnpackDictEPKcS1_,_ZN12_GLOBAL__N_19CompressEEPKcS1_S1_,_ZN5integ8CompressERKSt6vectorIhSaIhEEPKN4dict10DictionaryERKNS_7OptionsEPS2_PNS_6ReportE
# ENCX_KEEP: compressor-only functions that stay in .text (with what only they reach): the -e/-g
# per-byte coding loop, integ::RunEncode.  Moved into the block it sat at another 64-byte phase and
# -e ran +2.3% [1.7, 3.3] slower (w070 speed batch 1, Modal Zen 3, S15v corpus, tf on); in place it
# keeps HEAD's neighbourhood in the ordered .text.
ENCX_KEEP ?= _ZN5integ9RunEncodeERNS_4PredERKNS_7RunArgsERN5coder10ByteSourceERNS5_8ByteSinkEPNS5_11RunnerStatsE
OBJCOPY ?= objcopy
PLAIN_LINK = $(filter-out -flto -flto-partition=one,$(CXXFLAGS)) $(LDFLAGS)
# Modern x86 glibc startup objects and C23 parser redirects otherwise require
# 2.34/2.38 before main runs. Only the shipping executable uses these bindings.
ifeq ($(shell uname -s -m),Linux x86_64)
  ifneq ($(shell $(CXX) -dM -E -x c++ -include features.h /dev/null 2>/dev/null | grep -c '^.define __GLIBC__ '),0)
    $(BUILD)/reforge: private LDFLAGS += -Wl,--wrap=__libc_start_main,--wrap=__isoc23_strtol,--wrap=__isoc23_strtoull
  endif
endif
ifeq ($(SPLIT_ON),1)
$(BUILD)/reforge: $(MAIN_OBJS) $(BUILD)/pack
	cd $(dir $@) && $(CXX) $(PGO_FLAGS) $(CXXFLAGS) $(LDFLAGS) $(abspath $(MAIN_OBJS)) -o $(notdir $@).p0 $(LDLIBS) \
	  -save-temps -Wl,--verbose > $(notdir $@).p0.ld
	$(BUILD)/pack encx $@.p0.ltrans0.ltrans.o $@.encx $(ENCX_ENTRIES) $(ENCX_KEEP)
	$(OBJCOPY) @$@.encx $@.p0.ltrans0.ltrans.o $@.o
	$(BUILD)/pack ldscript $@.p0.ld - $@.s0.ld --split > /dev/null
	$(CXX) $(PLAIN_LINK) $@.o -o $@.p1 $(LDLIBS) -Wl,-T,$@.s0.ld -Wl,-Map,$@.p1.map
	$(BUILD)/pack sstrip $@.p1 $@.p1.img > /dev/null
	$(BUILD)/pack gnuorder $@.p1.img $@.p1.map $@.order > /dev/null
	$(BUILD)/pack ldscript $@.p0.ld $@.order $@.ld --split > /dev/null
	$(CXX) $(PLAIN_LINK) $@.o -o $@.tmp $(LDLIBS) -Wl,-T,$@.ld -Wl,-Map,$@.map
	$(BUILD)/pack guard $@.tmp $@.map --allow-to $$(cat $@.encx.entries) > $@.guard || { cat $@.guard; exit 1; }
	$(ISA_CHECK) $@.tmp
	mv $@.tmp $@
	@rm -f $@.p0 $@.p0.* $@.p1 $@.p1.img $@.p1.map $@.s0.ld $@.o
else ifeq ($(LINK_ORDER_ON),1)
$(BUILD)/reforge: $(MAIN_OBJS) $(BUILD)/pack
	$(CXX) $(PGO_FLAGS) $(CXXFLAGS) $(LDFLAGS) $(MAIN_OBJS) -o $@.p1 $(LDLIBS) -Wl,-Map,$@.p1.map -Wl,--verbose > $@.p1.ld
	$(BUILD)/pack sstrip $@.p1 $@.p1.img > /dev/null
	$(BUILD)/pack gnuorder $@.p1.img $@.p1.map $@.order > /dev/null
	$(BUILD)/pack ldscript $@.p1.ld $@.order $@.ld > /dev/null
	$(CXX) $(PGO_FLAGS) $(CXXFLAGS) $(LDFLAGS) $(MAIN_OBJS) -o $@ $(LDLIBS) -Wl,-T,$@.ld
	$(ISA_CHECK) $@ || { rm -f $@; exit 1; }
	@rm -f $@.p1 $@.p1.img $@.p1.map $@.p1.ld
else
$(BUILD)/reforge: $(MAIN_OBJS)
	$(CXX) $(PGO_FLAGS) $(CXXFLAGS) $(LDFLAGS) $^ -o $@ $(LDLIBS)
	$(ISA_CHECK) $@ || { rm -f $@; exit 1; }
endif

$(BUILD)/obj/main.o: src/main.cpp $(MK_DEPS)
	@mkdir -p $(dir $@)
	$(CXX) $(CPPFLAGS) $(CXXFLAGS) $(CXXFLAGS_integ) $(CXXFLAGS_MAIN) $(COLD_ALIGN) -c $< -o $@

# Rebuild src/integ (and main) when INTEG_WITH changes: the stamp's name
# carries a checksum of the defines.
INTEG_STAMP := $(BUILD)/obj/integ/defs.$(shell echo "$(INTEG_DEFS)" | cksum | cut -d' ' -f1)
$(call mod_objs,integ) $(BUILD)/obj/main.o: $(INTEG_STAMP)
$(INTEG_STAMP):
	@mkdir -p $(dir $@)
	@rm -f $(BUILD)/obj/integ/defs.*
	@touch $@

$(BUILD)/obj/%.o: src/%.cpp $(MK_DEPS)
	@mkdir -p $(dir $@)
	$(CXX) $(CPPFLAGS) $(CXXFLAGS) $(CXXFLAGS_$(firstword $(subst /, ,$*))) $(CXXFLAGS_FILE) -c $< -o $@

.SECONDEXPANSION:
$(BUILD)/tests/%: tests/%.cpp $$(call test_objs,$$*) $(MK_DEPS)
	@mkdir -p $(dir $@)
	$(CXX) $(CPPFLAGS) $(CXXFLAGS) $(CXXFLAGS_$(call test_mod,$*)) $< $(call test_objs,$*) -o $@ $(LDFLAGS) $(LDLIBS)

$(BUILD)/coder_loop_bench: bench/coder_loop_bench.cpp $(call mod_objs,coder)
	@mkdir -p $(dir $@)
	$(CXX) $(CPPFLAGS) $(CXXFLAGS) $^ -o $@ $(LDFLAGS) $(LDLIBS)

bench: $(BUILD)/coder_loop_bench $(BUILD)/reforge

# Integration round trips + edge cases (tests/integ_roundtrip.sh).
roundtrip: $(BUILD)/reforge
	sh tests/integ_roundtrip.sh

benches:
	-@for t in $(BENCHES); do $(MAKE) --no-print-directory -k $(BUILD)/tests/$$t || echo "BUILD-FAIL $$t"; done

# Every tests/<module>_*.cpp with its own main is a test (AGENTS.md), except
# tests/*_bench.cpp, which `make benches` builds but nobody runs automatically.
TESTS   := $(sort $(basename $(notdir $(filter-out %_bench.cpp,$(wildcard tests/$(T)*.cpp)))))
BENCHES := $(sort $(basename $(notdir $(wildcard tests/*_bench.cpp))))

test:
	@mkdir -p $(BUILD); $(MAKE) --no-print-directory $(BUILD)/reforge >$(BUILD)/reforge.build.log 2>&1 || \
	  echo "note: build/reforge does not build (see $(BUILD)/reforge.build.log)"
	@pass=0; fail=0; failed=""; \
	for t in $(TESTS); do \
	  if ! $(MAKE) --no-print-directory $(BUILD)/tests/$$t >$(BUILD)/$$t.build.log 2>&1; then \
	    echo "BUILD-FAIL $$t (see $(BUILD)/$$t.build.log)"; fail=$$((fail+1)); failed="$$failed $$t"; continue; \
	  fi; \
	  start=$$(date +%s); \
	  if ./$(BUILD)/tests/$$t >$(BUILD)/$$t.log 2>&1; then \
	    echo "PASS       $$t ($$(( $$(date +%s) - start )) s)"; pass=$$((pass+1)); \
	  else \
	    echo "FAIL       $$t (exit $$?, see $(BUILD)/$$t.log)"; fail=$$((fail+1)); failed="$$failed $$t"; \
	  fi; \
	done; \
	echo "tests: $$pass passed, $$fail failed$$failed"; \
	test $$fail -eq 0

clean:
	rm -rf $(BUILD)/obj $(BUILD)/tests $(BUILD)/reforge $(BUILD)/reforge.ld $(BUILD)/reforge.order $(BUILD)/coder_loop_bench $(BUILD)/*.log

-include $(shell find $(BUILD)/obj $(BUILD)/tests -name '*.d' 2>/dev/null)
