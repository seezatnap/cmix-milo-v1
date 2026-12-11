# src/fxcm/module.mk - per-file build flags of the fxcm text model (code size).
#
# Hot (per bit): fxcm.cpp at the global -O3; with gcc, complete loop peeling is disabled
#                (--param max-completely-peeled-insns=0): it doubled fxcm.o (43 -> 25 KB)
#                by unrolling small constant-trip loops; the one loop where it mattered (the
#                AVX2 4-row dot product) is written out by hand.
# Per byte:      fxcm_parse.cpp at -Os (instructions/bit +0.3% with clang; 42 -> 28 KB gcc).
# Cold:          fxcm_init.cpp, fxcm_tables.cpp, fxcm_stem.cpp at COLD_OPT (construction, table
#                generation, the stemmer which runs once per word).
# Debug-only:    debug/fxcm_debug.cpp is outside the module wildcard and never linked.
# The module builds with -fno-exceptions -fno-rtti -fno-asynchronous-unwind-tables.
#
# `override`: these must survive CXXFLAGS_fxcm=... / CXXFLAGS_FILE=... given on the make
# command line (scripts/pack_build.sh and gccsize do that); the per-file flags go into
# CXXFLAGS_FILE, which the compile rule puts last (after -O3).
override CXXFLAGS_fxcm += -fno-exceptions -fno-rtti -fno-asynchronous-unwind-tables
FXCM_IS_GCC := $(if $(findstring clang,$(shell $(CXX) --version 2>/dev/null)),,1)
ifeq ($(FXCM_IS_GCC),1)
$(BUILD)/obj/fxcm/fxcm.o: override CXXFLAGS_FILE += --param max-completely-peeled-insns=0
endif
$(BUILD)/obj/fxcm/fxcm_parse.o: override CXXFLAGS_FILE += -Os
# w028: the cold files at the Makefile's COLD_OPT (-Oz: fxcm_init 17.3 -> 11.9 KB arm64)
$(BUILD)/obj/fxcm/fxcm_init.o $(BUILD)/obj/fxcm/fxcm_tables.o $(BUILD)/obj/fxcm/fxcm_stem.o: override CXXFLAGS_FILE += $(COLD_OPT)
