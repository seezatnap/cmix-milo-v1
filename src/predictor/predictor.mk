# predictor.mk - build fragment for src/predictor (include from the top-level
# Makefile, or use standalone:  make -f src/predictor/predictor.mk test).
#
# Determinism contract: every file of this module must be compiled with
# -ffp-contract=off and WITHOUT -ffast-math (simd.h refuses fast-math).  All
# fused operations are explicit (simd::Fma / std::fma), so the NEON, AVX2 and
# scalar builds compute identical probabilities.  On x86-64 build with
# -mavx2 -mfma (otherwise the scalar fallback is used, same results, slower).
#
# Compile-time switches (all deterministic and identical across back ends):
#   -DPRED_SIMD_SCALAR=1   force the scalar back end (reference / debugging)
#   -DPRED_WEIGHTS_F16=1   layer-0 weights stored as IEEE half with
#                          deterministic stochastic rounding: half the weight
#                          memory and traffic; changes the coded bits (ladder
#                          total equal: 101,752 bytes); slower on M4 (update
#                          4x), meant for memory-bound hosts (measure there)
#   -DPRED_CENSUS_VZ       the census sign rule (default off: it predicts control
#                          bytes of the census legacy transform, CENSUS_LEGACY)
#   -DPRED_NO_ZERO_SKIP=1  dense bank loops (the default skips the exactly-zero
#                          inactive text-model tail; bit-identical either way)
#   -DPRED_EXPERIMENT_ENV  experiment builds only: env PRED_LEARN_SKIP and
#                          PRED_PPMD_LIM change the coded bits; never ship
# Runtime diagnostics: env PRED_STATS=1 prints zero-input, record, |error|
# and per-section timing statistics at exit (does not change the output).

PRED_DIR      ?= src/predictor
PRED_BUILD    ?= build/predictor
# hot (per bit / per byte):
PRED_HOT      := $(PRED_DIR)/predictor.cpp $(PRED_DIR)/mixer.cpp $(PRED_DIR)/stages.cpp \
                 $(PRED_DIR)/bit_head.cpp $(PRED_DIR)/end_stage.cpp $(PRED_DIR)/census_vz.cpp \
                 $(PRED_DIR)/detmath.cpp $(PRED_DIR)/slot.cpp
# cold (start-up / tables / loaders; fine at -Os):
PRED_COLDSRC  := $(PRED_DIR)/predictor_init.cpp $(PRED_DIR)/bit_head_init.cpp $(PRED_DIR)/sigmoid.cpp
# not needed by the shipping binary: tool/test loaders, the trace (empty
# unless -DPRED_BITHEAD_TRACE), the SEMCACHE lab (empty unless -DPRED_SEMLAB)
PRED_TOOLSRC  := $(PRED_DIR)/bit_head_tools.cpp $(PRED_DIR)/bit_head_trace.cpp $(PRED_DIR)/sem_lab.cpp
PRED_SRCS     := $(PRED_HOT) $(PRED_COLDSRC) $(PRED_TOOLSRC)
PRED_OBJS     := $(patsubst $(PRED_DIR)/%.cpp,$(PRED_BUILD)/%.o,$(PRED_SRCS))

UNAME_M       := $(shell uname -m)
ifeq ($(UNAME_M),x86_64)
PRED_ARCH     ?= -mavx2 -mfma -mf16c
else
PRED_ARCH     ?=
endif
CXX           ?= c++
PRED_CXXFLAGS ?= -std=c++17 -O2 -ffp-contract=off -fno-fast-math $(PRED_ARCH) -Wall -Wextra

$(PRED_BUILD)/%.o: $(PRED_DIR)/%.cpp $(wildcard $(PRED_DIR)/*.h)
	@mkdir -p $(PRED_BUILD)
	$(CXX) $(PRED_CXXFLAGS) -c $< -o $@

$(PRED_BUILD)/libpredictor.a: $(PRED_OBJS)
	ar rcs $@ $^

$(PRED_BUILD)/predictor_%: tests/predictor_%.cpp $(PRED_BUILD)/libpredictor.a tests/predictor_mocks.h
	$(CXX) $(PRED_CXXFLAGS) $< $(PRED_BUILD)/libpredictor.a -o $@

predictor-tests: $(PRED_BUILD)/predictor_unit $(PRED_BUILD)/predictor_e2e $(PRED_BUILD)/predictor_bench

test: predictor-tests
	$(PRED_BUILD)/predictor_unit
	$(PRED_BUILD)/predictor_e2e

.PHONY: predictor-tests test
