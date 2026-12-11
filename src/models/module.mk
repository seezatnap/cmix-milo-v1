# src/models/module.mk - build flags of the cmix-derived context-model layer (code size).
#
# Hot (per bit):  model_layer.cpp, word_label.cpp stay at the global -O3.
# Per byte:       model_byte.cpp (byte step: hashes, prefetches) stays -O3 (at -Os it
#                 retires +1.7% instructions per bit); model_parse.cpp (bracket and grammar
#                 parsers, no measurable cost) and page_contexts.cpp (fxcm-side trackers,
#                 allocation) at -Os.
# Cold:           model_init.cpp (construction, tables) at the Makefile's COLD_OPT (-Oz, w028).
# The module builds with -fno-exceptions -fno-rtti and without unwind tables (errors exit
# with E40). `override` keeps these when CXXFLAGS_models is given on the make command line.
override CXXFLAGS_models += -fno-exceptions -fno-rtti -fno-asynchronous-unwind-tables -fno-unwind-tables
$(BUILD)/obj/models/model_byte.o $(BUILD)/obj/models/model_parse.o $(BUILD)/obj/models/page_contexts.o: CXXFLAGS_models += -Os
$(BUILD)/obj/models/model_init.o: CXXFLAGS_models += $(COLD_OPT)
# w020: model_layer.cpp and word_label.cpp at -O2: clang's -O3 extras (loop unswitching, larger
# inlining) made them 1.9x / 4.6x larger (text 9.4 -> 4.9 KB, 22.0 -> 4.8 KB; with gcc the build
# shrinks too) for no measurable speed (T0-size timing, instructions and cycles within +-0.5%:
# work/w020/NOTES.md).
$(BUILD)/obj/models/model_layer.o $(BUILD)/obj/models/word_label.o: CXXFLAGS_models += -O2
