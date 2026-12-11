# src/dict/module.mk - build flags of the dictionary module (code size).
#
# The whole module is cold (one-time transforms; the rule view runs a few calls per stream
# byte next to the model's per-byte cost) and is compiled at -Os through COLD_MODULES.
# It has no throw/try and needs no RTTI, so it builds without exception tables:
# -fno-exceptions -fno-rtti -fno-asynchronous-unwind-tables -fno-unwind-tables (in the
# default build these tables are ~12 KB of dict's file bytes).
#   decompressor side: dictionary.cpp wrt_dec.cpp isbn_dec.cpp rules_dec.cpp
#   compressor only:   wrt_enc.cpp isbn_enc.cpp rules_enc.cpp article_enc.cpp
#   tool only:         derive.cpp (linked only if DeriveDictionary is called; src/main.cpp's
#                      "-e -" path calls it -- build with -DDICT_NO_DERIVE for a stub)
# No `override` on purpose: with it GNU make ignores the Makefile's later plain
# `CXXFLAGS_dict += -Os` (COLD_MODULES) and dict silently builds at -O3 (measured +29 KB).
# A CXXFLAGS_dict=... on the make command line (pack_build.sh, gccsize's noeh set) replaces
# this, and those already carry the same flags.
CXXFLAGS_dict += -fno-exceptions -fno-rtti -fno-asynchronous-unwind-tables -fno-unwind-tables
