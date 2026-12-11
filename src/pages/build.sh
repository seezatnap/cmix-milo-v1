#!/bin/sh
# Builds the page subsystem tests into build/pages (no other dependencies).
set -e
cd "$(dirname "$0")/../.."
mkdir -p build/pages
rm -f build/pages/*.o
CXX=${CXX:-clang++}
FLAGS="-std=c++17 -O2 -Wall -Wextra ${EXTRA:-}"
for f in util dec_form automata idexclude enc_xml enc_form enc_order enc_residual native; do
  $CXX $FLAGS -c src/pages/$f.cpp -o build/pages/$f.o
done
for t in pages_roundtrip pages_unit pages_stats_bench pages_hash; do
  [ -f tests/$t.cpp ] && $CXX $FLAGS tests/$t.cpp $(for f in util dec_form automata idexclude enc_xml enc_form enc_order enc_residual native; do echo build/pages/$f.o; done) -o build/pages/$t
done
echo built
