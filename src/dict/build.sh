#!/bin/sh
# Builds the dict module, its tools and tests into build/ (with the experimental derivation
# options, -DDICT_DERIVE_EXPERIMENTS; the project Makefile builds the shipped subset).
#   src/dict/build.sh            optimised build
#   DEBUG=1 src/dict/build.sh    -O1 -g with sanitizers
set -e
ROOT=$(cd "$(dirname "$0")/../.." && pwd)
OUT="$ROOT/build"
mkdir -p "$OUT/dict"
CXX=${CXX:-c++}
if [ -n "$DEBUG" ]; then
  FLAGS="-std=c++17 -O1 -g -fsanitize=address,undefined -Wall -Wextra -DDICT_DERIVE_EXPERIMENTS"
else
  FLAGS="-std=c++17 -O2 -Wall -Wextra -DDICT_DERIVE_EXPERIMENTS"
fi
SRCS="dictionary wrt_dec isbn_dec rules_dec wrt_enc isbn_enc rules_enc article_enc derive"
OBJS=""
for s in $SRCS; do
  $CXX $FLAGS -c "$ROOT/src/dict/$s.cpp" -o "$OUT/dict/$s.o" &
  OBJS="$OBJS $OUT/dict/$s.o"
done
wait
rm -f "$OUT/dict/libdict.a"
ar rcs "$OUT/dict/libdict.a" $OBJS
for t in dict_build dict_tool dict_bench; do
  $CXX $FLAGS -I"$ROOT/src/dict" "$ROOT/src/dict/tools/$t.cpp" "$OUT/dict/libdict.a" -o "$OUT/$t" &
done
for t in "$ROOT"/tests/dict_*.cpp; do
  [ -f "$t" ] || continue
  b=$(basename "$t" .cpp)
  $CXX $FLAGS -I"$ROOT/src/dict" "$t" "$OUT/dict/libdict.a" -o "$OUT/$b" &
done
wait
echo "built into $OUT"
