#!/usr/bin/env bash
set -euo pipefail
WORK="$(pwd)"
if [ -f /entry/Makefile ]; then
  SRC_ORIGIN="/entry"
else
  SRC_ORIGIN="$(cd "$(dirname "$0")" && pwd)"
fi
SRC="$WORK/.build-src"
rm -rf "$SRC"
mkdir -p "$SRC"
cp -a "$SRC_ORIGIN/Makefile" "$SRC_ORIGIN/src" "$SRC_ORIGIN/scripts" "$SRC_ORIGIN/frozen" "$SRC/"
for f in LICENSE NOTICE.md; do
  [ -f "$SRC_ORIGIN/$f" ] && cp -a "$SRC_ORIGIN/$f" "$SRC/"
done
cd "$SRC"

JOBS="$(nproc 2>/dev/null || echo 2)"
make -j"$JOBS" CXX=g++ PACKER_STUB_CXX=g++ BUILD=build-hutter build-hutter/reforge
make -j1 CXX=g++ PACKER_STUB_CXX=g++ BUILD=build-hutter build-hutter/pack build-hutter/packer/stage1.bin

strip -s -R .comment -R .note.gnu.build-id -R .note.ABI-tag -R .note.gnu.property -R .note.package \
  -o build-hutter/reforge.strip build-hutter/reforge
./build-hutter/pack sstrip build-hutter/reforge.strip build-hutter/reforge.sstrip
./build-hutter/pack pack build-hutter/packer/stage1.bin build-hutter/reforge.sstrip build-hutter/reforge.packed --nosplit
chmod 755 build-hutter/reforge.packed

python3 scripts/bundle.py comp9 build-hutter/reforge.packed frozen/enwik9.hints "frozen/weights-poc8m_w2048_tf2t3_pruned_v5k_w6.c5" \
  --archive-dict no --dict-form block --pack-tool build-hutter/pack -o "$WORK/comp9"
chmod 755 "$WORK/comp9"
python3 scripts/bundle.py info "$WORK/comp9"

cd "$WORK"
rm -rf "$SRC"
