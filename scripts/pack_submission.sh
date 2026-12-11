#!/usr/bin/env bash
# scripts/pack_submission.sh - emit a HutterPrizeJudgingAssistant entry directory
# containing entry.env and comp9.tar.gz directly from this repository.
#
# Usage:
#   bash scripts/pack_submission.sh OUT_DIR [--archive PATH]
set -euo pipefail

if [ $# -lt 1 ]; then
  echo "Usage: $0 OUT_DIR [--archive PATH]" >&2
  exit 2
fi

OUT_DIR=$1
shift
ARCHIVE_SRC=""
while [ $# -gt 0 ]; do
  case "$1" in
    --archive) ARCHIVE_SRC=$2; shift 2 ;;
    *) echo "Unknown option: $1" >&2; exit 2 ;;
  esac
done

REPO=$(cd "$(dirname "$0")/.." && pwd)
STAGE=$(mktemp -d "${TMPDIR:-/tmp}/cmix-milo-pkg.XXXXXX")
trap 'rm -rf "$STAGE"' EXIT

PKG="$STAGE/cmix-milo-1.0"
mkdir -p "$PKG/scripts" "$PKG/frozen"
cp "$REPO/Makefile" "$REPO/LICENSE" "$REPO/NOTICE.md" "$REPO/README.md" \
   "$REPO/install.sh" "$REPO/build.sh" "$REPO/comp9.args" "$PKG/"
cp "$REPO/scripts/bundle.py" "$PKG/scripts/"
cp -R "$REPO/src" "$PKG/src"
find "$PKG/src" \( -name '*.o' -o -name '*.d' -o -name '*.orig' -o -name '.DS_Store' \) -delete
cp "$REPO/frozen/"*.c5 "$REPO/frozen/enwik9.hints" "$PKG/frozen/"

mkdir -p "$OUT_DIR"
cp "$REPO/entry.env" "$OUT_DIR/entry.env"
COPYFILE_DISABLE=1 tar --no-xattrs -C "$STAGE" -czf "$OUT_DIR/comp9.tar.gz" cmix-milo-1.0 2>/dev/null \
  || COPYFILE_DISABLE=1 tar -C "$STAGE" -czf "$OUT_DIR/comp9.tar.gz" cmix-milo-1.0

if [ -n "$ARCHIVE_SRC" ]; then
  cp "$ARCHIVE_SRC" "$OUT_DIR/archive9"
  chmod 755 "$OUT_DIR/archive9"
fi

echo "Packaged Hutter Prize submission in $OUT_DIR:"
ls -lh "$OUT_DIR"
