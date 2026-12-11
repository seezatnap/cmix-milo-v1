#!/bin/sh
# src/packer/tools/isa_guard.sh - fail if x86-64 code uses instructions whose results or availability depend on
# the CPU the shipped program meets (w282).  Build time only: nothing of this reaches comp9 / archive9.
#
#   sh src/packer/tools/isa_guard.sh FILE...     ELF executables or objects; exit 0 clean, 1 forbidden code, 2 no check
#
# The prize machine is not ours (an Intel laptop decided a 2026 submission): encoder and decoder must get
# bit-identical arithmetic on any x86-64-v3 CPU.  Forbidden:
#   avx512  any EVEX-encoded instruction (first opcode byte 0x62 after the prefixes; in 64-bit mode 0x62 is
#           only EVEX), a 512-bit %zmm register or a mask register %k0-%k7: AVX-512 is absent on most
#           client CPUs (Alder Lake and later have it fused off), so the program would stop with SIGILL
#   vnni    vpdp* dot products, and any instruction objdump marks {vex}/{vex3}: the VEX forms of EVEX-era
#           opcodes (AVX-VNNI, AVX-IFMA, AVX-NE-CONVERT) exist on some CPUs only
#   recip   (v)rcp* / (v)rsqrt* (rcpps rcpss rsqrtps rsqrtss and the AVX-512 rcp14 / rsqrt14 forms):
#           reciprocal ESTIMATES, specified only to 1.5 * 2^-12; Intel and AMD return different bits,
#           so a probability computed with one desynchronises the arithmetic decoder on another
# Reforge avoids all of this by construction (-march=x86-64-v3, -ffp-contract=off, no -ffast-math, explicit
# divides): the guard catches a regression (a per-module -march, a target attribute, -mrecip, a compiler
# upgrade).  It reads the disassembly of the executable sections (objdump -d, binutils on the build host)
# and fails closed: no objdump, an objdump error, or no instruction parsed is exit 2.
# OBJDUMP=<tool> picks another disassembler (llvm-objdump prints the same fields).
OBJDUMP=${OBJDUMP:-objdump}
[ $# -gt 0 ] || { echo "usage: $0 FILE..." >&2; exit 2; }
command -v "$OBJDUMP" > /dev/null 2>&1 || { echo "isa_guard: no $OBJDUMP on this host: cannot check $*" >&2; exit 2; }
st=0
for f in "$@"; do
  dis=$("$OBJDUMP" -d -w "$f" 2>&1) || { printf 'isa_guard: %s -d %s failed:\n%s\n' "$OBJDUMP" "$f" "$dis" | head -5 >&2; exit 2; }
  printf '%s\n' "$dis" | awk -v file="$f" '
    function hit(cat, where) {
      n[cat]++
      if (n[cat] <= 3) ex[cat] = ex[cat] "    " where "\n"
    }
    # instruction lines: "  401000:\t62 f1 7c 48 10 00 \tvmovups (%rax),%zmm0" (GNU objdump -w) or
    # "  401000: 62 f1 7c 48 10 00   \tvmovups\t(%rax), %zmm0" (llvm-objdump); symbol lines have no ":" there
    match($0, /^ *[0-9a-f]+:/) {
      addr = substr($0, 1, RLENGTH); sub(/^ */, "", addr)
      rest = substr($0, RLENGTH + 1)
      k = split(rest, fld, "\t")
      i = 1
      while (i <= k && fld[i] ~ /^ *$/) i++
      if (i > k) next
      bytes = fld[i]
      insn = ""
      for (j = i + 1; j <= k; j++) insn = insn " " fld[j]
      if (insn ~ /^ *$/) next                       # bytes only (a wrapped line, padding)
      insns++
      t = tolower(insn)
      gsub(/<[^>]*>/, "", t)                        # symbol names: <rcp_table+0x8>
      sub(/#.*/, "", t)                             # comments: "# 402000 <x>"
      gsub(/[ ,]+/, " ", t)
      line = addr " " bytes "|" t
      if (t ~ /\(bad\)/) { bad++; next }
      # first opcode byte after legacy / segment / REX prefixes
      nb = split(bytes, b, " ")
      for (j = 1; j <= nb && b[j] ~ /^(26|2e|36|3e|64|65|66|67|f0|f2|f3|4[0-9a-f])$/; j++) ;
      if (j <= nb && b[j] == "62") hit("avx512", "EVEX      " line)
      if (t ~ /%zmm[0-9]/) hit("avx512", "zmm       " line)
      if (t ~ /%k[0-7]([^0-9]|$)/) hit("avx512", "mask reg  " line)
      if (t ~ /\{evex\}/) hit("avx512", "{evex}    " line)
      if (t ~ /\{vex3?\}/) hit("vnni", "{vex}     " line)
      if (t ~ /(^|[ }])vpdp[a-z]+/) hit("vnni", "vpdp*     " line)
      if (t ~ /(^|[ }])v?r(cp|sqrt)[0-9a-z]*( |$)/) hit("recip", "estimate  " line)
    }
    END {
      if (insns == 0) { printf "isa_guard: %s: no instructions parsed (objdump output format?)\n", file > "/dev/stderr"; exit 2 }
      bad_cats = 0
      split("avx512 vnni recip", cats, " ")
      for (c = 1; c <= 3; c++) if (n[cats[c]] > 0) {
        if (!bad_cats) printf "isa_guard: FAIL %s: forbidden x86 instructions (see src/packer/tools/isa_guard.sh)\n", file > "/dev/stderr"
        bad_cats++
        printf "  %s: %d\n%s", cats[c], n[cats[c]], ex[cats[c]] > "/dev/stderr"
      }
      if (bad_cats) exit 1
      printf "isa_guard: %s: %d instructions, no AVX-512 / VNNI / reciprocal estimate%s\n", file, insns,
             bad ? sprintf(" (%d undecodable, not judged)", bad) : ""
    }'
  rc=$?
  [ $rc -gt $st ] && st=$rc
done
# The unpacked program is the dynamic ELF inside both packed files. Section
# headers are still present here; the freestanding stub objects have no needs.
for file do
  case "$file" in *.o) continue;; esac
  versions=$(LC_ALL=C readelf --version-info --wide "$file") || exit 2
  if ! printf '%s\n' "$versions" | awk '
      /Name: (GLIBC_|GLIBCXX_)/ {
        for (i=1; i<=NF; i++) if ($i=="Name:") {
          name=$(i+1); if (name !~ /^(GLIBC_|GLIBCXX_)/) continue
          v=name; sub(/^[^_]+_/, "", v); split(v, n, ".")
          too_new = name ~ /^GLIBC_/ ? n[1]+0>2 || (n[1]+0==2 && (n[2]+0>31 || (n[2]+0==31 && n[3]+0>0))) : \
                     n[1]+0>3 || (n[1]+0==3 && (n[2]+0>4 || (n[2]+0==4 && n[3]+0>28)))
          if (v !~ /^[0-9]+(\.[0-9]+)+$/ || too_new) {
            print "ABI guard: Focal cannot provide " name > "/dev/stderr"; bad=1
          }
        }
      } END { exit bad }'; then st=1; fi
done
exit $st
