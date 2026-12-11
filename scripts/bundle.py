#!/usr/bin/env python3
"""bundle.py - build and inspect the shipped files comp9 and archive9 (layout: src/coder/bundle.h).

    comp9:    program | dictionary | weights           | u32 dict, u32 weights, tag 'C' (archive9 without the
                                                         dictionary), 'E' (archive9 with it) or 'P' (as 'C', the
                                                         dictionary block packed: see packdict)
    archive9: program | weights | payload              | u32 weights, u32 payload, tag 'A'
              program | weights | dictionary | payload | u32 weights, u32 dict, u32 payload, tag 'D'

Sizes are u32 little endian, in file order, followed by the tag byte; the program part is what is left in
front.  An independent implementation of the program's own reader and writer (src/coder/bundle.cpp): the
archive9 that `wrap` writes is byte-identical to the one comp9 writes after compressing.

  bundle.py comp9 PROGRAM DICT WEIGHTS --archive-dict yes|no [--dict-form packed|raw|block] [--packer R] -o comp9
        PROGRAM: the packed program (or any bundle: its program part is taken); packed without its split
        (`pack pack --nosplit`), it gets the split from `pack resplit` (--pack-tool, default `pack` beside
        PROGRAM), so archive9 carries the cut decompressor (w070).  --archive-dict: does the
        archive9 this comp9 writes carry the dictionary (yes while the decompressor needs the transformer's
        pairing dictionary as a file; no once it takes it from slot 1 of the stream).  --dict-form (w055):
        packed (default with --archive-dict no): DICT is packed as packdict does, with the program R (default
        PROGRAM itself, so it must run on this host), tag 'P'; raw (default with --archive-dict yes): DICT as
        it is, tag 'C' / 'E'; block: DICT is a block written by packdict, tag 'P'.  A packed comp9 writes the
        archive9 of the raw one, byte for byte. For a known input, --corpus PATH (default: ./enwik9 when
        present) also tries deriving the dictionary from that corpus and a hint block. A bundle using hints
        requires that corpus at run time. With no corpus the packed block is self-contained for any input.
        --dict-form block accepts an existing packed or hint block without repacking.
  bundle.py packdict REFORGE DICT [--weights W] [--try pipeline+tf,pipeline,generic] -o BLOCK
        the dictionary file in packed form, made with the program REFORGE (any build of the same source: the
        coded bytes do not depend on the platform) and the transformer weights W.  Candidates: the -e payload
        of a one-page document coded with DICT (the dictionary travels in its slot 1; only if DICT is a word
        list in canonical form, one word per line: comp9 restores it as that text), with and without the
        transformer, and the generic container (-g) of the file itself (any file).  The smallest of those named
        in --try (default: all) is kept and checked by decoding it with REFORGE -x.  The runs get a clean
        environment (no REFORGE_* switches from the caller).
  bundle.py wrap COMP9 PAYLOAD -o archive9
        archive9 from an EXISTING payload (the bare output of `reforge -e`), without recompressing: the
        decompressor part, weights and dictionary come from COMP9, exactly as comp9 itself would write them
  bundle.py info FILE...                     layout, sizes and sha256 of each part
  bundle.py extract FILE PART -o OUT         PART: program, dict, weights, payload
"""
import argparse
import hashlib
import os
import struct
import sys

HEAD = 144
TAGS = {b"C": ("dict", "weights"), b"E": ("dict", "weights"), b"P": ("dict", "weights"),
        b"A": ("weights", "payload"), b"D": ("weights", "dict", "payload")}


def parse(data: bytes):
    """dict part -> (offset, length), plus 'tag'; None if data is no bundle (same checks as bundle.cpp)"""
    n = len(data)
    if n < HEAD + 13:
        return None
    tag = data[-1:]
    if tag not in TAGS:
        return None
    names = TAGS[tag]
    k = len(names)
    sizes = struct.unpack("<%dI" % k, data[n - 1 - 4 * k:n - 1])
    if sum(sizes) + 4 * k + 1 + HEAD > n:
        return None
    prog = n - 1 - 4 * k - sum(sizes)
    elf = data[:4] == b"\x7fELF"
    if not elf and data[:4] != b"\xcf\xfa\xed\xfe":
        return None
    if elf and data[56] == 1 and data[57] == 0:
        off, clen = struct.unpack_from("<II", data, 120)
        if off + clen != prog:
            return None
    parts = {"tag": tag.decode(), "program": (0, prog)}
    o = prog
    for name, s in zip(names, sizes):
        parts[name] = (o, s)
        o += s
    return parts


def program_of(data: bytes) -> bytes:
    p = parse(data)
    if p is None:
        return data
    o, s = p["program"]
    return data[o:o + s]


def derive_decompressor(prog: bytes) -> bytes:
    """the decompressor form of a packed program (container.cpp DeriveDecompressor)"""
    b = bytearray(prog)
    n = len(b)
    if n < 144 or b[:4] != b"\x7fELF" or b[56] != 1 or b[57] != 0:
        return bytes(b)
    off, clen, dlen, img, split, k = struct.unpack_from("<6I", b, 120)
    if off == 0 or k == 0 or off + clen != n or k > clen or split == 0 or split >= img:
        return bytes(b)
    struct.pack_into("<II", b, 124, k, split)
    return bytes(b[:off + k])


def with_split(prog: bytes, tool: str, where: str):
    """w070: a packed program packed without its split (`pack pack --nosplit`) whose image has the
    compressor-only segment gets Nd and K in its header from `pack resplit` (the bytes `pack pack` writes
    without --nosplit; only header fields 4 and 5 change), so that its decompressor form is the cut one.
    Returns (program, note)."""
    import subprocess
    if len(prog) < 144 or prog[:4] != b"\x7fELF" or prog[56] != 1 or prog[57] != 0:
        return prog, "not a packed program"
    _, _, _, img, split, _ = struct.unpack_from("<6I", prog, 120)
    if split and split < img:
        return prog, "split already in the header"
    if not tool or not os.path.exists(tool):
        return prog, "no split: no pack tool (--pack-tool)"
    src, dst = (os.path.join(where, ".bundle-resplit" + x) for x in (".in", ".out"))
    open(src, "wb").write(prog)
    try:
        r = subprocess.run([tool, "resplit", src, dst], capture_output=True, text=True)
        if r.returncode == 3:
            return prog, "no split in the image (" + r.stderr.strip() + ")"
        if r.returncode != 0:
            raise SystemExit("bundle.py: pack resplit failed: " + (r.stderr or r.stdout).strip())
        out = open(dst, "rb").read()
    finally:
        for f in (src, dst):
            if os.path.exists(f):
                os.unlink(f)
    if len(out) != len(prog) or out[:136] != prog[:136] or out[144:] != prog[144:]:
        raise SystemExit("bundle.py: pack resplit changed more than the split fields")
    return out, r.stdout.strip()


def part(data: bytes, p, name: str) -> bytes:
    o, s = p[name]
    return data[o:o + s]


def write(path: str, chunks):
    tmp = path + ".tmp"
    with open(tmp, "wb") as f:
        for c in chunks:
            f.write(c)
    os.replace(tmp, path)
    os.chmod(path, 0o755)


def u32(x: int) -> bytes:
    if x >= 1 << 32:
        raise SystemExit("block too large for the trailer (4 GiB)")
    return struct.pack("<I", x)


def hint_dict(corpus, dictionary, where):
    import shlex
    import subprocess
    import tempfile
    from pathlib import Path

    if not os.path.isfile(corpus):
        raise SystemExit(f"bundle.py: corpus not found: {corpus}")
    src = Path(__file__).resolve().parent.parent / "src"
    with tempfile.TemporaryDirectory(prefix="dict-hints.", dir=where) as tmp:
        tool = Path(tmp) / "writer"
        output = Path(tmp) / "hints"
        build = shlex.split(os.environ.get("CXX_FOR_BUILD", "c++")) + [
                 "-std=c++17", "-Os", "-DDICT_HINT_WRITER",
                 "-I" + str(src), str(src / "dict/hint_codec.cpp"), "-o", str(tool)]
        try:
            subprocess.run(build, check=True)
            subprocess.run([str(tool), corpus, dictionary, str(output)], check=True)
        except (OSError, subprocess.CalledProcessError) as exc:
            print(f"dictionary hints unavailable ({exc}); using packed block", file=sys.stderr)
            return None
        return output.read_bytes()


def cmd_comp9(a):
    prog = program_of(open(a.program, "rb").read())
    tool = a.pack_tool if a.pack_tool is not None else os.path.join(os.path.dirname(os.path.abspath(a.program)), "pack")
    prog, note = with_split(prog, tool, os.path.dirname(os.path.abspath(a.o)))
    dec = derive_decompressor(prog)
    print(f"program {len(prog)} B, decompressor form {len(dec)} B ({note})")
    dic = open(a.dict, "rb").read()
    w = open(a.weights, "rb").read()
    tag = b"E" if a.archive_dict == "yes" else b"C"
    form = a.dict_form or ("raw" if tag == b"E" else "packed")
    if form != "raw":
        if tag == b"E":
            raise SystemExit("bundle.py: a packed dictionary block means an archive9 without the dictionary "
                             "(--archive-dict no)")
        if form == "packed":
            outdir = os.path.dirname(os.path.abspath(a.o))
            packed, _ = pack_dict(a.packer or a.program, dic, a.weights, TRIES, outdir)
            corpus = a.corpus
            if corpus is None and os.path.isfile("enwik9"):
                corpus = "enwik9"
            if corpus and canonical(dic):
                hints = hint_dict(corpus, a.dict, outdir)
                if hints is not None:
                    print(f"dictionary hints {len(hints)} B; packed block {len(packed)} B")
                    if len(hints) < len(packed):
                        packed = hints
            dic = packed
        elif dic[:1] not in (b"e", b"s") and not dic.startswith(b"h\x02"):  # an -x payload: enwik container 'e' or generic container 's'
            raise SystemExit(f"bundle.py: {a.dict} is no packdict block")
        tag = b"P"
    write(a.o, [prog, dic, w, u32(len(dic)), u32(len(w)), tag])
    if parse(open(a.o, "rb").read()) is None:
        raise SystemExit("bundle.py: the result does not parse (is PROGRAM a packed program or an executable?)")
    print(f"{a.o}: {os.path.getsize(a.o)} B (program {len(prog)}, dictionary {len(dic)}, weights {len(w)}, "
          f"trailer 9, tag {tag.decode()})")


def cmd_wrap(a):
    c = open(a.comp9, "rb").read()
    p = parse(c)
    if p is None or p["tag"] not in "CEP":
        raise SystemExit(f"{a.comp9}: not a comp9")
    dec = derive_decompressor(part(c, p, "program"))
    w = part(c, p, "weights")
    pay = open(a.payload, "rb").read()
    if p["tag"] == "E":
        d = part(c, p, "dict")
        chunks = [dec, w, d, pay, u32(len(w)), u32(len(d)), u32(len(pay)), b"D"]
    else:
        chunks = [dec, w, pay, u32(len(w)), u32(len(pay)), b"A"]
    write(a.o, chunks)
    n = os.path.getsize(a.o)
    print(f"{a.o}: {n} B = payload {len(pay)} + {n - len(pay)} (decompressor {len(dec)}, weights {len(w)}"
          + (f", dictionary {len(chunks[2])}" if p["tag"] == "E" else "") + f", trailer {13 if p['tag'] == 'E' else 9})")


def cmd_info(a):
    for path in a.files:
        data = open(path, "rb").read()
        p = parse(data)
        if p is None:
            print(f"{path}: {len(data)} B, no bundle")
            continue
        kind = {"C": "comp9 (archive9 without dictionary)", "E": "comp9 (archive9 with dictionary)",
                "P": "comp9 (packed dictionary block, archive9 without dictionary)",
                "A": "archive9", "D": "archive9 with dictionary"}[p["tag"]]
        print(f"{path}: {len(data)} B, {kind}")
        for name in ("program", "dict", "weights", "payload"):
            if name in p:
                b = part(data, p, name)
                print(f"  {name:8s} @{p[name][0]:>10d} {len(b):>10d} B  sha256 {hashlib.sha256(b).hexdigest()}")
        tl = 1 + 4 * len(TAGS[p["tag"].encode()])
        print(f"  trailer  @{len(data) - tl:>10d} {tl:>10d} B")
        if "payload" in p:
            print(f"  outside the payload: {len(data) - p['payload'][1]} B")


# packdict's one-page document: the smallest input the -e pipeline codes in page form (one <page>); it only
# carries the dictionary through slot 1, comp9 discards the decoded page
PAGE = (b"<mediawiki>\n  <page>\n    <title>A</title>\n    <id>1</id>\n    <revision>\n      <id>1</id>\n"
        b"      <timestamp>2001-01-01T00:00:00Z</timestamp>\n      <contributor>\n        <ip>1</ip>\n"
        b"      </contributor>\n      <text xml:space=\"preserve\">a</text>\n    </revision>\n  </page>\n"
        b"</mediawiki>\n")


def canonical(dic: bytes) -> bool:
    """one word of a..z per line, each closed by a line feed (dict::Dictionary::ToText of its word list)"""
    words = dic.split(b"\n")
    if not dic or words[-1] != b"":
        return False
    words = words[:-1]
    return (all(w and all(97 <= c <= 122 for c in w) and len(w) <= 58 for w in words)
            and len(set(words)) == len(words) and len(words) <= 65360)


TRIES = "pipeline+tf,pipeline,generic"


def pack_dict(reforge: str, dic: bytes, weights: str, tries: str, where: str):
    """(block, kind): the packed dictionary block of the file contents `dic` (see packdict)"""
    import subprocess
    import tempfile
    reforge = os.path.abspath(reforge)
    weights = os.path.abspath(weights) if weights else ""
    with tempfile.TemporaryDirectory(prefix="packdict.", dir=where) as tmp:
        dpath = os.path.join(tmp, "dict")
        with open(dpath, "wb") as f:
            f.write(dic)
        with open(os.path.join(tmp, "page"), "wb") as f:
            f.write(PAGE)

        def run(args, w, **extra):
            env = {k: v for k, v in os.environ.items() if not k.startswith("REFORGE_")}
            # REFORGE_TF_DICT = the dictionary itself: the transformer is paired with this word list (as comp9
            # does: bundle.cpp sets REFORGE_TF_DICT to its own dictionary)
            env.update(REFORGE_WEIGHTS=w, REFORGE_TF_DICT=dpath, **extra)
            r = subprocess.run([reforge] + args, cwd=tmp, env=env, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
            if r.returncode != 0:
                sys.stderr.write(r.stderr.decode(errors="replace"))
            return r.returncode == 0

        cands = []  # (size, name, file, expected -x output, weights)
        tries = tries.split(",")
        if canonical(dic):
            for name, w in (("pipeline+tf", weights), ("pipeline", "")):
                if name not in tries or (name == "pipeline+tf" and not w):
                    continue
                out = os.path.join(tmp, name)
                if run(["-e", dpath, "page", out], w, REFORGE_E_MIN="0") and open(out, "rb").read()[:1] == b"e":
                    cands.append((os.path.getsize(out), name, out, PAGE, w))
        out = os.path.join(tmp, "generic")
        if "generic" in tries and run(["-g", "-", dpath, out], ""):
            cands.append((os.path.getsize(out), "generic", out, dic, ""))
        if not cands:
            raise SystemExit(f"bundle.py: no packed dictionary block could be made with {reforge}")
        cands.sort(key=lambda c: (c[0], c[1]))
        print("packdict: " + ", ".join(f"{n} {s} B" for s, n, *_ in cands) + f" (raw {len(dic)} B)")
        size, name, out, want, w = cands[0]
        back = os.path.join(tmp, "back")
        if not run(["-x", out, back], w) or open(back, "rb").read() != want:
            raise SystemExit(f"bundle.py: the {name} dictionary block does not decode")
        print(f"packdict: kept {name} ({size} B; checked with -x)")
        return open(out, "rb").read(), name


def cmd_packdict(a):
    blk, name = pack_dict(a.reforge, open(a.dict, "rb").read(), a.weights, a.tries,
                          os.path.dirname(os.path.abspath(a.o)))
    with open(a.o, "wb") as f:
        f.write(blk)
    print(f"{a.o}: {len(blk)} B ({name})")


def cmd_extract(a):
    data = open(a.file, "rb").read()
    p = parse(data)
    if p is None or a.part not in p:
        raise SystemExit(f"{a.file}: no part {a.part}")
    with open(a.o, "wb") as f:
        f.write(part(data, p, a.part))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("comp9")
    s.add_argument("program"), s.add_argument("dict"), s.add_argument("weights")
    s.add_argument("--archive-dict", choices=("yes", "no"), required=True)
    s.add_argument("--dict-form", choices=("packed", "raw", "block"))
    s.add_argument("--corpus", help="input available to comp9 when deriving its dictionary (default: ./enwik9 if present)")
    s.add_argument("--packer", help="program that packs the dictionary (default: PROGRAM)")
    s.add_argument("--pack-tool", help="the pack tool for `pack resplit` (default: `pack` beside PROGRAM, "
                   "as in the Makefile's build directory; '' = never resplit)")
    s.add_argument("-o", required=True)
    s = sub.add_parser("packdict")
    s.add_argument("reforge"), s.add_argument("dict"), s.add_argument("--weights", default="")
    s.add_argument("--try", dest="tries", default=TRIES)
    s.add_argument("-o", required=True)
    s = sub.add_parser("wrap")
    s.add_argument("comp9"), s.add_argument("payload"), s.add_argument("-o", required=True)
    s = sub.add_parser("info")
    s.add_argument("files", nargs="+")
    s = sub.add_parser("extract")
    s.add_argument("file"), s.add_argument("part", choices=("program", "dict", "weights", "payload"))
    s.add_argument("-o", required=True)
    a = ap.parse_args()
    {"comp9": cmd_comp9, "wrap": cmd_wrap, "info": cmd_info, "extract": cmd_extract,
     "packdict": cmd_packdict}[a.cmd](a)


if __name__ == "__main__":
    sys.exit(main())
