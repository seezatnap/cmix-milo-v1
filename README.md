# cmix-milo 1.0

Submitted by George Pantazis (seezatnap@gmail.com)

**A lossless compressor and Hutter Prize submission developed through AI-assisted research.**

`cmix-milo-1.0` (Milo) is a deterministic, single-core C++17 compressor for the 1,000,000,000-byte `enwik9` benchmark of the [Hutter Prize](https://prize.hutter1.net/). It is derived from Marcus Wölk's [`cmix-neif-2.0`](https://github.com/marwoelk/cmix-neif-2.0) and distributed under the GNU General Public License, version 3.

Milo keeps the `cmix-neif-2.0` architecture and improves it in three ways. It predicts better, by ordering related articles together and carrying learned context across them. It stores its neural weights in less space. And it runs faster and ships less code, which leaves room inside the competition's time and size budget. The changes were found, built and tested by AI agents working in an iterative research loop under human direction.

## Results

The Hutter Prize scores a self-extracting entry by **S** = size of `comp9` + size of `archive9` + size of `comp9.args`.

| Metric | `cmix-neif-2.0` | **`cmix-milo-1.0`** | Delta |
|---|---:|---:|---:|
| **Hutter score (`S`)** | `93,388,956 B` | **`92,339,142 B`** | **`-1,049,814 B` (`-1.12%`)** |
| Self-extracting `archive9` | `89,346,392 B` | **`88,667,791 B`** | `-678,601 B` |
| Compressor `comp9` | `4,042,564 B` | **`3,671,351 B`** | `-371,213 B` |
| Packed neural weights (`RFTFWV6Z`) | `3,744,629 B` | **`3,330,589 B`** | `-414,040 B` (`-828 KB` in `S`) |
| Compress / decompress (`c2d-highcpu-8`, 1 core) | `49.18 h` / `49.30 h` | **`50.80 h`** / `~50 h` (estimate) | limit `53.68 h` (`GB5 = 1304`) |
| Peak RAM / temp disk | `9.77 GiB` / `~13 GB` | **`8.92 GiB`** / **`1.09 GB`** | limit `10 GiB` / `100 GB` |

### Verified run

Measured by the [Hutter Prize Judging Assistant](https://github.com/jabowery/HutterPrizeJudgingAssistant) in `--source-only` mode: it builds `comp9` from source offline, compresses `enwik9`, then decompresses the archive it generated and compares hashes.

| Quantity | `cmix-neif-2.0` | `cmix-milo-1.0` |
|---|---:|---:|
| `comp9` (self-contained compressor) | 4,042,564 B | **3,671,351 B** |
| Transformer weights container (`RFTFWV6Z`) | 3,744,629 B | **3,330,589 B** |
| Dictionary hint block | n/a | 43,840 B |
| `comp9.args` | 0 B | **0 B** |
| `archive9` (self-extracting archive) | 89,346,392 B | **88,667,791 B** |
| **Total `S = comp9 + archive9 + comp9.args`** | **93,388,956 B** | **92,339,142 B** |
| Margin vs `cmix-neif-2.0` (`(L - S) / L`) | n/a | **1.12%** (`-1,049,814 B`) |
| Test machine and Geekbench 5 (1-core) | AMD EPYC 7B13 (`c2d-highcpu-8`, GB5 = 1284, limit 54.52 h) | AMD EPYC Milan (`c2d-highcpu-8`, `us-east1-b`, SMT off, local NVMe, GB5 = **1304**, limit `53.68 h` = 53:40:51) |
| Compression wall time | 49.18 h | **50.80 h** (50:48:00, `182,880 s`; CPU 50:07:31), 2.88 h inside the limit |
| Decompression wall time | 49.30 h | ~50 h *(estimate; in progress, started 11 Dec 2026 03:30 UTC)* |
| Peak process-tree RSS (compression) | 9.77 GiB | **8.92 GiB** |
| Peak temporary disk (sampled) | ~13 GB | **1.09 GB** |
| `sha256(archive9)` | `88dd7087...` | `a9c4c7b6f0b299b7c0d1ac0d8255a065f4db90eb18cb632a878b21d62f0e9cfa` |
| `sha256(comp9.tar.gz)` (source package of the run) | n/a | `48ae10819b6729f8199fb43bbe21f0ea1aa2294e2b359bf38d43cd039bff1f6e` |
| `sha256(weights)` | n/a | `b225e766...` (`frozen/weights-poc8m_w2048_tf2t3_pruned_v5k_w6.c5`) |
| Judging Assistant commit | n/a | `be6b2645d9d59a309d6ea54a1b8d59a354458b50` |

Baseline figures are from the published `cmix-neif-2.0` submission. The time limit is `70,000 / Geekbench 5 single-core score` hours per direction.

The decompression time is an estimate until the run finishes: in paired tests on the same CPU type, decompression took 97% to 99% of the compression time. Decompression peak memory, the `comp9` hash and the bit-for-bit comparison of the restored `enwik9` will be added when it completes.

The `Makefile`, the build scripts' commands, the weights, the hint block and every source file in this repository are byte-identical to the source package of that run. The package also held 15 development-only source files that the shipped build excludes (`SHIP_EXCLUDE` in the `Makefile`); they are not in this repository.

## Reproducing the result

Package this repository as a Judging Assistant entry:

```bash
bash scripts/pack_submission.sh /path/to/entries/cmix-milo-1.0
# Add --archive /path/to/archive9 to include a generated archive for full qualification.
```

Then run the [Hutter Prize Judging Assistant](https://github.com/jabowery/HutterPrizeJudgingAssistant) on the same machine type as the baseline:

```bash
git clone https://github.com/jabowery/HutterPrizeJudgingAssistant.git
cd HutterPrizeJudgingAssistant
git checkout be6b2645d9d59a309d6ea54a1b8d59a354458b50
./launch-cloud-judging.sh \
    --project PROJECT_ID \
    --instance-name hpja-milo-c2d8 \
    --repo-ref be6b2645d9d59a309d6ea54a1b8d59a354458b50 \
    --machine-type c2d-highcpu-8 \
    --threads-per-core 1 \
    --local-ssd-nvme \
    --boot-disk-size 90GB \
    --region us-east1 \
    /path/to/entries/cmix-milo-1.0
```

With no `archive9` in the entry, the launcher runs in source-only mode on its own: it builds `comp9`, compresses, then decompresses the archive it generated.

## What Milo changes

Milo makes six changes to `cmix-neif-2.0`. The diagram shows where each one acts in the inherited pipeline (grey).

```mermaid
flowchart LR
    IN[enwik9]:::base --> PRE[Page transforms<br/>and WRT]:::base
    PRE --> MOD[Models<br/>FXCM · PPMd · transformer<br/>semantic cache]:::base
    MOD --> MIX[Mixers and<br/>BITLSTM]:::base
    MIX --> AC[Arithmetic<br/>coder]:::base
    AC --> OUT[archive9]:::base

    C2([2 · Global article ordering]):::milo -.-> PRE
    C1([1 · Compact mixed-precision weights]):::milo -.-> MOD
    C3([3 · Context carried across articles]):::milo -.-> MOD
    C4([4 · Dual-layer semantic cache]):::milo -.-> MOD
    C5([5 · Retrained mixing and Census model]):::milo -.-> MIX
    C6([6 · Smaller executables, faster code]):::milo -.-> OUT

    classDef base fill:#f6f8fa,stroke:#d0d7de,color:#57606a
    classDef milo fill:#0969da,stroke:#0969da,color:#ffffff
```

### 1. Compact, mixed-precision neural weights (`RFTFWV6Z`)

Both `comp9` and `archive9` carry the transformer's weights, so every byte of weights counts twice.

- **Learned container.** `cmix-neif-2.0` stores its weights in a 3.74 MB bits-back NP2 archive. Milo replaces it with a learned, context-coded `w6` container of 3.33 MB, refitted with Learned Step Size Quantization (LSQ) quantization-aware training.
- **Selective precision.** 97.9% of weights stay at 4-bit `Z7` (integers −7 to 7). The 11 most quantization-sensitive tensors, which are the embedding, unembedding and side-channel projections and make up 2.1% of the weights, move to `Z31` (−31 to 31). They are initialized by bit-exact scale refinement (`4q, s/4`).
- **Supporting changes.** Per-row scales set by rate–distortion water-filling, float32 prior embeddings, and per-row dynamic uint8 quantization of MLP down-projection activations.

### 2. Global article ordering

An adaptive compressor predicts an article better when it has just seen related ones. `cmix-neif-2.0` orders articles locally. Milo instead builds a global sparse k-nearest-neighbor graph from topical similarity and wikilinks. A sliding-window seam optimizer then scores each ordering over a horizon of 24 articles (`H = 24`), not just adjacent pairs.

The search and optimization run only during compression. The decompressor just decodes the chosen order from the stream, so it repeats none of this work and needs no ordering model in memory.

### 3. Context carried across articles

Because related articles now sit next to each other, an article boundary often does not change the subject. Milo stops discarding everything at each boundary.

```mermaid
flowchart LR
    B{{Article boundary}} --> Q{Same topical cluster<br/>as the previous article?}
    Q -- yes --> K["Keep decayed state<br/>S ← 0.25 · S<br/>in all 12 KDA layers"]:::milo
    Q -- no --> R["Reset state<br/>S ← 0"]:::base

    classDef base fill:#f6f8fa,stroke:#d0d7de,color:#57606a
    classDef milo fill:#0969da,stroke:#0969da,color:#ffffff
```

- **Decayed KDA state carry.** Within a cluster, the 12 KDA linear-attention state matrices are scaled by `γ = 0.25` instead of zeroed. This needs no extra memory and adds negligible time.
- **CountSketch fast-weight memory.** A 512K-slot int16 CountSketch bank (`fwc`) is added beside the dense `8 × 16` fast-weight head. It picks up rare entities and local phrasing within a cluster. Compressor and decompressor build it identically from the data, so it is not stored.

### 4. Dual-layer semantic cache

The semantic cache finds earlier positions whose transformer representations resemble the current one. Milo changes how it keys and searches:

- Keys combine blended intermediate MLP representations from layers 9 and 10 with the final-layer (layer 15) MLP representation.
- The cache persists across articles, and its end-stage is recalibrated online with iteratively reweighted least squares (IRLS).
- A branch-free AVX2 partial-sort kernel replaces the scalar candidate selection. It is about 4.25× faster, which pays for broader multi-probe retrieval and still lowers total semantic-cache time.
- The number of probes per lookup varies with how uncertain the model is, so confident positions cost less.

### 5. Retrained mixing and Census modeling

- **Mixing.** The 32-cell BITLSTM bit-level head is retrained on mixed-scale traces from the upgraded predictors. The L1 mixer gains a prior-free transformer logit channel, FinalBlend is upgraded, and grammar modeling is added for the structured front part of the transformed stream.
- **Census numbers.** Wikipedia's US Census place articles follow fixed templates with related numbers. Milo predicts those numbers with Cauchy-IRLS ridge regression (unpenalized intercept), conditioned on parent-county values, and codes what remains with an analytic truncated-Cauchy bit tree. It also codes Census 2000 half-integer offsets with an exact reversible ranking (`offset_rank`).

### 6. Smaller executables, faster single-core code

The score counts both executables, so code and dictionaries are part of what must be compressed.

```mermaid
flowchart LR
    subgraph C9["comp9"]
        direction TB
        c1[Decompressor code]
        c2[Compressor-only code]:::drop
        c3[w6 weights · 3.33 MB]
        c4[Dictionary hints · 43.8 KB]
    end
    subgraph A9["archive9"]
        direction TB
        a1[Decompressor code]
        a3[w6 weights · 3.33 MB]
        a4[Coded enwik9<br/>dictionary inside the stream]
    end
    c1 --> a1
    c3 --> a3
    c4 -. "dictionary rebuilt from enwik9,<br/>then coded into the stream" .-> a4

    classDef drop fill:#fff8c5,stroke:#9a6700,stroke-dasharray:4 3,color:#57606a
```

- **Encoder/decoder split.** Compressor-only code sits in a separate tail segment, which is cut away when `comp9` writes `archive9`.
- **No stored dictionary.** `comp9` carries a 43.8 KB block of hints instead of a dictionary. It rebuilds the dictionary from `enwik9` and the hints, and the dictionary then travels inside the coded stream. `archive9` holds no separate copy.
- **Speed without changing results.** AVX2/FMA transformer kernels, two-quad `vpmaddubsw` window-attention scores, sparse MLP epilogue scanning, arena-ordered KDA state streaming, and GCC 13.3 profile-guided optimization. For disk-backed PPMd, a global chained-hash page cache with frequency-weighted CLOCK eviction cuts writebacks by about 16%. Together with 2 KiB PPMd pages and a transformer skip gate, this build compresses `enwik9` 6.7% faster than the previous one on the same machine type (50.8 h against 54.4 h) and uses about 106 MiB less memory.

## How Milo was built

Development began with an approximately clean-room reimplementation of `cmix-neif-2.0`. The upstream implementation was first described in a detailed prose specification, and a new implementation was built from that specification. The aim was to understand the compressor's architecture and the reasons behind its design, not just to modify existing code. The clean-room boundary was later relaxed, and upstream components and pretrained weights were brought in to give a competitive baseline.

From there, development proceeded through iterative experimentation using specialized agent roles:

- **Coordinator:** Maintains the overall research direction, experimental priorities, and integration strategy.
- **Team Leads:** Manage teams of subagents working on defined tasks as provided by the coordinator.
- **Researchers:** Identify potential areas for improvement, and recommend specific ideas to the coordinator.

Human oversight remains responsible for research direction, experimental priorities, resource allocation, and the acceptance of changes into the submission.

### Compute

Training and testing used about $1,000 of rented compute. Hours below are estimated from that spend at the providers' published on-demand rates (December 2026).

| Quantity | Approximate value |
|---|---|
| CPU time | about 9,500 hours on one physical core, about a year |
| GPU time | about 180–290 GPU hours: 110–220 on RTX 5090, 55 on H100, and about 20 on other GPUs |

## Submission requirements

| Requirement | This entry |
|---|---|
| Entry format | Self-extracting, `linux-x86_64`, qualified on Ubuntu 24.04 (see `entry.env`) |
| Toolchain | GCC 13.3, GNU binutils, Python 3 |
| Compressor | `comp9`, no arguments (empty `comp9.args`); reads `enwik9` from the working directory and writes `archive9` |
| Decompressor | `archive9`, no arguments; restores `enwik9` bit for bit |
| Resources | One thread on one core, at most 10 GiB peak RSS, at most 100 GB temporary disk, no network |
| Self-contained | Weights, dictionary hints and code are all inside the scored files; nothing is read from outside at run time |
| Determinism | Built with `-ffp-contract=off` and no fast-math. `src/packer/tools/isa_guard.sh` fails the build if AVX-512, AVX-VNNI, `rcpps` or `rsqrtps` appear in the binary |
| Temporary files | Created in `$TMPDIR` or the working directory and unlinked at once, which suits the Judging Assistant's Landlock confinement |
| License | GNU GPL v3 |

## Building locally

On Ubuntu 24.04 with an `x86-64-v3` CPU (AVX2, FMA, BMI2):

```bash
sudo ./install.sh   # g++, make, binutils, python3
./build.sh          # writes ./comp9
./comp9             # in a directory containing enwik9; writes ./archive9
./archive9          # in an otherwise empty directory; restores enwik9
```

Check the restored `enwik9` against the original with SHA-256.

## Repository layout

| Path | Contents |
|---|---|
| `src/` | C++17 source, packer stub and GCC PGO profile |
| `frozen/` | Shipped `w6` weights and the dictionary hint block |
| `scripts/bundle.py` | Builds and inspects `comp9` and `archive9` |
| `scripts/pack_submission.sh` | Packages the repository as a Judging Assistant entry |
| `Makefile`, `build.sh`, `install.sh` | Build (LTO, PGO, encoder split, ISA guard) and dependency install |
| `entry.env`, `comp9.args` | Judging Assistant manifest and empty argument vector |
| `LICENSE`, `NOTICE.md` | GPL v3 and upstream attribution |

## License and acknowledgments

Milo builds on the work of Marcus Wölk and the contributors to `cmix-neif-2.0`, on Byron Knoll's [`cmix`](https://github.com/byronknoll/cmix), and on the many authors in their lineage. See [`NOTICE.md`](NOTICE.md) for the full list. Thanks also to Marcus Hutter and the Hutter Prize community for maintaining the benchmark.

Distributed under the **GNU General Public License, version 3**. See [`LICENSE`](LICENSE).
