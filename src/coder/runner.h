// runner.h - the coding loop with its ordered hooks (SPEC ch.2 "The coding
// loop", "The after-byte hook", "Bits that are not coded"; ch.6 "The coder
// interface").
//
// Runner<P> is a template on the predictor type so that the per-bit calls are
// direct (see predictor_iface.h).  Encoder and decoder share one templated
// byte loop (Loop<kEnc>), so both sides execute the same calls in the same
// order by construction; only the encoder-side checks differ.
//
// Error codes printed (as "E<n>" on stderr, spec scheme):
//   E105 + E106  a grammar-forced bit disagrees with the stream
//   E542         a text-start forced bit disagrees with the stream
//   E209         a stream byte outside the vocabulary (alphabet-forced bit mismatch)
//   E540         (not in the spec) a transformer-forced byte disagrees with the stream
#pragma once
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <string>

#include "arith.h"
#include "dict_run.h"
#include "floor_stage.h"
#include "grammar.h"
#include "predictor_iface.h"
#include "ts_progress.h"
#include "units_iface.h"
#include "vocab.h"

#if defined(__GNUC__)
#define CODER_NOINLINE __attribute__((noinline))
#define CODER_INLINE inline __attribute__((always_inline))
#else
#define CODER_NOINLINE
#define CODER_INLINE inline
#endif

namespace coder {

struct RunnerConfig {
  uint64_t length = 0;          // stream length in bytes
  bool full_alphabet = false;   // stream header bit 6
  bool blob_form = false;       // -D / -C
  Bitset256 vocab = kFrozenSet; // stream alphabet (masks are intersected with it)
  bool progress = false;        // console progress lines on stderr
  bool grammar_strict_utf8 = true;
  bool grammar_in_text_start = true;  // INTEGRATOR edit: init the grammar at the end of slot 1
  const WordList* slot1_default = nullptr;  // INTEGRATOR edit: word list of an empty slot 1
  std::string dict_out_path;    // slot-1 rebuild writes the word list here (empty: no file)
  void (*on_tick)(uint64_t pos, void* user) = nullptr;  // huge-page tick hook
  void* tick_user = nullptr;
  // Zone report (compressor): on_mark(i, tick_user) is called when exactly
  // marks[i] stream bytes have been coded (ascending, 0 < marks[i]).  The
  // marks are reached by shortening the tick countdown, so there is no
  // per-byte test, and the regular ticks stay where they were.
  const uint64_t* marks = nullptr;
  int n_marks = 0;
  void (*on_mark)(int i, void* user) = nullptr;
};

struct RunnerStats {
  uint64_t coded_bits = 0;      // bits through the arithmetic coder
  uint64_t alpha_forced = 0;    // ChrForced bits
  uint64_t known_bits = 0;      // grammar / text-start known bits
  uint64_t forced_bytes = 0;    // Tf1ZwangByte bytes
  uint64_t injected_bytes = 0;  // known bytes injected by the hook
};

template <class P>
class Runner {
 public:
  Runner(P& pred, const RunnerConfig& cfg, const Units& units = Units())
      : p_(pred), cfg_(cfg), u_(units) {
    inert_ = cfg_.blob_form || cfg_.full_alphabet;
    ts_.Reset();
  }

  // Generic mode / tests: a grammar over the whole stream from the start
  // (zone [lo, hi)).  In the enwik9 flow the grammar is initialised at the
  // end of slot 1 instead (after-byte hook).
  bool InitGrammar(const WordList& wl, uint64_t lo, uint64_t hi) {
    if (!gram_.Init(wl, cfg_.vocab, cfg_.grammar_strict_utf8)) return false;
    gram_.SetZone(lo, hi);
    return true;
  }
  Grammar& grammar() { return gram_; }

  // Codes cfg.length bytes from `in` into `out` (payload bytes only; the
  // stream header is the caller's).  Returns false on a violation.
  bool Encode(ByteSource& in, ByteSink& out) {
    ArithEncoder ac(&out);
    bool ok = Loop<ArithEncoder, true>(ac, &in, nullptr);
    if (cfg_.length) ac.Flush();  // an empty stream needs no byte at all
    out.Flush();
    return ok && !out.Error();
  }
  // Decodes cfg.length bytes from `in` into `out`.
  bool Decode(ByteSource& in, ByteSink& out) {
    ArithDecoder ac(&in);
    bool ok = Loop<ArithDecoder, false>(ac, nullptr, &out);
    out.Flush();
    return ok && !out.Error();
  }

  int error() const { return error_; }
  const RunnerStats& stats() const { return st_; }
  const WordList& slot1_dictionary() const { return slot1_dict_; }

 private:
  void Fail(int code) {
    if (!error_) error_ = code;
    fprintf(stderr, "E%d\n", code);
  }

  // One coded bit (the bit is ignored by the decoder). Returns the bit.
  template <class AC, bool kEnc>
  CODER_INLINE int CodeBit(AC& ac, int bit, int bitpos) {
    const int f = p_.ChrForced();
    if (f) {
      p_.Predict();
      const int y = f > 0;
      if (kEnc && y != bit) Fail(209);
      p_.Perceive(y);
      ++st_.alpha_forced;
      return y;
    }
    float pr = p_.Predict();
    if (!(pr >= 0.0f)) pr = 0.0f;       // also catches NaN
    else if (pr > 1.0f) pr = 1.0f;
    uint32_t p16 = 1 + uint32_t(65534.0f * pr);
    bool ov = false;
    const bool head = p_.HeadAdjust(&p16, &ov);
    if (p16 < 1) p16 = 1;
    else if (p16 > 65535) p16 = 65535;
    // w020: the floor stage on adaptive-depth skipped bits (SPEC ch.6) is gone: it was worth
    // +0.001% at T1 (w001 census); p32 = p16 << 16 for every bit.
    uint32_t p32 = p16 << 16;
    p32 = p_.SemCorrect(p32);
    if (p32 == 0) p32 = 1;
    const int y = ac.Code(bit, p32);
    p_.SemLearn(y);
    if (head) p_.HeadObserve(y);
    p_.Perceive(y);
    ++st_.coded_bits;
    return y;
  }

  template <class AC, bool kEnc>
  CODER_INLINE int CodeByteFree(AC& ac, int c) {
    int ctx = 1;
    for (int i = 7; i >= 0; --i) ctx = ctx * 2 + CodeBit<AC, kEnc>(ac, (c >> i) & 1, 7 - i);
    return ctx & 255;
  }

  // Bits with a forced row: -1 coded, 0/1 known.
  template <class AC, bool kEnc>
  CODER_INLINE int CodeByteRow(AC& ac, int c, const int8_t* row, int errcode) {
    int ctx = 1;
    for (int i = 7; i >= 0; --i) {
      const int bit = (c >> i) & 1;
      const int f = row[ctx];
      int y;
      if (f >= 0) {
        if (kEnc && f != bit) {
          if (errcode == 105) { Fail(105); Fail(106); } else Fail(errcode);
          return -1;
        }
        p_.ObserveKnownBit(f);
        y = f;
        ++st_.known_bits;
      } else {
        y = CodeBit<AC, kEnc>(ac, bit, 7 - i);
      }
      ctx = ctx * 2 + y;
    }
    return ctx & 255;
  }

  void ObserveKnownByte(int c) {
    for (int i = 7; i >= 0; --i) p_.ObserveKnownBit((c >> i) & 1);
  }

  // Known bytes injected by the hook: bit by bit, MSB first, with the global
  // injected-byte flag set, inside a bracket of the given kind.
  void InjectKnown(const uint8_t* b, int n, Inject kind) {
    if (n <= 0) return;
    p_.InjectLength(n);  // INTEGRATOR edit: block length for the transformer driver
    p_.BeginInject(kind);
    p_.SetInjected(true);
    for (int i = 0; i < n; ++i) ObserveKnownByte(b[i]);
    p_.SetInjected(false);
    p_.EndInject(kind);
    st_.injected_bytes += uint64_t(n);
  }

  template <class AC, bool kEnc>
  bool Loop(AC& ac, ByteSource* in, ByteSink* out) {
    const uint64_t n = cfg_.length;
    const uint64_t reload = 1 + n / 10000;
    uint64_t countdown = 1, reg = 0;  // reg: bytes from the countdown's end to the next regular tick
    int mk = 0;
    int prev = 0;
    for (uint64_t pos = 0; pos < n; ++pos) {
      int c = kEnc ? in->Get() : 0;
      p_.SemByteStart(prev);                                 // 1
      const int z = p_.Tf1ZwangByte();                       // 2
      if (z >= 0) {
        if (kEnc && z != c) { Fail(540); return false; }
        ObserveKnownByte(z);
        c = z;
        ++st_.forced_bytes;
        if (gram_.Active(pos)) gram_.Advance(c);
      } else if (ts_row_) {                                  // 3
        c = CodeByteRow<AC, kEnc>(ac, c, ts_row_, 542);
      } else if (gram_.Active(pos)) {                        // 4
        c = CodeByteRow<AC, kEnc>(ac, c, gram_.Row(), 105);
        if (c >= 0) gram_.Advance(c);
      } else {                                               // 5
        c = CodeByteFree<AC, kEnc>(ac, c);
      }
      if (c < 0 || error_) return false;
      if (!kEnc) out->Put(uint8_t(c));
      AfterByte(c, pos);                                     // 6
      if (error_) return false;
      if (--countdown == 0) {                                // 7
        if (reg == 0) {
          reg = reload;
          Tick(pos);
        }
        countdown = reg;
        if (kEnc) {  // zone marks (RunnerConfig::marks)
          while (mk < cfg_.n_marks && cfg_.marks[mk] <= pos + 1) cfg_.on_mark(mk++, cfg_.tick_user);
          if (mk < cfg_.n_marks && cfg_.marks[mk] - (pos + 1) < countdown)
            countdown = cfg_.marks[mk] - (pos + 1);
        }
        reg -= countdown;
      }
      prev = c;
    }
    return true;
  }

  void Tick(uint64_t pos) {
    if (cfg_.on_tick) cfg_.on_tick(pos, cfg_.tick_user);
    if (cfg_.progress && !inert_ && pos - last_print_ >= 500000) {
      last_print_ = pos;
      fprintf(stderr, "progress %.2f%%\n", 100.0 * double(pos) / double(cfg_.length));
    }
  }

  // The shared after-byte hook (SPEC ch.2 "The after-byte hook").  Not
  // inlined, one function for both directions.
  CODER_NOINLINE void AfterByte(int c, uint64_t pos) {
    // The text-start tracking lives in the metadata unit (ch.3 Einheit), which
    // sees the byte at step 1; its events are consumed in steps 4, 5 and 7.
    TextStartEvents ev;
    // 1. metadata-block unit
    if (!inert_ && u_.meta) {
      const int r = u_.meta->Observe(c);
      if (r & MetaBlockUnit::kMetaEnd) p_.OnMetaEnd();
      if (r & MetaBlockUnit::kBlockEnd) p_.RenewWordLabel();
    }
    if (!inert_ && u_.text_start) u_.text_start->Step(c, pos, &ev);
    // 2. alias context: fed to the transformer only
    if (u_.alias && u_.alias->Observe(c)) {
      ByteSpan s = u_.alias->Block();
      p_.InjectLength(s.n);  // INTEGRATOR edit: block length for the transformer driver
      p_.BeginInject(Inject::kAliasPrompt);
      for (int i = 0; i < s.n; ++i) p_.ObserveTfOnlyByte(s.p[i]);
      p_.EndInject(Inject::kAliasPrompt);
    }
    // 3. author block
    if (!inert_ && u_.author && u_.author->Observe(c)) {
      ByteSpan s = u_.author->Block();
      InjectKnown(s.p, s.n, Inject::kAuthorPrompt);
    }
    // 4. census block
    if (u_.census) {
      if (ev.slot_end && ev.slot == 4) {
        u_.census->TakeSlot(ev.slot_buf, ev.slot_len);
      } else if (u_.census->Observe(c)) {
        ByteSpan s = u_.census->Block();
        const bool tf = u_.census->BlockTfSees();
        p_.SetCopyEndLen(u_.census->BlockCopyEndLen());
        InjectKnown(s.p, s.n, tf ? Inject::kAuthorPrompt : Inject::kTsSkip);
        p_.SetCopyEndLen(0);
      }
      // 5. finished census line outside the text start.  INTEGRATOR edit: the
      // census line's own line feed also ends the head (TextStartEvents::active
      // is set for it, the slot-1 head line follows it), so the test is "not a
      // byte of a slot" rather than "not active".
      if (ev.slot == 0 && u_.census->LineFinished()) {
        p_.MetaLrBlockEnd();
        p_.OnCensusLine();
      }
    }
    // 6. timestamp progress
    if (!inert_ && u_.meta && u_.meta->OwnsTsProgress()) {  // INTEGRATOR edit, see units_iface.h
      ByteSpan tb;
      if (u_.meta->TsBlock(&tb)) InjectKnown(tb.p, tb.n, Inject::kTsSkip);
    } else if (!inert_ && u_.meta && !ts_.Finished()) {
      MetaBlockUnit::BLine bl;
      while (u_.meta->TakeFinishedBLine(&bl))
        if (ts_.OnBLine(bl.rank, bl.revid, bl.t, bl.has_next, bl.next_revid))
          InjectKnown(ts_.Block().data(), int(ts_.Block().size()), Inject::kTsSkip);
      if (u_.meta->TrailingPartEnded()) ts_.Finish();
    }
    // 7. text start
    ts_row_ = nullptr;
    if (!inert_ && u_.text_start && ev.active) TextStartStep(c, pos, ev);
    if (!inert_ && !ts_row_) {
      const Bitset256* m = u_.census ? u_.census->NextMask() : nullptr;
      if (!m) m = ev.name_mask;
      if (m) {
        MakeForcedRow(*m & cfg_.vocab, &rowbuf_);
        ts_row_ = rowbuf_.v;
      }
    }
  }

  void TextStartStep(int c, uint64_t pos, const TextStartEvents& ev) {
    if (ev.slot == 1 && !drun_.Push(c)) Fail(542);
    // (a) end of slot 1: the dictionary
    if (ev.slot_end && ev.slot == 1) {
      slot1_dict_ = drun_.TakeWordList();
      // INTEGRATOR edit: an empty slot 1 stands for a word list both sides
      // already have (the transformer's pairing dictionary, a static file)
      if (slot1_dict_.words.empty() && cfg_.slot1_default) slot1_dict_ = *cfg_.slot1_default;
      if (!cfg_.dict_out_path.empty()) {
        if (FILE* f = fopen(cfg_.dict_out_path.c_str(), "wb")) {
          std::string t = slot1_dict_.ToText();
          fwrite(t.data(), 1, t.size(), f);
          fclose(f);
        }
      }
      p_.OnDictionary(slot1_dict_);
      // INTEGRATOR edit: grammar_in_text_start = false keeps the grammar off
      // (the compressor found a byte the automaton does not admit).
      if (cfg_.grammar_in_text_start &&
          gram_.Init(slot1_dict_, cfg_.vocab, cfg_.grammar_strict_utf8)) {
        gram_.SetZone(7, cfg_.length);
        gram_.Lock();
      }
    }
    // (b) end of slot 2
    if (ev.slot_end && ev.slot == 2) p_.RenewWordLabel();
    // (c) head line of the next slot
    if (ev.head_slot) {
      static const char kH1[] = "neif\tpre dictionary\n";
      static const char kH2[] = "neif\tpre authors\n";
      static const char kH4[] = "neif\tpre census\n";
      const char* h = ev.head_slot == 1 ? kH1 : ev.head_slot == 2 ? kH2 : kH4;
      InjectKnown(reinterpret_cast<const uint8_t*>(h), int(strlen(h)), Inject::kAuthorPrompt);
      if (ev.head_slot == 1) drun_.Reset();
    }
    // (d) article line context
    if (ev.article_ctx.n > 0) InjectKnown(ev.article_ctx.p, ev.article_ctx.n, Inject::kAuthorPrompt);
    // (e) forced-bit row for the next byte
    if (ev.name_mask) {
      MakeForcedRow(*ev.name_mask & cfg_.vocab, &rowbuf_);
      ts_row_ = rowbuf_.v;
    } else if (ev.next_slot == 1) {
      Bitset256 m;
      drun_.Allowed(&m);
      MakeForcedRow(m & cfg_.vocab, &rowbuf_);
      ts_row_ = rowbuf_.v;
    }
    // (f) end of the text start
    if (ev.finished) {
      gram_.Open(pos + 1);
      p_.MetaLrBlockEnd();
      p_.OnPagesStart();
    }
  }

  P& p_;
  RunnerConfig cfg_;
  Units u_;
  bool inert_ = false;
  Grammar gram_;
  DictRunRule drun_;
  TsProgress ts_;
  ForcedRow rowbuf_;
  const int8_t* ts_row_ = nullptr;
  WordList slot1_dict_;
  RunnerStats st_;
  uint64_t last_print_ = 0;
  int error_ = 0;
};

}  // namespace coder
