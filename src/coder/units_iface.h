// units_iface.h - narrow interfaces to the automata the after-byte hook
// drives but that other chapters own (SPEC ch.2 "The after-byte hook"):
//   metadata-block unit (ch.3 metablock::Einheit), alias-context automaton
//   (ch.4), author-block automaton (ch.3), census automaton (ch.5),
//   text-start unit (ch.3).
// Every pointer in Units may be null: the step is then skipped.  These are
// called once per stream byte (not per bit), so virtual dispatch is fine.
// Every method has a no-op default so an implementation overrides only what
// it has.  Byte blocks returned by the units stay valid until the next call
// into the same unit.
#pragma once
#include <cstdint>

#include "vocab.h"

namespace coder {

struct ByteSpan {
  const uint8_t* p = nullptr;
  int n = 0;
};

// ---- metadata block (ch.3) ---------------------------------------------------
class MetaBlockUnit {
 public:
  virtual ~MetaBlockUnit() {}
  enum : int { kMetaEnd = 1, kBlockEnd = 2 };
  // Observe one stream byte; returns a combination of kMetaEnd / kBlockEnd.
  virtual int Observe(int /*c*/) { return 0; }

  // Queries for the timestamp-progress automaton (ts_progress.h).
  struct BLine {
    int64_t rank = 0;         // rank k of the finished part-B line
    int64_t revid = 0;        // revision id of rank k
    int64_t t = 0;            // timestamp of rank k, seconds since 2001-01-01
    bool has_next = false;    // a next rank exists
    int64_t next_revid = 0;   // revision id of rank k+1 (if has_next)
  };
  // True once per finished part-B line, filling *out (call after Observe).
  virtual bool TakeFinishedBLine(BLine* /*out*/) { return false; }
  // True when the trailing part (end of part B) has been reached.
  virtual bool TrailingPartEnded() { return false; }
  // INTEGRATOR edit: a unit with its own timestamp forecast (ch.3 "The
  // timestamp forecast", whose form must match its metadata codec) hands the
  // block here (after Observe); the runner injects it as a timestamp-skip
  // span and does not run its own TsProgress for this unit.
  virtual bool TsBlock(ByteSpan* /*out*/) { return false; }
  virtual bool OwnsTsProgress() { return false; }
};

// ---- alias context (ch.4) -------------------------------------------------
class AliasUnit {
 public:
  virtual ~AliasUnit() {}
  // Observe a stream byte; returns true if a block is ready (Block()).
  virtual bool Observe(int /*c*/) { return false; }
  virtual ByteSpan Block() { return {}; }
};

// ---- author block (ch.3) ----------------------------------------------------
class AuthorUnit {
 public:
  virtual ~AuthorUnit() {}
  virtual bool Observe(int /*c*/) { return false; }
  virtual ByteSpan Block() { return {}; }
};

// ---- census automaton (ch.5) ----------------------------------------------
class CensusUnit {
 public:
  virtual ~CensusUnit() {}
  // Inside the text start, at the end of slot 4: the slot buffer.
  virtual void TakeSlot(const uint8_t* /*p*/, int64_t /*n*/) {}
  // Otherwise: observe a stream byte; returns true if a block is ready.
  virtual bool Observe(int /*c*/) { return false; }
  virtual ByteSpan Block() { return {}; }
  virtual bool BlockTfSees() { return false; }   // author-prompt (true) or ts-skip (false)
  virtual int BlockCopyEndLen() { return 0; }    // copy-end length during the injection
  // A census line finished outside the text start (after the last Observe).
  virtual bool LineFinished() { return false; }
  // Forced-byte mask for the next byte inside the census line, or nullptr if free.
  virtual const Bitset256* NextMask() { return nullptr; }
};

// ---- text start (ch.3) ----------------------------------------------------
// Slot ids follow the runner's bit values: 1 dictionary, 2 contributors,
// 4 census pseudo-article.
struct TextStartEvents {
  bool active = false;      // the byte ended the metadata block or lies in the text start
  bool slot_end = false;    // the byte was the last byte of slot `slot`
  int slot = 0;             // slot the byte belonged to (0: none)
  int next_slot = 0;        // slot the next byte belongs to (0: none)
  int head_slot = 0;        // a slot begins next: inject its head line (1, 2, 4)
  ByteSpan article_ctx;     // an article line begins: known context bytes to inject
  const Bitset256* name_mask = nullptr;  // slot-2 name grammar: allowed next bytes
  bool finished = false;    // the text start ends with this byte
  const uint8_t* slot_buf = nullptr;     // contents of the finished slot (slot_end)
  int64_t slot_len = 0;
};

class TextStartUnit {
 public:
  virtual ~TextStartUnit() {}
  virtual void Step(int /*c*/, uint64_t /*pos*/, TextStartEvents* /*ev*/) {}
};

struct Units {
  MetaBlockUnit* meta = nullptr;
  AliasUnit* alias = nullptr;
  AuthorUnit* author = nullptr;
  CensusUnit* census = nullptr;
  TextStartUnit* text_start = nullptr;
};

}  // namespace coder
