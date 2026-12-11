// census_numcoder.h - the number coder of census records (SPEC 5, "The number coder").
// One function body serves both directions: the compressor turns value strings into tokens,
// the decoder tokens into value strings; both then learn the record identically.
#pragma once
#include <memory>
#include <string>
#include <vector>

namespace census {
namespace detail {

struct CodeRec {
  int kind = 0, page = 0, state = 0;
  std::vector<int> labels, years;   // per slot
  std::vector<std::string> values;  // per slot (input when encoding, output when decoding)
  std::vector<std::string> tokens;  // per token, in token order (output enc / input dec)
};

// Token plan: which slot each token belongs to and the field byte label the automaton feeds
// for it (0 for free tokens). The plan depends only on the labels, never on values.
void token_plan(const CodeRec& r, std::vector<int>& slot_of_token, std::vector<int>& label_of_token);

struct PreviewResult {
  bool ok = false;        // estimate available
  double est = 0, q = 1;  // back-transformed estimate and step
  bool coarse = false;
  double est_count = 0;
  int field = 0;
  bool income_bracket = false;  // HH/FAM/M/F incomes: magnitude / 2500
};

class NumCoderImpl;
class NumCoder {
 public:
  NumCoder();
  ~NumCoder();
  NumCoder(const NumCoder&) = delete;
  NumCoder& operator=(const NumCoder&) = delete;
  // Codes one record in line order and learns it. Returns false on malformed tokens (decoder).
  bool code(CodeRec& r, bool enc);
  // Incremental preview of one record (scale bytes, predicted repeats): begin with the record's
  // labels, then preview_at(i, tokens) for i = 0, 1, ... with tokens[0, i) known; it decodes
  // the new tokens without learning and stops in front of token i. preview_values() holds the
  // values decoded so far. preview_end() restores the state the preview touched; it must be
  // called before code() of the same record.
  void preview_begin(const CodeRec& r);
  PreviewResult preview_at(int i, const std::vector<std::string>& tokens);
  const std::vector<std::string>& preview_values() const;
  void preview_end();
  // w248: drop the model once the census line is coded (nothing reads it afterwards; ~35 MB at enwik9)
  void Release();
 private:
  std::unique_ptr<NumCoderImpl> p_;
};

}  // namespace detail
}  // namespace census
