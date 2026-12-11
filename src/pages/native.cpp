// native.cpp -- the native text form (FormMode::kNative), compiled only
// with PAGES_NATIVE_FORM=1. Not shipped while the original transformer
// weights are in use (they were trained on the SPEC form).
//
// Two text forms exist (FormMode): kSpec (default, specform.cpp) writes the
// SPEC's bytes because the shipped transformer weights were trained on
// them; kNative (below, F/G) is our cleaner form for retrained weights. The
// record parsing, conformance tests and junk fallback are shared.
//
// Design decision (differs from the SPEC's line machine, same purpose):
// instead of rewriting XML lines with several context-dependent passes
// (hent, hent2, hent5, removeamp, hent9, whose composition only works
// because of corpus assumptions), every page is parsed into a record with a
// strict schema and every text field passes one field transform F with an
// exact inverse G:
//   1. XML unescape (&amp; &quot; &lt; &gt; -> & " < >). A raw '"', '<' or
//      '>', any other '&', or a control byte other than tab/LF makes the
//      page non-conforming (it then travels verbatim as "junk").
//   2. Wiki-level entities behind '&' become one code byte: &nbsp; -> "&!",
//      &ndash; -> "&*", ... (table below, chosen by frequency in enwik9 and
//      by how rarely a literal '&' is followed by the code byte), numeric
//      references above 255 -> '&' 0x05 + UTF-8. A literal '&' followed by
//      a code byte, 0x03 or 0x05 gets the escape 0x03 behind it.
//   3. Bracket runs: a run of exactly one of { } [ ] becomes two and vice
//      versa (self-inverse).
// Compared with the SPEC this writes a wiki-level '&' as one byte instead
// of two ("&&"), removes the quirk that the ampersand in front of " < > is
// only dropped on non-final text lines (it is dropped everywhere, titles
// and comments included, so a title and a link to it have the same bytes),
// and is invertible by construction rather than by corpus luck.
#include "internal.h"

#if PAGES_NATIVE_FORM

namespace pages {
using namespace detail;

namespace {

struct Ent { const char* name; uint8_t code; };
// Wiki entities (as they read after XML unescaping) and their code bytes.
// Counts in enwik9: sup2 332k, nbsp 78k, ndash 77k, deg 50k, mdash 47k,
// minus 5k, times 3.4k, amp 2.9k, rarr 2.8k, middot 1.4k, lt/quot/gt ~1k,
// hellip 0.6k. '@' is avoided (the WRT escapes it), '#' (numeric refs) and
// brackets (run recoding) too.
const Ent kEnts[] = {
    {"sup2", '~'}, {"nbsp", '!'}, {"ndash", '*'}, {"mdash", '^'},
    {"deg", ')'},  {"minus", '+'}, {"times", '('}, {"amp", '&'},
    {"rarr", '`'}, {"lt", '<'},   {"gt", '>'},    {"quot", '"'},
    {"middot", '?'}, {"hellip", ':'},
};

struct Tables {
  int8_t code_of[256];      // code byte -> entity index, -1 none
  bool esc[256];            // needs 0x03 behind a literal '&'
  Tables() {
    memset(code_of, -1, sizeof code_of);
    memset(esc, 0, sizeof esc);
    for (size_t i = 0; i < sizeof kEnts / sizeof kEnts[0]; ++i) {
      code_of[kEnts[i].code] = (int8_t)i;
      esc[kEnts[i].code] = true;
    }
    esc[0x03] = esc[0x05] = true;
  }
};
const Tables& T() {
  static const Tables t;
  return t;
}

int match_entity(const char* p, size_t n) {  // p points behind '&'
  for (size_t i = 0; i < sizeof kEnts / sizeof kEnts[0]; ++i) {
    size_t l = strlen(kEnts[i].name);
    if (n >= l + 1 && memcmp(p, kEnts[i].name, l) == 0 && p[l] == ';')
      return (int)i;
  }
  return -1;
}

}  // namespace

bool field_to_form(std::string_view x, std::string& out) {
  // 1. XML unescape, strict.
  std::string w;
  w.reserve(x.size());
  const char* p = x.data();
  size_t n = x.size();
  for (size_t i = 0; i < n; ++i) {
    uint8_t c = (uint8_t)p[i];
    if (c == '&') {
      if (n - i >= 5 && memcmp(p + i, "&amp;", 5) == 0) { w.push_back('&'); i += 4; }
      else if (n - i >= 6 && memcmp(p + i, "&quot;", 6) == 0) { w.push_back('"'); i += 5; }
      else if (n - i >= 4 && memcmp(p + i, "&lt;", 4) == 0) { w.push_back('<'); i += 3; }
      else if (n - i >= 4 && memcmp(p + i, "&gt;", 4) == 0) { w.push_back('>'); i += 3; }
      else return false;
    } else if (c == '"' || c == '<' || c == '>') {
      return false;
    } else if (c < 0x20 && c != '\t' && c != '\n') {
      return false;
    } else {
      w.push_back((char)c);
    }
  }
  // 2. Wiki entities.
  const Tables& t = T();
  std::string y;
  y.reserve(w.size());
  n = w.size();
  p = w.data();
  for (size_t i = 0; i < n; ++i) {
    char c = p[i];
    if (c != '&') { y.push_back(c); continue; }
    int e = match_entity(p + i + 1, n - i - 1);
    if (e >= 0) {
      y.push_back('&');
      y.push_back((char)kEnts[e].code);
      i += strlen(kEnts[e].name) + 1;
      continue;
    }
    if (i + 1 < n && p[i + 1] == '#' && i + 2 < n && p[i + 2] >= '1' && p[i + 2] <= '9') {
      size_t j = i + 2;
      uint64_t v = 0;
      while (j < n && is_digit(p[j]) && j - i - 2 < 8) v = v * 10 + (uint64_t)(p[j++] - '0');
      if (j < n && p[j] == ';' && j - i - 2 <= 7 && v > 255 && v <= 0x10FFFF &&
          !(v >= 0xD800 && v < 0xE000)) {
        y.push_back('&');
        y.push_back('\x05');
        put_utf8(y, (uint32_t)v);
        i = j;
        continue;
      }
    }
    y.push_back('&');
    if (i + 1 < n && t.esc[(uint8_t)p[i + 1]]) y.push_back('\x03');
  }
  // 3. Bracket runs.
  bracket_swap(y);
  out.swap(y);
  return true;
}

bool field_from_form(std::string_view f, std::string& out) {
  std::string y(f);
  bracket_swap(y);
  const Tables& t = T();
  std::string w;
  w.reserve(y.size() + y.size() / 8);
  const uint8_t* p = (const uint8_t*)y.data();
  size_t n = y.size();
  for (size_t i = 0; i < n; ++i) {
    uint8_t c = p[i];
    if (c != '&') {
      if (c < 0x20 && c != '\t' && c != '\n') return false;
      w.push_back((char)c);
      continue;
    }
    if (i + 1 >= n) { w.push_back('&'); continue; }
    uint8_t b = p[i + 1];
    if (b == 0x03) { w.push_back('&'); ++i; continue; }
    if (b == 0x05) {
      uint32_t cp; size_t len;
      if (!get_utf8(p + i + 2, n - i - 2, cp, len)) return false;
      w += "&#";
      put_u64(w, cp);
      w.push_back(';');
      i += 1 + len;
      continue;
    }
    int e = t.code_of[b];
    if (e >= 0) {
      w.push_back('&');
      w += kEnts[e].name;
      w.push_back(';');
      ++i;
      continue;
    }
    w.push_back('&');
  }
  // XML escape.
  std::string o;
  o.reserve(w.size() + w.size() / 8);
  for (char c : w) {
    switch (c) {
      case '&': o += "&amp;"; break;
      case '"': o += "&quot;"; break;
      case '<': o += "&lt;"; break;
      case '>': o += "&gt;"; break;
      default: o.push_back(c);
    }
  }
  out.swap(o);
  return true;
}

}  // namespace pages

#endif  // PAGES_NATIVE_FORM
