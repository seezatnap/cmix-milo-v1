// arith.h - 32-bit carry-free binary arithmetic coder (SPEC ch.2 "The
// arithmetic coder"), with buffered byte sinks and sources.
//
// Bounds x1 (low) and x2 (high), both inclusive, start at 0 and 2^32-1.
// For a 32-bit probability p (of a 1, units of 2^-32, 1..2^32-1) the split is
//   xmid = x1 + ((x2 - x1) * p) >> 32          (64-bit product)
// a 1 keeps [x1, xmid], a 0 keeps [xmid+1, x2].  While the top bytes of the
// bounds agree the byte is shifted out.  Flush emits the top byte of x2.
//
// Decision (not in the spec): the encoder drops trailing 0x00 bytes of the
// payload.  The decoder reads zeros past the end of its input anyway, so this
// is free and exact; it saves 1/256 byte per stream on average.
#pragma once
#include <cstdint>
#include <cstdio>
#include <vector>

namespace coder {

// --------------------------------------------------------------------------
// Output: buffered writer to a FILE* or a std::vector.
class ByteSink {
 public:
  explicit ByteSink(FILE* f) : f_(f), buf_(kBuf) {}
  explicit ByteSink(std::vector<uint8_t>* v) : v_(v), buf_(kBuf) {}
  ByteSink(const ByteSink&) = delete;
  ByteSink& operator=(const ByteSink&) = delete;
  ~ByteSink() { Flush(); }
  inline void Put(uint8_t c) {
    buf_[n_++] = c;
    if (n_ == kBuf) Flush();
  }
  void Write(const uint8_t* p, size_t n) {
    for (size_t i = 0; i < n; ++i) Put(p[i]);
  }
  void Flush() {
    if (!n_) return;
    if (f_) { if (fwrite(buf_.data(), 1, n_, f_) != n_) err_ = true; }
    else if (v_) v_->insert(v_->end(), buf_.data(), buf_.data() + n_);
    total_ += n_;
    n_ = 0;
  }
  uint64_t Total() const { return total_ + n_; }
  bool Error() const { return err_; }

 private:
  static constexpr size_t kBuf = 1 << 20;  // 1 MiB, as the spec's static buffer
  FILE* f_ = nullptr;
  std::vector<uint8_t>* v_ = nullptr;
  size_t n_ = 0;
  uint64_t total_ = 0;
  bool err_ = false;
  std::vector<uint8_t> buf_;
};

// Input: from memory, or buffered from a FILE*.  Past the end: zeros.
class ByteSource {
 public:
  ByteSource(const uint8_t* p, size_t n) : p_(p), e_(p + n) {}
  explicit ByteSource(FILE* f) : f_(f), buf_(1 << 20) { p_ = e_ = buf_.data(); }
  inline uint8_t Get() {
    if (__builtin_expect(p_ == e_, 0)) {
      if (!f_ || !Refill()) return 0;
    }
    return *p_++;
  }

 private:
  bool Refill() {
    size_t n = fread(buf_.data(), 1, buf_.size(), f_);
    if (n == 0) { f_ = nullptr; p_ = e_ = buf_.data(); return false; }
    p_ = buf_.data(); e_ = p_ + n;
    return true;
  }
  const uint8_t* p_;
  const uint8_t* e_;
  FILE* f_ = nullptr;
  std::vector<uint8_t> buf_;
};

// --------------------------------------------------------------------------
class ArithEncoder {
 public:
  explicit ArithEncoder(ByteSink* out) : out_(out) {}
  // Codes `bit` with probability p32 of a 1 (1..2^32-1). Returns bit.
  inline int Code(int bit, uint32_t p32) {
    uint32_t xmid = x1_ + uint32_t((uint64_t(x2_ - x1_) * p32) >> 32);
    if (bit) x2_ = xmid; else x1_ = xmid + 1;
    while (((x1_ ^ x2_) & 0xff000000u) == 0) {
      Emit(uint8_t(x2_ >> 24));
      x1_ <<= 8;
      x2_ = (x2_ << 8) | 255;
    }
    return bit;
  }
  // Raw-bit primitive with a 16-bit probability (two-part 16-bit split).
  // Present for completeness (spec); unused by the release flow.
  inline int CodeRaw16(int bit, uint32_t p16) {
    if (p16 < 1) p16 = 1;
    if (p16 > 65534) p16 = 65534;
    uint32_t r = x2_ - x1_;
    uint32_t xmid = x1_ + (r >> 16) * p16 + (((r & 0xffff) * p16) >> 16);
    if (bit) x2_ = xmid; else x1_ = xmid + 1;
    while (((x1_ ^ x2_) & 0xff000000u) == 0) {
      Emit(uint8_t(x2_ >> 24));
      x1_ <<= 8;
      x2_ = (x2_ << 8) | 255;
    }
    return bit;
  }
  void Flush() {
    Emit(uint8_t(x2_ >> 24));
    zeros_ = 0;  // trailing zeros are implicit for the decoder
  }
  uint64_t BytesOut() const { return out_->Total() + zeros_; }

 private:
  inline void Emit(uint8_t c) {
    if (c == 0) { ++zeros_; return; }
    for (; zeros_; --zeros_) out_->Put(0);
    out_->Put(c);
  }
  ByteSink* out_;
  uint32_t x1_ = 0, x2_ = 0xffffffffu;
  uint64_t zeros_ = 0;
};

class ArithDecoder {
 public:
  explicit ArithDecoder(ByteSource* in) : in_(in) {
    for (int i = 0; i < 4; ++i) x_ = (x_ << 8) | in_->Get();
  }
  // Decodes a bit with probability p32 of a 1. The `bit` argument is ignored
  // (it exists so that encoder and decoder share one templated loop).
  inline int Code(int /*bit*/, uint32_t p32) {
    uint32_t xmid = x1_ + uint32_t((uint64_t(x2_ - x1_) * p32) >> 32);
    int y = x_ <= xmid;
    if (y) x2_ = xmid; else x1_ = xmid + 1;
    while (((x1_ ^ x2_) & 0xff000000u) == 0) {
      x1_ <<= 8;
      x2_ = (x2_ << 8) | 255;
      x_ = (x_ << 8) | in_->Get();
    }
    return y;
  }
  inline int CodeRaw16(int /*bit*/, uint32_t p16) {
    if (p16 < 1) p16 = 1;
    if (p16 > 65534) p16 = 65534;
    uint32_t r = x2_ - x1_;
    uint32_t xmid = x1_ + (r >> 16) * p16 + (((r & 0xffff) * p16) >> 16);
    int y = x_ <= xmid;
    if (y) x2_ = xmid; else x1_ = xmid + 1;
    while (((x1_ ^ x2_) & 0xff000000u) == 0) {
      x1_ <<= 8;
      x2_ = (x2_ << 8) | 255;
      x_ = (x_ << 8) | in_->Get();
    }
    return y;
  }
  void Flush() {}

 private:
  ByteSource* in_;
  uint32_t x1_ = 0, x2_ = 0xffffffffu, x_ = 0;
};

}  // namespace coder
