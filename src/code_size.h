// code_size.h - portable code-size and encoder/decoder split attributes.
//
// COLD_SIZE_ATTR follows cmix-neif-2.0 src/cold_size.h (GPL-3.0);
// DIR_INLINE and ENC_ONLY_NOINLINE follow cmix-neif-2.0 src/enc_only.h (GPL-3.0).
#pragma once

#if defined(__clang__)
#define COLD_SIZE_ATTR __attribute__((cold, minsize))
#elif defined(__GNUC__)
#define COLD_SIZE_ATTR __attribute__((cold))
#else
#define COLD_SIZE_ATTR
#endif

#if defined(__GNUC__) || defined(__clang__)
#define DIR_INLINE inline __attribute__((always_inline))
#define ENC_ONLY_NOINLINE __attribute__((noinline))
#else
#define DIR_INLINE inline
#define ENC_ONLY_NOINLINE
#endif
