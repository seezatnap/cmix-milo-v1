// throw_stubs.h - replace libstdc++ std::__throw_* calls with in-place traps.
//
// Adopted and adapted from cmix-neif-2.0 src/throw_stubs.h (GPL-3.0).
// Pre-included (-include src/throw_stubs.h) on Linux/libstdc++ builds so that
// standard container template overflow/allocation checks (which can never throw
// under -fno-exceptions and would abort in libstdc++ anyway) compile to an
// in-place __builtin_trap() without argument setup or message string literals.
// Safe no-op on libc++ (macOS) and other standard libraries.
#ifndef REFORGE_THROW_STUBS_H_
#define REFORGE_THROW_STUBS_H_

#include <cstddef>

#if defined(__GLIBCXX__)
#include <bits/functexcept.h>

namespace std _GLIBCXX_VISIBILITY(default) {
_GLIBCXX_BEGIN_NAMESPACE_VERSION
__attribute__((noreturn, always_inline)) inline void __throw_length_error(const char*) { __builtin_trap(); }
__attribute__((noreturn, always_inline)) inline void __throw_bad_array_new_length() { __builtin_trap(); }
__attribute__((noreturn, always_inline)) inline void __throw_bad_alloc() { __builtin_trap(); }
__attribute__((noreturn, always_inline)) inline void __throw_logic_error(const char*) { __builtin_trap(); }
__attribute__((noreturn, always_inline)) inline void __throw_out_of_range(const char*) { __builtin_trap(); }
__attribute__((noreturn, always_inline)) inline void __throw_invalid_argument(const char*) { __builtin_trap(); }
_GLIBCXX_END_NAMESPACE_VERSION
}  // namespace std
#endif

#endif  // REFORGE_THROW_STUBS_H_
