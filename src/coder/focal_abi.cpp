// Keep the Linux/x86-64 submission runnable with Ubuntu 20.04's glibc 2.31.
#include <cstddef>
#if defined(__x86_64__) && defined(__linux__) && defined(__GLIBC__)
#include <cerrno>
#include <cctype>

using Main = int (*)(int, char**, char**);
using Init = void (*)(int, char**, char**);
using Fini = void (*)();

extern "C" {
int OldStart(Main, int, char**, Init, Fini, Fini, void*);
long OldStrtol(const char*, char**, int);
unsigned long long OldStrtoull(const char*, char**, int);
asm(".symver OldStart,__libc_start_main@GLIBC_2.2.5");
asm(".symver OldStrtol,strtol@GLIBC_2.2.5");
asm(".symver OldStrtoull,strtoull@GLIBC_2.2.5");

void _init();
extern Init __init_array_start[], __init_array_end[];

// New CRT supplies a null init argument and new libc finds the constructors.
// Older libc expects the executable's CRT to invoke them. Preserve a real CRT
// callback when one was supplied, including on a native Focal build.
static void InitExecutable(int argc, char** argv, char** envp) {
  _init();
  for (auto p = __init_array_start; p != __init_array_end; ++p) (*p)(argc, argv, envp);
}

__attribute__((used, externally_visible))
int __wrap___libc_start_main(Main mainfn, int argc, char** argv, Init init, Fini fini,
                             Fini rtld_fini, void* end) {
  return OldStart(mainfn, argc, argv, init ? init : InitExecutable, fini, rtld_fini, end);
}

// All signed callers (decimal census fields, stoi and atoi) use base 10.
__attribute__((used, externally_visible))
long __wrap___isoc23_strtol(const char* s, char** end, int base) {
  return OldStrtol(s, end, base);
}

// The fxcm skip-map accepts base 0, including the C23 binary prefix. Keep
// its sign, overflow, end pointer and errno semantics on pre-C23 libc.
__attribute__((used, externally_visible))
unsigned long long __wrap___isoc23_strtoull(const char* s, char** end, int base) {
  if (base == 0 || base == 2) {
    const char* p = s;
    while (std::isspace(static_cast<unsigned char>(*p))) ++p;
    bool negative = *p == '-';
    if (negative || *p == '+') ++p;
    if (p[0] == '0' && (p[1] == 'b' || p[1] == 'B') && (p[2] == '0' || p[2] == '1')) {
      int saved = errno;
      errno = 0;
      auto u = OldStrtoull(p + 2, end, 2);
      bool overflow = errno == ERANGE;
      if (!errno) errno = saved;
      return negative && !overflow ? -u : u;
    }
  }
  return OldStrtoull(s, end, base);
}
}
#endif
