// tmpfile.h - Landlock-safe anonymous temporary file helpers.
//
// glibc's std::tmpfile() hardcodes /tmp and ignores $TMPDIR, which fails under
// HutterPrizeJudgingAssistant's Landlock policy (writes restricted to /work,
// i.e. cwd) and risks OOM when /tmp is a RAM-backed tmpfs.
//
// Every temp file is created via mkstemp() and immediately unlinked so the
// kernel reclaims its inode and blocks on exit or SIGKILL/crash. Directory
// preference:
//   1. $TMPDIR (if set and non-empty)
//   2. "." (current working directory; /work under Landlock)
//   3. "/tmp" (fallback when cwd is read-only)
// All temp files share a recognizable dot-prefix (".reforge-tmp." /
// ".reforge-ppm.") so any hypothetical crash-window orphan is easy to spot.
#pragma once

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <stdio.h>
#include <stdlib.h>
#include <unistd.h>

namespace reforge {

// Open and immediately unlink a temporary file in the first writable directory
// among ($TMPDIR if set, ".", "/tmp"). Returns an open read-write fd, or -1.
inline int OpenTempFd(const char* prefix = ".reforge-tmp.") {
  const char* dirs[3];
  int nd = 0;
  const char* td = std::getenv("TMPDIR");
  if (td && *td) dirs[nd++] = td;
  dirs[nd++] = ".";
  dirs[nd++] = "/tmp";
  char tmpl[4096];
  for (int i = 0; i < nd; i++) {
    size_t len = std::strlen(dirs[i]);
    while (len > 1 && dirs[i][len - 1] == '/') len--;
    if (len > 3800) continue;
    const char* sep = (len == 1 && dirs[i][0] == '/') ? "" : "/";
    int n = std::snprintf(tmpl, sizeof(tmpl), "%.*s%s%sXXXXXX", int(len), dirs[i], sep, prefix);
    if (n < 0 || size_t(n) >= sizeof(tmpl)) continue;
    int fd = ::mkstemp(tmpl);
    if (fd >= 0) {
      ::unlink(tmpl);
      return fd;
    }
  }
  return -1;
}

inline FILE* OpenTempFile(const char* prefix = ".reforge-tmp.") {
  int fd = OpenTempFd(prefix);
  if (fd < 0) return nullptr;
  FILE* f = ::fdopen(fd, "w+b");
  if (!f) ::close(fd);
  return f;
}

}  // namespace reforge
