/* stub1.S - stage 1 of the self-extracting stub (SPEC ch.13 "Stage 1: the
 * bootstrap").  Position-independent code only: the pack tool generates the
 * ELF header, the program header, the 24-byte header, the model list and
 * places the boot-coded stage 2 at 0x4000A2 (file offset 162) in front of
 * this code (packer.h "Layout decisions"), then patches two immediates
 * located by the labels patch_maplen_end / patch_s2end_end (imm32 ends).
 *
 * Assemble: clang --target=x86_64-unknown-linux-gnu -c stub1.S
 *
 * On entry rsp points at argc.  Map S2MEM + 8 MiB RWX at 0x10000000 (exit
 * 110 if it does not land there), decode stage 2 there (the 8 MiB behind it
 * are the coder's slot table, zero because fresh), call 0x10000010 with the
 * original stack pointer and the header address.  Stage 2 never returns.
 */
        .intel_syntax noprefix
        .text
        .globl  _start
_start:
        mov     rbp, rsp                /* original sp; frame below it */
        mov     edi, 0x10000000
        mov     esi, 0x11111111         /* S2MEM + 8 MiB (patched) */
patch_maplen_end:
        push    7
        pop     rdx                     /* PROT_READ|WRITE|EXEC */
        push    0x32
        pop     r10                     /* MAP_PRIVATE|ANONYMOUS|FIXED */
        or      r8, -1
        xor     r9d, r9d
        push    9
        pop     rax                     /* mmap */
        syscall
        cmp     rax, rdi
        jne     .Lfail
        mov     r15, rdi
        lea     r13, [rdi+rsi-0x800000] /* slot table behind stage 2 */
        mov     ebx, 0x400090           /* model list */
        mov     esi, 0x4000A2           /* boot-coded stage 2 */
#define CMP_END cmp r15d, 0x22222222; patch_s2end_end:
#include "stub1_decode.inc"
        mov     rdi, rbp
        mov     esi, 0x400078           /* header */
        mov     eax, 0x10000010         /* stage-2 entry (behind descriptor) */
        call    rax
.Lfail:
        push    110
        pop     rdi
        push    60
        pop     rax
        syscall
