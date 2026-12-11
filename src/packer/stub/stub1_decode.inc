/* stub1_decode.inc - the stage-1 bootstrap decoder body (SPEC ch.13 "The
 * stage-1 context mixer over byte masks"); bit-exact mirror of
 * boot::Dec in boot_cm.h.  Included by stub1.S (the real stub) and by the
 * Rosetta/native test harness tests/packer_stub1_harness.S.
 *
 * In:  rsi = coded source, r15 = destination, r13 = zeroed 2^22 x 2-byte
 *      slot table, rbx = model list (9 masks, 9 weights), rbp = frame
 *      (uses [rbp-96, rbp)), CMP_END = compare r15 with the end (macro).
 * Out: r15 = end.  Clobbers rax rcx rdx rdi r8-r12 r14, flags.
 * Frame: [rbp-72+8i] slot pointer of model i, [rbp-80] s0, [rbp-88] s1.
 */
        xor     r8d, r8d                /* x1 = 0 */
        or      r9d, -1                 /* x2 = 0xFFFFFFFF */
        mov     r10d, dword ptr [rsi]   /* x = first 4 bytes, MSB first */
        bswap   r10d
        add     rsi, 4
        xor     r11d, r11d              /* history of 8 bytes */
        push    1
        pop     r14                     /* partial byte with leading 1 */
.Lbit:
        push    3
        pop     rax
        mov     qword ptr [rbp-80], rax /* s0 = 3 */
        mov     qword ptr [rbp-88], rax /* s1 = 3 */
        xor     edi, edi                /* model index */
.Lmodel:
        mov     eax, r14d               /* h = partial */
        movzx   ecx, byte ptr [rbx+rdi] /* mask */
        mov     rdx, r11
.Lmask:
        test    ecx, ecx
        jz      .Lmaskdone
        shr     ecx, 1
        jnc     .Lnobyte
        movabs  r12, 0x100000001B3
        imul    rax, r12
        movzx   r12d, dl
        add     rax, r12
.Lnobyte:
        shr     rdx, 8
        jmp     .Lmask
.Lmaskdone:
        movabs  r12, 0x9E3779B97F4A7C15
        imul    r12, rdi
        add     rax, r12
        movabs  r12, 0x2545F4914F6CDD1D
        imul    rax, r12
        shr     rax, 42
        lea     rax, [r13+rax*2]
        mov     qword ptr [rbp+rdi*8-72], rax
        movzx   edx, byte ptr [rax]     /* n0 */
        movzx   eax, byte ptr [rax+1]   /* n1 */
        test    edx, edx
        jnz     1f
        add     eax, eax                /* only ones seen: trust more */
1:      test    eax, eax
        jnz     2f
        add     edx, edx                /* only zeros seen */
2:      movzx   ecx, byte ptr [rbx+rdi+9]
        shl     rdx, cl
        shl     rax, cl
        add     qword ptr [rbp-80], rdx
        add     qword ptr [rbp-88], rax
        inc     edi
        cmp     edi, 9
        jb      .Lmodel
        mov     rax, qword ptr [rbp-88]
        mov     rcx, qword ptr [rbp-80]
        add     rcx, rax
        shl     rax, 12
        xor     edx, edx
        div     rcx                     /* p = s1*4096/(s0+s1) < 4096 */
        test    eax, eax
        jnz     3f
        inc     eax                     /* clamp p >= 1 */
3:      mov     ecx, r9d
        sub     ecx, r8d
        imul    rcx, rax
        shr     rcx, 12
        add     ecx, r8d                /* xm */
        xor     eax, eax                /* y */
        cmp     r10d, ecx
        ja      4f
        mov     r9d, ecx                /* y = 1: x2 = xm */
        inc     eax
        jmp     .Lnorm
4:      lea     r8d, [rcx+1]            /* y = 0: x1 = xm + 1 */
.Lnorm:
        mov     ecx, r8d
        xor     ecx, r9d
        shr     ecx, 24
        jnz     .Lupd
        shl     r8d, 8
        shl     r9d, 8
        or      r9d, 255
        shl     r10d, 8
        mov     r10b, byte ptr [rsi]
        inc     rsi
        jmp     .Lnorm
.Lupd:
        xor     edi, edi
.Lupdloop:
        mov     rdx, qword ptr [rbp+rdi*8-72]
        cmp     byte ptr [rdx+rax], 255
        je      5f
        inc     byte ptr [rdx+rax]      /* seen count, saturating */
5:      xor     eax, 1
        movzx   ecx, byte ptr [rdx+rax]
        cmp     ecx, 1
        jbe     6f
        shr     ecx, 1
        inc     ecx
        mov     byte ptr [rdx+rax], cl  /* other count: n/2 + 1 */
6:      xor     eax, 1
        inc     edi
        cmp     edi, 9
        jb      .Lupdloop
        add     r14d, r14d
        or      r14d, eax
        cmp     r14d, 256
        jb      .Lbit
        mov     byte ptr [r15], r14b
        inc     r15
        shl     r11, 8
        mov     r11b, r14b
        push    1
        pop     r14
        CMP_END
        jb      .Lbit
