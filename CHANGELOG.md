# Changelog

## v1.24.0 — 2026-12-29 — AES last round, SHA-256, u64→u32 narrowing, u32x8 (Rana)

### Added

- **`aesenclast_u8x16(x, k)`** — the last AES round,
  `ShiftRows(SubBytes(x)) ^ k`: x86 `aesenclast`, behind `--aes` like
  `aesenc_u8x16`. x86-only; on AArch64 it is a compile error naming the
  idiom `aese_u8x16(x, zero) .^ k`. A test runs a whole AES-128 block
  (nine `aesenc`, one `aesenclast`) against FIPS-197 Appendix B.
- **SHA-256 instructions behind a new `--sha` flag** (x86 `+sha`, SHA-NI,
  not part of x86-64-v3; AArch64 `+sha2`), all `u32x4`:
  x86 `sha256rnds2_u32x4(cdgh, abef, wk)`, `sha256msg1_u32x4(a, b)`,
  `sha256msg2_u32x4(a, b)`; AArch64 `sha256h_u32x4(abcd, efgh, wk)`,
  `sha256h2_u32x4(efgh, abcd, wk)`, `sha256su0_u32x4(w0, w4)`,
  `sha256su1_u32x4(w0, w8, w12)`. Each is one instruction, a compile
  error on the other architecture naming its counterpart, and a compile
  error without `--sha`. `--sha` picks the feature from the target, given
  before or after `--target-triple`. A test runs one whole compression of
  "abc" against FIPS 180-4 on the host (x86 with SHA-NI; AArch64 with
  sha2, which runs on the ARM CI runner but has not run on ARM hardware
  here).
- **`narrow_u64x2_u32x4(a, b) -> u32x4`** — the low 32 bits of each 64-bit
  lane, `[lo(a[0]), lo(a[1]), lo(b[0]), lo(b[1])]`: ARM `uzp1 .4s`, or
  `xtn` when only lanes 0 and 1 are used; x86 `shufps`. Rana's ARM
  Poly1305 keeps u64x2 accumulators in registers and feeds their low halves
  to `wmul_u64_lo` / `wmul_u64_hi` (`narrow_u64x2_u32x4(acc, acc)` into
  `wmul_u64_lo` is `xtn` + `umull`).
- **`bitcast_u32x4` / `bitcast_u64x2`** — reinterpret any 128-bit vector,
  no instruction, like the other `bitcast_*`.
- `--pclmul`, `--aes` and `--sha` in `ea --help`.

### Fixed

- **`u32x8` was not a type.** It had no lexer token and parsed as a struct
  name, so `let v: u32x8 = load(p, 0)` from `*u32` was "cannot initialize
  'v' of type u32x8 with u32x4", `let v: u32x8 = splat(7)` was "... with
  i32x4", and `[..]u32x8` literals were "array literals can only be used as
  shuffle indices". `u32x8` is now a 256-bit vector type and literal suffix
  like `i32x8` (unsigned: `.>>` is a logical shift). x86 only; on ARM it is
  a compile error naming `u32x4`. Public API: `TokenKind::U32x8`.

## v1.23.0 — 2026-12-01 — rounding average and 16-bit high multiply (Tiro)

### Added

- **`avg_u8x16` / `avg_u8x32`** — the rounding average `(a + b + 1) >> 1`
  of each byte pair, with no overflow: x86 `pavgb`, ARM `urhadd` (`u8x16`).
  libwebp's SSE2 fancy upsampler computes VP8's exact 9:3:3:1 chroma
  blend from `pavgb` and an lsb correction. Tiro's lossy WebP kernel
  (`tiro_vp8y.ea`) now does the same.
- **`mulhi_i16x8` / `mulhi_i16x16` / `mulhi_u16x8` / `mulhi_u16x16`** —
  the high 16 bits of the 32-bit product: x86 `pmulhw` / `pmulhuw`. x86-only:
  NEON has no such instruction, so on ARM it is a compile error that points
  to `smull` / `umull`. Tiro emulated it with `madd_i16`, a shift and a pack
  (its VP8 inverse DCT); its YUV to RGB kernel now uses it as libwebp's
  `ConvertYUV444ToRGB_SSE2` does. The x16 forms are one `vpmulh{u}w` on a
  ymm register with AVX2, and two xmm `pmulh{u}w` without it. The AVX2
  intrinsic crashes LLVM's legalizer on a CPU without AVX2. AVX2 counts
  as present from `+avx2` or AVX-512 in the features, from the named CPU,
  or (native) from the host. `-avx2` turns it off.
- The codegen calls the x86 intrinsic for `mulhi`, not the widened form. The
  widened form is extend, multiply, shift right by 16, truncate. When LLVM
  knows the operand's low bits are zero (a byte shifted up by 8, as the YUV
  conversion feeds it), it rewrote that form in 32-bit lanes (`vpmovzxwd`,
  `vpmulhuw`, `vpackusdw`). A test keeps it to one `vpmulhuw`.

Not added: the 128-bit halves of a 256-bit vector were on the request list,
but `lo128_u8x32` / `hi128_u8x32` / `lo128_i16x16` / `hi128_i16x16` exist
already (since v1.11.0 and v1.12.0).

## v1.22.0 — 2026-12-01 — multi-register NEON byte lookup; literal and reduce types (Tiro)

### Added

- **`shuffle_bytes2_u8x16` / `shuffle_bytes4_u8x16`** — NEON `tbl` over a
  2- or 4-register table (32 or 64 bytes) in one instruction; an index past
  the table gives 0. **`shuffle_bytes2_keep_u8x16` /
  `shuffle_bytes4_keep_u8x16`** — `tbx`: an index past the table keeps the
  lane of the first argument. A 256-byte table is one `tbl` and three
  `tbx`. ARM-only; x86 is a compile error naming `shuffle_bytes` per
  16-byte table. Tiro's NEON colour kernel had no gather and read its
  256-entry f32 curve a lane at a time (vector-to-GPR moves and lane
  inserts, about 34 cycles a pixel on a Cortex-A76); Linta's ARM regexp
  kernels compose 2 `tbl` and a `bsl` per table pair.

### Fixed

- **A literal compared with a call codegen could not type itself.**
  `reduce_max(bitcast_u8x16(v)) == 0` emitted `icmp eq i8 %r, i32 0`
  (LLVM verifier failure), since codegen re-derived call types from its own
  table, which did not know `bitcast_*`; a `>` there would have been signed.
  Codegen now keeps the program's type checker and asks it for a call's
  type.
- **`reduce_max` / `reduce_min` of an unsigned vector from an expression.**
  Their signedness came only from a variable's type, so
  `reduce_max(bitcast_u8x16(v))` was a signed maximum (and a `u32x4`
  variable signed too); it now comes from the inferred type of any
  expression (every unsigned integer element type).

## v1.21.0 — 2026-11-27 — consumer gaps (Tiro, Linta, Vingilot)

### Added

- **`gather_i32x4` / `gather_i32x8` / `gather_f32x4` / `gather_f32x8`** —
  typed native gathers (AVX2 `vpgatherdd` / `vgatherdps`). The generic
  `gather` lowered to `llvm.masked.gather`, which LLVM scalarizes on
  x86-64-v3 (Linta's `cells.ea`: 30 `vpextrd`/`vpinsrd`, no `vpgatherdd`;
  Tiro's palette-row kernel was dropped for it). ARM: compile error.
- **`to_u64`** — the missing member of the `to_*` conversions (integers
  extend by their signedness, floats `fptoui`). Linta's `lex_masks_arm` and
  Vingilot's `vg_css_masks` built 64-bit masks from two `u32` halves
  through `i64` ("Eä has no to_u64").
- **`andnot_u8x16` / `andnot_u8x32` / `andnot_u64x2` / `andnot_u64x4`** —
  `a & !b` in one instruction (x86 `vpandn`, ARM `bic`). Linta's GC sweep
  computed `alloc & !mark` as `a ^ (a & m)` (two instructions), and its
  regexp kernels wrote NOT as `x .^ ff` for LLVM to fold into `vpandn`/`bic`
  unseen.
- **`.&`, `.|`, `.^` on comparison masks** — a comparison of `TxN` vectors
  now gives a `mask<T>xN`, and two masks of the same source and width
  combine directly (one `vpand`/`vpor`/`vpxor`; ARM `and`/`orr`/`eor`),
  feeding `select`, `movemask_*` and `nibble_mask_u8x16` as before.
  Vingilot's five ARM scanners and Linta's `cells.ea` went through
  `select(m, ff, 0)` (3 `vpblendvb` left in `cells`). Masks of different
  sources (`(a_i32x8 .< b) .& (c_f32x8 .< d)`), a mask with an integer
  vector, and shifts of masks are type errors: they would need a hidden
  pack or extend. Masks are still written inline (a `let` needs a type,
  and mask types have no spelling). Known: `select` still accepts a mask of
  another source with the same lane count, as before.
- **`floor_f32x4` / `floor_f32x8`** (x86 `vroundps` floor mode, ARM
  `frintm`) and **`bitcast_f32x4` / `bitcast_f32x8`** (the direction to
  float; no instruction). For Tiro's f32x8 colour kernel (Skia's
  `approx_pow2` needs `floor` and bit-level float/int moves). Integer to
  float was already `to_f32` on `i32xN` (`vcvtdq2ps`, ARM `scvtf`), now
  pinned by a test.
- **`bitcast_u8x32` / `bitcast_i16x16`** (no instruction) and
  **`widen_u8x16_u16x16`** (x86 `vpmovzxbw` into a ymm register; ARM error
  pointing to `widen_u8_u16` + `widen_u8_u16_hi`). For Tiro's 256-bit row
  kernels (8 RGBA pixels a step).
- **`load_masked_<t>` / `store_masked_<t>`** for `i32x4`, `i32x8`,
  `f32x4`, `f32x8` and `u64x4`: the first `n` lanes, zeros after on a load;
  AVX2 `vpmaskmovd` / `vpmaskmovq` / `vmaskmovps`. ARM: compile error (NEON
  has no masked load or store; use a padded buffer).
  A count below zero selects no lane.
- **x86 requires AVX2 for the new typed and 256-bit forms** (`--target`
  x86-64-v3 or newer). Eä does not check the CPU's features itself.

### Deprecated

- **`gather`** — use the typed spelling. Removal in v2.0.0.
- **`load_masked` / `store_masked`** — use the typed spelling. The generic
  forms are emulated by LLVM for 8- and 16-bit lanes on AVX2 and for every
  lane type on ARM. Removal in v2.0.0.

## v1.20.0 — 2026-11-12 — u8x16 bitcast

### Added

- **`bitcast_u8x16`** — any 128-bit vector reinterpreted as `u8x16`, no
  instruction on either architecture. Lanes loaded or computed as `i32`
  (RGBA pixels, a `load_masked` of the last 1-3 pixels of a row) had no way
  to the `u8x16` intrinsics (`widen_u8_u16`, `shuffle`). For Vingilot's glyph
  mask blend, which must not touch pixels past a row's end.

## v1.19.0 — 2026-11-12 — i16x8 bitcast

### Added

- **`bitcast_i16x8`** — any 128-bit vector reinterpreted as `i16x8`, no
  instruction on either architecture. The way back from u16 lanes
  (`widen_u8_u16`, 8-bit fixed-point blends) to `pack_usat_i16x8`, which
  takes `i16x8`; before it there was no path from `u16x8` to bytes. For
  Vingilot's glyph mask blend.

### Fixed

- **Intrinsics reference** — the bitcasts (`bitcast_i8x16`, `bitcast_i8x32`,
  `bitcast_i32x4`, `bitcast_i32x8`) were not documented; they now have a
  section next to the conversions.

## v1.18.0 — 2026-10-28 — AES rounds

### Added

- **`aesenc_u8x16`** (x86-only), **`aese_u8x16`** and **`aesmc_u8x16`**
  (ARM-only) — one AES round step on a `u8x16`, each a single native
  instruction: x86 `aesenc` is `MixColumns(ShiftRows(SubBytes(x))) ^ k`,
  ARM `aese` is `SubBytes(ShiftRows(x ^ k))` and `aesmc` is
  `MixColumns(x)`. On the other architecture each is a compile error naming
  the local idiom (an ARM round is `aesmc_u8x16(aese_u8x16(x, zero)) .^ k`),
  never an emulation. The building blocks of AES-based ciphers such as
  AEGIS.

### Changed

- **`--aes` is valid for x86-64 too**, where it enables AES-NI (not part of
  x86-64-v3); the AES intrinsics need it on both architectures. On AArch64
  it still also enables `pmull` for the carry-less multiply. In v1.17.0 it
  was refused for x86-64.

## v1.17.0 — 2026-10-19 — Carry-less multiply

### Added

- **`clmul_lo_u64x2` / `clmul_hi_u64x2`** — carry-less (GF(2) polynomial)
  multiply of lane 0 by lane 0, or lane 1 by lane 1, of two `u64x2`, into
  the 128-bit product as `u64x2` (low half in lane 0). The building block of
  CRC folding and GHASH. Native on both architectures behind a flag: x86
  `pclmulqdq` with `--pclmul` (PCLMULQDQ is not part of x86-64-v3), ARM
  `pmull` / `pmull2` with `--aes` (the crypto extension). Without the flag
  it is a compile error naming it. `--pclmul` is refused for AArch64 targets
  and `--aes` for x86-64.

### Fixed

- **Intrinsics reference** — `maddubs_i32` was documented but never
  existed; the table now lists `madd_i16` (`pmaddwd`), which with
  `maddubs_i16` gives the same 32-bit sums, and the 256-bit forms.

## v1.16.1 — 2026-10-09 — Unsigned conversion sources

### Fixed

- **Conversions of unsigned expressions zero-extend** (#44) — `to_i16` /
  `to_i32` / `to_i64` / `to_f32` / `to_f64` chose sign extension (and
  `sitofp`) for every source that was not a plain variable, constant or
  vector index, so `to_i64(a | b)`, `to_i64(movemask_u8x32(v))` or a call
  returning `u32` with the top bit set was silently sign-extended. Codegen's
  type inference now knows call result types (scalar intrinsics and user
  functions). Found by Linta's lexer kernel, whose 64-bit masks combine two
  `movemask_u8x32` halves.

## v1.16.0 — 2026-10-08 — Native bitmask and bit-scan intrinsics

### Added

- **`movemask_u8x16` / `movemask_u8x32` / `movemask_u64x4`** (x86-only) —
  typed bitmask extraction: bit `i` set when lane `i` of a comparison
  result is true. Lower to `pmovmskb` / `vpmovmskb` / `vmovmskpd`. Return
  `u32`, so masks compose with `ctz_u32` and `m & (m - 1)` without casts.
  On ARM each is a compile error naming the ARM idiom.
- **`nibble_mask_u8x16`** (ARM-only) — NEON's native counterpart:
  `cmeq` → `shrn #4` → `fmov`, returning a `u64` with 4 bits per lane
  (first match = `ctz_u64(m) / 4`). On x86 a compile error naming
  `movemask_u8x16`. Eä does not emulate one architecture's idiom on the
  other — kernels are per-arch (`*_arm.ea`) and each gets its native form.
- **`ctz_u32` / `ctz_u64`** (cross-platform) — count trailing zeros,
  defined at zero (32 / 64). `tzcnt` on x86-64-v3, `rbit` + `clz` on
  AArch64.

### Deprecated

- **`movemask`** (polymorphic) → `movemask_u8x16` / `movemask_u8x32`; on
  ARM `nibble_mask_u8x16`. Still compiles with a warning; removal in
  v2.0.0. See `docs/migrations/v1.16.0.md`. Generated code for existing
  callers is unchanged (byte-identical asm across 25 consumer kernels).

## v1.15.2 — 2026-10-08 — Integer type hints for pointer-index and u64 operands

### Fixed

- **Integer literals and signedness lost on `p[i]` and `u64` operands** —
  codegen's `infer_expr_type` had no arm for `Expr::Index`, and its scalar
  filter omitted `Type::U64`. A binary expression whose typed operand was a
  pointer/vector index or a `u64` value therefore got no type hint: integer
  literals defaulted to `i32`, and the signedness flag defaulted to signed.
  `p[0] == 1` with `p: *u8/*i8/*u16/*i16/*i64/*u64` (and `x == 1` with
  `x: u64`) emitted e.g. `icmp eq i8 %elem, i32 1` and failed LLVM
  verification; worse, `p[0] > q[0]` on `*u8` and `a > b` on `u64`
  compiled silently to *signed* predicates (`200 > 100` was false; values
  ≥&nbsp;2<sup>63</sup> compared wrong). `Index` now resolves the pointee /
  vector element type the same way `compile_expr` does, and `U64` joins the
  filter. Generated `-O3` code for the benchmark kernels is unchanged
  (verified byte-identical asm on x86_64 and aarch64). Kernels that worked
  around the bug (e.g. `!(a < b) && !(b < a)` for `u8` equality) can use
  plain `==` again. (#41)

### CI

- `public-api-check` is pinned to `nightly-2026-06-11` (`PUBLIC_API_NIGHTLY`
  in `ci.yml`, selected via `cargo +<toolchain> public-api`). The unpinned
  nightly had changed rustdoc-JSON rendering (`-> Self`,
  `core::io::Error`) and failed the snapshot diff with no API change.
  `RELEASING.md` uses the same pin. (#42)
- GitHub Actions bumped from Node-20 to Node-24 majors. (#40)

## v1.15.1 — 2026-06-11 — Loop-body alloca stack-overflow fix

### Fixed

- **Loop-body `alloca` stack overflow** — `let` bindings (and struct
  literals) inside a loop body emitted their `alloca` at the builder's
  current insertion point, placing it *inside the loop block*. An LLVM
  alloca in a non-entry block re-executes every iteration as a fresh
  dynamic stack allocation that is never reclaimed until the function
  returns, so the stack grew per iteration; `mem2reg`/`SROA` only promote
  allocas seeded from the entry block, so loop-body allocas also survived
  optimization. A SIMD kernel with ~50+ vector `let`s per loop iteration
  (Olorin's `log_level_scan.ea`) overflowed the 8&nbsp;MB main-thread
  stack on inputs ≥&nbsp;~1&nbsp;MB (~8 bytes of stack per input byte).
  All `alloca`s are now hoisted to the function entry block via the new
  `entry_block_alloca` helper (the standard "static alloca" frontend
  pattern); the `for`-loop induction variable already did this inline and
  is consolidated onto the helper. Generated `-O3` code for existing
  kernels is unchanged (verified byte-identical asm across the x86_64 and
  aarch64 benchmark kernels). (#39)

## v1.15.0 — 2026-05-20 — Non-temporal store family completion

### Added

- **Scalar `stream_store` overloads** — `i16/u16/i32/u32/i64/u64` value
  types now accepted in addition to vectors. Lowers via the same
  `!nontemporal` metadata path used for the vector form. On x86, `movnti`
  is emitted for i32/u32/i64/u64 (i16/u16 fall through to plain `mov`).
  On aarch64, `stnp` is synthesized only when LLVM can self-pair (i64
  splits to a `w`-pair; i32/i16 fall through to plain `str`/`strh` — see
  the target-lowering table in the reference for the full matrix).
  Closes the scalar-write surface gap blocking Olorin's `q4k_repack.ea`
  kernel.
- **`fence_nt()` intrinsic** — zero-argument store-store memory barrier
  for intra-kernel ordering of preceding `stream_store` operations.
  Lowers to `sfence` on x86 (via `@llvm.x86.sse.sfence`), `dmb ishst` on
  aarch64 (via `@llvm.aarch64.dmb`). Completes the `prefetch_nta` +
  `stream_store` + `fence_nt` non-temporal memory-hint family.

### Fixed

- **Vector `stream_store` alignment** — pre-existing bug where the
  `set_alignment` call used the element type's natural alignment (e.g.
  4 bytes for `f32x4`) rather than the full vector width. LLVM was
  silently decomposing 128/256-bit NT stores to a sequence of scalar
  (non-temporal-hinted) stores because the alignment metadata didn't
  authorize vector-width stores. Caught by the new objdump assertions;
  alignment now set to `element_size * lane_count`, so x86 emits
  `movntps`/`vmovntps`/`movntdq`/`vmovntdq` directly. Behavior change:
  kernels passing vector-aligned buffers see the intended fast path;
  kernels passing misaligned buffers now SIGSEGV per the documented
  alignment contract
  (previously they got slow scalarized stores).

### Changed

- **`stream_store` reference documentation** upgraded to `prefetch_nta`
  parity. Adds target-specific lowering table covering all vector and
  scalar widths, explicit alignment contract (general protection fault
  on x86 misalignment), explicit ordering contract, and a "When NOT to
  use" section calling out working-buffer anti-patterns (softmax
  accumulators, FWHT scratch) to prevent adoption regressions.

### Test hardening

- aarch64-gated runtime tests for scalar `stream_store` and `fence_nt`,
  verified on Pi 5 (Cortex-A76, LLVM 18.1.8) against expected mnemonics.
- objdump-level assertions verifying `movnti` / `movntps` / `vmovntps` /
  `vmovntdq` / `sfence` actually emitted on x86 (not just present in IR
  metadata) — caught the vector alignment bug fixed above.
- aarch64 objdump-level assertions for `dmb ishst` (`fence_nt`), the
  i64-to-`stnp` w-pair split (scalar i64), and the q-to-`stnp` d-pair
  split (vector 128-bit) — pin the actually-observed LLVM 18 behavior
  so a future LLVM upgrade changing aarch64 NT-store synthesis lands
  loudly rather than silently.
- Alignment-failure crash test pinning the alignment contract via
  deliberate SIGSEGV from a 1-byte-misaligned `f32x8` `stream_store`.

### Out of scope (deferred)

- In-language `parallel_for` keyword / binding-layer parallel dispatch —
  deferred indefinitely. Audit of the highest-performance Eä consumers
  (Olorin and Cougar) showed both already ship custom SpinBarrier-based
  thread pools strictly more capable than any generic primitive Eä
  could provide. See ROADMAP for amended entry.
- Sub-byte bit-packing intrinsics (`load_packed_iN_to_*`) — deferred
  indefinitely. Audit showed every shipped quantized-weight consumer
  either fuses unpack into compute (Cougar BitNet), has already-clean
  2-op unpacks (eakv Q4_1), or uses format-specific mixed-width
  layouts that no generic intrinsic could capture (Olorin GGML Q4_K /
  Q3_K).

## v1.14.0 — 2026-05-19 — f32 transcendental family complete + Olorin-driven SIMD primitives

Closes the v1.11.0-era "Future API consistency" list. The f32 transcendental approximation family is feature-complete: `tanh_approx_f32`, `log_approx_f32`, `sin_approx_f32`, and `cos_approx_f32` join `exp_poly_f32` (v1.11.0), all sharing the same f32-vector-only contract and ~3e-6 absolute error budget. `u16x32` + `lo256_u16x32` / `hi256_u16x32` close the i16/u16 lane-extractor symmetry deferred in v1.12.0 PR #10. `wmul_u64(u32x4, u32x4) -> u64x4` ships as a fused alternative to the v1.12.0 `wmul_u64_lo` / `wmul_u64_hi` pair. Olorin-driven SIMD primitives: `permute_runtime` (AVX2 runtime data permute), `prefetch_write` / `prefetch_nta` (write-intent + non-temporal cache hints), and two-source `shuffle(a, b, [indices])`. Doc-side: the types reference now lists every lexer-accepted vector type — closing a multi-release gap that included the AVX-512BW byte/word types — and the cookbook tanh-GELU recipe was rewritten to use the new `tanh_approx_f32` instead of the catastrophic-cancellation-prone `(exp_poly_f32(2x) - 1) / (exp_poly_f32(2x) + 1)` identity.

### Added

- `permute_runtime(f32x8, i32x8) -> f32x8` and `permute_runtime(i32x8, i32x8) -> i32x8` intrinsics. Lowers to `vpermps` / `vpermd` on x86 (AVX2). ARM is rejected with a codegen error pointing at the [NEON runtime-permute workaround](docs/src/cookbook/neon-runtime-permute-workaround.md). Motivating consumer: `autoresearch/kernels/particle_life/kernel_v113.ea` (measured 2.93× over scalar on Zen 4). See `docs/src/reference/intrinsics.md` for the full spec.
- `prefetch_write(ptr, offset)` — write-intent prefetch hint. Lowers to `prefetchw` on x86 (requires `PRFCHW` CPUID; fallback `prefetcht0` on older targets) / `prfm pstl1keep` on aarch64. Reuses the existing `prefetch` typeck path and `llvm.prefetch.p0` codegen with `(rw=1, locality=3)`. Motivating consumer: chacha20 ciphertext stores; eakv dequantize destinations.
- `prefetch_nta(ptr, offset)` — non-temporal prefetch hint, bypasses L2/L3 caching. Lowers to `prefetchnta` on x86 / `prfm pldl1strm` on aarch64. Same typeck/codegen paths with `(rw=0, locality=0)`. Motivating consumer: streaming-read kernels (Q4 dequantize input, large one-pass scans).
- `shuffle(a, b, [indices])` — two-source compile-time shuffle. Indices in `[0, width)` select from `a`; indices in `[width, 2 * width)` select from `b`. Lowers via LLVM `shufflevector`; backends pick instruction (x86 `vunpcklps` / `vblendps`, aarch64 `zip1` / `tbl`). Existing single-source `shuffle(v, [indices])` is unchanged. Motivating consumers: interleave / zip primitives, lane-by-lane blends, ChaCha-style concatenate-permute across two blocks.
- `tanh_approx_f32(v: f32xN) -> f32xN` — dedicated fast vector tanh. Rational `P(x²) · x / Q(x²)` approximation in the Eigen / TensorFlow / JAX family: degree-13 numerator (odd in x), degree-6 denominator (even in x²), one fdiv per call. Clamped internally to `[-9, 9]`; max absolute error ~3e-7 across the body. Avoids `@llvm.tanh.v*f32`, which LLVM scalarizes to per-lane libm `tanhf`. Replaces the catastrophic-cancellation-prone `(exp_poly_f32(2x) - 1) / (exp_poly_f32(2x) + 1)` workaround the cookbook previously documented for tanh-GELU. Motivating consumer: Olorin's `gemma4_gelu` activation path. See `docs/superpowers/specs/2026-05-19-tanh-approx-f32-design.md`.
- `u16x32` vector token + `lo256_u16x32(u16x32) -> u16x16` / `hi256_u16x32(u16x32) -> u16x16` lane extractors. Completes the i16/u16 symmetry — the signed pair (`lo256_i16x32` / `hi256_i16x32`) shipped in v1.12.0; PR #10 explicitly deferred the unsigned siblings because the `u16x32` token itself did not exist. Pure dispatch additions on the codegen side (typeck reuses `check_lo_extract` / `check_hi_extract`, codegen reuses width-generic `compile_lo_extract` / `compile_hi_extract`); the actual new code is in the lexer/parser layer for the type token. ARM rejection inherits from the existing >128-bit guard.
- `wmul_u64(u32x4, u32x4) -> u64x4` — fused full-width widening multiply, completing the `wmul_u64` family alongside the existing `wmul_u64_lo` / `wmul_u64_hi` pair (v1.12.0). One call widens all four lanes; lowers to two `vpmuludq` + interleave via LLVM's `mul(zext, zext)` pattern-match. x86-only: the `u64x4` return type is 256-bit and rejected by the existing ARM >128-bit guard. ARM callers continue to use the lo/hi pair (each returning `u64x2`). Wider-input variants (`u32x8` / `u32x16` inputs) explicitly deferred — those require new lexer tokens and have no documented consumer yet.
- `log_approx_f32(v: f32xN) -> f32xN` — natural log via Eigen/Cephes-family polynomial approximation. Bit-level decomposition (`x = m · 2^e` with `m ∈ [0.5, 1)`), √2/2 rebalance to center the polynomial range, degree-8 Horner in `(m - 1)`, Cody-Waite recombine with `e · ln(2)`. Max absolute error ~3e-6 across `(0, +∞)`. Avoids `@llvm.log.v*f32`, which LLVM scalarizes to per-lane libm `logf`. Companion to `exp_poly_f32` (v1.11.0) and `tanh_approx_f32` (v1.14.0); composes with `exp_poly_f32` to roundtrip-test pinned at ~1e-4 relative error.
- `sin_approx_f32(v: f32xN) -> f32xN` and `cos_approx_f32(v: f32xN) -> f32xN` — polynomial sin/cos via shared mod-π/2 range reduction (2-piece Cody-Waite + FMA), Taylor-truncated polynomials over `d' ∈ [-π/4, π/4]`, and a quadrant blend. The `cos` variant reuses the same core via `q += 1` (precision-free integer shift expressing `cos(x) = sin(x + π/2)`). Max abs error ~3e-6 across `[-1e7, 1e7]`. Closes the original "Future API consistency" trio (`tanh_approx_f32` v1.14.0, `log_approx_f32` v1.14.0, sin/cos v1.14.0); the f32 transcendental approximation family is feature-complete.

### Docs

- **`docs/src/reference/types.md` AVX-512BW gap.** The 512-bit AVX-512 section listed only `f32x16`, `f64x8`, `i32x16` — none of the AVX-512BW byte/word integer types (`i8x64`, `u8x64`, `i16x32`, `u16x32`) or the AVX-512F `u64x8`. The 128-bit and 256-bit sections were also missing the unsigned wider-integer types (`u32x4`, `u64x2`, `u64x4`). All were already in the lexer; the table just hadn't kept up across v1.12.0 (`u64x{2,4,8}`) and v1.14.0 (`u16x32`). Surfaced as a follow-up in the v1.14.0 `u16x32` PR #29 spec post-mortem. The 512-bit section gained a new "Feature" column distinguishing AVX-512F (foundation) from AVX-512BW (byte/word).

## v1.13.0 — 2026-05-15 — ea bench + first aarch64 baselines + Specification umbrella

Standing benchmark suite for the v1.11.0 audit kernels. Converts performance regression detection from vigilance-dependent to mechanical: `ea bench <manifest.toml>` builds an `.ea` kernel + C harness, runs the harness pinned to one core (`taskset` on Linux), captures JSONL measurements, wraps them with environment metadata, and diffs against a committed baseline JSON. Day-one manifests cover `exp_poly_f32` (x86_64 only — kernel uses `f32x8`), `fp16_kv` (aarch64), and `gather_compose` (x86 + ARM variants), with baselines captured on the maintainer's x86_64 dev host and the Raspberry Pi 5 (Cortex-A76). Warn-only regression gate at 10% in v1.13.0 — regressions print `WARNING:` but the process still exits 0 so we collect runner-variance signal for one release before deciding the threshold. Companion docs: a new Specification umbrella at `docs/src/reference/index.md` gives the language reference a single canonical entry point, and `RELEASING.md` documents the maintainer pre-tag ritual.

### Added

#### Tooling
- **`ea bench <manifest.toml>` subcommand.** Builds an `.ea` kernel + C harness, runs the harness pinned to one core (`taskset`-gated on Linux), captures JSONL measurements on stdout, relays harness stderr with a `[harness] ` prefix, and emits a single result JSON to stdout (or `--out PATH`). Flags: `--target=`, `--avx512`, `--fp16`, `--i8mm`, `--dotprod`, `--opt-level=`, `--update-baseline`, `--no-diff`, `--out PATH`. See `docs/src/reference/bench.md` for the manifest schema and harness contract.
- **JSONL harness contract.** The v1.11.0 audit harnesses (`exp_poly_f32_harness.c`, `fp16_kv_harness.c`, `gather_compose_harness.c`) now emit one `{"kernel":"...","median_ns":N,...}` line per measurement on stdout, with banners and verify messages on stderr. The existing methodology (deterministic LCG fill, warmup, median of N runs of M inner calls, volatile sink) is unchanged.
- **Committed baselines for x86_64.** `benchmarks/v1.11.0/exp_poly_f32.baseline.json` and `gather_compose_x86.baseline.json` captured on the maintainer's dev host. Future runs diff against these.
- **Committed baselines for aarch64 (Cortex-A76).** `benchmarks/v1.11.0/fp16_kv.baseline.json` and `gather_compose_arm.baseline.json` captured on Raspberry Pi 5 (`taskset`-pinned, `--fp16` / `--dotprod` enabled, eacompute `88da108`). Both surface design-spec gaps the bench was built to make visible — see Notes below.
- **CI smoke step.** `.github/workflows/ci.yml` runs `ea bench benchmarks/v1.11.0/exp_poly_f32.bench.toml` on the x86 Linux job and uploads the result JSON as a build artifact. Warn-only this release (`|| true` guard).
- **Reference doc.** `docs/src/reference/bench.md` documents the manifest schema, harness contract, output schema, diff/baseline semantics, and a "how to add a new benchmark" recipe.

#### Documentation
- **Specification umbrella.** New `docs/src/reference/index.md` names the seven existing reference files (`types`, `intrinsics`, `cli`, `arm`, `bindings`, `python-api`, `bench`) as the normative specification, with stability/deprecation notes and a "spec wins" pointer over informative Guide and Cookbook content. Linked from the README as the single canonical "this is the spec" entry point. Closes the v1.13.0 roadmap item asking for a single doc to link as "the spec"; takes the umbrella shape rather than re-attempting a monolithic file (the previous `Specification.md` was actively removed in commit `48fa313` and stayed gitignored).
- **`RELEASING.md`.** Top-level maintainer release checklist: refresh aarch64 baselines on the Pi 5 first (intermittent access), refresh x86_64 baselines on the dev host, finalize CHANGELOG date + version bump + migration docs + `docs/public-api.txt` snapshot, run `cargo test`, tag and push. CI handles the rest via `.github/workflows/release.yml`. Replaces the v1.13.0 roadmap's "Pi 5 self-hosted CI runner" item, which is not viable given intermittent Pi access.

### Fixed

- **`exp_poly_f32.bench.toml` arch declaration.** Manifest previously declared `arch = ["x86_64", "aarch64"]`, but the kernel uses `f32x8` throughout — strictly AVX2, rejected by the type checker on ARM (`f32x8 requires AVX2; use f32x4 on ARM`). Narrowed to `arch = ["x86_64"]`. A polynomial-exp variant for ARM would need an `f32x4`-width kernel and would ship as a separate `exp_poly_f32_arm.bench.toml`; no consumer has asked for it yet.

### Notes

- **aarch64 baselines surface microarch ceilings, not regressions or codegen bugs.** Disassembly investigation root-caused both gaps to Cortex-A76 hardware limits rather than codegen misses. `fp16_kv`'s `kv_native` runs at **0.85×** of `kv_roundtrip` (4114 vs 3501 ns); codegen is native `fmla.8h` / `fmul.8h`, but A76 issues f16 and f32 SIMD ops at the same per-cycle rate — the lane-doubling benefit only materializes on Neoverse-V1/V2 (and later A-series A78+). `gather_compose_arm`'s `compose_x4` runs at **0.96×** of `scalar_loop` (98743 vs 94713 ns); the disassembly is 4 dependent scalar loads feeding 1 vector store, which is the structural ceiling for unbounded-LUT gather on NEON (no real gather instruction; SVE2's `LD1W` is unavailable on A76). Both committed as honest A76 measurements, not regressions versus a prior release. Tracked as follow-up issues for spec-target wording refinement.
- **Pi 5 self-hosted runner deferred.** Maintainer access to the Pi (`peter@10.46.0.27`) is intermittent — a flaky self-hosted runner trains everyone to ignore CI signal. This release adopts a "run `ea bench` at release-cut" ritual instead of per-PR CI. See [`RELEASING.md`](RELEASING.md).
- Autoresearch archive integration and pre-v1.11.0 benchmark migration (`fma_kernel`, `horizontal_reduction`) are out of scope for v1.13.0. Both consume `ea bench` once it exists.
- Committed baselines are host-specific; CI runner deltas (often 20%+ on libm-backed kernels) are expected and warn-only for v1.13.0.

## v1.12.0 — 2026-05-13 — deprecation infrastructure + u64 widening multiply + typed sat_add/sat_sub/abs_diff

Seven PRs since v1.11.0. The intrinsic surface now has typed spellings for `sat_add` / `sat_sub` / `abs_diff` (polymorphic forms deprecated, removal v2.0.0), a cross-platform u32×u32→u64 widening multiply (`wmul_u64_lo`/`hi`, unblocks Poly1305), and additions that close API symmetries (`widen_u8_u16_hi`, `cvt_f32_f16` width-16, i16/u16 lane extractors). New `u64x{2,4,8}` vector types underpin the widening-multiply work. A deprecation-warning runtime + `docs/migrations/` directory + `cargo public-api` CI gate land alongside, exercised by the rename batch. Two latent codegen bugs from v1.11.0 caught and fixed by the new end-to-end test discipline. 847 tests on 3-platform CI (x86 Linux, Linux ARM64, Windows).

### Added

#### Cross-platform intrinsics
- `wmul_u64_lo(u32x4, u32x4) -> u64x2` and `wmul_u64_hi(u32x4, u32x4) -> u64x2` — unsigned widening multiply, u32×u32 → u64. `_lo` widens logical lanes 0,1; `_hi` widens logical lanes 2,3. Pair them to widen all four u32 lanes. **First cross-platform `wmul_*` family member** — every other `wmul_*` is ARM-only.
  - **ARM**: `umull v.2d, v.2s, v.2s` (lo) / `umull2 v.2d, v.4s, v.4s` (hi) — single instruction each via `llvm.aarch64.neon.umull.v2i64` with the appropriate shufflevector pattern (LLVM 18 pattern-matches the high-half extract+umull to `umull2`).
  - **x86**: lowers via the canonical IR pattern `mul(zext, zext)`; backend emits `vpmuludq` after `vpmovzxdq` (lo) or `vpshufd` (hi). No reliance on the deprecated `llvm.x86.sse2.pmulu.dq` intrinsic (removed in LLVM 7+).
  - **Motivating use case**: Poly1305 5-limb radix-2^26 accumulator (25 widening multiplies per block).
- `widen_u8_u16_hi(u8x16) -> u16x8` — zero-extend the **high** 8 lanes of a `u8x16` to a `u16x8`. Sibling of `widen_u8_u16` (low half). ARM: `ushll2 v.8h, v.16b, #0` (1 insn). x86: `vpxor + vpunpckhbw` (2 insn).
- `lo128_i16x16` / `hi128_i16x16` / `lo128_u16x16` / `hi128_u16x16` / `lo256_i16x32` / `hi256_i16x32` — lane extractors filling the i16/u16 gap in the existing `lo*`/`hi*` family. Pure dispatch wiring; reuses the generic `compile_lo_extract` / `compile_hi_extract`. ARM emits `ushll`/`ushll2` (where 128-bit input applies); x86 emits `vextractf128 $1` for `hi128_*` and free truncation for `lo128_*`.
- `cvt_f32_f16(f32x16) -> i16x16` — AVX-512 width-16 form. Closes the asymmetry: `cvt_f16_f32` already accepted widths `{4, 8, 16}`; `cvt_f32_f16` was capped at `{4, 8}`. Lowers via existing `fptrunc <16 x float> to <16 x half>` → single `vcvtps2ph $4, %zmm0, %ymm0`.

#### Typed (monomorphic) spellings for sat_add / sat_sub / abs_diff
- 14 new intrinsic names; the polymorphic parents continue to compile but emit a deprecation warning. See **Deprecated** section.
  - `sat_add_i8x16`, `sat_add_u8x16`, `sat_add_i16x8`, `sat_add_u16x8` (cross-platform).
  - `sat_sub_i8x16`, `sat_sub_u8x16`, `sat_sub_i16x8`, `sat_sub_u16x8` (cross-platform).
  - `abs_diff_i8x16`, `abs_diff_u8x16`, `abs_diff_i16x8`, `abs_diff_u16x8`, `abs_diff_i32x4`, `abs_diff_u32x4` (ARM-only).
- Codegen for all typed spellings forwards to the existing `compile_sat_add` / `compile_sat_sub` / `compile_abs_diff` — same lowering, no behavior change. First real exercise of the deprecation-warning runtime.

#### Types
- `u64x2` (128-bit, both platforms), `u64x4` (256-bit, x86 AVX2), `u64x8` (512-bit, x86 AVX-512). Vector types over `u64`; mirror the existing `f64x{2,4}` plumbing. ARM rejects `u64x4` / `u64x8` at the type-validation site with a narrowing hint ("u64xN requires AVX-512/AVX2; use u64x2 on ARM").
- New lexer tokens: `TokenKind::U64x2`, `U64x4`, `U64x8`. Additive — no rename of existing tokens.

#### Deprecation-warning infrastructure
- `src/typeck/deprecations.rs`: `DeprecationInfo`, `DeprecationWarning`, and a `DEPRECATED_INTRINSICS` table. Calling an intrinsic listed in the table records a warning on the active `TypeChecker` (the intrinsic still compiles normally).
- `TypeChecker::with_deprecations(table)` for tests; `TypeChecker::warnings()` accessor; `ea_compiler::check_types_with_warnings(stmts)` library entry point.
- The compiler driver (`ea` CLI, `compile_with_options`, `compile_to_ir_with_options`, `inspect_source`) prints any collected warnings to stderr after a successful type check.
- Production `DEPRECATED_INTRINSICS` now has three entries: the polymorphic `sat_add`, `sat_sub`, `abs_diff` (first real consumers).

#### Migration documentation
- New `docs/migrations/` directory with one file per breaking release. `docs/migrations/README.md` documents the deprecation-cycle policy: minor-release warning → at least one full minor cycle → removal in the next major release.
- `docs/migrations/v1.11.0.md` retroactively documents the `maddubs_i32` → `maddubs_i16` + `madd_i16` migration.
- `docs/migrations/v1.12.0.md` covers the sat_add / sat_sub / abs_diff typed-spelling migration, plus a summary of the additive changes that don't need migration.

#### CI
- New `public-api-check` job in `.github/workflows/ci.yml`: runs `cargo public-api --simplified` and diffs against `docs/public-api.txt`. Fails CI on unintended public-API drift; intentional changes require updating the snapshot in the same PR.
- Initial snapshot committed at `docs/public-api.txt`.

### Deprecated

- **Polymorphic `sat_add` / `sat_sub` / `abs_diff` — use the typed spellings.** The polymorphic forms continue to compile but emit a deprecation warning at each call site, pointing at the typed replacement. Removal scheduled for v2.0.0. See `docs/migrations/v1.12.0.md` for the migration recipes.

### Fixed

- **x86 codegen for `sat_add` / `sat_sub` no longer produces an unresolved symbol at link time.** The previous codegen called `llvm.x86.sse2.padds.b` / `paddus.b` / `psubs.w` etc. directly, but LLVM 7+ removed those target-specific intrinsics in favor of the canonical target-independent forms (`llvm.sadd.sat.vNiM`, `llvm.uadd.sat.vNiM`, etc.). The old names link-failed with `undefined reference to llvm.x86.sse2.padds.b` whenever a program was actually built into an executable. Existing tests only compiled to object file, so the bug went unnoticed in v1.11.0. Codegen now uses the canonical intrinsic names, which the backend lowers to `padds`/`paddus` on x86 and `sqadd`/`uqadd` on ARM. Removes the x86/ARM branching in `src/codegen/simd_saturating.rs`.
- **`wmul_u64` codegen on x86** — caught during development of the new intrinsic: the analogous `llvm.x86.sse2.pmulu.dq` was also removed in LLVM 7+; new codegen uses canonical `mul(zext, zext)` IR. Same lesson, separate fix.

## v1.11.0 — 2026-05-13 — ARM I8MM + FP16 intrinsics, exp_poly_f32, pack/saturate surface

### Added

#### CLI flags
- `--fp16` flag: appends `+fullfp16` to LLVM target features, enabling native f16 SIMD codegen on ARM (Pi 5 / Cortex-A76 and newer). Rejected on non-ARM targets.
- `--i8mm` flag: appends `+i8mm` to LLVM target features, gating `smmla_i32`, `ummla_i32`, `usmmla_i32`. AArch64 only.

#### Types
- Scalar `f16` (IEEE 754 half-precision) — recognized by lexer, parser, and typeck. Counts as float in `is_float()`; element size 16 bits.
- Vector types `f16x4`, `f16x8` — arithmetic, splat, load/store, fma, and reductions all lower to native NEON f16 instructions under `--fp16`.
- Additional SIMD vector tokens: `i8x8`, `u8x8`, `i16x4`, `u16x4`, `u16x8`, `u16x16`, `i32x2`, `u32x4`, `i8x64`, `u8x64`, `i16x32`.

#### Cross-platform intrinsics
- `abs(T) -> T` for scalar and vector floats / ints.
- `bitcast_i8x16`, `bitcast_i8x32`, `bitcast_i32x4`, `bitcast_i32x8` — zero-cost LLVM bitcasts between same-size vectors.
- AVX-512 lane intrinsics (also fine on smaller targets where LLVM pattern-matches the underlying `shufflevector` mask): `concat_*`, `lo128_*`, `hi128_*`, `lo256_*`, `hi256_*`, `shuffle_i32x{8,16}`, `blend_i32`, `bcast_even_pairs_i32x{8,16}`, `bcast_odd_pairs_i32x{8,16}`.
- `f32x4_from_scalars` and `f32x8_from_scalars` — gather compose primitives (canonical NEON gather workaround; also available on x86).
- `bsrli_i8x{16,32}` / `bslli_i8x{16,32}` — byte-shift left/right logical, immediate count.
- `cvt_f16_f32` / `cvt_f32_f16` — i16↔f32 pair via f16 (NEON `fcvtl/fcvtn` on ARM, F16C `vcvtph2ps/vcvtps2ph` on x86). `cvt_f16_f32` accepts widths 4/8/16: i16x4↔f32x4 cross-platform; i16x8↔f32x8 and i16x16↔f32x16 x86-only. `cvt_f32_f16` is symmetric only up to 8: f32x4→i16x4 cross-platform; f32x8→i16x8 x86-only.
- `round_f32x{4,8}_i32x{4,8}` — round-to-nearest f32→i32.
- `pack_sat_i16x8`, `pack_sat_i32x4` — signed saturation pack (cross-platform); wide AVX2 variants `pack_sat_i16x16`, `pack_sat_i32x8` are x86-only.
- `pack_usat_i16x8`, `pack_usat_i32x4` — unsigned saturation pack (cross-platform); wide variants `pack_usat_i16x16`, `pack_usat_i32x8` are x86-only.
- `sat_add`, `sat_sub` — saturating integer add/sub for SIMD vectors.
- `exp_poly_f32(f32xN) -> f32xN` — degree-5 minimax polynomial vector exp, defined on `[-50, 50]`, ~7–8 FMAs per lane, no libm call, no scalarization.
- `to_f16(x)` and `to_i16(x)` — scalar conversion intrinsics (companions to existing `to_f32`, `to_f64`, `to_i32`, `to_i64`).
- `ptr_as_i8`, `ptr_as_u8`, `ptr_as_i16`, `ptr_as_u16`, `ptr_as_i32`, `ptr_as_u32`, `ptr_as_i64`, `ptr_as_u64`, `ptr_as_f32`, `ptr_as_f64` — zero-cost typed pointer casts.
- `widen_u8_u16(u8x16) -> u16x8` — zero-extend the low 8 lanes of a u8x16 vector to u16x8 (upper 8 lanes of the source are discarded).
- Multi-width widen variants with lane offsets: `widen_i8_f32x4_{4,8,12}`, `widen_u8_f32x4_{4,8,12}`, `widen_u8_i32x4_{4,8,12}`.

#### x86-only intrinsics
- `madd_i16` — SSE2/AVX2/AVX-512 `pmaddwd` (widths 8, 16, 32).
- `hadd_i16` — SSSE3/AVX2 `phaddw` (widths 8, 16).

#### ARM-only intrinsics
- `abs_diff(T, T) -> T` — NEON `sabd`/`uabd` for 128-bit vectors.
- `addp_i16`, `addp_i32` — NEON pairwise add.
- `wmul_i16`, `wmul_u16`, `wmul_i32`, `wmul_u32` — NEON `smull`/`umull` widening multiply.
- `vdot_lane_i32` — NEON `sdot`-by-lane (requires `--dotprod`).
- `smmla_i32`, `ummla_i32`, `usmmla_i32` — ARMv8.6-A I8MM 8×8→32 matrix-multiply-accumulate (requires `--i8mm`).
- Native f16 splat / load / store / FMA / `reduce_add` / `reduce_add_fast` / `reduce_min` / `reduce_max` (requires `--fp16`).

#### Language features
- Vector literal annotation form: `let v: i32x4 = [1, 2, 3, 4]` — the type annotation drives the element type; the suffix form (`[1i32, 2i32, ...]`) still works.
- Scalar bitwise operators: `&`, `|`, `^`, `<<`, `>>` on integer scalars (companion to the existing dot-prefixed vector ops `.&`, `.|`, etc.).

#### Documentation
- `docs/idioms/neon-gather.md` — canonical NEON-gather compose pattern.
- `docs/src/reference/intrinsics.md` — new entries for the v1.11.0 surface.
- `docs/src/cookbook/image-processing.md`, `ml-preprocessing.md` — worked examples for the new pack/saturating intrinsics.
- `docs/src/guide/common-intrinsics.md`, `docs/src/reference/arm.md`, `docs/src/reference/cli.md` — updates for new flags and surfaces.

### Changed

- `intrinsics.rs` split into nine per-family modules (`intrinsics_byteshift`, `intrinsics_conv`, `intrinsics_dotprod`, `intrinsics_f16`, `intrinsics_lane`, `intrinsics_memory`, `intrinsics_neon`, `intrinsics_pack`, `intrinsics_simd`) to keep each under the 500-line cap and group by capability.
- `simd.rs` codegen split into thirteen helper modules (`simd_arithmetic`, `simd_byteshift`, `simd_conv`, `simd_dotprod`, `simd_exp_poly`, `simd_fp16`, `simd_lane`, `simd_pack`, `simd_pack_unsigned`, `simd_saturating`, `simd_util`, `simd_wmul`, `simd_x86_dotprod`).
- `--dotprod` flag-handler refactored into the shared `append_feature` helper alongside `--fp16`/`--i8mm` (behavior unchanged; flag still ARM-only).
- NEON `gather()` error message rewritten to point at the new `f32x{4,8}_from_scalars` compose primitives and `docs/idioms/neon-gather.md`, instead of "use a scalar loop on ARM".
- Type-checker error messages improved for SIMD width / element-type mismatches across many intrinsics.
- `main.rs` slimmed (498 → 400 lines) by extracting the `ea bind` command into `src/bind_handler.rs` (115 lines).

### Fixed

- **Linux→Windows cross-compilation produces real PE32+ DLLs.** Commit `7c6a9c0`: the `SharedLib` linker step dispatched on the host triple (`#[cfg(target_os = "windows")]`), so cross-compiling from Linux to `x86_64-pc-windows-gnu` fell through to `cc -shared` and emitted ELF `.so` files dressed up as `.dll`. Dispatch now reads `opts.target_triple`: target=windows + host=windows uses `lld-link.exe` (unchanged); target=windows + host=linux uses `x86_64-w64-mingw32-gcc -shared -static-libgcc` (override with `WINDOWS_CC`); else falls back to `cc -shared -lm`. Validated by Olorin cross-building 39 SIMD kernels and loading them on Windows via `libloading`.
- **LLVM Machine Outliner disabled in hot loops.** Commits `f33ab3d` + `38fd50e`: the outliner extracted repeated instruction sequences into subroutines, producing `bl` calls that caused register spills and broke scheduling inside compute kernels (e.g. mins accumulation in Q4_K dot product). Global flag `-enable-machine-outliner=never` is now set inside `create_target_machine()` before the machine is constructed (the previous flag-setting path in `optimize_module()` ran too late to take effect).
- **`--emit-llvm` now runs optimization passes before dumping IR.** Commit `e455383`: previously `--emit-llvm` always printed unoptimized IR regardless of `--opt-level`, making it impossible to verify `alwaysinline` and other attributes. The IR dump now honors the optimization level.
- **`vpermq 0xD8` lane fixup after `vpackssdw`/`vpacksswb`.** Commit `6291514`: AVX2 pack instructions operate per 128-bit lane and produce interleaved output. A `vpermq` shuffle `[0,2,1,3]` is now emitted after each pack so callers see sequential element order (numerical correctness fix for AVX2 pack chains).
- **`pack_sat_i16x16` ARM codegen.** Commit `4658431`: the ARM split-concat implementation was missing; all three `pack_sat_*` intrinsics now have full cross-platform codegen.
- **`--fp16` gate fires for declared-but-unused f16 vector params.** Commit `a53c983`: `validate_type_for_target` previously only ran on params actually used in the function body, so declared-but-unused `f16x8` params bypassed the gate and panicked in `llvm_type()` on non-FP16 targets. The validator now runs on each param and on the return type at `declare_function` time.
- **`--fp16` cross-arch guard extended to `inspect_source` + `compile_to_ir`.** Commit `c5ed9d8`: the initial guard (`a53c983`) only covered `compile_with_options`, so `ea inspect --fp16` on x86 bypassed it. The guard is now mirrored in `inspect_source` and `compile_to_ir_with_options` for full library-API coverage.

### Removed (breaking)

- `maddubs_i32` intrinsic — replaced with `madd_i16` per commit `89130cb`. The old name hid a 2-instruction chain (`pmaddubsw + pmaddwd`) behind one symbol, violating Eä's "programmer sees the cost" philosophy. **Migration:** rewrite `let r: i32x4 = maddubs_i32(a_u8, b_i8)` as the explicit chain:
  ```
  let t: i16x8 = maddubs_i16(a_u8, b_i8)
  let r: i32x4 = madd_i16(t, ones_i16x8)
  ```
  `maddubs_i16` is retained.

### Performance

- `exp_poly_f32` throughput vs scalar `exp()` is baseline-dependent. Measured on the Phase 6 benchmarks:
  - **2.93× isolated** on x86 AMD Zen 4 + glibc 2.42 (modern scalar `expf`).
  - **2.60×** inside the bundled softmax kernel on the same host.
  - **2.23×** end-to-end on Pi 5 inside Olorin's `gemma4_gelu` kernel (Cortex-A76, glibc `expf`, no `libmvec`).
  - The spec's original "~10×" headline is an upper bound against older or scalar-only libm without a vectorized `expf`; against modern glibc the win is the 2-3× range shown above.
- Native f16 NEON eliminates the f32 round-trip on every KV read in Olorin's attention / RoPE / RMSNorm hot paths under `--fp16`.

### Notes

- `--fp16` and `--i8mm` are silently ignored at parse time on non-ARM hosts but produce an explicit error during target configuration: `error: --i8mm is only valid for AArch64 targets` and `--fp16 is incompatible with non-ARM target`.
- The two `cvt_*` intrinsics are cross-platform at the 128-bit width (i16x4 / f32x4) but x86-only at the 256-bit width (i16x8 / f32x8); ARM users get a clear error pointing at the narrower form.
- Existing `cvt_f16_f32` / `cvt_f32_f16` continue to work with or without `--fp16`; the flag only opts in to in-register f16 arithmetic.
- AVX-512 lane intrinsics use pure LLVM `shufflevector` with constant masks and rely on LLVM 18+ pattern-matching to the right ISA (`vinserti32x8`, `vextracti128`, `vpshufd`); no explicit AVX-512-only flag gate at the type-check level.

## v1.7.0 — exp intrinsic, multi-width widen, i32x16

**`exp()` intrinsic** — scalar f32/f64 plus all float vector widths (f32x4, f32x8, f32x16, f64x2, f64x4). Maps to `llvm.exp.*`. Motivated by softmax/attention kernels (eakv GQA) that need exponentiation in the hot path.

**Multi-width widen intrinsics** — `widen_u8_f32x8`, `widen_i8_f32x8`, `widen_u8_f32x16`, `widen_i8_f32x16`, `widen_u8_i32x4`, `widen_u8_i32x8`, `widen_u8_i32x16`. Extends the existing `widen_u8_f32x4`/`widen_i8_f32x4` pair to all practical SIMD widths. Enables wider quantized-to-float conversion pipelines without manual lane splitting.

**`i32x16` vector type** — 512-bit integer vector. Requires `--avx512`. Completes the i32 vector width progression (i32x4 → i32x8 → i32x16).

420 tests, all files ≤500 lines, clippy/fmt clean.

## v1.6.0 — Profile-driven consolidation

Every feature motivated by `perf stat` analysis across 6 demos. Profile first, feature second, two proofs before merge.

**Scalar `min` / `max`** — branchless min/max for i32, f32, f64. Lowers to `llvm.smin`/`llvm.smax` (CMOVcc) and `llvm.minnum`/`llvm.maxnum` (MINSS/CSEL). Attacks the 25.6% branch mispredict tax identified in 1BRC microarchitectural analysis.

**`f64x4` / `f64x2` vector types** — double-precision SIMD for statistical accumulators. f64x4 on x86 AVX2, f64x2 on ARM NEON. All existing intrinsics (load, store, splat, reduce_add, fma, select, dot operators) work on f64 vectors.

**`for` loop syntax** — `for i in 0..n step 8 { }`. Desugared to while loop in the same pass as kernel→func. Half-open range `[start, end)`, optional step clause.

**`#[cfg(x86_64)]` / `#[cfg(aarch64)]` conditional compilation** — merge platform-specific kernels into one file. Evaluated at desugar time. Eliminates the scan.ea/scan_arm.ea file duplication pattern.

**Pointer-to-pointer `**T`** — recursive pointer parsing for batch operations. `frames: **f32` gives clean signatures for multi-buffer workloads like astro_stack batch accumulation.

**`i32x8` verification** — token and parser support already existed. Full operation coverage confirmed: load, store, splat, reduce_add, select, arithmetic, multiply.

420 tests (45 new), all files ≤500 lines, clippy/fmt clean.

## v1.5.4 — Freestanding kernel correctness

**Disable LLVM loop-idiom libcalls** — LLVM's LoopIdiomRecognize pass silently replaces store-loops with `memset`/`memcpy` calls. For freestanding kernels with no C runtime, this causes linker failures on Windows (`/NODEFAULTLIB`) and hides what the programmer actually wrote on all platforms. The optimizer now sets `-disable-loop-idiom-memset` and `-disable-loop-idiom-memcpy` via `LLVMParseCommandLineOptions` before running passes. Kernels contain exactly the code the programmer wrote — no synthesized libcalls, on any platform.

**ARM build fix** — `c_char` is `u8` on ARM Linux but `i8` on x86. The loop-idiom flag setup used `*const i8` for the LLVM CLI argument pointers, which failed to compile on aarch64. Fixed by using inferred pointer types.

## v1.5 — Multi-kernel files, `static_assert`, `ea inspect`

**Multi-kernel files** — multiple structs, constants, helper functions, and exported kernels in a single `.ea` file. The full pipeline (parser, desugarer, type checker, codegen, metadata, header, all five binding generators) handles everything seamlessly. No special syntax needed — just write multiple exports.

```
struct Vec2 { x: f32, y: f32 }
const SCALE: f32 = 2.0

export kernel add(a: *f32, b: *f32, out: *mut f32) over i in n step 8 { ... }
export kernel mul(a: *f32, b: *f32, out: *mut f32) over i in n step 8 { ... }
export func dot(a: *f32, b: *f32, n: i32) -> f32 { ... }
```

**`static_assert`** — compile-time assertions evaluated during type checking. No code emitted.

```
const STEP: i32 = 8
static_assert(STEP % 4 == 0, "STEP must be SIMD-aligned")
static_assert(STEP > 0 && STEP <= 16, "STEP must be in range 1..16")
```

Supports arithmetic (`+`, `-`, `*`, `/`, `%`), comparisons (`==`, `!=`, `<`, `>`, `<=`, `>=`), and boolean logic (`&&`, `||`, `!`) on compile-time constants. Non-constant references produce clear errors.

**`ea inspect`** — analyze post-optimization instruction mix, loops, vector width, and register usage.

```bash
ea inspect kernel.ea                  # all exports, native target
ea inspect kernel.ea --avx512         # with AVX-512
ea inspect kernel.ea --target=skylake # specific CPU
```

```
=== vscale (exported) ===
  vector instructions:  12
  scalar instructions:   4
  vector width:         256-bit (f32x8)
  loops:                2 (1 main, 1 tail)
  vector registers:     ymm0, ymm1, ymm2, ymm3 (4 used)
```

## v1.4 — Output annotations

Mark `*mut` pointer parameters as outputs with buffer sizing hints. Binding generators auto-allocate and return buffers, eliminating the allocate-call-unpack pattern from host code.

```
export func transform(data: *f32, out result: *mut f32 [cap: n], n: i32) {
    let mut i: i32 = 0
    while i < n {
        result[i] = data[i] * 2.0
        i = i + 1
    }
}
```

Three forms:

| Syntax | Behavior |
|--------|----------|
| `out result: *mut f32 [cap: n]` | Auto-allocated by binding, returned to caller |
| `out result: *mut f32 [cap: n, count: actual]` | Auto-allocated with separate actual-length path |
| `out result: *mut f32` | Caller provides buffer (stays in signature) |

Generated bindings handle allocation per target:

| Target | Auto-allocation | Return type |
|--------|----------------|-------------|
| Python | `np.empty(n, dtype=np.float32)` | `np.ndarray` |
| Rust | `vec![Default::default(); n]` | `Vec<f32>` |
| C++ | `std::vector<float>(n)` | `std::vector<float>` |
| PyTorch | `torch.empty(n, dtype=torch.float32)` | `Tensor` |

Type checker validates: `out` requires `*mut` pointer type, cap identifiers must reference preceding input params or constants. Metadata JSON emits `direction`, `cap`, and `count` fields per arg. Backward-compatible: old JSON without these fields works unchanged.

## v1.3 — Kernel construct, compile-time constants, tail strategies

**`kernel`** — declarative loop construct for data-parallel operations:

```
export kernel double_it(data: *i32, out: *mut i32)
    over i in n step 1
{
    out[i] = data[i] * 2
}
```

Desugars to a function with a generated loop. The range bound (`n`) becomes the last parameter automatically. SIMD kernels use `step 4`/`step 8` for explicit vectorization.

**`tail`** — handle remainder elements when array length isn't a multiple of step:

```
export kernel vscale(data: *f32, out: *mut f32, factor: f32)
    over i in n step 8
    tail scalar { out[i] = data[i] * factor }
{
    store(out, i, load(data, i) .* splat(factor))
}
```

Three strategies: `tail scalar { ... }` (element-wise loop), `tail mask { ... }` (single masked iteration), `tail pad` (skip remainder).

**`const`** — compile-time constants inlined at every use site:

```
const BLOCK_SIZE: i32 = 64
const PI: f64 = 3.14159265358979
```

Supports integer and float types. Constants are validated at type-check time and referenced in kernel bodies, cap expressions, and function parameters.

## v1.2 — `ea bind` multi-language bindings

**`ea bind`** now generates native bindings for five targets from a single kernel:

| Flag | Output | What you get |
|------|--------|--------------|
| `--python` | `kernel.py` | NumPy ctypes module with dtype checks, length collapsing |
| `--rust` | `kernel.rs` | `extern "C"` FFI + safe wrappers with `&[T]`/`&mut [T]` |
| `--pytorch` | `kernel_torch.py` | `torch.autograd.Function` per export, tensor contiguity/device checks |
| `--cpp` | `kernel.hpp` | `namespace ea`, `extern "C"` declarations, `std::span` overloads |
| `--cmake` | `CMakeLists.txt` + `EaCompiler.cmake` | Ready-to-build CMake project skeleton |

All generators share a common JSON parser (`bind_common.rs`) and the same length-collapsing heuristic: parameters named `n`/`len`/`length`/`count`/`size`/`num` after a pointer arg are auto-filled from the slice/array/tensor size.

## v1.1 — ARM/NEON support, integration examples, CI

**ARM/AArch64 cross-compilation** — compile kernels for ARM targets with NEON (128-bit) SIMD:

```bash
ea kernel.ea --lib --target=aarch64   # produces kernel.so for ARM
```

The compiler validates vector widths at the type-check level: 128-bit types (`f32x4`, `i32x4`, `u8x16`, `i16x8`) work on ARM; 256-bit+ types (`f32x8`, `i32x8`) and x86-specific intrinsics (`maddubs`, `gather`, `scatter`) produce clear error messages with alternatives.

**Integration examples** — manual integration patterns for embedding Eä kernels into host projects. Most are now superseded by `ea bind`; see [FFmpeg filter](integrations/ffmpeg-filter/) for the remaining manual example.

**CI** — build and test on Linux x86_64, Linux ARM (aarch64), and Windows on every push.

## v1.0 — error diagnostics, masked ops, scatter/gather

**`foreach`** — auto-vectorized element-wise loops with phi-node codegen:

```
export func scale(data: *f32, out: *mut f32, n: i32, factor: f32) {
    foreach (i in 0..n) {
        out[i] = data[i] * factor
    }
}
```

`foreach` generates a scalar loop with phi nodes. LLVM may auto-vectorize at `-O2+`.
For guaranteed SIMD width, use explicit `load`/`store` with `f32x4`/`f32x8`.

**`unroll(N)`** — hint to unroll the following loop:

```
unroll(4) foreach (i in 0..n) { out[i] = data[i] * factor }
unroll(4) while i < n { ... }
```

Relies on LLVM unrolling heuristics. Not a hard guarantee.

**`prefetch(ptr, offset)`** — software prefetch hint for large-array streaming:

```
prefetch(data, i + 16)
```

**`--header`** — generate a C header alongside the object file:

```bash
ea kernel.ea --header    # produces kernel.o + kernel.h
```

```c
// kernel.h (generated)
#ifndef KERNEL_H
#define KERNEL_H
#include <stdint.h>
void scale(const float* data, float* out, int32_t n, float factor);
#endif
```

**`--emit-asm`** — emit assembly for inspection:

```bash
ea kernel.ea --emit-asm  # produces kernel.s
```

## v0.4.0

### Breaking Changes
- `maddubs(u8x16, i8x16) -> i16x8` renamed to `maddubs_i16` — update all kernels

### New Intrinsics
- `maddubs_i32(u8x16, i8x16) -> i32x4` — safe accumulation via pmaddubsw+pmaddwd chain.
  Programmer explicitly chooses the overflow model by choosing the instruction.
  No silent widening.

### Demos
- `demo/conv2d_3x3/conv_safe.ea` — i32x4 accumulator variant, immune to accumulator overflow
