//! v1.24.0 u64 -> u32 narrowing and the u64x2 <-> u32x4 bitcasts.
//!
//! `narrow_u64x2_u32x4(a, b)` keeps the low 32 bits of each 64-bit lane,
//! a's in lanes 0..2 and b's in lanes 2..4 (ARM `uzp1`, `xtn` when only the
//! low half is used; x86 `shufps`). `bitcast_u32x4` / `bitcast_u64x2`
//! reinterpret 128 bits, no instruction. The consumer is a Poly1305 kernel
//! that keeps u64x2 accumulators and feeds their low halves to
//! `wmul_u64_lo` / `wmul_u64_hi`.
//!
//! Tests that compile for the x86 triple are gated to x86 hosts: the LLVM on
//! the ubuntu-24.04-arm runner has no x86 backend.

#[cfg(feature = "llvm")]
mod tests {
    use ea_compiler::{CompileOptions, OutputMode};
    use std::process::Command;
    use tempfile::TempDir;

    #[allow(dead_code)] // only used by tests gated to x86 hosts
    const X86: (&str, &str) = ("x86_64-unknown-linux-gnu", "x86-64-v3");
    const ARM: (&str, &str) = ("aarch64-unknown-linux-gnu", "generic");

    const NARROW: &str = "export func narrow(a: *u64, b: *u64, out: *mut u32) {\n    let x: u64x2 = load(a, 0)\n    let y: u64x2 = load(b, 0)\n    store(out, 0, narrow_u64x2_u32x4(x, y))\n}\n";

    /// A u64x2 accumulator in a register (computed, not loaded), its low
    /// halves narrowed and multiplied by r: the Poly1305 shape.
    const ACC_MUL: &str = "export func acc_mul(a: *u64, c: *u64, r: *u32, out: *mut u64) {\n    let x: u64x2 = load(a, 0)\n    let y: u64x2 = load(c, 0)\n    let acc: u64x2 = x .+ y\n    let rr: u32x4 = load(r, 0)\n    let n: u32x4 = narrow_u64x2_u32x4(acc, acc)\n    store(out, 0, wmul_u64_lo(n, rr))\n}\n";

    const BITCASTS: &str = "export func casts(a: *u64, out: *mut u64, out32: *mut u32) {\n    let x: u64x2 = load(a, 0)\n    let u: u32x4 = bitcast_u32x4(x)\n    store(out32, 0, u)\n    let one: u32x4 = splat(1)\n    store(out, 0, bitcast_u64x2(u .+ one))\n}\n";

    fn opts((triple, cpu): (&str, &str)) -> CompileOptions {
        CompileOptions {
            target_triple: Some(triple.to_string()),
            target_cpu: Some(cpu.to_string()),
            ..CompileOptions::default()
        }
    }

    fn asm(src: &str, target: (&str, &str)) -> String {
        let dir = TempDir::new().unwrap();
        let out = dir.path().join("t.s");
        ea_compiler::compile_with_options(src, &out, OutputMode::Asm, &opts(target))
            .expect("compile to asm");
        std::fs::read_to_string(out).unwrap()
    }

    fn error(src: &str) -> String {
        let dir = TempDir::new().unwrap();
        match ea_compiler::compile_with_options(
            src,
            &dir.path().join("t.o"),
            OutputMode::ObjectFile,
            &opts(ARM),
        ) {
            Ok(()) => panic!("compiled"),
            Err(e) => e.to_string(),
        }
    }

    #[test]
    fn arm_narrow_is_uzp1() {
        let a = asm(NARROW, ARM);
        assert!(a.contains("uzp1\tv0.4s"), "{a}");
    }

    #[test]
    fn arm_narrow_of_a_register_into_wmul_is_xtn_umull() {
        let a = asm(ACC_MUL, ARM);
        assert!(a.contains("xtn\t") || a.contains("uzp1\t"), "{a}");
        assert!(a.contains("umull\t"), "{a}");
    }

    #[test]
    #[cfg(target_arch = "x86_64")]
    fn x86_narrow_is_one_shuffle() {
        let a = asm(NARROW, X86);
        assert!(a.contains("shufps") || a.contains("pshufd"), "{a}");
    }

    #[test]
    fn bitcasts_are_free() {
        let a = asm(BITCASTS, ARM);
        // load, splat, add, two stores: no lane moves.
        for insn in ["uzp", "zip", "trn", "ext\t", "rev"] {
            assert!(!a.contains(insn), "{insn}: {a}");
        }
    }

    #[test]
    fn narrow_wants_u64x2() {
        let src = "export func f(a: *u32, out: *mut u32) {\n    let x: u32x4 = load(a, 0)\n    store(out, 0, narrow_u64x2_u32x4(x, x))\n}\n";
        let e = error(src);
        assert!(e.contains("narrow_u64x2_u32x4 expects u64x2"), "{e}");
    }

    #[test]
    fn narrow_wants_two_arguments() {
        let src = "export func f(a: *u64, out: *mut u32) {\n    let x: u64x2 = load(a, 0)\n    store(out, 0, narrow_u64x2_u32x4(x))\n}\n";
        let e = error(src);
        assert!(e.contains("narrow_u64x2_u32x4 expects 2 arguments"), "{e}");
    }

    #[test]
    fn bitcast_u64x2_needs_128_bits() {
        let src = "export func f(a: *u32, out: *mut u64) {\n    let x: u32x8 = load(a, 0)\n    store(out, 0, bitcast_u64x2(x))\n}\n";
        let dir = TempDir::new().unwrap();
        let e = ea_compiler::compile_with_options(
            src,
            &dir.path().join("t.o"),
            OutputMode::ObjectFile,
            &CompileOptions::default(),
        )
        .expect_err("256 -> 128 bits");
        assert!(e.to_string().contains("matching bit widths"), "{e}");
    }

    #[test]
    fn values_on_host() {
        let src = format!("{NARROW}{ACC_MUL}{BITCASTS}");
        let dir = TempDir::new().unwrap();
        let obj = dir.path().join("kernel.o");
        ea_compiler::compile_with_options(
            &src,
            &obj,
            OutputMode::ObjectFile,
            &CompileOptions::default(),
        )
        .expect("compile");
        let c = r#"
#include <stdint.h>
#include <stdio.h>
void narrow(const uint64_t *a, const uint64_t *b, uint32_t *out);
void acc_mul(const uint64_t *a, const uint64_t *c, const uint32_t *r, uint64_t *out);
void casts(const uint64_t *a, uint64_t *out, uint32_t *out32);
int main(void) {
    int bad = 0;
    uint64_t a[2] = {0x1122334455667788u, 0xfedcba9876543210u};
    uint64_t b[2] = {0x00000001ffffffffu, 0x8000000000000001u};
    uint32_t n[4];
    narrow(a, b, n);
    bad += n[0] != 0x55667788u || n[1] != 0x76543210u || n[2] != 0xffffffffu || n[3] != 1u;

    uint64_t c[2] = {0x0000000100000000u, 0x0000000000000005u};
    uint32_t r[4] = {3, 0xffffffffu, 7, 9};
    uint64_t m[2];
    acc_mul(a, c, r, m);
    bad += m[0] != (uint64_t)0x55667788u * 3u;
    bad += m[1] != (uint64_t)0x76543215u * 0xffffffffu;

    uint64_t o[2];
    uint32_t o32[4];
    casts(a, o, o32);
    bad += o32[0] != 0x55667788u || o32[1] != 0x11223344u || o32[2] != 0x76543210u || o32[3] != 0xfedcba98u;
    bad += o[0] != 0x1122334555667789u || o[1] != 0xfedcba9976543211u;
    printf("%d\n", bad);
    return 0;
}
"#;
        let c_path = dir.path().join("h.c");
        let bin = dir.path().join("h");
        std::fs::write(&c_path, c).unwrap();
        let st = Command::new("cc")
            .args([
                c_path.to_str().unwrap(),
                obj.to_str().unwrap(),
                "-o",
                bin.to_str().unwrap(),
            ])
            .status()
            .unwrap();
        assert!(st.success());
        let out = Command::new(&bin).output().unwrap();
        assert_eq!(String::from_utf8_lossy(&out.stdout).trim(), "0");
    }
}
