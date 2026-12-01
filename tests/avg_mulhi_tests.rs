//! v1.23.0 rounding average and high multiply.
//!
//! - `avg_u8x16` / `avg_u8x32`: `(a + b + 1) >> 1` with no overflow
//!   (x86 `vpavgb`, ARM `urhadd`).
//! - `mulhi_{i16,u16}x{8,16}`: the high 16 bits of the 32-bit product
//!   (x86 `vpmulhw` / `vpmulhuw`); x86-only, a compile error on ARM.
//!
//! Tiro's lossy WebP decoder needs them in its pixel kernels, as libwebp's
//! SSE2 code uses `pavgb` (fancy upsampling) and `pmulhuw` / `pmulhw` (YUV
//! to RGB, the inverse DCT). Without them, Tiro emulated `mulhi` with
//! `madd_i16`, a shift and a pack (four instructions where one does).
//!
//! The runtime tests check every byte pair (avg) and every i16/u16 value
//! against a sample of multipliers (mulhi) against C.

#[cfg(feature = "llvm")]
#[allow(dead_code)]
mod common;

#[cfg(feature = "llvm")]
mod tests {
    use super::common::*;
    use ea_compiler::{CompileOptions, OutputMode};
    use tempfile::TempDir;

    const AVG: &str = "export func avg16(a: *u8, b: *u8, out: *mut u8, n: i32) {
    let mut i: i32 = 0
    while i < n {
        let x: u8x16 = load(a, i)
        let y: u8x16 = load(b, i)
        store(out, i, avg_u8x16(x, y))
        i = i + 16
    }
}
";
    const AVG32: &str = "export func avg32(a: *u8, b: *u8, out: *mut u8, n: i32) {
    let mut i: i32 = 0
    while i < n {
        let x: u8x32 = load(a, i)
        let y: u8x32 = load(b, i)
        store(out, i, avg_u8x32(x, y))
        i = i + 32
    }
}
";
    const MULHI: &str = "export func hs8(a: *i16, b: *i16, out: *mut i16, n: i32) {
    let mut i: i32 = 0
    while i < n {
        let x: i16x8 = load(a, i)
        let y: i16x8 = load(b, i)
        store(out, i, mulhi_i16x8(x, y))
        i = i + 8
    }
}
export func hs16(a: *i16, b: *i16, out: *mut i16, n: i32) {
    let mut i: i32 = 0
    while i < n {
        let x: i16x16 = load(a, i)
        let y: i16x16 = load(b, i)
        store(out, i, mulhi_i16x16(x, y))
        i = i + 16
    }
}
export func hu8(a: *u16, b: *u16, out: *mut u16, n: i32) {
    let mut i: i32 = 0
    while i < n {
        let x: u16x8 = load(a, i)
        let y: u16x8 = load(b, i)
        store(out, i, mulhi_u16x8(x, y))
        i = i + 8
    }
}
export func hu16(a: *u16, b: *u16, out: *mut u16, n: i32) {
    let mut i: i32 = 0
    while i < n {
        let x: u16x16 = load(a, i)
        let y: u16x16 = load(b, i)
        store(out, i, mulhi_u16x16(x, y))
        i = i + 16
    }
}
";

    /// Every (a, b) byte pair through `fname`, against C's rounding average.
    const AVG_C: &str = r#"
        #include <stdio.h>
        #include <stdint.h>
        void FNAME(const uint8_t *a, const uint8_t *b, uint8_t *out, int32_t n);
        int main(void) {
            static uint8_t a[65536], b[65536], o[65536];
            for (int i = 0; i < 65536; i++) { a[i] = (uint8_t)(i >> 8); b[i] = (uint8_t)i; }
            FNAME(a, b, o, 65536);
            int bad = 0;
            for (int i = 0; i < 65536; i++)
                if (o[i] != (uint8_t)((a[i] + b[i] + 1) >> 1)) bad++;
            printf("bad %d\n", bad);
            return 0;
        }
    "#;

    /// Every 16-bit value times a set of multipliers (the edges and VP8's
    /// constants among them), each exported function against C.
    const MULHI_C: &str = r#"
        #include <stdio.h>
        #include <stdint.h>
        void hs8(const int16_t *, const int16_t *, int16_t *, int32_t);
        void hs16(const int16_t *, const int16_t *, int16_t *, int32_t);
        void hu8(const uint16_t *, const uint16_t *, uint16_t *, int32_t);
        void hu16(const uint16_t *, const uint16_t *, uint16_t *, int32_t);
        static const int32_t K[] = {0, 1, -1, 2, 255, 256, 20091, -30068, 35468,
                                    19077, 26149, 6419, 13320, 33050, 32767, -32768,
                                    65535, 12345, 40000, 54321};
        int main(void) {
            static int16_t sa[65536], sb[65536], so[65536];
            static uint16_t ua[65536], ub[65536], uo[65536];
            int bad = 0;
            for (unsigned k = 0; k < sizeof K / sizeof K[0]; k++) {
                for (int i = 0; i < 65536; i++) {
                    sa[i] = (int16_t)(uint16_t)i; sb[i] = (int16_t)(uint16_t)K[k];
                    ua[i] = (uint16_t)i; ub[i] = (uint16_t)K[k];
                }
                for (int f = 0; f < 2; f++) {
                    if (f) hs16(sa, sb, so, 65536); else hs8(sa, sb, so, 65536);
                    for (int i = 0; i < 65536; i++)
                        if (so[i] != (int16_t)(((int32_t)sa[i] * sb[i]) >> 16)) bad++;
                    if (f) hu16(ua, ub, uo, 65536); else hu8(ua, ub, uo, 65536);
                    for (int i = 0; i < 65536; i++)
                        if (uo[i] != (uint16_t)(((uint32_t)ua[i] * ub[i]) >> 16)) bad++;
                }
            }
            printf("bad %d\n", bad);
            return 0;
        }
    "#;

    fn asm(src: &str, triple: &str, cpu: &str) -> String {
        let dir = TempDir::new().unwrap();
        let out = dir.path().join("t.s");
        let opts = CompileOptions { target_triple: Some(triple.to_string()), target_cpu: Some(cpu.to_string()), ..CompileOptions::default() };
        ea_compiler::compile_with_options(src, &out, OutputMode::Asm, &opts).expect("compile to asm");
        std::fs::read_to_string(out).unwrap()
    }

    fn arm_error(src: &str) -> String {
        let dir = TempDir::new().unwrap();
        let arm = CompileOptions { target_triple: Some("aarch64-unknown-linux-gnu".to_string()), target_cpu: Some("generic".to_string()), ..CompileOptions::default() };
        ea_compiler::compile_with_options(src, &dir.path().join("t.o"), OutputMode::ObjectFile, &arm).expect_err("x86-only").to_string()
    }

    #[test]
    #[cfg(target_arch = "x86_64")]
    fn avg_is_the_rounding_average_x86() {
        assert_c_interop(AVG, &AVG_C.replace("FNAME", "avg16"), "bad 0");
        assert_c_interop(AVG32, &AVG_C.replace("FNAME", "avg32"), "bad 0");
    }

    #[test]
    #[cfg(target_arch = "aarch64")]
    fn avg_is_the_rounding_average_arm() {
        assert_c_interop(AVG, &AVG_C.replace("FNAME", "avg16"), "bad 0");
    }

    #[test]
    #[cfg(target_arch = "x86_64")]
    fn mulhi_is_the_high_product() {
        assert_c_interop(MULHI, MULHI_C, "bad 0");
    }

    // The x86 asm checks run on x86 hosts only: the ARM CI runner's LLVM
    // has no x86 backend. The ARM asm check runs everywhere, as andnot_is_bic.
    #[test]
    #[cfg(target_arch = "x86_64")]
    fn avg_is_vpavgb() {
        let s = asm(AVG, "x86_64-unknown-linux-gnu", "x86-64-v3");
        assert!(s.contains("vpavgb"), "{s}");
        let s = asm(AVG32, "x86_64-unknown-linux-gnu", "x86-64-v3");
        assert!(s.contains("vpavgb") && s.contains("ymm"), "{s}");
        let s = asm(AVG, "x86_64-unknown-linux-gnu", "x86-64");
        assert!(s.contains("pavgb"), "{s}");
    }

    #[test]
    fn avg_is_urhadd() {
        let s = asm(AVG, "aarch64-unknown-linux-gnu", "generic");
        assert!(s.contains("urhadd\tv"), "{s}");
        assert!(!s.contains("uaddl") && !s.contains("ushr"), "{s}");
    }

    #[test]
    #[cfg(target_arch = "x86_64")]
    fn mulhi_is_vpmulhw_and_vpmulhuw() {
        let s = asm(MULHI, "x86_64-unknown-linux-gnu", "x86-64-v3");
        assert!(s.contains("vpmulhw") && s.contains("vpmulhuw") && s.contains("ymm"), "{s}");
        assert!(!s.contains("vpmulld") && !s.contains("vpmovsx") && !s.contains("vpmovzx"), "{s}");
        let s = asm(MULHI.split("export func hs16").next().unwrap(), "x86_64-unknown-linux-gnu", "x86-64");
        assert!(s.contains("pmulhw"), "{s}");
    }

    /// A byte shifted up by 8 and multiplied (libwebp's YUV conversion):
    /// with the operand's low bits known, LLVM rewrote the widened form in
    /// 32-bit lanes (vpmovzxwd, vpmulhuw, vpackusdw). The x86 intrinsic
    /// keeps it one vpmulhuw.
    #[test]
    #[cfg(target_arch = "x86_64")]
    fn mulhi_of_a_shifted_byte_stays_16_bit() {
        let src = "export func f(a: *u8, out: *mut u16) {
    let x: u8x16 = load(a, 0)
    let eight: u16x16 = splat(8)
    let k: u16x16 = splat(19077)
    store(out, 0, mulhi_u16x16(widen_u8x16_u16x16(x) .<< eight, k))
}
";
        let s = asm(src, "x86_64-unknown-linux-gnu", "x86-64-v3");
        assert!(s.contains("vpmulhuw"), "{s}");
        assert!(!s.contains("vpmovzxwd") && !s.contains("vpackusdw") && !s.contains("vpmulld"), "{s}");
    }

    /// The 16-lane forms without AVX2 (baseline x86-64): the AVX2
    /// intrinsic would crash LLVM's legalizer ("Do not know how to split
    /// the result of this operator!"); they are two xmm pmulh{u}w instead.
    #[test]
    #[cfg(target_arch = "x86_64")]
    fn mulhi_x16_without_avx2_is_two_xmm_halves() {
        let s = asm(MULHI, "x86_64-unknown-linux-gnu", "x86-64");
        assert!(s.contains("pmulhw") && s.contains("pmulhuw"), "{s}");
        assert!(!s.contains("ymm"), "{s}");
        let s = asm(MULHI, "x86_64-unknown-linux-gnu", "x86-64-v2");
        assert!(!s.contains("ymm"), "{s}");
        // An explicit -avx2 wins over the CPU.
        let dir = TempDir::new().unwrap();
        let out = dir.path().join("t.s");
        let opts = CompileOptions { target_triple: Some("x86_64-unknown-linux-gnu".to_string()), target_cpu: Some("x86-64-v3".to_string()), extra_features: "-avx2".to_string(), ..CompileOptions::default() };
        ea_compiler::compile_with_options(MULHI, &out, OutputMode::Asm, &opts).expect("compile to asm");
        let s = std::fs::read_to_string(out).unwrap();
        assert!(s.contains("pmulhuw") && !s.contains("ymm"), "{s}");
    }

    /// The halves give the same products: the whole C check, built for
    /// baseline x86-64.
    #[test]
    #[cfg(target_arch = "x86_64")]
    fn mulhi_x16_without_avx2_is_the_high_product() {
        let dir = TempDir::new().unwrap();
        let (obj, c, bin) = (dir.path().join("k.o"), dir.path().join("h.c"), dir.path().join("t"));
        let opts = CompileOptions { target_cpu: Some("x86-64".to_string()), ..CompileOptions::default() };
        ea_compiler::compile_with_options(MULHI, &obj, OutputMode::ObjectFile, &opts).expect("compile");
        std::fs::write(&c, MULHI_C).unwrap();
        let ok = std::process::Command::new("cc").args([c.to_str().unwrap(), obj.to_str().unwrap(), "-o", bin.to_str().unwrap()]).status().unwrap();
        assert!(ok.success());
        let out = std::process::Command::new(&bin).output().unwrap();
        assert_eq!(String::from_utf8_lossy(&out.stdout).trim(), "bad 0");
    }

    #[test]
    fn avg_u8x32_is_a_compile_error_on_arm() {
        let msg = arm_error(AVG32);
        assert!(msg.contains("u8x32"), "{msg}");
    }

    #[test]
    fn mulhi_is_a_compile_error_on_arm() {
        for src in [
            "export func f(a: i16x8, b: i16x8) -> i16x8 { return mulhi_i16x8(a, b) }",
            "export func f(a: u16x8, b: u16x8) -> u16x8 { return mulhi_u16x8(a, b) }",
            "export func f(a: *i16, out: *mut i16) {\n    let x: i16x16 = load(a, 0)\n    store(out, 0, mulhi_i16x16(x, x))\n}\n",
            "export func f(a: *u16, out: *mut u16) {\n    let x: u16x16 = load(a, 0)\n    store(out, 0, mulhi_u16x16(x, x))\n}\n",
        ] {
            let msg = arm_error(src);
            assert!(msg.contains("x86-only") && msg.contains("mulhi_"), "{msg}");
        }
    }

    #[test]
    fn avg_mulhi_check_their_operands() {
        assert_typecheck_error("export func f(a: i8x16, b: i8x16) -> u8x16 { return avg_u8x16(a, b) }", "u8x16");
        assert_typecheck_error("export func f(a: u8x16, b: u8x32) -> u8x16 { return avg_u8x16(a, b) }", "u8x32");
        assert_typecheck_error("export func f(a: u16x8, b: u16x8) -> i16x8 { return mulhi_i16x8(a, b) }", "i16x8");
        assert_typecheck_error("export func f(a: u16x8) -> u16x8 { return mulhi_u16x8(a) }", "expects 2 arguments");
    }
}
