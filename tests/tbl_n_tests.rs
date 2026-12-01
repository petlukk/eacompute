#[cfg(feature = "llvm")]
mod common;

// NEON byte lookups over 2- and 4-register tables (v1.22.0):
// shuffle_bytes{2,4}_u8x16 (tbl, index past the table -> 0) and
// shuffle_bytes{2,4}_keep_u8x16 (tbx, index past the table -> the kept
// lane). ARM-only: x86 gets a compile error naming the alternative.
#[cfg(feature = "llvm")]
mod tests {
    use super::common::*;
    use ea_compiler::{CompileOptions, OutputMode};
    use tempfile::TempDir;

    fn arm_opts() -> CompileOptions {
        CompileOptions {
            target_triple: Some("aarch64-unknown-linux-gnu".to_string()),
            ..CompileOptions::default()
        }
    }

    fn arm_output(source: &str, mode: &str) -> String {
        let dir = TempDir::new().unwrap();
        let path = dir.path().join("t.out");
        let m = if mode == "asm" { OutputMode::Asm } else { OutputMode::LlvmIr };
        ea_compiler::compile_with_options(source, &path, m, &arm_opts()).expect("compiles for aarch64");
        std::fs::read_to_string(&path).unwrap_or_default()
    }

    const TBL4: &str = r#"
export func look4(t: *u8, idx: *u8, out: *mut u8) {
    let t0: u8x16 = load(t, 0)
    let t1: u8x16 = load(t, 16)
    let t2: u8x16 = load(t, 32)
    let t3: u8x16 = load(t, 48)
    let i: u8x16 = load(idx, 0)
    store(out, 0, shuffle_bytes4_u8x16(t0, t1, t2, t3, i))
}

export func keep4(t: *u8, idx: *u8, k: *u8, out: *mut u8) {
    let t0: u8x16 = load(t, 0)
    let t1: u8x16 = load(t, 16)
    let t2: u8x16 = load(t, 32)
    let t3: u8x16 = load(t, 48)
    let i: u8x16 = load(idx, 0)
    let kk: u8x16 = load(k, 0)
    store(out, 0, shuffle_bytes4_keep_u8x16(kk, t0, t1, t2, t3, i))
}

export func look2(t: *u8, idx: *u8, out: *mut u8) {
    let t0: u8x16 = load(t, 0)
    let t1: u8x16 = load(t, 16)
    let i: u8x16 = load(idx, 0)
    store(out, 0, shuffle_bytes2_u8x16(t0, t1, i))
}

export func keep2(t: *u8, idx: *u8, k: *u8, out: *mut u8) {
    let t0: u8x16 = load(t, 0)
    let t1: u8x16 = load(t, 16)
    let i: u8x16 = load(idx, 0)
    let kk: u8x16 = load(k, 0)
    store(out, 0, shuffle_bytes2_keep_u8x16(kk, t0, t1, i))
}
"#;

    #[test]
    fn tbl_n_lowers_to_the_neon_intrinsics() {
        let ir = arm_output(TBL4, "ir");
        for name in ["neon.tbl4.v16i8", "neon.tbx4.v16i8", "neon.tbl2.v16i8", "neon.tbx2.v16i8"] {
            assert!(ir.contains(name), "expected {name} in IR:\n{ir}");
        }
    }

    #[test]
    fn tbl_n_is_one_instruction_on_arm() {
        let asm = arm_output(TBL4, "asm");
        assert!(asm.contains("tbl\tv") && asm.contains("tbx\tv"), "expected tbl/tbx in:\n{asm}");
        assert!(!asm.lines().any(|l| l.trim_start().starts_with("bl\t")), "no call expected:\n{asm}");
    }

    #[test]
    fn tbl_n_is_a_compile_error_on_x86() {
        let dir = TempDir::new().unwrap();
        // The x86 target named, not the host's: on an aarch64 host the
        // default target is ARM, where the lookup compiles.
        let x86 = CompileOptions { target_triple: Some("x86_64-unknown-linux-gnu".to_string()), ..CompileOptions::default() };
        let err = ea_compiler::compile_with_options(TBL4, &dir.path().join("t.o"), OutputMode::ObjectFile, &x86).expect_err("ARM-only");
        let msg = err.to_string();
        assert!(msg.contains("ARM-only") && msg.contains("shuffle_bytes"), "{msg}");
    }

    #[test]
    fn tbl_n_checks_its_arguments() {
        assert_typecheck_error(
            "export func f(a: u8x16) -> u8x16 { return shuffle_bytes4_u8x16(a, a, a, a) }",
            "expects 5 u8x16 arguments",
        );
        assert_typecheck_error(
            "export func f(a: u8x16, b: i8x16) -> u8x16 { return shuffle_bytes2_u8x16(a, b, a) }",
            "expects u8x16 arguments",
        );
        assert_typecheck_error(
            "export func f(a: u8x16) -> u8x16 { return shuffle_bytes2_keep_u8x16(a, a, a) }",
            "expects 4 u8x16 arguments",
        );
    }

    #[test]
    #[cfg(target_arch = "aarch64")]
    fn tbl_n_looks_up_on_arm() {
        assert_c_interop(
            TBL4,
            r#"
            #include <stdio.h>
            #include <stdint.h>
            void look4(const uint8_t*, const uint8_t*, uint8_t*);
            void keep4(const uint8_t*, const uint8_t*, const uint8_t*, uint8_t*);
            void look2(const uint8_t*, const uint8_t*, uint8_t*);
            void keep2(const uint8_t*, const uint8_t*, const uint8_t*, uint8_t*);
            int main(void) {
                uint8_t t[64], idx[16], k[16], o[16];
                for (int i = 0; i < 64; i++) t[i] = (uint8_t)(200 - i);
                for (int i = 0; i < 16; i++) { idx[i] = (uint8_t)(i * 5); k[i] = 7; }
                int ok = 1;
                look4(t, idx, o);
                for (int i = 0; i < 16; i++) ok &= o[i] == (idx[i] < 64 ? t[idx[i]] : 0);
                keep4(t, idx, k, o);
                for (int i = 0; i < 16; i++) ok &= o[i] == (idx[i] < 64 ? t[idx[i]] : 7);
                look2(t, idx, o);
                for (int i = 0; i < 16; i++) ok &= o[i] == (idx[i] < 32 ? t[idx[i]] : 0);
                keep2(t, idx, k, o);
                for (int i = 0; i < 16; i++) ok &= o[i] == (idx[i] < 32 ? t[idx[i]] : 7);
                printf("%d\n", ok);
                return 0;
            }
        "#,
            "1",
        );
    }
}
