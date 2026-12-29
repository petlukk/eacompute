//! v1.24.0 u32x8 as a type (AVX2, 256-bit). Until v1.23.0 `u32x8` had no
//! lexer token and parsed as a struct name, so `load` from `*u32` gave
//! u32x4, `splat` gave i32x4 and `[..]u32x8` literals were refused; each of
//! the three is checked here, plus the unsigned lowering (lshr, not ashr)
//! and the ARM error.

#[cfg(feature = "llvm")]
mod common;

#[cfg(feature = "llvm")]
mod tests {
    #[allow(unused_imports)]
    use super::common::*;

    const PRINT8: &str = r#"
        #include <stdio.h>
        #include <stdint.h>
        static void print8(const uint32_t *o) {
            printf("%u %u %u %u %u %u %u %u\n", o[0], o[1], o[2], o[3], o[4], o[5], o[6], o[7]);
        }
    "#;

    #[test]
    #[cfg(target_arch = "x86_64")]
    fn load_from_u32_pointer_is_u32x8() {
        let c = format!(
            "{PRINT8}
            extern void test(const uint32_t*, uint32_t*);
            int main() {{
                uint32_t a[8] = {{1, 2, 3, 4, 5, 6, 7, 0x80000000u}};
                uint32_t out[8];
                test(a, out);
                print8(out);
                return 0;
            }}"
        );
        assert_c_interop(
            r#"
            export func test(a: *u32, out: *mut u32) {
                let v: u32x8 = load(a, 0)
                store(out, 0, v .>> splat(1))
            }
            "#,
            &c,
            "0 1 1 2 2 3 3 1073741824",
        );
    }

    #[test]
    #[cfg(target_arch = "x86_64")]
    fn splat_is_u32x8() {
        let c = format!(
            "{PRINT8}
            extern void test(uint32_t*);
            int main() {{ uint32_t out[8]; test(out); print8(out); return 0; }}"
        );
        assert_c_interop(
            r#"
            export func test(out: *mut u32) {
                let v: u32x8 = splat(4000000000)
                store(out, 0, v)
            }
            "#,
            &c,
            "4000000000 4000000000 4000000000 4000000000 4000000000 4000000000 4000000000 4000000000",
        );
    }

    #[test]
    #[cfg(target_arch = "x86_64")]
    fn literals_are_u32x8() {
        let c = format!(
            "{PRINT8}
            extern void test(uint32_t*);
            int main() {{ uint32_t out[8]; test(out); print8(out); return 0; }}"
        );
        assert_c_interop(
            r#"
            export func test(out: *mut u32) {
                let a: u32x8 = [1, 2, 3, 4, 5, 6, 7, 8]u32x8
                let b: u32x8 = [10, 20, 30, 40, 50, 60, 70, 80]
                store(out, 0, a .+ b)
            }
            "#,
            &c,
            "11 22 33 44 55 66 77 88",
        );
    }

    #[test]
    #[cfg(target_arch = "x86_64")]
    fn shift_right_is_logical() {
        let ir = compile_to_ir(
            r#"
            export func test(a: *u32, out: *mut u32) {
                let v: u32x8 = load(a, 0)
                store(out, 0, v .>> splat(3))
            }
            "#,
        );
        assert!(ir.contains("lshr <8 x i32>"), "{ir}");
        assert!(!ir.contains("ashr"), "{ir}");
    }

    #[test]
    fn mixing_with_i32x8_is_a_type_error() {
        assert_typecheck_error(
            r#"
            export func test(a: *u32, b: *i32, out: *mut u32) {
                let x: u32x8 = load(a, 0)
                let y: i32x8 = load(b, 0)
                store(out, 0, x .+ y)
            }
            "#,
            "element type mismatch: u32 vs i32",
        );
    }

    #[test]
    fn arm_rejects_u32x8() {
        use ea_compiler::{CompileOptions, OutputMode};
        let dir = tempfile::TempDir::new().unwrap();
        let opts = CompileOptions {
            target_triple: Some("aarch64-unknown-linux-gnu".to_string()),
            target_cpu: Some("generic".to_string()),
            ..CompileOptions::default()
        };
        let e = ea_compiler::compile_with_options(
            "export func f(a: *u32, out: *mut u32) {\n    let v: u32x8 = load(a, 0)\n    store(out, 0, v)\n}\n",
            &dir.path().join("t.o"),
            OutputMode::ObjectFile,
            &opts,
        )
        .expect_err("u32x8 on ARM");
        assert!(e.to_string().contains("use u32x4 on ARM"), "{e}");
    }
}
