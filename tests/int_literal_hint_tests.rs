#[cfg(feature = "llvm")]
mod common;

#[cfg(feature = "llvm")]
mod tests {
    use super::common::*;

    // === Integer type hints for pointer-index and u64 operands ===
    // Regression: `p[i]` gave no type hint and u64 was missing from the hint
    // filter, so `p[0] == 1` (p: *u8/*u16/*i64/*u64...) emitted
    // `icmp eq i8 %elem, i32 1` (LLVM verifier failure), and `p[0] > q[0]`
    // on *u8 / `a > b` on u64 silently used signed predicates.

    #[test]
    fn test_index_literal_compare_compiles_for_every_int_type() {
        for ty in ["u8", "i8", "u16", "i16", "u32", "i32", "u64", "i64"] {
            let ir = compile_to_ir(&format!(
                "export func f(p: *{ty}) -> i32 {{\n    if p[0] == 1 {{ return 1 }}\n    return 0\n}}\n"
            ));
            assert!(ir.contains("icmp eq"), "{ty}: {ir}");
        }
    }

    #[test]
    fn test_u64_scalar_literal_compare_compiles() {
        let ir = compile_to_ir(
            "export func f(x: u64) -> i32 {\n    if x == 1 { return 1 }\n    return 0\n}\n",
        );
        assert!(ir.contains("icmp eq i64"), "{ir}");
    }

    #[test]
    fn test_u8_index_vs_index_compare_is_unsigned() {
        assert_c_interop(
            r#"
            export func gt(p: *u8, q: *u8) -> i32 {
                if p[0] > q[0] { return 1 }
                return 0
            }
        "#,
            r#"
            #include <stdio.h>
            #include <stdint.h>
            extern int32_t gt(const uint8_t*, const uint8_t*);
            int main() {
                uint8_t a = 200, b = 100;
                printf("%d %d\n", gt(&a, &b), gt(&b, &a));
                return 0;
            }
        "#,
            "1 0",
        );
    }

    #[test]
    fn test_u64_compare_is_unsigned() {
        assert_c_interop(
            r#"
            export func gt(a: u64, b: u64) -> i32 {
                if a > b { return 1 }
                return 0
            }
        "#,
            r#"
            #include <stdio.h>
            #include <stdint.h>
            extern int32_t gt(uint64_t, uint64_t);
            int main() {
                printf("%d %d\n", gt(1ULL << 63, 1), gt(1, 1ULL << 63));
                return 0;
            }
        "#,
            "1 0",
        );
    }

    // === Literals compared with a call whose type codegen could not infer ===
    // Regression (found by Tiro's NEON IDCT): `reduce_max(bitcast_u8x16(v)) == 0`
    // emitted `icmp eq i8 %reduce, i32 0` (LLVM verifier failure), since
    // codegen's own table did not know `bitcast_*`; codegen now asks the
    // type checker, which types every call.

    #[test]
    fn test_reduce_of_bitcast_literal_compare_compiles() {
        let ir = compile_to_ir(
            "export func f(a: *i16) -> i32 {\n    let v: i16x8 = load(a, 0)\n    if reduce_max(bitcast_u8x16(v)) == 0 { return 1 }\n    return 0\n}\n",
        );
        assert!(ir.contains("icmp eq i8"), "{ir}");
    }

    #[test]
    fn test_reduce_of_bitcast_u8_compare_is_unsigned() {
        assert_c_interop(
            r#"
            export func gt(a: *i16) -> i32 {
                let v: i16x8 = load(a, 0)
                if reduce_max(bitcast_u8x16(v)) > 100 { return 1 }
                return 0
            }
        "#,
            r#"
            #include <stdio.h>
            #include <stdint.h>
            extern int32_t gt(const int16_t*);
            int main() {
                int16_t hi[8] = {200, 0, 0, 0, 0, 0, 0, 0};
                int16_t lo[8] = {50, 0, 0, 0, 0, 0, 0, 0};
                printf("%d %d\n", gt(hi), gt(lo));
                return 0;
            }
        "#,
            "1 0",
        );
    }

    #[test]
    fn test_literal_compare_with_widened_call() {
        let ir = compile_to_ir(
            "export func f(a: *u8) -> i32 {\n    let v: u8x16 = load(a, 0)\n    if reduce_add(widen_u8_u16(v)) == 7 { return 1 }\n    return 0\n}\n",
        );
        assert!(ir.contains("icmp eq i16"), "{ir}");
    }

    #[test]
    fn test_reduce_max_of_u32_vector_is_unsigned() {
        let ir = compile_to_ir(
            "export func f(a: *u32) -> u32 {\n    let v: u32x4 = load(a, 0)\n    return reduce_max(v)\n}\n",
        );
        assert!(ir.contains("reduce.umax"), "{ir}");
    }
}
