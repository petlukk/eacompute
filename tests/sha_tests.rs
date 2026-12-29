//! v1.24.0 SHA-256 instructions behind `--sha`, all u32x4: x86 (SHA-NI)
//! sha256rnds2_u32x4, sha256msg1_u32x4, sha256msg2_u32x4; AArch64
//! sha256h_u32x4, sha256h2_u32x4, sha256su0_u32x4, sha256su1_u32x4.
//!
//! Native or error: each is a compile error on the other architecture,
//! naming its counterpart, and without --sha a compile error naming it.
//! On the host, one whole compression of the padded block "abc" is checked
//! against FIPS 180-4 (x86 with SHA-NI; AArch64 with the sha2 extension).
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

    /// One SHA-256 compression with SHA-NI. The state is packed into ABEF /
    /// CDGH, each 4-round group is two sha256rnds2 (wk in xmm0), and the
    /// next message group is msg2(msg1(w0, w1) + w[t-7], w3).
    const COMPRESS_X86: &str = r#"
export func sha256_block(state: *mut u32, block: *u8, k: *u32) {
    let s0: u32x4 = load(state, 0)
    let s1: u32x4 = load(state, 4)
    let mut abef: u32x4 = shuffle(s0, s1, [5, 4, 1, 0])
    let mut cdgh: u32x4 = shuffle(s0, s1, [7, 6, 3, 2])
    let abef0: u32x4 = abef
    let cdgh0: u32x4 = cdgh
    let bswap: u8x16 = [3, 2, 1, 0, 7, 6, 5, 4, 11, 10, 9, 8, 15, 14, 13, 12]
    let b0: u8x16 = load(block, 0)
    let b1: u8x16 = load(block, 16)
    let b2: u8x16 = load(block, 32)
    let b3: u8x16 = load(block, 48)
    let mut w0: u32x4 = bitcast_u32x4(shuffle_bytes(b0, bswap))
    let mut w1: u32x4 = bitcast_u32x4(shuffle_bytes(b1, bswap))
    let mut w2: u32x4 = bitcast_u32x4(shuffle_bytes(b2, bswap))
    let mut w3: u32x4 = bitcast_u32x4(shuffle_bytes(b3, bswap))
    for g in 0..16 {
        let kk: u32x4 = load(k, g * 4)
        let wk: u32x4 = w0 .+ kk
        cdgh = sha256rnds2_u32x4(cdgh, abef, wk)
        abef = sha256rnds2_u32x4(abef, cdgh, shuffle(wk, [2, 3, 0, 1]))
        let t: u32x4 = sha256msg2_u32x4(sha256msg1_u32x4(w0, w1) .+ shuffle(w2, w3, [1, 2, 3, 4]), w3)
        w0 = w1
        w1 = w2
        w2 = w3
        w3 = t
    }
    abef = abef .+ abef0
    cdgh = cdgh .+ cdgh0
    store(state, 0, shuffle(abef, cdgh, [3, 2, 7, 6]))
    store(state, 4, shuffle(abef, cdgh, [1, 0, 5, 4]))
}
"#;

    /// One SHA-256 compression with the AArch64 SHA-256 instructions: four
    /// rounds are sha256h + sha256h2 (h2 takes the abcd from before h), the
    /// next message group is su1(su0(w0, w1), w2, w3).
    const COMPRESS_ARM: &str = r#"
export func sha256_block(state: *mut u32, block: *u8, k: *u32) {
    let mut abcd: u32x4 = load(state, 0)
    let mut efgh: u32x4 = load(state, 4)
    let abcd0: u32x4 = abcd
    let efgh0: u32x4 = efgh
    let bswap: u8x16 = [3, 2, 1, 0, 7, 6, 5, 4, 11, 10, 9, 8, 15, 14, 13, 12]
    let b0: u8x16 = load(block, 0)
    let b1: u8x16 = load(block, 16)
    let b2: u8x16 = load(block, 32)
    let b3: u8x16 = load(block, 48)
    let mut w0: u32x4 = bitcast_u32x4(shuffle_bytes(b0, bswap))
    let mut w1: u32x4 = bitcast_u32x4(shuffle_bytes(b1, bswap))
    let mut w2: u32x4 = bitcast_u32x4(shuffle_bytes(b2, bswap))
    let mut w3: u32x4 = bitcast_u32x4(shuffle_bytes(b3, bswap))
    for g in 0..16 {
        let kk: u32x4 = load(k, g * 4)
        let wk: u32x4 = w0 .+ kk
        let prev: u32x4 = abcd
        abcd = sha256h_u32x4(abcd, efgh, wk)
        efgh = sha256h2_u32x4(efgh, prev, wk)
        let t: u32x4 = sha256su1_u32x4(sha256su0_u32x4(w0, w1), w2, w3)
        w0 = w1
        w1 = w2
        w2 = w3
        w3 = t
    }
    store(state, 0, abcd .+ abcd0)
    store(state, 4, efgh .+ efgh0)
}
"#;

    fn opts((triple, cpu): (&str, &str), sha: bool) -> CompileOptions {
        let feat = if triple.starts_with("aarch64") {
            "+sha2"
        } else {
            "+sha"
        };
        CompileOptions {
            target_triple: Some(triple.to_string()),
            target_cpu: Some(cpu.to_string()),
            extra_features: if sha { feat.to_string() } else { String::new() },
            ..CompileOptions::default()
        }
    }

    fn asm(src: &str, target: (&str, &str)) -> String {
        let dir = TempDir::new().unwrap();
        let out = dir.path().join("t.s");
        ea_compiler::compile_with_options(src, &out, OutputMode::Asm, &opts(target, true))
            .expect("compile to asm");
        std::fs::read_to_string(out).unwrap()
    }

    fn error(src: &str, target: (&str, &str), sha: bool) -> String {
        let dir = TempDir::new().unwrap();
        match ea_compiler::compile_with_options(
            src,
            &dir.path().join("t.o"),
            OutputMode::ObjectFile,
            &opts(target, sha),
        ) {
            Ok(()) => panic!("compiled"),
            Err(e) => e.to_string(),
        }
    }

    fn one(call: &str) -> String {
        format!(
            "export func f(a: *u32, out: *mut u32) {{\n    let x: u32x4 = load(a, 0)\n    let y: u32x4 = load(a, 4)\n    let z: u32x4 = load(a, 8)\n    store(out, 0, {call})\n}}\n"
        )
    }

    fn has_insn(asm: &str, insn: &str) -> bool {
        asm.contains(&format!("{insn}\t")) || asm.contains(&format!("{insn} "))
    }

    #[test]
    #[cfg(target_arch = "x86_64")]
    fn x86_compression_has_the_sha_ni_instructions() {
        let a = asm(COMPRESS_X86, X86);
        assert!(has_insn(&a, "sha256rnds2"), "{a}");
        assert!(has_insn(&a, "sha256msg1"), "{a}");
        assert!(has_insn(&a, "sha256msg2"), "{a}");
    }

    #[test]
    #[cfg(target_arch = "x86_64")]
    fn x86_each_is_one_instruction() {
        for (call, insn) in [
            ("sha256rnds2_u32x4(x, y, z)", "sha256rnds2"),
            ("sha256msg1_u32x4(x, y)", "sha256msg1"),
            ("sha256msg2_u32x4(x, y)", "sha256msg2"),
        ] {
            let a = asm(&one(call), X86);
            assert_eq!(a.matches(insn).count(), 1, "{call}: {a}");
        }
    }

    #[test]
    fn arm_compression_has_the_sha2_instructions() {
        let a = asm(COMPRESS_ARM, ARM);
        assert!(has_insn(&a, "sha256h"), "{a}");
        assert!(has_insn(&a, "sha256h2"), "{a}");
        assert!(has_insn(&a, "sha256su0"), "{a}");
        assert!(has_insn(&a, "sha256su1"), "{a}");
    }

    #[test]
    fn arm_each_is_one_instruction() {
        for (call, insn) in [
            ("sha256h_u32x4(x, y, z)", "sha256h\t"),
            ("sha256h2_u32x4(x, y, z)", "sha256h2\t"),
            ("sha256su0_u32x4(x, y)", "sha256su0\t"),
            ("sha256su1_u32x4(x, y, z)", "sha256su1\t"),
        ] {
            let a = asm(&one(call), ARM);
            assert_eq!(a.matches(insn).count(), 1, "{call}: {a}");
        }
    }

    #[test]
    #[cfg(target_arch = "x86_64")]
    fn x86_needs_sha() {
        let e = error(COMPRESS_X86, X86, false);
        assert!(e.contains("--sha") && e.contains("SHA-NI") && e.contains("x86-64-v3"), "{e}");
    }

    #[test]
    fn arm_needs_sha() {
        let e = error(COMPRESS_ARM, ARM, false);
        assert!(e.contains("--sha") && e.contains("sha2"), "{e}");
    }

    #[test]
    fn x86_intrinsics_on_arm_name_their_counterparts() {
        for (call, other) in [
            ("sha256rnds2_u32x4(x, y, z)", "sha256h_u32x4 and sha256h2_u32x4"),
            ("sha256msg1_u32x4(x, y)", "sha256su0_u32x4"),
            ("sha256msg2_u32x4(x, y)", "sha256su1_u32x4"),
        ] {
            let e = error(&one(call), ARM, true);
            assert!(e.contains("x86-only") && e.contains(other), "{call}: {e}");
        }
    }

    #[test]
    #[cfg(target_arch = "x86_64")]
    fn arm_intrinsics_on_x86_name_their_counterparts() {
        for (call, other) in [
            ("sha256h_u32x4(x, y, z)", "sha256rnds2_u32x4"),
            ("sha256h2_u32x4(x, y, z)", "sha256rnds2_u32x4"),
            ("sha256su0_u32x4(x, y)", "sha256msg1_u32x4"),
            ("sha256su1_u32x4(x, y, z)", "sha256msg2_u32x4"),
        ] {
            let e = error(&one(call), X86, true);
            assert!(e.contains("AArch64-only") && e.contains(other), "{call}: {e}");
        }
    }

    /// The other architecture's feature does not enable the instructions:
    /// `+sha` is not AArch64's `+sha2`.
    #[test]
    fn arm_sha_feature_is_sha2() {
        let mut o = opts(ARM, false);
        o.extra_features = "+sha".to_string();
        let dir = TempDir::new().unwrap();
        let e = ea_compiler::compile_with_options(
            &one("sha256su0_u32x4(x, y)"),
            &dir.path().join("t.o"),
            OutputMode::ObjectFile,
            &o,
        )
        .expect_err("+sha is not the AArch64 feature");
        assert!(e.to_string().contains("--sha"), "{e}");
    }

    #[test]
    fn wrong_argument_type_is_a_type_error() {
        let src = "export func f(a: *u8, out: *mut u8) {\n    let x: u8x16 = load(a, 0)\n    store(out, 0, sha256su0_u32x4(x, x))\n}\n";
        let e = error(src, ARM, true);
        assert!(e.contains("sha256su0_u32x4 expects u32x4"), "{e}");
    }

    #[test]
    fn wrong_arity_is_a_type_error() {
        let e = error(&one("sha256rnds2_u32x4(x, y)"), ARM, true);
        assert!(e.contains("sha256rnds2_u32x4 expects 3 arguments"), "{e}");
        let e = error(&one("sha256msg1_u32x4(x, y, z)"), ARM, true);
        assert!(e.contains("sha256msg1_u32x4 expects 2 arguments"), "{e}");
    }

    /// FIPS 180-4 (and its example "abc"): one padded block, one
    /// compression from the initial hash value.
    const HARNESS: &str = r#"
#include <stdint.h>
#include <stdio.h>
#include <string.h>
void sha256_block(uint32_t *state, const uint8_t *block, const uint32_t *k);
static const uint32_t K[64] = {
    0x428a2f98, 0x71374491, 0xb5c0fbcf, 0xe9b5dba5, 0x3956c25b, 0x59f111f1, 0x923f82a4, 0xab1c5ed5,
    0xd807aa98, 0x12835b01, 0x243185be, 0x550c7dc3, 0x72be5d74, 0x80deb1fe, 0x9bdc06a7, 0xc19bf174,
    0xe49b69c1, 0xefbe4786, 0x0fc19dc6, 0x240ca1cc, 0x2de92c6f, 0x4a7484aa, 0x5cb0a9dc, 0x76f988da,
    0x983e5152, 0xa831c66d, 0xb00327c8, 0xbf597fc7, 0xc6e00bf3, 0xd5a79147, 0x06ca6351, 0x14292967,
    0x27b70a85, 0x2e1b2138, 0x4d2c6dfc, 0x53380d13, 0x650a7354, 0x766a0abb, 0x81c2c92e, 0x92722c85,
    0xa2bfe8a1, 0xa81a664b, 0xc24b8b70, 0xc76c51a3, 0xd192e819, 0xd6990624, 0xf40e3585, 0x106aa070,
    0x19a4c116, 0x1e376c08, 0x2748774c, 0x34b0bcb5, 0x391c0cb3, 0x4ed8aa4a, 0x5b9cca4f, 0x682e6ff3,
    0x748f82ee, 0x78a5636f, 0x84c87814, 0x8cc70208, 0x90befffa, 0xa4506ceb, 0xbef9a3f7, 0xc67178f2,
};
int main(void) {
    uint32_t h[8] = {0x6a09e667, 0xbb67ae85, 0x3c6ef372, 0xa54ff53a,
                     0x510e527f, 0x9b05688c, 0x1f83d9ab, 0x5be0cd19};
    uint8_t block[64];
    memset(block, 0, sizeof block);
    memcpy(block, "abc", 3);
    block[3] = 0x80;
    block[63] = 24; /* message length in bits, big-endian */
    sha256_block(h, block, K);
    for (int i = 0; i < 8; i++) printf("%08x", h[i]);
    printf("\n");
    return 0;
}
"#;

    #[test]
    fn compression_of_abc_matches_fips180_on_host() {
        if cfg!(target_arch = "x86_64") && !host_has("sha_ni") {
            eprintln!("skipped: the host CPU has no SHA-NI");
            return;
        }
        if cfg!(target_arch = "aarch64") && !host_has("sha2") {
            eprintln!("skipped: the host CPU has no sha2");
            return;
        }
        let (host, src) = if cfg!(target_arch = "x86_64") {
            (X86, COMPRESS_X86)
        } else {
            (ARM, COMPRESS_ARM)
        };
        let dir = TempDir::new().unwrap();
        let obj = dir.path().join("kernel.o");
        let mut o = opts(host, true);
        o.target_triple = None; // the host triple: its C ABI
        o.target_cpu = None; // the host CPU
        ea_compiler::compile_with_options(src, &obj, OutputMode::ObjectFile, &o).expect("compile");
        let c_path = dir.path().join("h.c");
        let bin = dir.path().join("h");
        std::fs::write(&c_path, HARNESS).unwrap();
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
        assert_eq!(
            String::from_utf8_lossy(&out.stdout).trim(),
            "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"
        );
    }

    /// A CPU flag in /proc/cpuinfo (x86 "flags", AArch64 "Features"); true
    /// when the file cannot be read, so a missing flag is never silent on
    /// Linux.
    fn host_has(flag: &str) -> bool {
        match std::fs::read_to_string("/proc/cpuinfo") {
            Ok(s) => s
                .lines()
                .filter(|l| l.starts_with("flags") || l.starts_with("Features"))
                .any(|l| l.split_whitespace().any(|w| w == flag)),
            Err(_) => true,
        }
    }

    /// `--sha` on the command line picks the target's feature: it works
    /// for AArch64 whether it comes before or after the triple.
    #[test]
    fn sha_flag_picks_the_target_feature() {
        let dir = TempDir::new().unwrap();
        let src = dir.path().join("k.ea");
        std::fs::write(&src, one("sha256su0_u32x4(x, y)")).unwrap();
        for args in [
            ["--sha", "--target-triple=aarch64-unknown-linux-gnu"],
            ["--target-triple=aarch64-unknown-linux-gnu", "--sha"],
        ] {
            let out = Command::new(env!("CARGO_BIN_EXE_ea"))
                .arg(&src)
                .args(args)
                .arg("--emit-asm")
                .current_dir(dir.path())
                .output()
                .unwrap();
            assert!(
                out.status.success(),
                "{}",
                String::from_utf8_lossy(&out.stderr)
            );
            let a = std::fs::read_to_string(dir.path().join("k.s")).unwrap();
            assert!(a.contains("sha256su0"), "{a}");
        }
    }

    #[test]
    #[cfg(target_arch = "x86_64")]
    fn sha_flag_is_accepted_for_x86_64() {
        let dir = TempDir::new().unwrap();
        let src = dir.path().join("k.ea");
        std::fs::write(&src, one("sha256msg1_u32x4(x, y)")).unwrap();
        let out = Command::new(env!("CARGO_BIN_EXE_ea"))
            .arg(&src)
            .args(["--sha", "--target-triple=x86_64-unknown-linux-gnu", "--emit-asm"])
            .current_dir(dir.path())
            .output()
            .unwrap();
        assert!(
            out.status.success(),
            "{}",
            String::from_utf8_lossy(&out.stderr)
        );
        let a = std::fs::read_to_string(dir.path().join("k.s")).unwrap();
        assert!(a.contains("sha256msg1"), "{a}");
    }
}
