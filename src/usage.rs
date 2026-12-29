pub fn print_usage() {
    eprint!(
        "\
Usage: ea <file.ea> [options]
       ea bind <file.ea> --python [--rust] [--pytorch] [--cmake] [--cpp]
       ea inspect <file.ea> [--avx512] [--target=CPU]
       ea bench <manifest.toml> [--update-baseline] [--no-diff]

Options:
  -o <name>          Compile and link to executable
  --lib              Produce shared library (.so/.dll) + JSON metadata
  --opt-level=N      Optimization level 0-3 (default: 3)
  --target=CPU       Target CPU (default: native)
  --target-triple=T  Cross-compile target (e.g. aarch64-unknown-linux-gnu)
  --avx512           Enable AVX-512 (f32x16)
  --fp16             Enable ARM FEAT_FP16 native f16 SIMD (ARM only)
  --dotprod          Enable ARM dot-product (sdot/udot/vdot) (ARM only)
  --i8mm             Enable ARM I8MM (smmla/ummla/usmmla) (ARM only)
  --pclmul           Enable x86 PCLMULQDQ (clmul_*) (x86 only)
  --aes              Enable AES-NI (x86) / the crypto extension (ARM)
  --sha              Enable SHA-NI (x86 +sha) / SHA-256 (ARM +sha2)
  --emit-llvm        Print LLVM IR
  --emit-asm         Emit assembly (.s file)
  --header           Generate C header (.h)
  --emit-ast/--emit-tokens  Print AST or lexer tokens
  --print-target     Print resolved native CPU name and exit
  --help, -h / --version, -V

Subcommands:
  bench <manifest.toml>    Run a benchmark and diff against committed baseline
  inspect <file.ea>        Analyze kernel: instruction mix, loops, registers
  bind <file.ea> --python  Generate Python/NumPy bindings
  bind <file.ea> --rust    Generate Rust FFI + safe wrappers
  bind <file.ea> --pytorch Generate PyTorch autograd wrappers
  bind <file.ea> --cmake   Generate CMakeLists.txt + EaCompiler.cmake
  bind <file.ea> --cpp     Generate C++ header with std::span
"
    );
}
