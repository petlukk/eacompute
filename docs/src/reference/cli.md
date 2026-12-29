# CLI Reference

The `ea` binary provides three commands: compile (default), bind, and inspect.

## Compile

```bash
ea <file.ea> [flags]
```

Compile an Eä source file to a native object file (`.o`) by default.

### Flags

| Flag | Effect |
|------|--------|
| `-o <name>` | Link the object file into an executable via `cc` |
| `--lib` | Produce a shared library (`.so`/`.dll`) and metadata (`.ea.json`) |
| `--opt-level=N` | Optimization level 0--3 (default: 3) |
| `--avx512` | Enable AVX-512 vector types and intrinsics. Errors on ARM targets |
| `--dotprod` | Enable ARMv8.2-A dot product extension (`vdot_i32`). ARM targets only |
| `--i8mm` | Enable ARMv8.6-A I8MM extension (`smmla_i32`, `ummla_i32`, `usmmla_i32`). ARM targets only |
| `--pclmul` | Enable x86 PCLMULQDQ (`clmul_lo_u64x2`, `clmul_hi_u64x2`). x86-64 targets only |
| `--aes` | Enable AES-NI on x86 (`aesenc_u8x16`, `aesenclast_u8x16`) and the crypto extension on ARM (`aese_u8x16`, `aesmc_u8x16`, `clmul_*`) |
| `--sha` | Enable the SHA-256 instructions: x86 SHA-NI (`+sha`; `sha256rnds2_u32x4`, `sha256msg1_u32x4`, `sha256msg2_u32x4`), ARM `+sha2` (`sha256h_u32x4`, `sha256h2_u32x4`, `sha256su0_u32x4`, `sha256su1_u32x4`) |
| `--target=CPU` | LLVM CPU name, e.g. `skylake`, `znver3`, `native` (default: `native`) |
| `--target-triple=T` | Cross-compile to a different architecture, e.g. `aarch64-unknown-linux-gnu` |
| `--emit-llvm` | Write LLVM IR to a `.ll` file and print it to stdout |
| `--emit-asm` | Write assembly to a `.s` file |
| `--header` | Generate a C header (`.h`) for the exported functions |
| `--emit-ast` | Print the parsed AST. Does not require LLVM |
| `--emit-tokens` | Print the token stream. Does not require LLVM |
| `--help` / `-h` | Print usage information |
| `--version` / `-V` | Print compiler version |

### Examples

```bash
# Compile to object file
ea kernel.ea

# Compile and link to executable
ea kernel.ea -o kernel

# Build shared library for Python/Rust/C++ consumption
ea kernel.ea --lib

# Cross-compile for ARM
ea kernel.ea --lib --target-triple=aarch64-unknown-linux-gnu

# Emit LLVM IR for debugging
ea kernel.ea --emit-llvm

# Compile with AVX-512 support
ea kernel.ea --lib --avx512

# Cross-compile for ARM with dot product extension
ea kernel.ea --lib --target-triple=aarch64-unknown-linux-gnu --dotprod

# Cross-compile for ARM with I8MM matrix multiply
ea kernel.ea --lib --target-triple=aarch64-unknown-linux-gnu --i8mm

# Generate C header
ea kernel.ea --header
```

Compiler status output goes to stderr, so `--emit-llvm` stdout is clean for piping.

## Bind

```bash
ea bind <file.ea> --python [--rust] [--cpp] [--pytorch] [--cmake]
```

Generate language bindings from a compiled kernel. At least one language flag is required.

Requires the `.ea.json` metadata file produced by `ea <file.ea> --lib`. Run the `--lib` compile first.

### Language Flags

| Flag | Output | Description |
|------|--------|-------------|
| `--python` | `<name>.py` | Python wrapper using `ctypes` |
| `--rust` | `<name>.rs` | Rust FFI bindings |
| `--cpp` | `<name>.hpp` | C++ header with inline wrappers |
| `--pytorch` | `<name>_torch.py` | PyTorch custom op wrapper |
| `--cmake` | `CMakeLists.txt` | CMake build file for C++ integration |

### Example

```bash
# Full workflow: compile, then generate Python bindings
ea kernel.ea --lib
ea bind kernel.ea --python
```

## Inspect

```bash
ea inspect <file.ea> [target flags]
```

Post-optimization analysis of the compiled kernel. Shows instruction mix, loop structure, vector width usage, and register pressure. Accepts the same target flags as compile (`--target`, `--target-triple`, `--avx512`, `--dotprod`, `--i8mm`).

### Example

```bash
ea inspect kernel.ea
ea inspect kernel.ea --avx512
ea inspect kernel.ea --target-triple=aarch64-unknown-linux-gnu
```

## Print Target

```bash
ea --print-target
```

Print the resolved native CPU name for the current machine. Useful for understanding which CPU features the compiler will target by default.
