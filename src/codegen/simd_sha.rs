use inkwell::values::{BasicValueEnum, FunctionValue};

use crate::ast::Expr;
use crate::error::CompileError;

use super::CodeGenerator;

/// v1.24.0 SHA-256 instructions. The two architectures split the
/// compression and the message schedule differently, so each instruction
/// is its own intrinsic and the other architecture's is a compile error
/// naming its counterpart, never an emulation: x86 (SHA-NI)
/// `sha256rnds2_u32x4`, `sha256msg1_u32x4`, `sha256msg2_u32x4`; AArch64
/// `sha256h_u32x4`, `sha256h2_u32x4`, `sha256su0_u32x4`,
/// `sha256su1_u32x4`. All need `--sha` (x86 `+sha`, not part of
/// x86-64-v3; AArch64 `+sha2`).
impl<'ctx> CodeGenerator<'ctx> {
    pub(crate) fn is_sha_intrinsic(name: &str) -> bool {
        Self::sha_info(name).is_some()
    }

    /// (LLVM intrinsic, is x86, the other architecture's counterpart).
    fn sha_info(name: &str) -> Option<(&'static str, bool, &'static str)> {
        Some(match name {
            "sha256rnds2_u32x4" => (
                "llvm.x86.sha256rnds2",
                true,
                "sha256h_u32x4 and sha256h2_u32x4 (four rounds)",
            ),
            "sha256msg1_u32x4" => ("llvm.x86.sha256msg1", true, "sha256su0_u32x4"),
            "sha256msg2_u32x4" => ("llvm.x86.sha256msg2", true, "sha256su1_u32x4"),
            "sha256h_u32x4" => (
                "llvm.aarch64.crypto.sha256h",
                false,
                "sha256rnds2_u32x4 (two rounds)",
            ),
            "sha256h2_u32x4" => (
                "llvm.aarch64.crypto.sha256h2",
                false,
                "sha256rnds2_u32x4 (two rounds)",
            ),
            "sha256su0_u32x4" => ("llvm.aarch64.crypto.sha256su0", false, "sha256msg1_u32x4"),
            "sha256su1_u32x4" => ("llvm.aarch64.crypto.sha256su1", false, "sha256msg2_u32x4"),
            _ => return None,
        })
    }

    pub(super) fn compile_sha_intrinsic(
        &mut self,
        name: &str,
        args: &[Expr],
        function: FunctionValue<'ctx>,
    ) -> crate::error::Result<BasicValueEnum<'ctx>> {
        let (llvm_name, x86, other) = Self::sha_info(name)
            .ok_or_else(|| CompileError::codegen_error(format!("unknown SHA intrinsic {name}")))?;
        let insn = &name[..name.len() - 6];
        if x86 && self.is_arm {
            return Err(CompileError::codegen_error(format!(
                "{name} is x86-only (SHA-NI {insn}); on AArch64 use {other}"
            )));
        }
        if !x86 && !self.is_arm {
            return Err(CompileError::codegen_error(format!(
                "{name} is AArch64-only ({insn}); on x86-64 use {other}"
            )));
        }
        if !self.sha {
            let what = if self.is_arm {
                "the SHA-256 crypto extension (sha2)"
            } else {
                "SHA-NI, which is not part of x86-64-v3"
            };
            return Err(CompileError::codegen_error(format!(
                "{name} needs {what}; compile with --sha"
            )));
        }
        let mut vals = Vec::with_capacity(args.len());
        for a in args {
            vals.push(self.compile_expr(a, function)?.into_vector_value().into());
        }
        let v4i32 = self.context.i32_type().vec_type(4);
        let f = self.module.get_function(llvm_name).unwrap_or_else(|| {
            let params = vec![v4i32.into(); vals.len()];
            self.module
                .add_function(llvm_name, v4i32.fn_type(&params, false), None)
        });
        self.builder
            .build_call(f, &vals, name)
            .map_err(|e| CompileError::codegen_error(e.to_string()))?
            .try_as_basic_value()
            .basic()
            .ok_or_else(|| CompileError::codegen_error(format!("{name} did not return a value")))
    }
}
