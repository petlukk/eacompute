use inkwell::values::{BasicValueEnum, FunctionValue};

use crate::ast::Expr;
use crate::error::CompileError;

use super::CodeGenerator;

/// v1.21.0 `widen_u8x16_u16x16`: `zext <16 x i8>` to `<16 x i16>`, x86
/// `vpmovzxbw ymm, xmm` (checked in the disassembly). ARM: error.
/// v1.24.0 `narrow_u64x2_u32x4`: both operands as `<4 x i32>`, then one
/// shufflevector of the even (low, little-endian) lanes, `<0, 2, 4, 6>`:
/// ARM `uzp1 .4s` (`xtn` when only lanes 0..2 are used), x86 `shufps`.
impl<'ctx> CodeGenerator<'ctx> {
    pub(crate) fn is_wide_intrinsic(name: &str) -> bool {
        matches!(name, "widen_u8x16_u16x16" | "narrow_u64x2_u32x4")
    }

    pub(super) fn compile_wide_intrinsic(
        &mut self,
        name: &str,
        args: &[Expr],
        function: FunctionValue<'ctx>,
    ) -> crate::error::Result<BasicValueEnum<'ctx>> {
        if name == "narrow_u64x2_u32x4" {
            return self.compile_narrow_u64x2_u32x4(args, function);
        }
        if self.is_arm {
            return Err(CompileError::codegen_error(format!(
                "{name}: ARM has no 256-bit vectors; use widen_u8_u16 and widen_u8_u16_hi (two u16x8)"
            )));
        }
        let v = self.compile_expr(&args[0], function)?.into_vector_value();
        let target = self.context.i16_type().vec_type(16);
        let r = self
            .builder
            .build_int_z_extend(v, target, name)
            .map_err(|e| CompileError::codegen_error(e.to_string()))?;
        Ok(r.into())
    }

    fn compile_narrow_u64x2_u32x4(
        &mut self,
        args: &[Expr],
        function: FunctionValue<'ctx>,
    ) -> crate::error::Result<BasicValueEnum<'ctx>> {
        let err = |e: inkwell::builder::BuilderError| CompileError::codegen_error(e.to_string());
        let v4i32 = self.context.i32_type().vec_type(4);
        let a = self.compile_expr(&args[0], function)?;
        let b = self.compile_expr(&args[1], function)?;
        let a = self.builder.build_bit_cast(a, v4i32, "narrow_a").map_err(err)?.into_vector_value();
        let b = self.builder.build_bit_cast(b, v4i32, "narrow_b").map_err(err)?.into_vector_value();
        let i32t = self.context.i32_type();
        let mask = inkwell::types::VectorType::const_vector(&[
            i32t.const_int(0, false),
            i32t.const_int(2, false),
            i32t.const_int(4, false),
            i32t.const_int(6, false),
        ]);
        let r = self
            .builder
            .build_shuffle_vector(a, b, mask, "narrow_u64x2_u32x4")
            .map_err(err)?;
        Ok(r.into())
    }
}
