use inkwell::values::{BasicValueEnum, FunctionValue, VectorValue};

use crate::ast::Expr;
use crate::error::CompileError;

use super::CodeGenerator;

/// v1.23.0 rounding average and high multiply.
/// - `mulhi` calls the x86 intrinsic (`llvm.x86.{sse2,avx2}.pmulh{u}.w`).
///   The widened form (extend, multiply, shift, truncate) is not safe:
///   when LLVM knows the operand's low bits (a byte shifted up by 8, as
///   libwebp's YUV conversion feeds it), it rewrites the product in 32-bit
///   lanes (`vpmovzxwd`, `vpmulhuw`, `vpackusdw`).
/// - `avg` is the widened form on x86, which is LLVM's own canonical form of
///   `pavgb` (instcombine turns `llvm.x86.sse2.pavg.b` into it), and NEON's
///   `urhadd` intrinsic on ARM.
///
/// The tests check the disassembly.
impl<'ctx> CodeGenerator<'ctx> {
    pub(crate) fn is_avg_mulhi_intrinsic(name: &str) -> bool {
        matches!(
            name,
            "avg_u8x16" | "avg_u8x32" | "mulhi_i16x8" | "mulhi_i16x16" | "mulhi_u16x8" | "mulhi_u16x16"
        )
    }

    pub(super) fn compile_avg_mulhi_intrinsic(
        &mut self,
        name: &str,
        args: &[Expr],
        function: FunctionValue<'ctx>,
    ) -> crate::error::Result<BasicValueEnum<'ctx>> {
        let mulhi = name.starts_with("mulhi_");
        if mulhi && self.is_arm {
            return Err(CompileError::codegen_error(format!(
                "{name} is x86-only (pmulhw/pmulhuw); NEON has no 16-bit high multiply. \
                 On ARM widen with smull/umull (or madd) and shift right by 16"
            )));
        }
        let a = self.compile_expr(&args[0], function)?.into_vector_value();
        let b = self.compile_expr(&args[1], function)?.into_vector_value();
        if mulhi || self.is_arm {
            let lanes = a.get_type().get_size();
            let intrinsic = match (name, lanes) {
                ("avg_u8x16", _) => "llvm.aarch64.neon.urhadd.v16i8",
                ("mulhi_i16x8", _) => "llvm.x86.sse2.pmulh.w",
                ("mulhi_u16x8", _) => "llvm.x86.sse2.pmulhu.w",
                ("mulhi_i16x16", _) => "llvm.x86.avx2.pmulh.w",
                ("mulhi_u16x16", _) => "llvm.x86.avx2.pmulhu.w",
                _ => return Err(CompileError::codegen_error(format!("{name} has no lowering for this target"))),
            };
            let ty = a.get_type();
            let fn_type = ty.fn_type(&[ty.into(), ty.into()], false);
            let f = self.module.get_function(intrinsic).unwrap_or_else(|| self.module.add_function(intrinsic, fn_type, None));
            return self
                .builder
                .build_call(f, &[a.into(), b.into()], name)
                .map_err(|e| CompileError::codegen_error(e.to_string()))?
                .try_as_basic_value()
                .basic()
                .ok_or_else(|| CompileError::codegen_error(format!("{name} did not return a value")));
        }
        self.build_avg(a, b).map(Into::into).map_err(|e| CompileError::codegen_error(e.to_string()))
    }

    fn wide_of(&self, v: VectorValue<'ctx>) -> inkwell::types::VectorType<'ctx> {
        let lanes = v.get_type().get_size();
        let bits = v.get_type().get_element_type().into_int_type().get_bit_width();
        self.context.custom_width_int_type(bits * 2).vec_type(lanes)
    }

    /// `(zext a + zext b + 1) >> 1`, truncated.
    fn build_avg(
        &self,
        a: VectorValue<'ctx>,
        b: VectorValue<'ctx>,
    ) -> Result<VectorValue<'ctx>, inkwell::builder::BuilderError> {
        let wide = self.wide_of(a);
        let lanes = wide.get_size() as usize;
        let one = wide.get_element_type().into_int_type().const_int(1, false);
        let ones = inkwell::types::VectorType::const_vector(&vec![one; lanes]);
        let wa = self.builder.build_int_z_extend(a, wide, "avg.a")?;
        let wb = self.builder.build_int_z_extend(b, wide, "avg.b")?;
        let s = self.builder.build_int_add(wa, wb, "avg.s")?;
        let s = self.builder.build_int_add(s, ones, "avg.r")?;
        let h = self.builder.build_right_shift(s, ones, false, "avg.h")?;
        self.builder.build_int_truncate(h, a.get_type(), "avg")
    }
}
