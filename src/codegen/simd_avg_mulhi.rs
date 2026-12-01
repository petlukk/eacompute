use inkwell::values::{BasicValueEnum, FunctionValue, VectorValue};

use crate::ast::Expr;
use crate::error::CompileError;

use super::CodeGenerator;

/// x86 CPUs (LLVM names) with AVX2. Only the choice between one ymm
/// `vpmulh{u}w` and two xmm ones depends on it, never correctness.
const AVX2_CPUS: &[&str] = &[
    "x86-64-v3", "x86-64-v4", "core-avx2", "haswell", "broadwell", "skylake", "skylake-avx512", "skx",
    "cascadelake", "cooperlake", "cannonlake", "icelake-client", "icelake-server", "rocketlake", "tigerlake",
    "sapphirerapids", "emeraldrapids", "graniterapids", "graniterapids-d", "alderlake", "raptorlake",
    "meteorlake", "arrowlake", "arrowlake-s", "lunarlake", "pantherlake", "gracemont", "sierraforest",
    "grandridge", "clearwaterforest", "knl", "knm", "bdver4", "znver1", "znver2", "znver3", "znver4", "znver5",
];

/// Whether the x86 target has AVX2: an explicit `+avx2` / `-avx2` (or
/// AVX-512) feature, else the named CPU, else (native) the host's features.
/// A target named without a CPU is `generic`, without AVX2.
pub(crate) fn x86_avx2(opts: &crate::CompileOptions) -> bool {
    let f = &opts.extra_features;
    if f.contains("-avx2") {
        return false;
    }
    if f.contains("+avx2") || f.contains("avx512") {
        return true;
    }
    match (&opts.target_cpu, &opts.target_triple) {
        (Some(cpu), _) => AVX2_CPUS.contains(&cpu.as_str()),
        (None, None) => inkwell::targets::TargetMachine::get_host_cpu_features().to_string().split(',').any(|x| x == "+avx2"),
        (None, Some(_)) => false,
    }
}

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
            if mulhi && lanes == 16 && !self.avx2 {
                return self.mulhi_halves(name, a, b);
            }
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

    /// A 16-lane `mulhi` without AVX2 (`llvm.x86.avx2.pmulh{u}.w` would
    /// crash LLVM's legalizer): the SSE2 intrinsic on each 8-lane half.
    fn mulhi_halves(
        &mut self,
        name: &str,
        a: VectorValue<'ctx>,
        b: VectorValue<'ctx>,
    ) -> crate::error::Result<BasicValueEnum<'ctx>> {
        let err = |e: inkwell::builder::BuilderError| CompileError::codegen_error(e.to_string());
        let i32t = self.context.i32_type();
        let idx = |r: std::ops::Range<u64>| inkwell::types::VectorType::const_vector(&r.map(|i| i32t.const_int(i, false)).collect::<Vec<_>>());
        let half_ty = self.context.i16_type().vec_type(8);
        let intrinsic = if name == "mulhi_i16x16" { "llvm.x86.sse2.pmulh.w" } else { "llvm.x86.sse2.pmulhu.w" };
        let fn_type = half_ty.fn_type(&[half_ty.into(), half_ty.into()], false);
        let f = self.module.get_function(intrinsic).unwrap_or_else(|| self.module.add_function(intrinsic, fn_type, None));
        let poison = a.get_type().get_poison();
        let mut halves = Vec::with_capacity(2);
        for r in [0..8u64, 8..16] {
            let x = self.builder.build_shuffle_vector(a, poison, idx(r.clone()), "mulhi.x").map_err(err)?;
            let y = self.builder.build_shuffle_vector(b, poison, idx(r), "mulhi.y").map_err(err)?;
            let h = self
                .builder
                .build_call(f, &[x.into(), y.into()], name)
                .map_err(err)?
                .try_as_basic_value()
                .basic()
                .ok_or_else(|| CompileError::codegen_error(format!("{name} did not return a value")))?;
            halves.push(h.into_vector_value());
        }
        let r = self.builder.build_shuffle_vector(halves[0], halves[1], idx(0..16), name).map_err(err)?;
        Ok(r.into())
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
