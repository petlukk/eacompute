use inkwell::values::{BasicValueEnum, FunctionValue};

use crate::ast::Expr;
use crate::error::CompileError;
use crate::typeck::Type;
use crate::typeck::types as typeck_types;

use super::CodeGenerator;

impl<'ctx> CodeGenerator<'ctx> {
    /// Returns true if the argument expression is a vector variable with an unsigned element type.
    /// Whether `arg` is a vector of unsigned integers, by its inferred type
    /// (any expression, not only a variable: `reduce_max(bitcast_u8x16(v))`
    /// is an unsigned maximum).
    pub(crate) fn infer_unsigned_elem_from_arg(&self, arg: &Expr) -> bool {
        matches!(self.infer_expr_type(arg), Some(Type::Vector { elem, .. }) if elem.is_unsigned_integer())
    }

    pub(crate) fn is_simd_intrinsic(name: &str) -> bool {
        matches!(
            name,
            "splat"
                | "load"
                | "store"
                | "stream_store"
                | "fence_nt"
                | "gather"
                | "gather_i32x4"
                | "gather_i32x8"
                | "gather_f32x4"
                | "gather_f32x8"
                | "scatter"
                | "load_masked"
                | "store_masked"
                | "fma"
                | "abs"
                | "sqrt"
                | "rsqrt"
                | "exp"
                | "exp_poly_f32"
                | "tanh_approx_f32"
                | "log_approx_f32"
                | "sin_approx_f32"
                | "cos_approx_f32"
                | "reduce_add"
                | "reduce_add_fast"
                | "reduce_max"
                | "reduce_min"
                | "shuffle"
                | "select"
                | "widen_i8_f32x4"
                | "widen_u8_f32x4"
                | "widen_i8_f32x8"
                | "widen_u8_f32x8"
                | "widen_i8_f32x16"
                | "widen_u8_f32x16"
                | "widen_u8_i32x4"
                | "widen_u8_i32x8"
                | "widen_u8_i32x16"
                | "widen_u8_f32x4_4"
                | "widen_u8_f32x4_8"
                | "widen_u8_f32x4_12"
                | "widen_i8_f32x4_4"
                | "widen_i8_f32x4_8"
                | "widen_i8_f32x4_12"
                | "widen_u8_i32x4_4"
                | "widen_u8_i32x4_8"
                | "widen_u8_i32x4_12"
                | "narrow_f32x4_i8"
                | "maddubs_i16"
                | "madd_i16"
                | "hadd_i16"
                | "vdot_i32"
                | "vdot_lane_i32"
                | "smmla_i32"
                | "ummla_i32"
                | "usmmla_i32"
                | "shuffle_bytes"
                | "shuffle_bytes2_u8x16"
                | "shuffle_bytes4_u8x16"
                | "shuffle_bytes2_keep_u8x16"
                | "shuffle_bytes4_keep_u8x16"
                | "to_f32"
                | "to_f64"
                | "to_f16"
                | "to_i16"
                | "to_i32"
                | "to_i64"
                | "to_u64"
                | "prefetch"
                | "prefetch_write"
                | "prefetch_nta"
                | "movemask"
                | "min"
                | "max"
                | "sat_add"
                | "sat_add_i8x16"
                | "sat_add_u8x16"
                | "sat_add_i16x8"
                | "sat_add_u16x8"
                | "sat_sub"
                | "sat_sub_i8x16"
                | "sat_sub_u8x16"
                | "sat_sub_i16x8"
                | "sat_sub_u16x8"
                | "abs_diff"
                | "abs_diff_i8x16"
                | "abs_diff_u8x16"
                | "abs_diff_i16x8"
                | "abs_diff_u16x8"
                | "abs_diff_i32x4"
                | "abs_diff_u32x4"
                | "addp_i32"
                | "addp_i16"
                | "wmul_i16"
                | "wmul_u16"
                | "wmul_i32"
                | "wmul_u32"
                | "wmul_u64_lo"
                | "wmul_u64_hi"
                | "wmul_u64"
                | "round_f32x8_i32x8"
                | "pack_sat_i32x8"
                | "pack_sat_i16x16"
                | "round_f32x4_i32x4"
                | "pack_sat_i32x4"
                | "pack_sat_i16x8"
                | "pack_usat_i32x8"
                | "pack_usat_i16x16"
                | "pack_usat_i32x4"
                | "pack_usat_i16x8"
                | "bsrli_i8x16"
                | "bsrli_i8x32"
                | "bslli_i8x16"
                | "bslli_i8x32"
                | "cvt_f16_f32"
                | "cvt_f32_f16"
                | "widen_u8_u16"
                | "widen_u8_u16_hi"
                | "concat_i8x16"
                | "concat_u8x16"
                | "concat_i8x32"
                | "concat_u8x32"
                | "concat_i32x8"
                | "concat_f32x8"
                | "lo128_i8x32"
                | "hi128_i8x32"
                | "lo128_u8x32"
                | "hi128_u8x32"
                | "lo256_i8x64"
                | "hi256_i8x64"
                | "lo256_u8x64"
                | "hi256_u8x64"
                | "lo256_i32x16"
                | "hi256_i32x16"
                | "lo256_f32x16"
                | "hi256_f32x16"
                | "lo128_i16x16"
                | "hi128_i16x16"
                | "lo128_u16x16"
                | "hi128_u16x16"
                | "lo256_i16x32"
                | "hi256_i16x32"
                | "lo256_u16x32"
                | "hi256_u16x32"
                | "bcast_even_pairs_i32x8"
                | "bcast_odd_pairs_i32x8"
                | "bcast_even_pairs_i32x16"
                | "bcast_odd_pairs_i32x16"
                | "shuffle_i32x8"
                | "shuffle_i32x16"
                | "blend_i32"
                | "bitcast_i8x16"
                | "bitcast_i8x32"
                | "bitcast_i32x4"
                | "bitcast_i32x8"
                | "bitcast_i16x8"
                | "bitcast_u8x16"
                | "bitcast_f32x4"
                | "bitcast_u8x32"
                | "bitcast_i16x16"
                | "bitcast_f32x8"
                | "bitcast_u32x4"
                | "bitcast_u64x2"
                | "f32x4_from_scalars"
                | "f32x8_from_scalars"
                | "permute_runtime"
        ) || typeck_types::parse_typed_load(name).is_some()
            || Self::is_bitmask_intrinsic(name)
            || Self::is_clmul_intrinsic(name)
            || Self::is_logic_intrinsic(name)
            || Self::is_avg_mulhi_intrinsic(name)
            || Self::is_float_intrinsic(name)
            || Self::is_wide_intrinsic(name)
            || Self::is_maskmem_intrinsic(name)
            || Self::is_aes_intrinsic(name)
            || Self::is_sha_intrinsic(name)
    }

    /// Returns true if the expression is a variable whose type is an f16 vector.
    fn value_is_f16_vector(&self, expr: &Expr) -> bool {
        if let Expr::Variable(name, _) = expr
            && let Some((_, Type::Vector { elem, .. })) = self.variables.get(name)
            && matches!(**elem, Type::F16)
        {
            return true;
        }
        false
    }

    /// Returns true if any arg is an f16 vector variable, or if the type_hint is an f16 vector.
    fn call_uses_f16(&self, args: &[Expr], type_hint: Option<&Type>) -> bool {
        if let Some(Type::Vector { elem, .. }) = type_hint
            && matches!(**elem, Type::F16)
        {
            return true;
        }
        for a in args {
            if let Expr::Variable(name, _) = a
                && let Some((_, Type::Vector { elem, .. })) = self.variables.get(name)
                && matches!(**elem, Type::F16)
            {
                return true;
            }
        }
        false
    }

    pub(crate) fn compile_simd_call(
        &mut self,
        name: &str,
        args: &[Expr],
        type_hint: Option<&Type>,
        function: FunctionValue<'ctx>,
    ) -> crate::error::Result<BasicValueEnum<'ctx>> {
        if !self.fp16 && self.call_uses_f16(args, type_hint) {
            return Err(CompileError::codegen_error(
                "f16 vector types require --fp16; use cvt_f16_f32 to compute through f32 instead",
            ));
        }
        match name {
            "splat" => {
                let elem_hint = if let Some(Type::Vector { elem, .. }) = type_hint {
                    Some(elem.as_ref())
                } else {
                    None
                };
                if matches!(elem_hint, Some(Type::F16)) {
                    return self.compile_splat_f16(args, type_hint, function);
                }
                let width = match type_hint {
                    Some(Type::Vector { width, .. }) => *width as u32,
                    _ => 4,
                };
                let val = self.compile_expr_typed(&args[0], elem_hint, function)?;
                let vec = self.build_splat(val, width)?;
                Ok(BasicValueEnum::VectorValue(vec))
            }
            "load" => {
                if let Some(Type::Vector { elem, .. }) = type_hint
                    && matches!(**elem, Type::F16)
                {
                    return self.compile_load_f16(args, type_hint, function);
                }
                self.compile_load(args, type_hint, function)
            }
            "store" => {
                if self.value_is_f16_vector(&args[2]) {
                    return self.compile_store_f16(args, function);
                }
                self.compile_store(args, function)
            }
            "stream_store" => self.compile_stream_store(args, function),
            "fence_nt" => self.compile_fence_nt(args, function),
            "gather" => self.compile_gather(args, type_hint, function),
            "gather_i32x4" | "gather_i32x8" | "gather_f32x4" | "gather_f32x8" => {
                self.compile_gather_typed(name, args, function)
            }
            "permute_runtime" => self.compile_permute_runtime(args, function),
            "scatter" => self.compile_scatter(args, function),
            "load_masked" => self.compile_load_masked(args, type_hint, function, false),
            "store_masked" => self.compile_store_masked(args, function, false),
            "fma" => {
                if self.call_uses_f16(args, None) {
                    return self.compile_fma_f16(args, function);
                }
                self.compile_fma(args, function)
            }
            "abs" => self.compile_abs(args, function),
            "sqrt" => self.compile_sqrt(args, function),
            "rsqrt" => self.compile_rsqrt(args, function),
            "exp" => self.compile_exp(args, function),
            "exp_poly_f32" => self.compile_exp_poly_f32(args, function),
            "tanh_approx_f32" => self.compile_tanh_approx_f32(args, function),
            "log_approx_f32" => self.compile_log_approx_f32(args, function),
            "sin_approx_f32" => self.compile_sin_approx_f32(args, function),
            "cos_approx_f32" => self.compile_cos_approx_f32(args, function),
            "reduce_add" | "reduce_add_fast" | "reduce_max" | "reduce_min" => {
                if self.call_uses_f16(args, None) {
                    return self.compile_reduce_f16(args, name, function);
                }
                self.compile_reduce(args, name, function)
            }
            "shuffle" => self.compile_shuffle(args, function),
            "select" => self.compile_select(args, function),
            "widen_i8_f32x4" => self.compile_widen_i8_f32(args, false, 4, 0, function),
            "widen_u8_f32x4" => self.compile_widen_i8_f32(args, true, 4, 0, function),
            "widen_i8_f32x8" => self.compile_widen_i8_f32(args, false, 8, 0, function),
            "widen_u8_f32x8" => self.compile_widen_i8_f32(args, true, 8, 0, function),
            "widen_i8_f32x16" => self.compile_widen_i8_f32(args, false, 16, 0, function),
            "widen_u8_f32x16" => self.compile_widen_i8_f32(args, true, 16, 0, function),
            "widen_u8_i32x4" => self.compile_widen_u8_i32(args, 4, 0, function),
            "widen_u8_i32x8" => self.compile_widen_u8_i32(args, 8, 0, function),
            "widen_u8_i32x16" => self.compile_widen_u8_i32(args, 16, 0, function),
            "widen_u8_f32x4_4" => self.compile_widen_i8_f32(args, true, 4, 4, function),
            "widen_u8_f32x4_8" => self.compile_widen_i8_f32(args, true, 4, 8, function),
            "widen_u8_f32x4_12" => self.compile_widen_i8_f32(args, true, 4, 12, function),
            "widen_i8_f32x4_4" => self.compile_widen_i8_f32(args, false, 4, 4, function),
            "widen_i8_f32x4_8" => self.compile_widen_i8_f32(args, false, 4, 8, function),
            "widen_i8_f32x4_12" => self.compile_widen_i8_f32(args, false, 4, 12, function),
            "widen_u8_i32x4_4" => self.compile_widen_u8_i32(args, 4, 4, function),
            "widen_u8_i32x4_8" => self.compile_widen_u8_i32(args, 4, 8, function),
            "widen_u8_i32x4_12" => self.compile_widen_u8_i32(args, 4, 12, function),
            "narrow_f32x4_i8" => self.compile_narrow_f32x4_i8(args, function),
            "maddubs_i16" => self.compile_maddubs_i16(args, function),
            "madd_i16" => self.compile_madd_i16(args, function),
            "hadd_i16" => self.compile_hadd_i16(args, function),
            "vdot_i32" => self.compile_vdot_i32(args, function),
            "vdot_lane_i32" => {
                let lane = Self::extract_imm8(&args[3])?;
                self.compile_vdot_lane_i32(args, function, lane)
            }
            "smmla_i32" => self.compile_smmla_i32(args, function),
            "ummla_i32" => self.compile_ummla_i32(args, function),
            "usmmla_i32" => self.compile_usmmla_i32(args, function),
            "shuffle_bytes" => self.compile_shuffle_bytes(args, function),
            "shuffle_bytes2_u8x16" => self.compile_shuffle_bytes_n(name, args, 2, false, function),
            "shuffle_bytes4_u8x16" => self.compile_shuffle_bytes_n(name, args, 4, false, function),
            "shuffle_bytes2_keep_u8x16" => self.compile_shuffle_bytes_n(name, args, 2, true, function),
            "shuffle_bytes4_keep_u8x16" => self.compile_shuffle_bytes_n(name, args, 4, true, function),
            "to_f32" | "to_f64" | "to_f16" | "to_i16" | "to_i32" | "to_i64" | "to_u64" => {
                self.compile_conversion(name, args, function)
            }
            "prefetch" => self.compile_prefetch(args, function, 0, 3),
            "prefetch_write" => self.compile_prefetch(args, function, 1, 3),
            "prefetch_nta" => self.compile_prefetch(args, function, 0, 0),
            "movemask" => self.compile_movemask(args, function),
            "min" | "max" => self.compile_min_max(args, name, function),
            "sat_add" | "sat_add_i8x16" | "sat_add_u8x16" | "sat_add_i16x8" | "sat_add_u16x8" => {
                self.compile_sat_add(args, function)
            }
            "sat_sub" | "sat_sub_i8x16" | "sat_sub_u8x16" | "sat_sub_i16x8" | "sat_sub_u16x8" => {
                self.compile_sat_sub(args, function)
            }
            "abs_diff" | "abs_diff_i8x16" | "abs_diff_u8x16" | "abs_diff_i16x8"
            | "abs_diff_u16x8" | "abs_diff_i32x4" | "abs_diff_u32x4" => {
                self.compile_abs_diff(args, function)
            }
            "addp_i32" => self.compile_addp_i32(args, function),
            "addp_i16" => self.compile_addp_i16(args, function),
            "wmul_i16" => self.compile_wmul_i16(args, function),
            "wmul_u16" => self.compile_wmul_u16(args, function),
            "wmul_i32" => self.compile_wmul_i32(args, function),
            "wmul_u32" => self.compile_wmul_u32(args, function),
            "wmul_u64_lo" => self.compile_wmul_u64_lo(args, function),
            "wmul_u64_hi" => self.compile_wmul_u64_hi(args, function),
            "wmul_u64" => self.compile_wmul_u64(args, function),
            "round_f32x4_i32x4" => self.compile_round_f32x4_i32x4(args, function),
            "round_f32x8_i32x8" => self.compile_round_f32x8_i32x8(args, function),
            "pack_sat_i16x8" => self.compile_pack_sat_i16x8(args, function),
            "pack_sat_i16x16" => self.compile_pack_sat_i16x16(args, function),
            "pack_sat_i32x4" => self.compile_pack_sat_i32x4(args, function),
            "pack_sat_i32x8" => self.compile_pack_sat_i32x8(args, function),
            "pack_usat_i16x8" => self.compile_pack_usat_i16x8(args, function),
            "pack_usat_i16x16" => self.compile_pack_usat_i16x16(args, function),
            "pack_usat_i32x4" => self.compile_pack_usat_i32x4(args, function),
            "pack_usat_i32x8" => self.compile_pack_usat_i32x8(args, function),
            "bsrli_i8x16" => {
                let imm = Self::extract_imm8(&args[1])?;
                self.compile_bsrli_i8x16(args, function, imm)
            }
            "bsrli_i8x32" => {
                let imm = Self::extract_imm8(&args[1])?;
                self.compile_bsrli_i8x32(args, function, imm)
            }
            "bslli_i8x16" => {
                let imm = Self::extract_imm8(&args[1])?;
                self.compile_bslli_i8x16(args, function, imm)
            }
            "bslli_i8x32" => {
                let imm = Self::extract_imm8(&args[1])?;
                self.compile_bslli_i8x32(args, function, imm)
            }
            "cvt_f16_f32" => self.compile_cvt_f16_f32(args, function),
            "cvt_f32_f16" => self.compile_cvt_f32_f16(args, function),
            "bitcast_i8x16" => self.compile_bitcast(args, function, Type::I8, 16),
            "bitcast_i8x32" => self.compile_bitcast(args, function, Type::I8, 32),
            "bitcast_i32x4" => self.compile_bitcast(args, function, Type::I32, 4),
            "bitcast_i32x8" => self.compile_bitcast(args, function, Type::I32, 8),
            "bitcast_i16x8" => self.compile_bitcast(args, function, Type::I16, 8),
            "bitcast_u8x16" => self.compile_bitcast(args, function, Type::U8, 16),
            "bitcast_f32x4" => self.compile_bitcast(args, function, Type::F32, 4),
            "bitcast_u8x32" => self.compile_bitcast(args, function, Type::U8, 32),
            "bitcast_i16x16" => self.compile_bitcast(args, function, Type::I16, 16),
            "bitcast_f32x8" => self.compile_bitcast(args, function, Type::F32, 8),
            "bitcast_u32x4" => self.compile_bitcast(args, function, Type::U32, 4),
            "bitcast_u64x2" => self.compile_bitcast(args, function, Type::U64, 2),
            "widen_u8_u16" => self.compile_widen_u8_u16(args, function),
            "widen_u8_u16_hi" => self.compile_widen_u8_u16_hi(args, function),
            "concat_i8x16" | "concat_u8x16" | "concat_i8x32" | "concat_u8x32" | "concat_i32x8"
            | "concat_f32x8" => self.compile_concat(args, function),
            "lo128_i8x32" | "lo128_u8x32" | "lo256_i8x64" | "lo256_u8x64" | "lo256_i32x16"
            | "lo256_f32x16" | "lo128_i16x16" | "lo128_u16x16" | "lo256_i16x32"
            | "lo256_u16x32" => self.compile_lo_extract(args, function),
            "hi128_i8x32" | "hi128_u8x32" | "hi256_i8x64" | "hi256_u8x64" | "hi256_i32x16"
            | "hi256_f32x16" | "hi128_i16x16" | "hi128_u16x16" | "hi256_i16x32"
            | "hi256_u16x32" => self.compile_hi_extract(args, function),
            "shuffle_i32x8" | "shuffle_i32x16" => {
                let imm = Self::extract_imm8(&args[1])?;
                self.compile_shuffle_i32(args, function, imm)
            }
            "blend_i32" => {
                let imm = Self::extract_imm8(&args[2])?;
                self.compile_blend_i32(args, function, imm)
            }
            "bcast_even_pairs_i32x8" | "bcast_even_pairs_i32x16" => {
                self.compile_bcast_pairs(args, function, false)
            }
            "bcast_odd_pairs_i32x8" | "bcast_odd_pairs_i32x16" => {
                self.compile_bcast_pairs(args, function, true)
            }
            "f32x4_from_scalars" => self.compile_f32_from_scalars(args, function, 4),
            "f32x8_from_scalars" => self.compile_f32_from_scalars(args, function, 8),
            _ if typeck_types::parse_typed_load(name).is_some() => {
                let vec_type = typeck_types::parse_typed_load(name).unwrap();
                self.compile_load(args, Some(&vec_type), function)
            }
            _ if Self::is_logic_intrinsic(name) => self.compile_logic_intrinsic(name, args, function),
            _ if Self::is_avg_mulhi_intrinsic(name) => self.compile_avg_mulhi_intrinsic(name, args, function),
            _ if Self::is_float_intrinsic(name) => self.compile_float_intrinsic(name, args, function),
            _ if Self::is_wide_intrinsic(name) => self.compile_wide_intrinsic(name, args, function),
            _ if Self::is_maskmem_intrinsic(name) => self.compile_maskmem_intrinsic(name, args, function),
            _ if Self::is_clmul_intrinsic(name) => {
                self.compile_clmul_intrinsic(name, args, function)
            }
            _ if Self::is_aes_intrinsic(name) => self.compile_aes_intrinsic(name, args, function),
            _ if Self::is_sha_intrinsic(name) => self.compile_sha_intrinsic(name, args, function),
            _ if Self::is_bitmask_intrinsic(name) => {
                self.compile_bitmask_intrinsic(name, args, function)
            }
            _ => Err(CompileError::codegen_error(format!(
                "unknown SIMD intrinsic '{name}'"
            ))),
        }
    }
}
