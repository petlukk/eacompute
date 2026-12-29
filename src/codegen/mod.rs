#[cfg(feature = "llvm")]
mod arm_rejection;
#[cfg(feature = "llvm")]
mod builtins;
#[cfg(feature = "llvm")]
mod comparisons;
#[cfg(feature = "llvm")]
mod expressions;
#[cfg(feature = "llvm")]
mod simd;
mod simd_aes;
mod simd_sha;
#[cfg(feature = "llvm")]
mod simd_arithmetic;
#[cfg(feature = "llvm")]
mod simd_bitmask;
#[cfg(feature = "llvm")]
mod simd_byteshift;
mod simd_clmul;
mod simd_float;
mod simd_maskmem;
mod simd_wide;
mod simd_logic;
mod simd_avg_mulhi;
#[cfg(feature = "llvm")]
mod simd_conv;
#[cfg(feature = "llvm")]
mod simd_dotprod;
#[cfg(feature = "llvm")]
mod simd_exp_poly;
#[cfg(feature = "llvm")]
mod simd_fence;
#[cfg(feature = "llvm")]
mod simd_fp16;
#[cfg(feature = "llvm")]
mod simd_lane;
#[cfg(feature = "llvm")]
mod simd_log_approx;
#[cfg(feature = "llvm")]
mod simd_masked;
#[cfg(feature = "llvm")]
mod simd_math;
#[cfg(feature = "llvm")]
mod simd_memory;
#[cfg(feature = "llvm")]
mod simd_pack;
#[cfg(feature = "llvm")]
mod simd_pack_unsigned;
#[cfg(feature = "llvm")]
mod simd_saturating;
#[cfg(feature = "llvm")]
mod simd_sin_cos_approx;
#[cfg(feature = "llvm")]
mod simd_tanh_approx;
#[cfg(feature = "llvm")]
mod simd_util;
#[cfg(feature = "llvm")]
mod simd_wmul;
#[cfg(feature = "llvm")]
mod simd_x86_dotprod;
#[cfg(feature = "llvm")]
mod statements;
#[cfg(feature = "llvm")]
mod statements_select;
#[cfg(feature = "llvm")]
mod structs;

#[cfg(feature = "llvm")]
use std::collections::HashMap;

#[cfg(feature = "llvm")]
use inkwell::AddressSpace;
#[cfg(feature = "llvm")]
use inkwell::DLLStorageClass;
#[cfg(feature = "llvm")]
use inkwell::builder::Builder;
#[cfg(feature = "llvm")]
use inkwell::context::Context;
#[cfg(feature = "llvm")]
use inkwell::module::{Linkage, Module};
#[cfg(feature = "llvm")]
use inkwell::types::{BasicMetadataTypeEnum, BasicType, BasicTypeEnum};
#[cfg(feature = "llvm")]
use inkwell::values::{FunctionValue, PointerValue};

#[cfg(feature = "llvm")]
use crate::ast::{Literal, Stmt, TypeAnnotation};
#[cfg(feature = "llvm")]
use crate::error::CompileError;
#[cfg(feature = "llvm")]
use crate::typeck::Type;

#[cfg(feature = "llvm")]
pub struct CodeGenerator<'ctx> {
    pub(crate) context: &'ctx Context,
    pub(crate) module: Module<'ctx>,
    pub(crate) builder: Builder<'ctx>,
    pub(crate) variables: HashMap<String, (PointerValue<'ctx>, Type)>,
    pub(crate) functions: HashMap<String, FunctionValue<'ctx>>,
    pub(crate) func_signatures: HashMap<String, (Vec<Type>, Option<Type>)>,
    pub(crate) struct_types: HashMap<String, inkwell::types::StructType<'ctx>>,
    pub(crate) struct_fields: HashMap<String, Vec<(String, u32, Type)>>,
    pub(crate) avx512: bool,
    /// Whether the x86 target has AVX2 (`super::simd_avg_mulhi::x86_avx2`).
    pub(crate) avx2: bool,
    pub(crate) dotprod: bool,
    pub(crate) i8mm: bool,
    pub(crate) fp16: bool,
    pub(crate) pclmul: bool,
    pub(crate) aes: bool,
    /// `--sha`: x86 `+sha` (SHA-NI), AArch64 `+sha2`.
    pub(crate) sha: bool,
    pub(crate) is_arm: bool,
    pub(crate) constants: HashMap<String, (Type, Literal)>,
    /// The program's type checker, when the caller kept it: the source of
    /// a call's result type for literal hints (`infer_expr_type`).
    pub(crate) types: Option<crate::typeck::TypeChecker>,
}

#[cfg(feature = "llvm")]
impl<'ctx> CodeGenerator<'ctx> {
    /// Keep the program's type checker for typing expressions (see
    /// [`Self::types`]).
    pub(crate) fn set_types(&mut self, types: crate::typeck::TypeChecker) {
        self.types = Some(types);
    }

    pub fn new(context: &'ctx Context, module_name: &str, opts: &crate::CompileOptions) -> Self {
        let module = context.create_module(module_name);
        let builder = context.create_builder();

        if let Some(ref triple) = opts.target_triple {
            use inkwell::targets::TargetTriple;
            module.set_triple(&TargetTriple::create(triple));
        }

        // On Windows, LLVM emits a reference to _fltused in every object that
        // uses floating-point.  It is an MSVC CRT sentinel (int = 1) that is
        // never called at runtime.  Defining it here satisfies lld-link without
        // /FORCE:UNRESOLVED and without linking against the CRT.
        #[cfg(target_os = "windows")]
        {
            let i32_ty = context.i32_type();
            let fltused = module.add_global(i32_ty, Some(AddressSpace::default()), "_fltused");
            fltused.set_initializer(&i32_ty.const_int(1, false));
            fltused.set_linkage(Linkage::External);
        }

        Self {
            context,
            module,
            builder,
            variables: HashMap::new(),
            functions: HashMap::new(),
            func_signatures: HashMap::new(),
            struct_types: HashMap::new(),
            struct_fields: HashMap::new(),
            avx512: opts.extra_features.contains("avx512"),
            avx2: simd_avg_mulhi::x86_avx2(opts),
            dotprod: opts.extra_features.contains("dotprod"),
            i8mm: opts.extra_features.contains("i8mm"),
            fp16: opts.extra_features.contains("fullfp16"),
            pclmul: opts.extra_features.contains("pclmul"),
            aes: opts.extra_features.contains("+aes"),
            sha: crate::sha_enabled(opts),
            is_arm: opts.is_arm(),
            constants: HashMap::new(),
            types: None,
        }
    }

    pub fn compile_program(&mut self, stmts: &[Stmt]) -> crate::error::Result<()> {
        self.declare_printf();

        for stmt in stmts {
            if let Stmt::Const {
                name, ty, value, ..
            } = stmt
            {
                let resolved = Self::resolve_annotation(ty);
                self.constants
                    .insert(name.clone(), (resolved, value.clone()));
            }
        }

        for stmt in stmts {
            if let Stmt::Struct { name, fields, .. } = stmt {
                self.register_struct(name, fields);
            }
        }

        for stmt in stmts {
            if let Stmt::Function {
                name,
                params,
                return_type,
                export,
                ..
            } = stmt
            {
                self.declare_function(name, params, return_type.as_ref(), *export)?;
            }
        }

        for stmt in stmts {
            if let Stmt::Function {
                name,
                params,
                body,
                return_type,
                ..
            } = stmt
            {
                self.compile_function(name, params, body, return_type.as_ref())?;
            }
        }

        Ok(())
    }

    fn declare_printf(&mut self) {
        let i32_type = self.context.i32_type();
        let i8_ptr_type = self.context.ptr_type(AddressSpace::default());
        let printf_type = i32_type.fn_type(&[BasicMetadataTypeEnum::from(i8_ptr_type)], true);
        let printf = self
            .module
            .add_function("printf", printf_type, Some(Linkage::External));
        self.functions.insert("printf".to_string(), printf);
    }

    fn register_struct(&mut self, name: &str, fields: &[crate::ast::StructField]) {
        let field_types: Vec<BasicTypeEnum> = fields
            .iter()
            .map(|f| {
                let ty = Self::resolve_annotation(&f.ty);
                self.llvm_type(&ty)
            })
            .collect();
        let struct_type = self.context.struct_type(&field_types, false);
        self.struct_types.insert(name.to_string(), struct_type);
        let field_map: Vec<(String, u32, Type)> = fields
            .iter()
            .enumerate()
            .map(|(i, f)| {
                let ty = Self::resolve_annotation(&f.ty);
                (f.name.clone(), i as u32, ty)
            })
            .collect();
        self.struct_fields.insert(name.to_string(), field_map);
    }

    pub(crate) fn llvm_type(&self, ty: &Type) -> BasicTypeEnum<'ctx> {
        match ty {
            Type::I8 | Type::U8 => BasicTypeEnum::IntType(self.context.i8_type()),
            Type::I16 | Type::U16 => BasicTypeEnum::IntType(self.context.i16_type()),
            Type::I32 | Type::U32 | Type::IntLiteral => {
                BasicTypeEnum::IntType(self.context.i32_type())
            }
            Type::I64 | Type::U64 => BasicTypeEnum::IntType(self.context.i64_type()),
            Type::F16 => BasicTypeEnum::FloatType(self.context.f16_type()),
            Type::F32 => BasicTypeEnum::FloatType(self.context.f32_type()),
            Type::F64 | Type::FloatLiteral => BasicTypeEnum::FloatType(self.context.f64_type()),
            Type::Bool | Type::Mask(_) => BasicTypeEnum::IntType(self.context.bool_type()),
            Type::Pointer { .. } => {
                BasicTypeEnum::PointerType(self.context.ptr_type(AddressSpace::default()))
            }
            Type::Vector { elem, width } => {
                let elem_ty = self.llvm_type(elem);
                match elem_ty {
                    BasicTypeEnum::IntType(t) => t.vec_type(*width as u32).into(),
                    BasicTypeEnum::FloatType(t) => t.vec_type(*width as u32).into(),
                    BasicTypeEnum::PointerType(t) => t.vec_type(*width as u32).into(),
                    _ => panic!(
                        "internal compiler error: unsupported vector element type '{elem}' (please report this bug)"
                    ),
                }
            }
            Type::Struct(name) => {
                if let Some(st) = self.struct_types.get(name) {
                    BasicTypeEnum::StructType(*st)
                } else {
                    panic!(
                        "internal compiler error: struct type '{name}' not found (please report this bug)"
                    )
                }
            }
            Type::String | Type::Void => {
                panic!(
                    "internal compiler error: type '{ty}' cannot be compiled (please report this bug)"
                )
            }
        }
    }

    /// Allocate a stack slot in the function's entry block, regardless of where
    /// the builder is currently positioned.
    ///
    /// `alloca` re-executes every time control reaches it, so an alloca emitted
    /// inside a loop body allocates fresh stack on each iteration and is never
    /// reclaimed until the function returns — the stack grows without bound.
    /// mem2reg/SROA only seed promotion from the entry block, so such allocas
    /// also survive optimization. Hoisting every alloca to the entry block (the
    /// standard "static alloca" frontend pattern) makes it a single fixed slot
    /// that promotes reliably at every opt level. Uses a throwaway builder so
    /// the caller's insertion point is left untouched.
    pub(crate) fn entry_block_alloca(
        &self,
        function: FunctionValue<'ctx>,
        llvm_ty: BasicTypeEnum<'ctx>,
        name: &str,
    ) -> crate::error::Result<PointerValue<'ctx>> {
        let builder = self.context.create_builder();
        let entry = function.get_first_basic_block().ok_or_else(|| {
            CompileError::codegen_error("function has no entry block for alloca".to_string())
        })?;
        match entry.get_first_instruction() {
            Some(first) => builder.position_before(&first),
            None => builder.position_at_end(entry),
        }
        builder
            .build_alloca(llvm_ty, name)
            .map_err(|e| CompileError::codegen_error(e.to_string()))
    }

    pub(crate) fn type_alignment(ty: &Type) -> u32 {
        match ty {
            Type::Bool | Type::Mask(_) | Type::I8 | Type::U8 => 1,
            Type::I16 | Type::U16 => 2,
            Type::I32 | Type::U32 | Type::F32 | Type::IntLiteral => 4,
            Type::I64 | Type::U64 | Type::F64 | Type::FloatLiteral | Type::Pointer { .. } => 8,
            _ => 4,
        }
    }

    pub(crate) fn resolve_annotation(ann: &TypeAnnotation) -> Type {
        match ann {
            TypeAnnotation::Named(name, _) => match name.as_str() {
                "i8" => Type::I8,
                "u8" => Type::U8,
                "i16" => Type::I16,
                "u16" => Type::U16,
                "i32" => Type::I32,
                "u32" => Type::U32,
                "i64" => Type::I64,
                "u64" => Type::U64,
                "f16" => Type::F16,
                "f32" => Type::F32,
                "f64" => Type::F64,
                "bool" => Type::Bool,
                other => Type::Struct(other.to_string()),
            },
            TypeAnnotation::Pointer {
                mutable,
                restrict,
                inner,
                ..
            } => {
                let inner_type = Self::resolve_annotation(inner);
                Type::Pointer {
                    mutable: *mutable,
                    restrict: *restrict,
                    inner: Box::new(inner_type),
                }
            }
            TypeAnnotation::Vector { elem, width, .. } => {
                let elem_type = Self::resolve_annotation(elem);
                Type::Vector {
                    elem: Box::new(elem_type),
                    width: *width,
                }
            }
        }
    }

    fn declare_function(
        &mut self,
        name: &str,
        params: &[crate::ast::Param],
        return_type: Option<&TypeAnnotation>,
        export: bool,
    ) -> crate::error::Result<()> {
        let param_types: Vec<BasicMetadataTypeEnum> = {
            let mut out = Vec::with_capacity(params.len());
            for p in params {
                let ty = Self::resolve_annotation(&p.ty);
                self.validate_type_for_target(&ty)?;
                out.push(self.llvm_type(&ty).into());
            }
            out
        };

        let fn_type = match return_type {
            Some(ann) => {
                let ret_ty = Self::resolve_annotation(ann);
                self.validate_type_for_target(&ret_ty)?;
                let llvm_ret = self.llvm_type(&ret_ty);
                llvm_ret.fn_type(&param_types, false)
            }
            None => {
                if name == "main" {
                    self.context.i32_type().fn_type(&param_types, false)
                } else {
                    self.context.void_type().fn_type(&param_types, false)
                }
            }
        };

        let linkage = if export || name == "main" {
            Some(Linkage::External)
        } else {
            Some(Linkage::Private)
        };

        let function = self.module.add_function(name, fn_type, linkage);

        // On Windows PE/COFF, ExternalLinkage alone does not place a symbol in
        // the DLL export table — dllexport is required for that.  On Linux/ELF
        // ExternalLinkage is sufficient; this attribute is a harmless no-op there.
        if export {
            function
                .as_global_value()
                .set_dll_storage_class(DLLStorageClass::Export);
        }

        // Eä functions never throw exceptions or unwind the stack.
        let nounwind_id = inkwell::attributes::Attribute::get_named_enum_kind_id("nounwind");
        let nounwind = self.context.create_enum_attribute(nounwind_id, 0);
        function.add_attribute(inkwell::attributes::AttributeLoc::Function, nounwind);

        // Non-exported helpers must always be inlined — Eä has no recursion
        // and private functions exist solely as helpers within one compilation unit.
        if !export && name != "main" {
            let inline_id = inkwell::attributes::Attribute::get_named_enum_kind_id("alwaysinline");
            let inline_attr = self.context.create_enum_attribute(inline_id, 0);
            function.add_attribute(inkwell::attributes::AttributeLoc::Function, inline_attr);
        }

        for (i, param) in params.iter().enumerate() {
            if let TypeAnnotation::Pointer { restrict: true, .. } = &param.ty {
                let kind_id = inkwell::attributes::Attribute::get_named_enum_kind_id("noalias");
                let attr = self.context.create_enum_attribute(kind_id, 0);
                function.add_attribute(inkwell::attributes::AttributeLoc::Param(i as u32), attr);
            }
        }

        self.functions.insert(name.to_string(), function);

        let sig_param_types: Vec<Type> = params
            .iter()
            .map(|p| Self::resolve_annotation(&p.ty))
            .collect();
        let sig_ret = return_type.map(Self::resolve_annotation);
        self.func_signatures
            .insert(name.to_string(), (sig_param_types, sig_ret));

        Ok(())
    }

    pub(crate) fn validate_type_for_target(&self, ty: &Type) -> crate::error::Result<()> {
        if let Type::Vector { elem, .. } = ty
            && matches!(**elem, Type::F16)
            && !self.fp16
        {
            return Err(CompileError::codegen_error(
                "f16 vector types require --fp16; use cvt_f16_f32 to compute through f32 instead",
            ));
        }
        if let Type::Vector { elem, width } = ty {
            let elem_bits = match elem.as_ref() {
                Type::F32 | Type::I32 | Type::U32 => 32,
                Type::I16 | Type::U16 => 16,
                Type::I8 | Type::U8 => 8,
                Type::F64 | Type::I64 | Type::U64 => 64,
                _ => return Ok(()),
            };
            let total_bits = elem_bits * width;
            if !self.is_arm && total_bits == 64 {
                let type_name = format!("{ty}");
                return Err(CompileError::codegen_error(format!(
                    "{type_name} is a 64-bit NEON type; not available on x86 — use {} or wider",
                    match elem.as_ref() {
                        Type::I8 => "i8x16",
                        Type::U8 => "u8x16",
                        Type::I16 => "i16x8",
                        Type::U16 => "u16x8",
                        Type::I32 => "i32x4",
                        _ => "a 128-bit vector",
                    }
                )));
            }
            if self.is_arm && total_bits > 128 {
                let type_name = format!("{ty}");
                let hint = match (elem.as_ref(), total_bits) {
                    (Type::F32, 256) => "f32x8 requires AVX2; use f32x4 on ARM",
                    (Type::F32, 512) => "f32x16 requires AVX-512; use f32x4 on ARM",
                    (Type::I32, 256) => "i32x8 requires AVX2; use i32x4 on ARM",
                    (Type::U32, 256) => "u32x8 requires AVX2; use u32x4 on ARM",
                    (Type::I8, 256) => "i8x32 requires AVX2; use i8x16 on ARM",
                    (Type::F64, 256) => "f64x4 requires AVX2; use f64x2 on ARM",
                    (Type::U64, 256) => "u64x4 requires AVX2; use u64x2 on ARM",
                    (Type::U64, 512) => "u64x8 requires AVX-512; use u64x2 on ARM",
                    (Type::I16, 256) => "i16x16 requires AVX2; use i16x8 on ARM",
                    _ => {
                        return Err(CompileError::codegen_error(format!(
                            "{type_name} exceeds 128-bit NEON maximum; use a narrower vector on ARM"
                        )));
                    }
                };
                return Err(CompileError::codegen_error(hint));
            }
        }
        Ok(())
    }

    pub fn module(&self) -> &Module<'ctx> {
        &self.module
    }

    pub fn print_ir(&self) -> String {
        self.module.print_to_string().to_string()
    }
}
