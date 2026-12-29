use std::collections::HashMap;

use crate::ast::{BinaryOp, Expr, Literal};
use crate::error::CompileError;

use super::TypeChecker;
use super::types::{self, Type};

impl TypeChecker {
    pub(crate) fn check_expr(
        &self,
        expr: &Expr,
        locals: &HashMap<String, (Type, bool)>,
    ) -> crate::error::Result<Type> {
        match expr {
            Expr::Literal(Literal::Integer(_), _) => Ok(Type::IntLiteral),
            Expr::Literal(Literal::Float(_), _) => Ok(Type::FloatLiteral),
            Expr::Literal(Literal::Bool(_), _) => Ok(Type::Bool),
            Expr::Literal(Literal::StringLit(_), _) => Ok(Type::String),
            Expr::Variable(name, span) => {
                if let Some((ty, _)) = locals.get(name) {
                    return Ok(ty.clone());
                }
                if let Some((ty, _)) = self.constants.get(name) {
                    return Ok(ty.clone());
                }
                {
                    let candidates = locals
                        .keys()
                        .map(|k| k.as_str())
                        .chain(self.constants.keys().map(|k| k.as_str()));
                    let suggestion = types::suggest_closest_name(name, candidates)
                        .map(|s| format!(". Did you mean '{s}'?"))
                        .unwrap_or_default();
                    Err(CompileError::type_error(
                        format!("undefined variable '{name}'{suggestion}"),
                        span.clone(),
                    ))
                }
            }
            Expr::Not(inner, span) => {
                let inner_type = self.check_expr(inner, locals)?;
                if !inner_type.is_bool() {
                    return Err(CompileError::type_error(
                        format!("'!' requires bool operand, got {inner_type}"),
                        span.clone(),
                    ));
                }
                Ok(Type::Bool)
            }
            Expr::Negate(inner, span) => {
                let inner_type = self.check_expr(inner, locals)?;
                if inner_type.is_numeric() || inner_type.is_vector() {
                    Ok(inner_type)
                } else {
                    Err(CompileError::type_error(
                        format!("unary '-' requires numeric or vector operand, got {inner_type}"),
                        span.clone(),
                    ))
                }
            }
            Expr::Index {
                object,
                index,
                span,
            } => {
                let obj_type = self.check_expr(object, locals)?;
                let idx_type = self.check_expr(index, locals)?;
                if !idx_type.is_integer() {
                    return Err(CompileError::type_error(
                        format!("index must be integer, got {idx_type}"),
                        index.span().clone(),
                    ));
                }
                if let Type::Vector { elem, .. } = &obj_type {
                    return Ok(*elem.clone());
                }
                match obj_type.pointee() {
                    Some(inner) => Ok(inner.clone()),
                    None => Err(CompileError::type_error(
                        format!(
                            "cannot index type {obj_type}. Only pointers and vectors support indexing"
                        ),
                        span.clone(),
                    )),
                }
            }
            Expr::Binary(lhs, op, rhs, span) => {
                let lt = self.check_expr(lhs, locals)?;
                // Propagate vector type as hint to RHS (enables splat width inference)
                let rt = if matches!(&lt, Type::Vector { .. }) {
                    self.check_expr_with_hint(rhs, locals, Some(&lt))?
                } else {
                    self.check_expr(rhs, locals)?
                };
                // If RHS is vector but LHS wasn't, re-check LHS with RHS hint
                let lt =
                    if !matches!(&lt, Type::Vector { .. }) && matches!(&rt, Type::Vector { .. }) {
                        self.check_expr_with_hint(lhs, locals, Some(&rt))?
                    } else {
                        lt
                    };
                match op {
                    BinaryOp::Add
                    | BinaryOp::Subtract
                    | BinaryOp::Multiply
                    | BinaryOp::Divide
                    | BinaryOp::Modulo => {
                        if let Some(suggestion) = types::suggest_dot_op(&lt, &rt, op) {
                            return Err(CompileError::type_error(suggestion, span.clone()));
                        }
                        types::unify_numeric(&lt, &rt, span.clone())
                    }
                    BinaryOp::Less
                    | BinaryOp::Greater
                    | BinaryOp::LessEqual
                    | BinaryOp::GreaterEqual => {
                        if let Some(suggestion) = types::suggest_dot_op(&lt, &rt, op) {
                            return Err(CompileError::type_error(suggestion, span.clone()));
                        }
                        types::unify_numeric(&lt, &rt, span.clone())?;
                        Ok(Type::Bool)
                    }
                    BinaryOp::Equal | BinaryOp::NotEqual => {
                        if lt.is_bool() && rt.is_bool() {
                            Ok(Type::Bool)
                        } else {
                            if let Some(suggestion) = types::suggest_dot_op(&lt, &rt, op) {
                                return Err(CompileError::type_error(suggestion, span.clone()));
                            }
                            types::unify_numeric(&lt, &rt, span.clone())?;
                            Ok(Type::Bool)
                        }
                    }
                    BinaryOp::BitAnd
                    | BinaryOp::BitOr
                    | BinaryOp::BitXor
                    | BinaryOp::ShiftLeft
                    | BinaryOp::ShiftRight => {
                        let result = types::unify_numeric(&lt, &rt, span.clone())?;
                        if result.is_float() {
                            return Err(CompileError::type_error(
                                format!(
                                    "bitwise operators require integer operands, got {lt} and {rt}"
                                ),
                                span.clone(),
                            ));
                        }
                        Ok(result)
                    }
                    BinaryOp::And | BinaryOp::Or => {
                        if !lt.is_bool() || !rt.is_bool() {
                            return Err(CompileError::type_error(
                                format!(
                                    "logical operators require bool operands, got {lt} and {rt}"
                                ),
                                span.clone(),
                            ));
                        }
                        Ok(Type::Bool)
                    }
                    BinaryOp::AddDot | BinaryOp::SubDot | BinaryOp::MulDot | BinaryOp::DivDot => {
                        types::unify_vector(&lt, &rt, span.clone())
                    }
                    BinaryOp::AndDot
                    | BinaryOp::OrDot
                    | BinaryOp::XorDot
                    | BinaryOp::ShiftLeftDot
                    | BinaryOp::ShiftRightDot => {
                        let mask = |t: &Type| matches!(t, Type::Vector { elem, .. } if matches!(elem.as_ref(), Type::Mask(_)));
                        if mask(&lt) || mask(&rt) {
                            let logic = matches!(op, BinaryOp::AndDot | BinaryOp::OrDot | BinaryOp::XorDot);
                            if logic && lt == rt {
                                return Ok(lt);
                            }
                            return Err(CompileError::type_error(
                                format!(
                                    "masks combine only with .&, .| and .^, and only with a mask of the same source and width: got {lt} and {rt}"
                                ),
                                span.clone(),
                            ));
                        }
                        let result = types::unify_vector(&lt, &rt, span.clone())?;
                        match &result {
                            Type::Vector { elem, .. } if elem.is_integer() => Ok(result),
                            Type::Vector { elem, .. } => Err(CompileError::type_error(
                                format!(
                                    "bitwise vector ops require integer element type, got {elem}"
                                ),
                                span.clone(),
                            )),
                            _ => Err(CompileError::type_error(
                                format!("bitwise vector ops require vector operands, got {result}"),
                                span.clone(),
                            )),
                        }
                    }
                    BinaryOp::LessDot
                    | BinaryOp::GreaterDot
                    | BinaryOp::LessEqualDot
                    | BinaryOp::GreaterEqualDot
                    | BinaryOp::EqualDot
                    | BinaryOp::NotEqualDot => {
                        types::unify_vector(&lt, &rt, span.clone())?;
                        match &lt {
                            Type::Vector { elem, width } => Ok(Type::Vector {
                                elem: Box::new(Type::Mask(elem.clone())),
                                width: *width,
                            }),
                            _ => Err(CompileError::type_error(
                                format!("dotted comparison requires vectors, got {lt}"),
                                span.clone(),
                            )),
                        }
                    }
                }
            }

            Expr::Vector { elements, ty, span } => {
                let vec_type = types::resolve_type(ty)?;
                let (elem_type, width) = match &vec_type {
                    Type::Vector { elem, width } => (elem.as_ref(), *width),
                    _ => {
                        return Err(CompileError::type_error(
                            format!("expected vector type, got {vec_type}"),
                            span.clone(),
                        ));
                    }
                };

                if elements.len() != width {
                    return Err(CompileError::type_error(
                        format!("vector expects {width} elements, got {}", elements.len()),
                        span.clone(),
                    ));
                }

                for (i, el) in elements.iter().enumerate() {
                    let actual = self.check_expr(el, locals)?;
                    if !types::types_compatible(&actual, elem_type) {
                        return Err(CompileError::type_error(
                            format!("vector element {i} expected {elem_type}, got {actual}"),
                            el.span().clone(),
                        ));
                    }
                }
                Ok(vec_type)
            }
            Expr::ArrayLiteral(_, span) => Err(CompileError::type_error(
                "array literals can only be used as shuffle indices",
                span.clone(),
            )),
            Expr::FieldAccess {
                object,
                field,
                span,
            } => {
                let obj_type = self.check_expr(object, locals)?;
                let struct_name = match &obj_type {
                    Type::Struct(name) => name.clone(),
                    Type::Pointer { inner, .. } => match inner.as_ref() {
                        Type::Struct(name) => name.clone(),
                        _ => {
                            return Err(CompileError::type_error(
                                format!("field access on non-struct pointer type {obj_type}"),
                                span.clone(),
                            ));
                        }
                    },
                    _ => {
                        return Err(CompileError::type_error(
                            format!("field access on non-struct type {obj_type}"),
                            span.clone(),
                        ));
                    }
                };
                let fields = self.structs.get(&struct_name).ok_or_else(|| {
                    CompileError::type_error(
                        format!("unknown struct '{struct_name}'"),
                        span.clone(),
                    )
                })?;
                {
                    let all_field_names: Vec<String> =
                        fields.iter().map(|(n, _)| n.clone()).collect();
                    fields
                        .iter()
                        .find(|(n, _)| n == field)
                        .map(|(_, t)| t.clone())
                        .ok_or_else(|| {
                            let suggestion = types::suggest_closest_name(
                                field,
                                all_field_names.iter().map(|n| n.as_str()),
                            )
                            .map(|s| format!(". Did you mean '{s}'?"))
                            .unwrap_or_default();
                            CompileError::type_error(
                                format!(
                                    "struct '{struct_name}' has no field '{field}'{suggestion}"
                                ),
                                span.clone(),
                            )
                        })
                }
            }
            Expr::StructLiteral { name, fields, span } => {
                let def_fields = self.structs.get(name).ok_or_else(|| {
                    CompileError::type_error(format!("unknown struct '{name}'"), span.clone())
                })?;
                if fields.len() != def_fields.len() {
                    return Err(CompileError::type_error(
                        format!(
                            "struct '{name}' expects {} fields, got {}",
                            def_fields.len(),
                            fields.len()
                        ),
                        span.clone(),
                    ));
                }
                for (field_name, field_val) in fields {
                    let all_field_names: Vec<String> =
                        def_fields.iter().map(|(n, _)| n.clone()).collect();
                    let expected = def_fields
                        .iter()
                        .find(|(n, _)| n == field_name)
                        .map(|(_, t)| t.clone())
                        .ok_or_else(|| {
                            let suggestion = types::suggest_closest_name(
                                field_name,
                                all_field_names.iter().map(|n| n.as_str()),
                            )
                            .map(|s| format!(". Did you mean '{s}'?"))
                            .unwrap_or_default();
                            CompileError::type_error(
                                format!("struct '{name}' has no field '{field_name}'{suggestion}"),
                                field_val.span().clone(),
                            )
                        })?;
                    let actual = self.check_expr(field_val, locals)?;
                    if !types::types_compatible(&actual, &expected) {
                        return Err(CompileError::type_error(
                            format!("field '{field_name}': expected {expected}, got {actual}"),
                            field_val.span().clone(),
                        ));
                    }
                }
                Ok(Type::Struct(name.clone()))
            }
            Expr::Call { name, args, span } => {
                if let Some(result) = self.check_intrinsic_call(name, args, locals, None, span) {
                    return result;
                }
                let sig = self.functions.get(name).ok_or_else(|| {
                    let intrinsics = [
                        "println",
                        "splat",
                        "load",
                        "store",
                        "fma",
                        "sqrt",
                        "rsqrt",
                        "exp",
                        "to_f32",
                        "to_f64",
                        "to_i16",
                        "to_i32",
                        "to_i64",
                        "to_u64",
                        "reduce_add",
                        "reduce_max",
                        "reduce_min",
                        "reduce_add_fast",
                        "shuffle",
                        "select",
                        "prefetch",
                        "prefetch_write",
                        "prefetch_nta",
                        "gather",
                        "scatter",
                        "load_masked",
                        "store_masked",
                        "stream_store",
                        "movemask",
                        "movemask_u8x16",
                        "movemask_u8x32",
                        "movemask_u64x4",
                        "nibble_mask_u8x16",
                        "ctz_u32",
                        "ctz_u64",
                        "clmul_lo_u64x2",
                        "clmul_hi_u64x2",
                        "aesenc_u8x16",
                        "aesenclast_u8x16",
                        "aese_u8x16",
                        "aesmc_u8x16",
                        "sha256rnds2_u32x4",
                        "sha256msg1_u32x4",
                        "sha256msg2_u32x4",
                        "sha256h_u32x4",
                        "sha256h2_u32x4",
                        "sha256su0_u32x4",
                        "sha256su1_u32x4",
                        "narrow_u64x2_u32x4",
                        "min",
                        "max",
                        "maddubs_i16",
                        "madd_i16",
                        "hadd_i16",
                        "narrow_f32x4_i8",
                        "cvt_f16_f32",
                        "cvt_f32_f16",
                        "widen_u8_u16",
                        "avg_u8x16",
                        "avg_u8x32",
                        "mulhi_i16x8",
                        "mulhi_i16x16",
                        "mulhi_u16x8",
                        "mulhi_u16x16",
                    ];
                    let candidates = self
                        .functions
                        .keys()
                        .map(|k| k.as_str())
                        .chain(intrinsics.into_iter());
                    let suggestion = types::suggest_closest_name(name, candidates)
                        .map(|s| format!(". Did you mean '{s}'?"))
                        .unwrap_or_default();
                    CompileError::type_error(
                        format!("undefined function '{name}'{suggestion}"),
                        span.clone(),
                    )
                })?;
                if args.len() != sig.params.len() {
                    return Err(CompileError::type_error(
                        format!(
                            "function '{}' expects {} arguments, got {}",
                            name,
                            sig.params.len(),
                            args.len()
                        ),
                        span.clone(),
                    ));
                }
                for (i, (arg, expected)) in args.iter().zip(&sig.params).enumerate() {
                    let actual = self.check_expr(arg, locals)?;
                    if !types::types_compatible(&actual, expected) {
                        return Err(CompileError::type_error(
                            format!(
                                "argument {} of '{}': expected {}, got {}",
                                i + 1,
                                name,
                                expected,
                                actual
                            ),
                            arg.span().clone(),
                        ));
                    }
                }
                Ok(sig.return_type.clone())
            }
        }
    }

    pub(super) fn check_expr_with_hint(
        &self,
        expr: &Expr,
        locals: &HashMap<String, (Type, bool)>,
        type_hint: Option<&Type>,
    ) -> crate::error::Result<Type> {
        if let Expr::Call { name, args, span } = expr
            && let Some(result) = self.check_intrinsic_call(name, args, locals, type_hint, span)
        {
            return result;
        }
        self.check_expr(expr, locals)
    }
}
