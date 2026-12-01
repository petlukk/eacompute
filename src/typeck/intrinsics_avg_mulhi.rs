use std::collections::HashMap;

use crate::ast::Expr;
use crate::error::CompileError;
use crate::lexer::Span;

use super::TypeChecker;
use super::types::Type;

impl TypeChecker {
    /// v1.23.0: `avg_u8x16` / `avg_u8x32` (rounding average,
    /// `(a + b + 1) >> 1` without overflow; x86 `pavgb`, ARM `urhadd`) and
    /// `mulhi_{i16,u16}x{8,16}` (the high 16 bits of the 32-bit product;
    /// x86 `pmulhw` / `pmulhuw`, x86-only). Both operands and the result
    /// have the type in the name.
    pub(super) fn check_avg_mulhi_intrinsic(
        &self,
        name: &str,
        args: &[Expr],
        locals: &HashMap<String, (Type, bool)>,
        span: &Span,
    ) -> Option<crate::error::Result<Type>> {
        let (elem, width) = match name {
            "avg_u8x16" => (Type::U8, 16),
            "avg_u8x32" => (Type::U8, 32),
            "mulhi_i16x8" => (Type::I16, 8),
            "mulhi_i16x16" => (Type::I16, 16),
            "mulhi_u16x8" => (Type::U16, 8),
            "mulhi_u16x16" => (Type::U16, 16),
            _ => return None,
        };
        Some(self.check_same_typed_pair(name, elem, width, args, locals, span))
    }

    fn check_same_typed_pair(
        &self,
        name: &str,
        elem: Type,
        width: usize,
        args: &[Expr],
        locals: &HashMap<String, (Type, bool)>,
        span: &Span,
    ) -> crate::error::Result<Type> {
        if args.len() != 2 {
            return Err(CompileError::type_error(format!("{name} expects 2 arguments"), span.clone()));
        }
        let want = Type::Vector { elem: Box::new(elem), width };
        for a in args {
            let t = self.check_expr(a, locals)?;
            if t != want {
                return Err(CompileError::type_error(
                    format!("{name} expects {want} operands, got {t}"),
                    a.span().clone(),
                ));
            }
        }
        Ok(want)
    }
}
