use std::collections::HashMap;

use crate::ast::Expr;
use crate::error::CompileError;
use crate::lexer::Span;

use super::TypeChecker;
use super::types::Type;

impl TypeChecker {
    /// v1.21.0 `widen_u8x16_u16x16(v: u8x16) -> u16x16`: all 16 bytes
    /// zero-extended into one 256-bit vector (x86 `vpmovzxbw` ymm; ARM has
    /// no 256-bit vectors, so codegen gives an error there).
    pub(super) fn check_wide_intrinsic(
        &self,
        name: &str,
        args: &[Expr],
        locals: &HashMap<String, (Type, bool)>,
        span: &Span,
    ) -> Option<crate::error::Result<Type>> {
        if name == "narrow_u64x2_u32x4" {
            return Some(self.check_narrow_u64x2_u32x4(name, args, locals, span));
        }
        if name != "widen_u8x16_u16x16" {
            return None;
        }
        if args.len() != 1 {
            return Some(Err(CompileError::type_error(format!("{name} expects 1 argument"), span.clone())));
        }
        let want = Type::Vector { elem: Box::new(Type::U8), width: 16 };
        Some(self.check_expr(&args[0], locals).and_then(|t| {
            if t == want {
                Ok(Type::Vector { elem: Box::new(Type::U16), width: 16 })
            } else {
                Err(CompileError::type_error(format!("{name} expects u8x16, got {t}"), args[0].span().clone()))
            }
        }))
    }

    /// v1.24.0 `narrow_u64x2_u32x4(a: u64x2, b: u64x2) -> u32x4`: the low
    /// 32 bits of each 64-bit lane, `a`'s two in lanes 0..2 and `b`'s in
    /// lanes 2..4 (ARM `uzp1 .4s`, or `xtn` when only the low half is used;
    /// x86 `shufps`). Pass the same vector twice to narrow one: its low
    /// halves then sit where `wmul_u64_lo` reads them (and `wmul_u64_hi`).
    fn check_narrow_u64x2_u32x4(
        &self,
        name: &str,
        args: &[Expr],
        locals: &HashMap<String, (Type, bool)>,
        span: &Span,
    ) -> crate::error::Result<Type> {
        if args.len() != 2 {
            return Err(CompileError::type_error(
                format!("{name} expects 2 arguments (u64x2, u64x2)"),
                span.clone(),
            ));
        }
        let want = Type::Vector { elem: Box::new(Type::U64), width: 2 };
        for arg in args {
            let t = self.check_expr(arg, locals)?;
            if t != want {
                return Err(CompileError::type_error(
                    format!("{name} expects u64x2 arguments, got {t}"),
                    arg.span().clone(),
                ));
            }
        }
        Ok(Type::Vector { elem: Box::new(Type::U32), width: 4 })
    }
}
