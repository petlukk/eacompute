use std::collections::HashMap;

use crate::ast::Expr;
use crate::error::CompileError;
use crate::lexer::Span;

use super::TypeChecker;
use super::types::Type;

impl TypeChecker {
    /// v1.24.0 SHA-256 instructions, one native instruction each, all on
    /// u32x4. x86 (SHA-NI): `sha256rnds2_u32x4(cdgh, abef, wk)` (two rounds;
    /// `wk` is the implicit xmm0 operand), `sha256msg1_u32x4(a, b)`,
    /// `sha256msg2_u32x4(a, b)`. AArch64: `sha256h_u32x4(abcd, efgh, wk)`,
    /// `sha256h2_u32x4(efgh, abcd, wk)`, `sha256su0_u32x4(w0, w4)`,
    /// `sha256su1_u32x4(w0, w8, w12)`. The architecture and the `--sha`
    /// flag are checked at codegen, like the other native-or-error
    /// intrinsics.
    pub(super) fn check_sha_intrinsic(
        &self,
        name: &str,
        args: &[Expr],
        locals: &HashMap<String, (Type, bool)>,
        span: &Span,
    ) -> Option<crate::error::Result<Type>> {
        let arity = match name {
            "sha256rnds2_u32x4" | "sha256h_u32x4" | "sha256h2_u32x4" | "sha256su1_u32x4" => 3,
            "sha256msg1_u32x4" | "sha256msg2_u32x4" | "sha256su0_u32x4" => 2,
            _ => return None,
        };
        Some(self.check_sha(name, arity, args, locals, span))
    }

    fn check_sha(
        &self,
        name: &str,
        arity: usize,
        args: &[Expr],
        locals: &HashMap<String, (Type, bool)>,
        span: &Span,
    ) -> crate::error::Result<Type> {
        if args.len() != arity {
            let want = if arity == 3 {
                "3 arguments (u32x4, u32x4, u32x4)"
            } else {
                "2 arguments (u32x4, u32x4)"
            };
            return Err(CompileError::type_error(
                format!("{name} expects {want}"),
                span.clone(),
            ));
        }
        let u32x4 = Type::Vector {
            elem: Box::new(Type::U32),
            width: 4,
        };
        for arg in args {
            let t = self.check_expr(arg, locals)?;
            if t != u32x4 {
                return Err(CompileError::type_error(
                    format!("{name} expects u32x4 arguments, got {t}"),
                    arg.span().clone(),
                ));
            }
        }
        Ok(u32x4)
    }
}
