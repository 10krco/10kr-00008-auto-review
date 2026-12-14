//! Syntactic calls, without type inference or dynamic dispatch resolution.

use crate::symbols::{grammar_for_path, parse, ExtractError};
use tree_sitter::Node;

/// A bare callee name and the one-based line of that identifier.
#[derive(Debug, Clone, PartialEq, Eq)]
#[non_exhaustive]
pub struct CallSite {
    pub callee: String,
    pub line: u32,
}

/// Extract named calls in source order, including Rust macros.
/// Unsupported extensions yield no sites.
///
/// # Errors
///
/// Returns an error when loading a grammar or parsing fails.
#[inline]
pub fn extract_call_sites_for_path(
    path: &str,
    source: &str,
) -> Result<Vec<CallSite>, ExtractError> {
    let Some((language, _)) = grammar_for_path(path) else {
        return Ok(Vec::new());
    };
    let tree = parse(source, &language)?;
    let mut cursor = tree.walk();
    let mut calls = Vec::new();
    // Use a cursor instead of recursion for deeply nested expressions.
    loop {
        let node = cursor.node();
        if let Some(identifier) = callee(node) {
            if let Ok(name) = identifier.utf8_text(source.as_bytes()) {
                calls.push(CallSite {
                    callee: name.to_owned(),
                    line: u32::try_from(identifier.start_position().row)
                        .unwrap_or(u32::MAX)
                        .saturating_add(1),
                });
            }
        }
        if cursor.goto_first_child() {
            continue;
        }
        while !cursor.goto_next_sibling() {
            if !cursor.goto_parent() {
                calls.sort_by_key(|call| call.line);
                return Ok(calls);
            }
        }
    }
}

/// Follow only the fields naming a call. An arbitrary expression such as
/// the outer call in `factory()()` has no statically named target.
fn callee(node: Node<'_>) -> Option<Node<'_>> {
    let mut target = match node.kind() {
        "call_expression" | "call" => node.child_by_field_name("function")?,
        "macro_invocation" => node.child_by_field_name("macro")?,
        _ => return None,
    };
    loop {
        target = match target.kind() {
            "identifier"
            | "field_identifier"
            | "property_identifier"
            | "private_property_identifier" => return Some(target),
            "attribute" => target.child_by_field_name("attribute")?,
            "field_expression" | "selector_expression" => target.child_by_field_name("field")?,
            "member_expression" => target.child_by_field_name("property")?,
            "scoped_identifier" => target.child_by_field_name("name")?,
            "generic_function" => target.child_by_field_name("function")?,
            "parenthesized_expression" => target.named_child(0)?,
            _ => return None,
        };
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn go_calls() {
        check(
            "a.go",
            "package a\nfunc f(){ free()\n obj.method() }",
            &[("free", 2), ("method", 3)],
        );
    }

    #[test]
    fn python_calls() {
        check(
            "a.py",
            "free()\nobj.method()\n# ignored()\n'ignored()'",
            &[("free", 1), ("method", 2)],
        );
    }

    #[test]
    fn rust_calls() {
        check(
            "a.rs",
            "fn f(){ ns::free::<u8>();\n obj\n.method();\n ns::mac!(); }",
            &[("free", 1), ("method", 3), ("mac", 4)],
        );
    }

    #[test]
    fn typescript_calls() {
        check(
            "a.ts",
            "free<T>();\nobj.method()",
            &[("free", 1), ("method", 2)],
        );
        check(
            "a.tsx",
            "const view = <p>{free()}\n{obj.method()}</p>;",
            &[("free", 1), ("method", 2)],
        );
    }

    #[test]
    fn unsupported_files_have_no_calls() {
        check("a.txt", "free()", &[]);
    }

    #[expect(
        clippy::expect_used,
        reason = "grammar must load for supported fixtures"
    )]
    fn check(path: &str, source: &str, expected: &[(&str, u32)]) {
        let calls = extract_call_sites_for_path(path, source).expect("extract calls");
        assert_eq!(
            calls
                .iter()
                .map(|call| (call.callee.as_str(), call.line))
                .collect::<Vec<_>>(),
            expected
        );
    }
}
