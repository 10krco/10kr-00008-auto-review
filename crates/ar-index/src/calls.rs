//! Syntactic calls, without type inference or dynamic dispatch resolution.

use crate::symbols::{
    grammar_for_path, is_javascript, parse, visit_symbols, ExtractError, QueryPurpose,
};
use alloc::sync::Arc;
use core::cmp::Reverse;
use core::ops::RangeInclusive;
use tree_sitter::Node;

/// A bare callee name and the one-based line of that identifier.
#[derive(Debug, Clone, PartialEq, Eq)]
#[non_exhaustive]
pub struct CallSite {
    pub callee: String,
    /// Innermost named symbol containing the call, if any.
    pub enclosing: Option<Arc<str>>,
    pub line: u32,
}

/// Keep only symbols whose ranges can still contain the next call.
struct Enclosing {
    /// Byte offset immediately after the definition.
    end: usize,
    /// Inclusive symbol line range.
    lines: RangeInclusive<u32>,
    /// Name shared by calls inside this definition.
    name: Arc<str>,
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
    let Some((language, load_query)) = grammar_for_path(path, QueryPurpose::Verifier) else {
        return Ok(Vec::new());
    };
    let tree = parse(source, &language)?;
    let mut cursor = tree.walk();
    let javascript = is_javascript(path);
    let mut identifiers = Vec::new();
    // Use a cursor instead of recursion for deeply nested expressions.
    'walk: loop {
        let node = cursor.node();
        if let Some(identifier) = callee(node, javascript) {
            identifiers.push(identifier);
        }
        if cursor.goto_first_child() {
            continue;
        }
        while !cursor.goto_next_sibling() {
            if !cursor.goto_parent() {
                break 'walk;
            }
        }
    }

    // A chain's outer method is visited before its receiver. Order by
    // identifier and sweep nested symbol ranges once, outermost first.
    identifiers.sort_unstable_by_key(Node::start_byte);
    let mut ranges = Vec::new();
    visit_symbols(
        source,
        tree.root_node(),
        load_query(QueryPurpose::Verifier)?,
        |symbol, span| {
            ranges.push((span, symbol));
        },
    );
    ranges.sort_unstable_by_key(|entry| (entry.0.start, Reverse(entry.0.end)));
    let mut remaining = ranges.into_iter().peekable();
    let mut active = Vec::<Enclosing>::new();
    let mut calls = Vec::new();
    for identifier in identifiers {
        let pos = identifier.start_byte();
        let line = u32::try_from(identifier.start_position().row)
            .unwrap_or(u32::MAX)
            .saturating_add(1);
        while active.last().is_some_and(|symbol| symbol.end <= pos) {
            active.pop();
        }
        while let Some((span, symbol)) = remaining.next_if(|entry| entry.0.start <= pos) {
            if span.end > pos {
                active.push(Enclosing {
                    end: span.end,
                    lines: symbol.line_start..=symbol.line_end,
                    name: Arc::from(symbol.name),
                });
            }
        }
        if let Ok(name) = identifier.utf8_text(source.as_bytes()) {
            calls.push(CallSite {
                callee: name.to_owned(),
                enclosing: active
                    .last()
                    .filter(|symbol| symbol.lines.contains(&line))
                    .map(|symbol| Arc::clone(&symbol.name)),
                line,
            });
        }
    }
    Ok(calls)
}

/// Follow only the fields naming a call. An arbitrary expression such as
/// the outer call in `factory()()` has no statically named target.
fn callee(node: Node<'_>, javascript: bool) -> Option<Node<'_>> {
    // The JSX-capable TSX parser also accepts TypeScript type arguments.
    // In JavaScript, lower < middle > (upper) is a pair of comparisons.
    if javascript && node.child_by_field_name("type_arguments").is_some() {
        return None;
    }
    let mut target = match node.kind() {
        "call_expression" | "call" => node.child_by_field_name("function")?,
        "new_expression" => node.child_by_field_name("constructor")?,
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
            "parenthesized_expression"
            | "non_null_expression"
            | "instantiation_expression"
            | "as_expression"
            | "satisfies_expression"
            | "type_assertion" => {
                let mut cursor = target.walk();
                let expression = target
                    .named_children(&mut cursor)
                    .find(|child| !child.is_extra() && child.kind() != "type_arguments")?;
                expression
            }
            _ => return None,
        };
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::symbols::extract_symbols_for_path;
    #[test]
    #[expect(clippy::expect_used, reason = "fixture grammar must load")]
    fn lookup_only_symbols_do_not_expand_embedding_inputs() {
        for (path, source) in [
            (
                "value.ts",
                "const f = () => load(); const g = function() {};",
            ),
            (
                "value.go",
                "package main\nvar (\nfirst = load()\nsecond = load()\n)",
            ),
        ] {
            assert_eq!(extract_symbols_for_path(path, source).expect("symbols"), []);
        }
    }

    #[test]
    fn chained_calls_preserve_source_order() {
        check("a.py", "factory().run()", &[("factory", 1), ("run", 1)]);
    }

    #[test]
    fn commented_callee() {
        check("a.ts", "(/* note */ target)()", &[("target", 1)]);
    }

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
