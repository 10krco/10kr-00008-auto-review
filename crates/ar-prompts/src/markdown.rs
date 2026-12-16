//! Render model-supplied code as literal Markdown blocks.

/// Pick a fence strictly longer than any backtick run in the code.
#[inline]
#[must_use = "use this fence for both ends of the code block"]
pub fn pick_fence(body: &str) -> String {
    let max_internal = longest_backtick_run(body);
    "`".repeat(max_internal.max(2).saturating_add(1))
}

/// Length of the longest run of consecutive backticks in `body`.
fn longest_backtick_run(body: &str) -> usize {
    let mut max: usize = 0;
    let mut current: usize = 0;
    for ch in body.chars() {
        if ch == '`' {
            current = current.saturating_add(1);
            max = max.max(current);
        } else {
            current = 0;
        }
    }
    max
}

/// Preserve paired examples while preventing a second suggestion or an
/// unterminated fence from swallowing the replacement.
#[inline]
#[must_use = "the original prose remains unchanged"]
pub fn escape_fences(prose: &str) -> String {
    let mut output = String::with_capacity(prose.len());
    let mut lines = prose.split_inclusive('\n');
    while let Some(line) = lines.next() {
        if let Some(fence) = example_fence(line) {
            // Preserve simple pairs only. Nested markers could introduce
            // another suggestion or obscure its boundary.
            let close = lines
                .clone()
                .find(|inner| inner.contains("```") || inner.contains("~~~"));
            if close.is_some_and(|end| fence_line(end) == fence) {
                output.push_str(line);
                for inner in lines.by_ref() {
                    output.push_str(inner);
                    if fence_line(inner) == fence {
                        break;
                    }
                }
                continue;
            }
        }
        output.push_str(
            &line
                .replace("```", "&#96;&#96;&#96;")
                .replace("~~~", "&#126;&#126;&#126;"),
        );
    }
    output
}

/// Recognize a standalone fence with an optional plain language identifier.
fn example_fence(line: &str) -> Option<&str> {
    let trimmed = fence_line(line);
    let marker = trimmed.chars().next()?;
    if !matches!(marker, '`' | '~') {
        return None;
    }
    let language = trimmed.trim_start_matches(marker);
    let fence = trimmed.strip_suffix(language)?;
    (fence.len() >= 3
        && !language.eq_ignore_ascii_case("suggestion")
        && language
            .chars()
            .all(|ch| ch.is_ascii_alphanumeric() || matches!(ch, '_' | '-' | '+')))
    .then_some(fence)
}

/// Only spaces and tabs can follow a Markdown closing delimiter.
fn fence_line(line: &str) -> &str {
    line.trim_end_matches([' ', '\t', '\r', '\n'])
}

/// Append a single suggestion, preserving the replacement verbatim.
#[inline]
pub fn append_suggestion(body: &mut String, replacement: &str) {
    let fence = pick_fence(replacement);
    body.push_str(&fence);
    body.push_str("suggestion\n");
    body.push_str(replacement);
    if !replacement.is_empty() && !replacement.ends_with('\n') {
        body.push('\n');
    }
    body.push_str(&fence);
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn only_paired_ordinary_examples_keep_their_fences() {
        for text in ["~~~rust\nx\n~~~", "```\r\nx\r\n```", "````c++\nx\n````"] {
            assert_eq!(escape_fences(text), text);
        }
        for text in [
            "```suggestion\nx\n```",
            "~~~SUGGESTION\nx\n~~~",
            "```rust\nx",
            "```rust\nx\n```\u{a0}",
        ] {
            let escaped = escape_fences(text);
            assert!(!escaped.contains("```") && !escaped.contains("~~~"));
        }
    }

    #[test]
    fn pick_fence_default_is_three_backticks() {
        // Plain replacement with no internal backticks → standard
        // 3-backtick fence (preserves prior behaviour for the
        // common case).
        assert_eq!(pick_fence("plain code"), "```");
        assert_eq!(pick_fence("code with `single` backticks"), "```");
    }

    #[test]
    fn pick_fence_grows_one_longer_than_internal_run() {
        assert_eq!(pick_fence("a ``` b"), "````");
        assert_eq!(pick_fence("a ```` b"), "`````");
    }

    #[test]
    fn longest_backtick_run_counts_consecutive_only() {
        assert_eq!(longest_backtick_run("no backticks"), 0);
        assert_eq!(longest_backtick_run("`a`"), 1);
        assert_eq!(longest_backtick_run("``code``"), 2);
        assert_eq!(longest_backtick_run("```hi``` and ``"), 3);
        // Non-consecutive runs don't merge.
        assert_eq!(longest_backtick_run("`` x ``"), 2);
    }

    #[test]
    fn suggestions_close_on_a_fresh_line_without_extra_blank_lines() {
        for (replacement, expected) in [
            ("", "```suggestion\n```"),
            ("edit", "```suggestion\nedit\n```"),
            ("edit\n", "```suggestion\nedit\n```"),
            ("```\n```", "````suggestion\n```\n```\n````"),
        ] {
            let mut body = "Fix\n".to_owned();
            append_suggestion(&mut body, replacement);
            assert_eq!(body, format!("Fix\n{expected}"));
        }
    }
}
