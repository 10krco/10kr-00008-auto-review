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
            if current > max {
                max = current;
            }
        } else {
            current = 0;
        }
    }
    max
}

/// Keep prose from opening a second fenced block or swallowing the replacement.
#[inline]
#[must_use = "the original prose remains unchanged"]
pub fn escape_fences(prose: &str) -> String {
    prose
        .replace("```", "&#96;&#96;&#96;")
        .replace("~~~", "&#126;&#126;&#126;")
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
}
