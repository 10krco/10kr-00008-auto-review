//! Bound the rendered Markdown while preserving complete findings.
use crate::diff::char_boundary_prefix;
use crate::mapping::{render_body, MappedFindings, PublishedFindings};
use crate::noise::Suppressed;
use ar_prompts::ReviewOutput;
use core::iter::empty;

#[expect(
    clippy::pub_with_shorthand,
    reason = "rustfmt normalizes restricted visibility"
)]
/// Limit for each host write.
pub(crate) const REVIEW_BODY_MAX_BYTES: usize = 32 * 1024;
#[expect(
    clippy::pub_with_shorthand,
    reason = "rustfmt normalizes restricted visibility"
)]
/// Stable prefix shared by both hosts.
pub(crate) const SUMMARY_MARKER: &str = "<!-- auto-review:summary v1 -->";
/// Visible notice for omitted material.
const NOTE: &str = "\n\n[review body truncated]\n";

/// Return the last visible byte boundary for publication counts.
#[expect(
    clippy::pub_with_shorthand,
    reason = "rustfmt normalizes restricted visibility"
)]
pub(crate) fn bounded(
    body: &mut String,
    limit: usize,
    start: usize,
    sections: usize,
    overflow_end: usize,
    ends: impl Iterator<Item = usize>,
) -> usize {
    if body.len() <= limit {
        return body.len();
    }
    let budget = limit.saturating_sub(NOTE.len());
    let mut close = "";
    let visible = if start < budget && budget < start.saturating_add(sections) {
        let available = budget.saturating_sub(start);
        let end = ends
            .take_while(|end| {
                let reserve = if *end <= overflow_end {
                    "\n</details>".len()
                } else {
                    0
                };
                end.saturating_add(reserve) <= available
            })
            .last()
            .unwrap_or_default();
        if end > 0 && end <= overflow_end {
            close = "\n</details>";
        }
        start.saturating_add(end)
    } else {
        char_boundary_prefix(body, budget).len()
    };
    body.truncate(visible);
    body.push_str(close);
    body.push_str(char_boundary_prefix(NOTE, limit.saturating_sub(body.len())));
    visible
}

/// Bound the verdict even when a metadata rationale is unusually large.
#[expect(
    clippy::pub_with_shorthand,
    reason = "rustfmt normalizes restricted visibility"
)]
pub(crate) fn bounded_review(body: &mut String) {
    bounded(body, REVIEW_BODY_MAX_BYTES, 0, 0, 0, empty());
}

/// Compose the persistent comment, reserving the footer before fitting optional sections.
#[expect(
    clippy::pub_with_shorthand,
    reason = "rustfmt normalizes restricted visibility"
)]
pub(crate) fn render(
    output: &ReviewOutput,
    verdict: &str,
    profile: &str,
    suppressed: &Suppressed,
    mapped: MappedFindings,
    footer: &str,
    notice: &str,
) -> (String, PublishedFindings) {
    let mut preamble = format!("{verdict}\n\nReview profile: {profile}");
    suppressed.append_summary(&mut preamble);
    let prefix = if notice.is_empty() {
        String::new()
    } else {
        format!("{SUMMARY_MARKER}\n\n{notice}")
    };
    render_body(output, &preamble, mapped, &prefix, footer)
}
