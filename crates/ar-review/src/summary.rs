//! Bound the rendered Markdown while preserving complete findings.
use crate::approval::{Decision, Mode};
use crate::diff::char_boundary_prefix;
use crate::mapping::{render_body, MappedFindings, PublishedFindings};
use crate::noise::Suppressed;
use crate::outstanding::recommendation_paragraph;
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

/// Findings selected for this review and the results of reconciliation.
#[derive(Default)]
#[expect(
    clippy::pub_with_shorthand,
    reason = "shared by mapping and publication"
)]
pub(crate) struct Counts {
    /// Confirmed edits to earlier reports.
    pub addressed: usize,
    /// Warnings and notes, including repeated findings.
    pub advisory: usize,
    /// Errors, including repeated findings.
    pub blockers: usize,
    /// New findings routed to the summary.
    pub non_inline: usize,
    /// Unresolved earlier findings.
    pub open: usize,
    /// New inline comments.
    pub posted: usize,
}

/// Trusted policy and review receipt, before any model prose.
#[expect(clippy::pub_with_shorthand, reason = "constructed by the pipeline")]
pub(crate) struct Header<'review> {
    /// Final review event and approval outcome.
    pub decision: Decision,
    /// A failed metadata check blocks the review.
    pub metadata: bool,
    /// Repository approval configuration.
    pub mode: Mode,
    /// Effective noise profile.
    pub profile: &'review str,
    /// Candidates hidden by category.
    pub suppressed: &'review Suppressed,
    /// Bounded host review receipt.
    pub verdict: &'review str,
}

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
pub(crate) fn bounded_review(body: &mut String, limit: usize) {
    bounded(body, limit, 0, 0, 0, empty());
}

/// The event takes precedence over counts when only an earlier thread blocks.
fn verdict(counts: &Counts, decision: Decision, metadata: bool) -> String {
    if decision == Decision::ChangesRequested {
        let reason = if metadata {
            "PR metadata check failed".to_owned()
        } else if counts.blockers > 0 {
            format!("{} blocking findings", counts.blockers)
        } else {
            "review threads require attention".to_owned()
        };
        format!("\u{1f534} Changes requested \u{2014} {reason}")
    } else if counts.advisory > 0 {
        format!(
            "\u{1f7e1} No blocking findings \u{2014} {} advisory findings",
            counts.advisory
        )
    } else {
        "\u{1f7e2} No issues found".to_owned()
    }
}

/// Compare the generated policy paragraph with the review, including legacy summaries.
/// Never search past provisional notices or quoted text.
#[expect(clippy::pub_with_shorthand, reason = "called by summary confirmation")]
pub(crate) fn recommendation(body: &str) -> Option<&str> {
    if let Some((line, rest)) = body.split_once("\n\n") {
        if line.starts_with(['\u{1f534}', '\u{1f7e1}', '\u{1f7e2}']) {
            return rest
                .split("\n\n")
                .next()?
                .strip_prefix("Merge recommendation: ");
        }
    }
    recommendation_paragraph(body)
}

/// Show only nonempty groups, in the order a reader encounters the findings.
fn strip(counts: &Counts, header: &Header<'_>) -> String {
    let mut parts = Vec::new();
    if counts.posted > 0 {
        parts.push(format!("{} posted", counts.posted));
    }
    if counts.non_inline > 0 {
        parts.push(format!("{} not posted inline", counts.non_inline));
    }
    let mut suppression = String::new();
    header.suppressed.append_summary(&mut suppression);
    if !suppression.is_empty() {
        parts.push(suppression.trim().to_owned());
    }
    if counts.open > 0 {
        parts.push(format!("{} still open", counts.open));
    }
    if counts.addressed > 0 {
        parts.push(format!("{} addressed", counts.addressed));
    }
    parts.push(format!("Review profile: {}", header.profile));
    parts.join(" \u{b7} ")
}

/// Keep the policy paragraph intact so chat can compare the exact Ready receipt.
fn preamble(counts: &Counts, header: &Header<'_>) -> String {
    let line = verdict(counts, header.decision, header.metadata);
    let mode = match (header.mode, header.decision) {
        (Mode::Shadow, Decision::ClearedStale) => "Clearing approval (shadow mode)",
        (_, Decision::Approved) => "Approved (automatic approval on)",
        (_, Decision::WouldApprove) => "Would have approved (shadow mode)",
        (Mode::Off, _) => "Automatic approval off",
        (Mode::Shadow, _) => "Would not approve (shadow mode)",
        (Mode::On, _) => "Automatic approval on",
    };
    let warning = if header.decision == Decision::ClearedStale {
        "\n\n**This approval only clears the earlier change request and is not a merge-readiness approval.**"
    } else {
        ""
    };
    let (policy, details) = header
        .verdict
        .split_once("\n\nMerge recommendation: ")
        .map_or((header.verdict, ""), |(_, rest)| {
            rest.split_once("\n\n").unwrap_or((rest, ""))
        });
    let mut result = format!(
        "{line}\n\nMerge recommendation: {policy}\n\n{mode}{warning}\n\n{}",
        strip(counts, header)
    );
    if !details.is_empty() {
        result.push_str("\n\n");
        result.push_str(details);
    }
    result
}

/// Budget once for the larger header. A self-contained review must retain
/// the original machine-readable event and metadata failure receipt.
#[expect(clippy::pub_with_shorthand, reason = "called by review pipeline")]
pub(crate) fn render(
    output: &ReviewOutput,
    header: &Header<'_>,
    since: &str,
    mapped: MappedFindings,
    footer: &str,
    notice: &str,
) -> (String, String, PublishedFindings) {
    let summary = format!(
        "{SUMMARY_MARKER}\n\n{notice}{}",
        preamble(mapped.counts(), header)
    );
    let fallback = format!("{}\n\n{}", header.verdict, strip(mapped.counts(), header));
    let longest = if summary.len() >= fallback.len() {
        &summary
    } else {
        &fallback
    };
    let (body, findings) = render_body(output, "", mapped, longest, footer, since);
    let tail = body.strip_prefix(longest).unwrap_or_default();
    (
        format!("{summary}{tail}"),
        format!("{fallback}{tail}"),
        findings,
    )
}

#[cfg(test)]
mod tests {
    use super::{preamble, recommendation, Counts, Decision, Header, Mode, Suppressed};

    #[test]
    fn summary_header_follows_the_event() {
        for (decision, metadata, blockers, advisory, line) in [
            (
                Decision::ChangesRequested,
                true,
                2,
                1,
                "\u{1f534} Changes requested \u{2014} PR metadata check failed",
            ),
            (
                Decision::ChangesRequested,
                false,
                2,
                1,
                "\u{1f534} Changes requested \u{2014} 2 blocking findings",
            ),
            (
                Decision::ChangesRequested,
                false,
                0,
                1,
                "\u{1f534} Changes requested \u{2014} review threads require attention",
            ),
            (
                Decision::NotEligible,
                false,
                0,
                3,
                "\u{1f7e1} No blocking findings \u{2014} 3 advisory findings",
            ),
            (
                Decision::WouldApprove,
                false,
                0,
                0,
                "\u{1f7e2} No issues found",
            ),
        ] {
            let counts = Counts {
                advisory,
                blockers,
                ..Counts::default()
            };
            let header = Header {
                decision,
                metadata,
                mode: Mode::Shadow,
                profile: "standard",
                suppressed: &Suppressed::default(),
                verdict: "**Comment**\n\nMerge recommendation: Policy",
            };
            let body = preamble(&counts, &header);
            assert_eq!(body.lines().next(), Some(line));
            assert_eq!(recommendation(&body), Some("Policy"));
            assert!(body.ends_with("\n\nReview profile: standard"));
        }
    }
}
