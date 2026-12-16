//! Bound the rendered Markdown while preserving complete findings.
use crate::approval::{Decision, Mode};
use crate::checks::CheckResult;
use crate::config::ReviewSettings;
use crate::diff::char_boundary_prefix;
use crate::mapping::{render_body, MappedFindings, PublishedFindings};
use crate::noise::Suppressed;
use crate::outstanding::decision_receipt;
use ar_forge::ChangedFile;
use ar_prompts::ReviewOutput;
use core::cmp::Reverse;
use core::fmt::Write as _;
use core::iter::empty;
use globset::GlobSet;
use std::collections::HashMap;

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
    /// Unique findings before inline selection or truncation.
    pub by_path: HashMap<String, usize>,
    /// New findings routed to the summary.
    pub non_inline: usize,
    /// Unresolved earlier findings.
    pub open: usize,
    /// Inline candidates displaced by the configured cap before body truncation.
    pub overflow: usize,
    /// Comments selected for inline review before any host retry.
    pub selected_inline: usize,
}

/// Whether the file total can be stated exactly.
#[expect(clippy::pub_with_shorthand, reason = "constructed by the pipeline")]
pub(crate) enum Inventory {
    /// No known omissions.
    Complete,
    /// The local comparison hit its read limit.
    Partial,
    /// The host may have stopped returning files at a page boundary.
    PossiblyCapped,
}

/// Bound source rows before retaining paths from a large tree.
#[derive(Default)]
#[expect(
    clippy::pub_with_shorthand,
    reason = "shared by workspace and pipeline"
)]
pub(crate) struct Guidance {
    /// Rows that did not fit.
    omitted: usize,
    /// Complete Markdown rows in prompt order.
    rows: String,
}

impl Guidance {
    /// Render repository choices and provenance independently of model output.
    pub(crate) fn disclosure(
        &self,
        profile: &str,
        review: &ReviewSettings,
        ignored: usize,
        ids: &[u64],
    ) -> String {
        let defaults = ReviewSettings::default();
        let categories = ar_prompts::FindingCategory::ALL;
        if self.rows.is_empty()
            && self.omitted == 0
            && ignored == 0
            && ids.is_empty()
            && review.profile() == defaults.profile()
            && categories
                .iter()
                .all(|&category| review.suppresses(category) == defaults.suppresses(category))
        {
            return String::new();
        }
        let exclusions = categories
            .into_iter()
            .filter(|&category| review.suppresses(category))
            .map(ar_prompts::FindingCategory::as_str)
            .collect::<Vec<_>>()
            .join(", ");
        let suppressed = if exclusions.is_empty() {
            "none"
        } else {
            &exclusions
        };
        let mut body = format!("\n\n<details><summary>Guidelines applied</summary>\n\nProfile: {profile} · Suppressed categories: {suppressed} · `ignored_paths` patterns: {ignored}\n");
        if !ids.is_empty() {
            let learning_ids = ids
                .iter()
                .map(u64::to_string)
                .collect::<Vec<_>>()
                .join(", ");
            if writeln!(body, "\nLearning IDs: {learning_ids}").is_err() {
                return String::new();
            }
        }
        if !self.rows.is_empty() {
            body.push_str(
                "\n| Source | Base | Scope | Bytes | Status |\n| --- | --- | --- | ---: | --- |\n",
            );
            body.push_str(&self.rows);
        }
        if self.omitted > 0 && writeln!(body, "\n{} more sources omitted", self.omitted).is_err() {
            return String::new();
        }
        body.push_str("\n</details>");
        body
    }

    /// Record the actual result of adding a block, without its text.
    pub(crate) fn record(
        &mut self,
        path: &str,
        revision: &str,
        scope: &str,
        bytes: usize,
        status: ar_prompts::GuidelineStatus,
    ) {
        use ar_prompts::GuidelineStatus;
        let outcome = match status {
            GuidelineStatus::Applied => "applied".to_owned(),
            GuidelineStatus::Truncated => "truncated".to_owned(),
            GuidelineStatus::TooLarge => "skipped: too large".to_owned(),
            GuidelineStatus::OverBudget => "skipped: budget".to_owned(),
            GuidelineStatus::Skipped(reason) => format!("skipped: {reason}"),
            _ => "unknown".to_owned(),
        };
        let source = file_cell(path);
        let base = file_cell(revision);
        let area = file_cell(scope);
        let row = format!("| {source} | {base} | {area} | {bytes} | {outcome} |\n");
        if self.rows.len().saturating_add(row.len()) <= 7 * 1024 {
            self.rows.push_str(&row);
        } else {
            self.omitted = self.omitted.saturating_add(1);
        }
    }
}

/// Trusted policy and review receipt, before any model prose.
#[expect(clippy::pub_with_shorthand, reason = "constructed by the pipeline")]
pub(crate) struct Header<'review> {
    /// Aggregate error-mode custom gate.
    pub custom: CheckResult,
    /// Final review event and approval outcome.
    pub decision: Decision,
    /// Complete disclosure for enforced feedback.
    pub disclosure: &'review str,
    /// Full inventory or just the comparison patch.
    pub files: Vec<&'review ChangedFile>,
    /// Bounded provenance for the prompt.
    pub guidance: String,
    /// Completeness of the displayed file list.
    pub inventory: Inventory,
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
    let visible = if (start..start.saturating_add(sections)).contains(&budget) {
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
fn verdict(counts: &Counts, decision: Decision, metadata: bool, custom: CheckResult) -> String {
    if decision == Decision::ChangesRequested {
        let reason = if custom == CheckResult::Fail {
            "custom check failed".to_owned()
        } else if metadata {
            "PR metadata check failed".to_owned()
        } else if counts.blockers > 0 {
            format!("{} blocking findings", counts.blockers)
        } else {
            "review threads require attention".to_owned()
        };
        format!("\u{1f534} Changes requested \u{2014} {reason}")
    } else if custom == CheckResult::Inconclusive {
        "\u{1f7e1} Needs human review \u{2014} custom check inconclusive".to_owned()
    } else if counts.advisory > 0 {
        format!(
            "\u{1f7e1} No blocking findings \u{2014} {} advisory findings",
            counts.advisory
        )
    } else {
        "\u{1f7e2} No issues found".to_owned()
    }
}

/// Show only nonempty groups, in the order a reader encounters the findings.
fn strip(counts: &Counts, header: &Header<'_>) -> String {
    let mut parts = Vec::new();
    if counts.selected_inline > 0 {
        parts.push(format!(
            "{} selected for inline review",
            counts.selected_inline
        ));
    }
    if counts.non_inline > 0 {
        parts.push(format!("{} routed to summary", counts.non_inline));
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
    let line = verdict(counts, header.decision, header.metadata, header.custom);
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
    result.push_str(header.disclosure);
    if !details.is_empty() {
        result.push_str("\n\n");
        result.push_str(details);
    }
    result
}

/// Use the same path exclusions as the review input without cloning patches.
#[expect(clippy::pub_with_shorthand, reason = "called by review pipeline")]
pub(super) fn inventory<'review>(
    files: &'review [ChangedFile],
    ignored: &GlobSet,
) -> Vec<&'review ChangedFile> {
    files
        .iter()
        .filter(|file| !ignored.is_match(&file.filename))
        .collect()
}

/// Keep arbitrary filenames on one Markdown row and inside a code span.
fn file_cell(path: &str) -> String {
    let escaped = path
        .escape_debug()
        .to_string()
        .replace('|', r"\|")
        .replace('`', r"\x60")
        .replace('<', r"\x3c");
    format!("`{escaped}`")
}

/// Reserve room for findings and always close the disclosure, even for long paths.
fn file_table(header: &Header<'_>, counts: &Counts, available: usize) -> String {
    const MAX_ROWS: usize = 50;
    const TABLE_BYTES: usize = 8 * 1024;
    const CLOSE: &str = "\n</details>";
    let mut rows: Vec<_> = header
        .files
        .iter()
        .copied()
        .map(|file| {
            (
                counts
                    .by_path
                    .get(&file.filename)
                    .copied()
                    .unwrap_or_default(),
                file,
            )
        })
        .collect();
    rows.sort_unstable_by_key(|&(count, file)| (Reverse(count), &file.filename));
    let total = rows.len();
    let (label, prefix) = match header.inventory {
        Inventory::Complete => (total.to_string(), "+"),
        Inventory::Partial => ("partial".to_owned(), "At least "),
        Inventory::PossiblyCapped => ("possibly partial".to_owned(), "At least "),
    };
    let mut table = format!(
        "\n\n<details><summary>Changed files ({label})</summary>\n\n| File | Status | +/- | Findings |\n| --- | --- | ---: | ---: |\n"
    );
    let budget = available
        .min(TABLE_BYTES)
        .saturating_sub(CLOSE.len())
        .saturating_sub(format!("\n{prefix}{total} more\n").len());
    if table.len() > budget {
        return String::new();
    }
    let mut remaining = total;
    for (count, file) in rows.into_iter().take(MAX_ROWS) {
        let status = match file.status.as_str() {
            "added" | "removed" | "deleted" | "modified" | "renamed" | "copied" | "changed"
            | "unchanged" => file.status.as_str(),
            _ => "unknown",
        };
        let stat = |n: Option<u32>| n.map_or_else(|| "?".to_owned(), |value| value.to_string());
        let row = format!(
            "| {} | {status} | +{}/-{} | {count} |\n",
            file_cell(&file.filename),
            stat(file.additions),
            stat(file.deletions)
        );
        if table.len().saturating_add(row.len()) > budget {
            break;
        }
        table.push_str(&row);
        remaining = remaining.saturating_sub(1);
    }
    if remaining > 0 && writeln!(table, "\n{prefix}{remaining} more").is_err() {
        return String::new();
    }
    table.push_str(CLOSE);
    table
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
    let mut fallback = preamble(mapped.counts(), header);
    let mut summary = format!("{SUMMARY_MARKER}\n\n{notice}{fallback}");
    // Preserve the policy evidence even for a clean verdict and skip
    // any clearing-approval disclaimer above the decision line.
    let (_, receipt) = decision_receipt(header.verdict);
    if header.decision == Decision::ChangesRequested
        || mapped.counts().advisory > 0
        || receipt.contains(" Base: `")
    {
        if let Some(end) = fallback.find('\n') {
            fallback.insert_str(end, &format!("\n<!-- {receipt} -->"));
        }
    }
    let available = REVIEW_BODY_MAX_BYTES
        .saturating_sub(footer.len())
        .saturating_sub(NOTE.len())
        .saturating_sub(summary.len().max(fallback.len()));
    let guidance = &header.guidance;
    // Keep the disclosure from pushing findings below optional tables.
    let mut remaining = if header.disclosure.is_empty() {
        available
    } else {
        available
            .saturating_sub(mapped.section_bytes())
            .saturating_sub(64)
    };
    if guidance.len() <= remaining {
        summary.push_str(guidance);
        fallback.push_str(guidance);
        remaining = remaining.saturating_sub(guidance.len());
    }
    let table = file_table(header, mapped.counts(), remaining);
    summary.push_str(&table);
    fallback.push_str(&table);
    let longest = if summary.len() >= fallback.len() {
        &summary
    } else {
        &fallback
    };
    let (body, findings) = render_body(output, "", mapped, longest, footer, since);
    if let Some(tail) = body.strip_prefix(longest) {
        return (
            format!("{summary}{tail}"),
            format!("{fallback}{tail}"),
            findings,
        );
    }
    // Truncation landed inside the header. Neither path can publish any
    // sections, but both must retain the truncation notice and cost footer.
    let budget = REVIEW_BODY_MAX_BYTES
        .saturating_sub(footer.len())
        .saturating_sub(NOTE.len());
    let truncated =
        |prefix: &str| format!("{}{NOTE}{footer}", char_boundary_prefix(prefix, budget));
    (truncated(&summary), truncated(&fallback), findings)
}

#[cfg(test)]
mod tests {
    use super::{preamble, CheckResult, Counts, Decision, Header, Inventory, Mode, Suppressed};
    use crate::outstanding::recommendation_paragraph;

    #[test]
    fn disclosure_shows_individual_choices_and_complete_applied_rows() {
        use ar_prompts::GuidelineStatus;
        let mut report = super::Guidance::default();
        let settings = super::ReviewSettings::default();
        assert!(report
            .disclosure("standard", &settings, 1, &[])
            .contains("patterns: 1"));
        assert!(report
            .disclosure("standard", &settings, 0, &[7])
            .contains("Learning IDs: 7"));
        report.record(
            &"x".repeat(2048),
            "base",
            "general",
            12,
            GuidelineStatus::Applied,
        );
        let body = report.disclosure("standard", &settings, 0, &[]);
        assert!(body.contains("| 12 | applied |"));
        assert!(!body.contains("sources omitted"));
    }

    #[test]
    fn truncation_closes_only_visible_overflow_rows() {
        const HEADER: &str = "Review";
        const FIRST: &str = "<details>\n- first\n";
        const MORE: &str = "- second finding\n";
        const CLOSE: &str = "\n</details>";
        let rows = format!("{FIRST}{MORE}{CLOSE}");
        let first = FIRST.len();
        let second = first.saturating_add(MORE.len());
        for (budget, kept, end) in [
            (0, "", 0),
            (1, "", 0),
            (first, "", 0),
            (first.saturating_add(CLOSE.len()), FIRST, first),
            (rows.len(), rows.as_str(), rows.len()),
        ] {
            let mut body = format!("{HEADER}{rows}{}", "history".repeat(10));
            let visible = super::bounded(
                &mut body,
                HEADER
                    .len()
                    .saturating_add(budget)
                    .saturating_add(super::NOTE.len()),
                HEADER.len(),
                rows.len(),
                rows.len(),
                [first, second].into_iter(),
            );
            assert_eq!(visible, HEADER.len().saturating_add(end));
            let close = if kept == FIRST { CLOSE } else { "" };
            assert_eq!(body, format!("{HEADER}{kept}{close}{}", super::NOTE));
        }
    }

    #[test]
    fn file_table_accepts_exact_header_and_row_budgets() {
        let file = super::ChangedFile {
            filename: "a.rs".into(),
            status: "added".into(),
            additions: Some(1),
            deletions: Some(0),
            changes: 1,
            patch: None,
            previous_filename: None,
        };
        let header = Header {
            custom: CheckResult::Pass,
            disclosure: "",
            guidance: String::new(),
            files: vec![&file],
            inventory: Inventory::Complete,
            decision: Decision::WouldApprove,
            metadata: false,
            mode: Mode::Shadow,
            profile: "standard",
            suppressed: &Suppressed::default(),
            verdict: "Ready",
        };
        let table = |bytes| super::file_table(&header, &Counts::default(), bytes);
        let title="\n\n<details><summary>Changed files (1)</summary>\n\n| File | Status | +/- | Findings |\n| --- | --- | ---: | ---: |\n";
        let row = "| `a.rs` | added | +1/-0 | 0 |\n";
        let partial = format!("{title}\n+1 more\n\n</details>");
        let limit = partial.len().saturating_add(row.len());
        assert_eq!(table(partial.len().saturating_sub(1)), "");
        assert_eq!(table(partial.len()), partial);
        assert_eq!(table(limit.saturating_sub(1)), partial);
        assert_eq!(table(limit), format!("{title}{row}\n</details>"));
    }

    #[test]
    fn guidelines_applied_bounds_complete_rows_and_reports_settings() {
        use ar_prompts::GuidelineStatus;
        let mut report = super::Guidance::default();
        let review = super::ReviewSettings::default();
        assert_eq!(report.disclosure("standard", &review, 0, &[]), "");
        for status in [
            GuidelineStatus::OverBudget,
            GuidelineStatus::Skipped("excluded dir"),
            GuidelineStatus::TooLarge,
            GuidelineStatus::Truncated,
        ] {
            report.record("dir|\n`</details>", "abcdef123", "review rules", 37, status);
        }
        report.record(
            &"x".repeat(8192),
            "abcdef123",
            "general",
            8,
            GuidelineStatus::Applied,
        );
        let body = report.disclosure("standard", &review, 2, &[25, 8]);
        for expected in [
            "skipped: budget",
            "skipped: excluded dir",
            "skipped: too large",
            "| 37 | truncated",
            r"`dir\|\n\x60\x3c/details>` | `abcdef123`",
            "1 more sources omitted",
            "Learning IDs: 25, 8",
            "`ignored_paths` patterns: 2",
            "Suppressed categories: tests, documentation",
        ] {
            assert!(body.contains(expected), "{body}");
        }
        assert_eq!(body.matches("</details>").count(), 1);
        assert!(body.ends_with("</details>"));
    }

    #[test]
    fn both_bodies_keep_guidance_when_it_fits_and_notice_when_truncated() {
        let header = Header {
            custom: CheckResult::Pass,
            disclosure: "",
            guidance: String::new(),
            files: Vec::new(),
            inventory: Inventory::Complete,
            decision: Decision::ChangesRequested,
            metadata: true,
            mode: Mode::Shadow,
            profile: "standard",
            suppressed: &Suppressed::default(),
            verdict: &format!(
                "Changes requested\n\nMerge recommendation: {}",
                "\u{2014}".repeat(12_000)
            ),
        };
        let output = super::ReviewOutput {
            summary: String::new(),
            walkthrough: String::new(),
            mermaid: String::new(),
            review_effort: None,
            review_effort_reason: None,
            findings: Vec::new(),
        };
        let (summary, fallback, _) = super::render(
            &output,
            &header,
            "",
            super::MappedFindings::default(),
            "cost",
            "",
        );
        for body in [summary, fallback] {
            assert!(body.len() <= super::REVIEW_BODY_MAX_BYTES);
            assert!(body.ends_with("\n\n[review body truncated]\ncost"));
        }
        let mut small = Header {
            guidance: "guidance details".into(),
            verdict: "Changes requested",
            ..header
        };
        let (short_summary, short_fallback, _) = super::render(
            &output,
            &small,
            "",
            super::MappedFindings::default(),
            "",
            "",
        );
        assert!(short_summary.contains("guidance details"));
        assert!(short_fallback.contains("guidance details"));
        assert!(short_fallback.contains("<!-- Changes requested -->"));
        small.decision = Decision::ClearedStale;
        assert!(
            preamble(&Counts::default(), &small).contains("only clears the earlier change request")
        );
    }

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
                custom: CheckResult::Pass,
                disclosure: "",
                guidance: String::new(),
                files: Vec::new(),
                inventory: Inventory::Complete,
                decision,
                metadata,
                mode: Mode::Shadow,
                profile: "standard",
                suppressed: &Suppressed::default(),
                verdict: "**Comment**\n\nMerge recommendation: Policy",
            };
            let body = preamble(&counts, &header);
            assert_eq!(body.lines().next(), Some(line));
            assert_eq!(recommendation_paragraph(&body), Some("Policy"));
            assert!(body.ends_with("\n\nReview profile: standard"));
        }
    }
}
