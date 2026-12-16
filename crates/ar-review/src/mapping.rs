//! Map validated review output to a repository-host review request.

use crate::agent_prompt;
use crate::approval::{recommend, ApprovalInputs, ApprovalPolicy, MergeRecommendation};
use crate::checks::CheckResult;
use crate::config::ReviewSettings;
use crate::diff::{anchor_text, char_boundary_prefix, right_side_ranges, RightSideRanges};
use crate::feedback::embedding_text;
use crate::fingerprint::{finding_id, fp_anchor, fp_text, occurrence_id};
use crate::history::Annotations;
use crate::noise::rank_and_cap;
use crate::noise::Suppressed;
use crate::outstanding::{CODE_READY, FAILED_METADATA};
use crate::pipeline::PublicationCounts;
use crate::scope::posted_range;
use crate::summary::{bounded, Counts, REVIEW_BODY_MAX_BYTES};
use crate::threads::{comparison_footer, stamp_comparison, ThreadStatus};

use crate::workspace_tools::{check_relative_path, has_evidence_line};
use ar_forge::{CreateReviewRequest, ReviewComment, ReviewEvent};
use ar_index::findings::FindingEmbedding;
use ar_prompts::markdown::{append_suggestion, escape_fences};
use ar_prompts::validate::{shorten_message, shorten_title};
use ar_prompts::{FindingCategory, FindingSide, ReviewFinding, ReviewOutput, ReviewSeverity};
use core::fmt::Write as _;
use core::mem::take;
use std::collections::HashMap;
use std::path::Path;

/// A failed history read prevents linking an otherwise repeated finding.
const HISTORY_UNAVAILABLE: &str = "\n\n<!-- auto-review:history-unavailable v1 -->";

/// Leave room in the rendered body for the verdict and findings.
const WITHHELD_PATH_NOTICE_MAX_BYTES: usize = 4_096;

/// Keep optional supporting context outside the stable thread identity.
#[expect(
    clippy::pub_with_shorthand,
    reason = "rustfmt normalizes restricted visibility"
)]
pub(super) const EVIDENCE_MARKER: &str = "\n\n<!-- auto-review:evidence v1 -->\n\n";

/// Separate generated code from ordinary examples in the escaped prose.
#[expect(
    clippy::pub_with_shorthand,
    reason = "rustfmt normalizes restricted visibility"
)]
pub(super) const REPLACEMENT_MARKER: &str = "\n\n<!-- auto-review:replacement v1 -->\n\n";

/// Presentation suffix, not part of the concern's identity.
#[expect(
    clippy::pub_with_shorthand,
    reason = "rustfmt normalizes restricted visibility"
)]
pub(super) const UNCERTAINTY_FOOTER: &str = "\n\nThis possible blocker was not independently verified. Reply with evidence that the PR does not introduce or worsen the problem, or explain what prevents it.";

/// Coordinates shared by all inline comments in a review.
#[non_exhaustive]
pub struct Posting<'review> {
    /// Include inline and combined coding agent prompts.
    pub agent_prompts: bool,
    /// Local comparison provenance, when available.
    pub comparison: Option<&'review str>,
    /// Reviewed patch, never the incremental walkthrough.
    pub diff: &'review str,
    /// Reviewed commit.
    pub head_sha: &'review str,
    /// Advertise reply commands.
    pub hint: bool,
    /// Maximum new inline comments for this review.
    pub max_inline_comments: usize,
    /// Repository name including its owner.
    pub owner_repo: &'review str,
    /// Pull request number.
    pub pr: u64,
    /// Host namespace.
    pub provider: &'review str,
    /// Base policy for authenticating claimed checklist names.
    pub review: Option<&'review ReviewSettings>,
    /// Fallback source for anchors outside the patch.
    pub workspace: Option<&'review Path>,
}

impl<'review> Posting<'review> {
    /// Supply the coordinates and full PR patch for a standalone review.
    #[inline]
    #[must_use = "the context must be supplied to the mapper"]
    pub const fn new(
        provider: &'review str,
        owner_repo: &'review str,
        pr: u64,
        head_sha: &'review str,
        diff: &'review str,
    ) -> Self {
        Self {
            agent_prompts: true,
            review: None,
            provider,
            owner_repo,
            pr,
            head_sha,
            diff,
            hint: true,
            max_inline_comments: ReviewSettings::DEFAULT_MAX_INLINE_COMMENTS,
            comparison: None,
            workspace: None,
        }
    }
}

/// One inline finding in the order submitted to the host.
#[derive(Debug, Clone, PartialEq)]
#[non_exhaustive]
pub struct PostedFinding {
    /// Model classification.
    pub category: ar_prompts::FindingCategory,
    /// Host comment identifier when readback matched this finding.
    pub comment_id: Option<u64>,
    /// Model input and vector when the optional batch succeeded.
    pub embedding: Option<FindingEmbedding>,
    /// Versioned code fingerprint.
    pub fp_anchor: String,
    /// Versioned description fingerprint.
    pub fp_text: String,
    /// PR-head-specific identity.
    pub id: String,
    /// Last line when the model supplied a range.
    pub line_end: Option<u32>,
    /// First line.
    pub line_start: u32,
    /// First 280 Unicode characters of the original message.
    pub message_excerpt: String,
    /// Repository-relative path.
    pub path: String,
    /// Posted severity.
    pub severity: ReviewSeverity,
    /// Original title, possibly blank.
    pub title: String,
}

/// Keep the body findings separate until approval text fixes the available space.
#[derive(Default)]
pub struct MappedFindings {
    /// Summary totals before the body byte budget.
    counts: Counts,
    /// Candidates collapsed by exact message and anchor.
    duplicates: usize,
    /// Full messages for the embedding tier, in inline submission order.
    embed_texts: Vec<String>,
    /// Byte position of the end of each complete finding.
    ends: Vec<(usize, ReviewSeverity, FindingCategory)>,
    /// End of the optional leading details block, relative to sections.
    overflow_end: usize,
    /// Inline comments do not share the review body budget.
    posted: Vec<PostedFinding>,
    /// Numbered entries awaiting the final review body budget.
    prompts: Vec<String>,
    /// Escaped body sections, with offsets relative to their start.
    sections: String,
}

/// Totals cover inline and body findings. Only inline comments carry reply metadata.
#[derive(Default)]
#[non_exhaustive]
pub struct PublishedFindings {
    pub category_counts: [usize; FindingCategory::ALL.len()],
    pub errors: usize,
    pub notes: usize,
    pub posted: Vec<PostedFinding>,
    pub warnings: usize,
}

/// Validated inline identity and the original finding text.
#[expect(clippy::pub_with_shorthand, reason = "shared by the review pipeline")]
pub(super) struct Marker<'body> {
    /// Normalized code fingerprint.
    pub anchor: &'body str,
    /// Comparison base for incremental reviews.
    pub comparison: Option<&'body str>,
    /// Finding without the generated footer.
    pub content: &'body str,
    /// Original range end for hosts reporting only a start.
    pub end: Option<u64>,
    /// This review was published without access to prior reports.
    pub history_unavailable: bool,
    /// Run-specific identity.
    pub id: &'body str,
    /// Original position when neither host nor store has a range.
    pub line: Option<u64>,
    /// Earlier host comment superseded by this repost.
    pub predecessor: Option<u64>,
    /// Normalized headline fingerprint.
    pub text: &'body str,
}

impl MappedFindings {
    /// Summary totals independent of the body budget.
    pub(crate) const fn counts(&self) -> &Counts {
        &self.counts
    }

    /// Include only edits acknowledged by the host.
    pub(crate) fn reconcile(
        &mut self,
        open: usize,
        publication: &mut PublicationCounts,
        suppressed: &Suppressed,
    ) {
        publication.overflow = self.counts.overflow;
        publication.suppressed_by_category = suppressed.by_category();
        self.counts.open = open;
        self.counts.addressed = publication.addressed;
    }

    /// Space required for complete summary findings before optional tables.
    pub(crate) const fn section_bytes(&self) -> usize {
        self.sections.len()
    }

    /// Consume the full messages in the same order as the posted comments.
    pub(crate) fn take_embedding_texts(&mut self) -> Vec<String> {
        take(&mut self.embed_texts)
    }
}

impl PublishedFindings {
    /// Tally each submitted finding in both dimensions.
    fn count(&mut self, severity: ReviewSeverity, category: FindingCategory) {
        let total = match severity {
            ReviewSeverity::Error => &mut self.errors,
            ReviewSeverity::Warning => &mut self.warnings,
            ReviewSeverity::Note => &mut self.notes,
        };
        *total = total.saturating_add(1);
        for (label, count) in FindingCategory::ALL
            .into_iter()
            .zip(&mut self.category_counts)
        {
            if label == category {
                *count = count.saturating_add(1);
                break;
            }
        }
    }
}

/// Compute the stable code and description fingerprints used for posting and benchmarking.
#[inline]
#[must_use = "fingerprints identify the finding across revisions"]
pub fn finding_fingerprints(
    diff: &str,
    workspace: Option<&Path>,
    finding: &ReviewFinding,
) -> (String, String) {
    let code = anchor_text(diff, workspace, finding);
    let anchor = fp_anchor(&finding.path, finding.category.as_str(), &code);
    let description = if finding.title.trim().is_empty() {
        &finding.message
    } else {
        &finding.title
    };
    let text = fp_text(&finding.path, description);
    (anchor, text)
}

/// Append trusted metadata only after capping and escaping model output.
fn stamp(
    comment: &mut ReviewComment,
    finding: &ReviewFinding,
    posting: &Posting<'_>,
    prior: &[PostedFinding],
    labels: &Annotations,
) -> PostedFinding {
    if let Some(base) = posting.comparison {
        stamp_comparison(comment, base);
    }
    if let Some((previous, _)) = labels.predecessor(finding) {
        comment
            .body
            .push_str("\n\n<!-- auto-review:replaces v1 comment=");
        comment.body.push_str(&previous.to_string());
        comment.body.push_str(" -->");
    }
    let (anchor, text) = finding_fingerprints(posting.diff, posting.workspace, finding);
    let canonical = finding_id(
        posting.provider,
        posting.owner_repo,
        posting.pr,
        posting.head_sha,
        &anchor,
        &text,
    );
    // Repeat occurrences keep the same stable fingerprints. Only the
    // reference within this review needs disambiguation.
    let mut occurrence = prior
        .iter()
        .filter(|entry| entry.fp_anchor == anchor && entry.fp_text == text)
        .count();
    let id = loop {
        // Assuming distinct 128-bit candidate hashes, every skipped occurrence
        // must be occupied by a previous comment or a reserved history ID.
        debug_assert!(
            occurrence <= prior.len().saturating_add(labels.reserved_ids.len()),
            "no free finding ID after checking all occupied slots"
        );
        let candidate = occurrence_id(canonical.clone(), occurrence);
        if !labels.reserved_ids.contains(&candidate)
            && !prior.iter().any(|entry| entry.id == candidate)
        {
            break candidate;
        }
        occurrence = occurrence.saturating_add(1);
    };
    if labels.history_unavailable {
        comment.body.push_str(HISTORY_UNAVAILABLE);
    }
    let (line_start, line_end) = posted_range(posting.diff, finding);
    comment
        .body
        .push_str("\n\n<!-- auto-review:position v1 line=");
    comment.body.push_str(&line_start.to_string());
    if let Some(end) = line_end {
        comment.body.push_str(" end=");
        comment.body.push_str(&end.to_string());
    }
    comment.body.push_str(" -->");
    if posting.hint {
        comment.body.push_str(&feedback_hint(&id));
    }
    let marker = format!("\n\n<!-- auto-review:finding v1 id={id} a={anchor} t={text} -->");
    comment.body.push_str(&marker);
    PostedFinding {
        category: finding.category,
        comment_id: None,
        embedding: None,
        fp_anchor: anchor,
        fp_text: text,
        id,
        line_end,
        line_start,
        message_excerpt: finding.message.chars().take(280).collect(),
        path: finding.path.clone(),
        severity: finding.severity,
        title: finding.title.clone(),
    }
}

/// Human-readable reference preceding a v1 marker.
fn feedback_hint(id: &str) -> String {
    format!("\n\n<sub>ar:{id:.8} \u{b7} reply @auto-review addressed | wontfix | incorrect</sub>")
}

/// Accept only the generated v1 layout.
#[expect(clippy::pub_with_shorthand, reason = "shared by the review pipeline")]
pub(super) fn parse_marker(body: &str) -> Option<Marker<'_>> {
    let (content, trailing) = body.rsplit_once("\n\n<!-- auto-review:finding v1 id=")?;
    let suffix = trailing
        .split_once(agent_prompt::INLINE)
        .map_or(trailing, |(marker, _)| marker);
    let (id, rest) = suffix.split_once(" a=")?;
    let (anchor, text) = rest.strip_suffix(" -->")?.split_once(" t=")?;
    if id.len() == 32
        && anchor.len() == 12
        && text.len() == 12
        && [id, anchor, text]
            .iter()
            .all(|value| value.bytes().all(|byte| byte.is_ascii_hexdigit()))
    {
        let prose = content.strip_suffix(&feedback_hint(id)).unwrap_or(content);
        let position = prose
            .rsplit_once("\n\n<!-- auto-review:position v1 line=")
            .and_then(|(body_text, value)| {
                let range = value.strip_suffix(" -->")?;
                let (line, end) = if let Some((start, last)) = range.split_once(" end=") {
                    (start, Some(last.parse::<u64>().ok()?))
                } else {
                    (range, None)
                };
                Some((body_text, line.parse::<u64>().ok()?, end))
            });
        let positionless = position.map_or(prose, |entry| entry.0);
        let available = positionless.strip_suffix(HISTORY_UNAVAILABLE);
        let history_unavailable = available.is_some();
        let original = available.unwrap_or(positionless);
        // Early incremental reposts wrote the comparison after the link.
        let (without_base, legacy) = comparison_footer(original);
        let link = without_base
            .rsplit_once("\n\n<!-- auto-review:replaces v1 comment=")
            .and_then(|(body_text, value)| {
                Some((body_text, value.strip_suffix(" -->")?.parse::<u64>().ok()?))
            });
        let (concern, current) = comparison_footer(link.map_or(without_base, |entry| entry.0));
        return Some(Marker {
            anchor,
            comparison: legacy.or(current),
            history_unavailable,
            content: concern,
            end: position.and_then(|entry| entry.2),
            line: position.map(|entry| entry.1),
            predecessor: link.map(|entry| entry.1),
            id,
            text,
        });
    }
    None
}

/// Map a validated [`ReviewOutput`] to a Forgejo [`CreateReviewRequest`].
///
/// Conventions:
/// - The review body starts with the verdict and counts derived from the
///   findings actually posted. Optional walkthrough and Mermaid follow.
/// - `event` is `RequestChanges` if any finding has severity `Error`,
///   otherwise `Comment`. Advisory findings are printed in the review body
///   and never open conversations that require resolution.
/// - Only the highest ranked line blockers open inline conversations.
///   Overflow and file-level blockers appear in the review body.
///   Multi-line ranges are rendered as a `**Lines N–M:**` prefix in the
///   comment since Forgejo's per-line position schema doesn't carry an end line.
#[inline]
#[must_use = "mapping has no side effects; the request must be posted to take effect"]
pub fn output_to_review_request(out: &ReviewOutput, posting: &Posting<'_>) -> CreateReviewRequest {
    map_review(out, posting, false)
}

/// Map final findings and the trusted metadata check into one posted verdict.
#[inline]
#[must_use = "the resulting verdict and comments must be posted to take effect"]
pub fn map_review(
    out: &ReviewOutput,
    posting: &Posting<'_>,
    metadata_blocks: bool,
) -> CreateReviewRequest {
    let (mut request, _, findings) = map_review_with_evidence(
        out,
        posting,
        (metadata_blocks, CheckResult::Pass),
        &Annotations::default(),
        &ThreadStatus::default(),
        Vec::new(),
        ("", ApprovalInputs::default(), &ApprovalPolicy::default()),
    );
    request.body = render_body(out, &request.body, findings, "", "", "").0;
    request
}

/// Keep the first occurrence of each finding we can publish.
#[expect(clippy::pub_with_shorthand, reason = "shared with review history")]
pub(super) fn unique_findings(findings: &[ReviewFinding]) -> impl Iterator<Item = &ReviewFinding> {
    let mut seen_findings = Vec::new();
    findings.iter().filter(move |&finding| {
        let anchor = (finding.severity == ReviewSeverity::Error && finding.line_start > 0)
            .then_some((finding.path.as_str(), finding.side, finding.line_start));
        let message = finding
            .original_message
            .as_deref()
            .unwrap_or(&finding.message);
        let key = (finding.severity, message, anchor);
        if seen_findings.contains(&key) {
            return false;
        }
        seen_findings.push(key);
        true
    })
}

/// Gate results inform the recommendation without changing finding counts.
fn gate_recommendation(
    verdict: &str,
    inputs: &mut ApprovalInputs<'_>,
    policy: &ApprovalPolicy,
    (metadata_blocks, custom): (bool, CheckResult),
    threads: &ThreadStatus,
    labels: &Annotations,
) -> (String, MergeRecommendation) {
    if threads.blocks() {
        inputs.flags.push("review threads require attention");
    }
    if custom == CheckResult::Inconclusive {
        inputs.flags.push("custom check inconclusive");
    }
    let code_ready =
        custom != CheckResult::Fail && recommend(inputs, policy) == MergeRecommendation::Ready;
    let mut summary = decision_line(verdict, inputs, metadata_blocks, code_ready);
    if !labels.deduplicated.is_empty() {
        summary.push_str("\n\n");
        summary.push_str(&labels.deduplicated.len().to_string());
        summary.push_str(" previously reported findings still open");
    }
    if metadata_blocks {
        inputs.flags.push("PR metadata requires changes");
    }
    summary.push_str("\n\nMerge recommendation: ");
    let recommendation = if custom == CheckResult::Fail && inputs.errors == 0 {
        MergeRecommendation::ChangesRequested(vec!["custom check failed".to_owned()])
    } else {
        recommend(inputs, policy)
    };
    summary.push_str(&recommendation.to_string());
    (summary, recommendation)
}

/// Render unverified blockers with a request for clarifying evidence.
#[expect(
    clippy::pub_with_shorthand,
    reason = "rustfmt normalizes restricted visibility"
)]
pub(super) fn map_review_with_evidence(
    out: &ReviewOutput,
    posting: &Posting<'_>,
    gates: (bool, CheckResult),
    labels: &Annotations,
    threads: &ThreadStatus,
    withheld_paths: Vec<String>,
    context: (&str, ApprovalInputs<'_>, &ApprovalPolicy),
) -> (CreateReviewRequest, MergeRecommendation, MappedFindings) {
    let mut findings = MappedFindings::default();
    let mut file_blockers = Vec::new();
    let mut outside_patch = Vec::new();
    let ranges = right_side_ranges(posting.diff);
    let mut suggestions = Vec::new();
    let mut inline = Vec::new();
    let mut by_path = HashMap::<String, usize>::new();
    findings.duplicates = out.findings.len();
    for finding in unique_findings(&out.findings) {
        findings.duplicates = findings.duplicates.saturating_sub(1);
        let count = by_path.entry(finding.path.clone()).or_default();
        *count = count.saturating_add(1);
        if finding.severity != ReviewSeverity::Error {
            suggestions.push(finding);
        } else if finding.line_start == 0 {
            file_blockers.push(finding);
        } else if finding.side == FindingSide::New && !ranges.contains(finding) {
            outside_patch.push(finding);
        } else {
            inline.push(finding);
        }
    }
    let blockers = inline
        .len()
        .saturating_add(file_blockers.len())
        .saturating_add(outside_patch.len());
    let (comments, overflow) = inline_comments(inline, posting, &ranges, labels, &mut findings);
    let (metadata_blocks, custom) = gates;
    let (event, verdict) = if blockers > 0
        || custom == CheckResult::Fail
        || metadata_blocks
        || threads.blocks()
        || labels.deduplicated.contains(&ReviewSeverity::Error)
    {
        (ReviewEvent::RequestChanges, "Changes requested")
    } else {
        (ReviewEvent::Comment, "Comment")
    };
    let advisory = suggestions.len();
    let (config_advisory, mut inputs, policy) = context;
    inputs.errors = blockers;
    inputs.warnings = suggestions
        .iter()
        .filter(|finding| finding.severity == ReviewSeverity::Warning)
        .count();
    inputs.notes = advisory.saturating_sub(inputs.warnings);
    include_open_matches(&mut inputs, labels);
    let (mut summary, recommendation) =
        gate_recommendation(verdict, &mut inputs, policy, gates, threads, labels);
    findings.counts = Counts {
        by_path,
        blockers: inputs.errors,
        advisory: inputs.warnings.saturating_add(inputs.notes),
        selected_inline: comments.len(),
        overflow: overflow.len(),
        non_inline: blockers
            .saturating_add(advisory)
            .saturating_sub(comments.len()),
        open: labels.deduplicated.len(),
        addressed: 0,
    };
    summary.push_str(config_advisory);
    threads.append_reasons(&mut summary);
    append_withheld_paths(&mut summary, withheld_paths);
    append_overflow(&mut findings, &overflow, labels);
    for (heading, group) in [
        ("Blockers outside the diff hunks", outside_patch),
        ("File-level blockers", file_blockers),
    ] {
        append_summary_findings(&mut findings, heading, group, labels);
    }
    append_summary_findings(
        &mut findings,
        "Non-blocking suggestions",
        suggestions,
        labels,
    );

    (
        CreateReviewRequest {
            body: summary,
            commit_id: posting.head_sha.to_owned(),
            event,
            comments,
        },
        recommendation,
        findings,
    )
}

/// Keep the counts needed for approval on later metadata-only edits.
#[expect(
    clippy::pub_with_shorthand,
    reason = "rustfmt normalizes restricted visibility"
)]
pub(super) fn decision_line(
    verdict: &str,
    inputs: &ApprovalInputs<'_>,
    metadata: bool,
    code_ready: bool,
) -> String {
    let advisory = inputs.warnings.saturating_add(inputs.notes);
    let mut line = format!(
        "**{verdict}** \u{2014} Blocking findings: {}. Non-blocking findings: {advisory}.",
        inputs.errors
    );
    if inputs.notes > 0 {
        line.push_str(" Notes: ");
        line.push_str(&inputs.notes.to_string());
        line.push('.');
    }
    if code_ready {
        line.push_str(CODE_READY);
        if let Some(count) = inputs.increment_lines() {
            line.push_str(" Increment lines: ");
            line.push_str(&count.to_string());
            line.push('.');
        }
    }
    if metadata {
        line.push_str(FAILED_METADATA);
    }
    line
}

/// Count matched candidates for approval without treating them as newly posted.
fn include_open_matches(inputs: &mut ApprovalInputs<'_>, labels: &Annotations) {
    for severity in &labels.deduplicated {
        let count = match *severity {
            ReviewSeverity::Error => &mut inputs.errors,
            ReviewSeverity::Warning => &mut inputs.warnings,
            ReviewSeverity::Note => &mut inputs.notes,
        };
        *count = count.saturating_add(1);
    }
}

/// Rank and render validated inline comments before stamping trusted metadata.
fn inline_comments<'finding>(
    inline: Vec<&'finding ReviewFinding>,
    posting: &Posting<'_>,
    ranges: &RightSideRanges<'_>,
    labels: &Annotations,
    mapped: &mut MappedFindings,
) -> (Vec<ReviewComment>, Vec<&'finding ReviewFinding>) {
    let (selected, overflow) = rank_and_cap(inline, posting.max_inline_comments, |finding| {
        ranges.suggestion_is_postable(finding)
    });
    if posting.agent_prompts {
        let posted = selected
            .iter()
            .map(|finding| (*finding, ranges.suggestion_is_postable(finding)));
        let remaining = overflow.iter().map(|finding| (*finding, false));
        mapped.prompts = agent_prompt::numbered(posted.chain(remaining), posting.head_sha);
    }
    let mut comments = Vec::new();
    for finding in selected {
        let mut comment = publication_comment(finding, posting.review);
        if labels.reappeared(finding) {
            comment.body.push_str("\n\n**reappeared**");
        }
        append_evidence(&mut comment.body, finding, posting, ranges);
        let suggestion = finding
            .suggestion
            .as_deref()
            .filter(|_| ranges.suggestion_is_postable(finding));
        if let Some(code) = suggestion {
            comment.body.push_str(REPLACEMENT_MARKER);
            append_suggestion(&mut comment.body, code);
        }
        if labels.uncertain.contains(finding) {
            comment.body.push_str(UNCERTAINTY_FOOTER);
        }
        mapped.embed_texts.push(embedding_text(finding));
        mapped.posted.push(stamp(
            &mut comment,
            finding,
            posting,
            &mapped.posted,
            labels,
        ));
        if posting.agent_prompts {
            agent_prompt::append_inline(
                &mut comment.body,
                finding,
                posting.head_sha,
                suggestion.is_some(),
            );
        }
        comments.push(comment);
    }
    (comments, overflow)
}

/// Render only verified citations. A missing workspace file never falls back
/// to the diff, which may still contain a deleted file or a symlink.
fn append_evidence(
    body: &mut String,
    finding: &ReviewFinding,
    posting: &Posting<'_>,
    ranges: &RightSideRanges<'_>,
) {
    let mut opened = false;
    for entry in finding.evidence.iter().take(3) {
        let path = entry.path.as_str();
        let line = entry.line;
        let on_anchor = finding.side == FindingSide::New
            && path == finding.path
            && (finding.line_start..=finding.line_end.unwrap_or(finding.line_start))
                .contains(&line);
        if on_anchor
            || line == 0
            || entry.note.chars().count() > 120
            || path.contains(['`', '<', '>'])
            || path.chars().any(char::is_control)
        {
            continue;
        }
        let verified = match posting.workspace {
            Some(root) => has_evidence_line(root, posting.head_sha, path, line),
            None => check_relative_path(path).is_ok() && ranges.proves_line(path, line),
        };
        if !verified {
            continue;
        }
        if !opened {
            body.push_str(EVIDENCE_MARKER);
            body.push_str("<details><summary>Why this was flagged</summary>\n\n");
            opened = true;
        }
        if writeln!(body, "- `{path}:{line}` — {}", overflow_cell(&entry.note)).is_err() {
            return;
        }
    }
    if opened {
        body.push_str("\n</details>");
    }
}

/// Keep model text on one row and outside the surrounding HTML.
#[expect(clippy::pub_with_shorthand, reason = "shared with feedback disclosure")]
pub(super) fn overflow_cell(text: &str) -> String {
    let mut escaped = String::with_capacity(text.len());
    for ch in text.chars() {
        match ch {
            '&' => escaped.push_str("&amp;"),
            '<' => escaped.push_str("&lt;"),
            '>' => escaped.push_str("&gt;"),
            '\\' | '|' | '[' | ']' | '_' | '*' | '`' | '~' => {
                escaped.push('\\');
                escaped.push(ch);
            }
            _ if ch.is_control() => escaped.push(' '),
            _ => escaped.push(ch),
        }
    }
    escaped
}

/// Only line-level errors are eligible for inline conversations.
fn append_overflow(mapped: &mut MappedFindings, overflow: &[&ReviewFinding], labels: &Annotations) {
    if overflow.is_empty() {
        return;
    }
    let summary = &mut mapped.sections;
    let count = overflow.len();
    if write!(
        summary,
        "\n\n<details><summary>{count} more findings not posted inline</summary>\n\n"
    )
    .is_err()
    {
        return;
    }
    for finding in overflow {
        if summary.len() >= REVIEW_BODY_MAX_BYTES {
            break;
        }
        let path = overflow_cell(&finding.path);
        let line = finding.line_start;
        let side = if finding.side == FindingSide::Old {
            " (old)"
        } else {
            ""
        };
        let mut title = overflow_cell(&sanitize_title(&finding.title));
        if title.is_empty() {
            title = overflow_cell(&sanitize_title(&finding.message));
        }
        if labels.uncertain.contains(finding) {
            title.push_str(" (Not independently verified.)");
        }
        if labels.reappeared(finding) {
            title.push_str(" (reappeared)");
        }
        if writeln!(summary, "- error | {path}:{line}{side} | {title}").is_err() {
            break;
        }
        mapped
            .ends
            .push((summary.len(), finding.severity, finding.category));
    }
    summary.push_str("\n</details>");
    mapped.overflow_end = summary.len();
}

/// Render findings that must not open an inline conversation.
fn append_summary_findings(
    mapped: &mut MappedFindings,
    heading: &str,
    findings: Vec<&ReviewFinding>,
    labels: &Annotations,
) {
    let summary = &mut mapped.sections;
    if findings.is_empty() || write!(summary, "\n\n## {heading}\n").is_err() {
        return;
    }
    for finding in findings {
        if summary.len() >= REVIEW_BODY_MAX_BYTES {
            break;
        }
        let path = display_path(&finding.path).replace("<!--", r"<\!--");
        let line = finding.line_start;
        let location = if line == 0 {
            path
        } else if finding.side == FindingSide::Old && finding.severity == ReviewSeverity::Error {
            format!("{path}:{line} (old)")
        } else {
            format!("{path}:{line}")
        };
        let mut body = finding_body(finding, None).replace("<!--", r"<\!--");
        if labels.reappeared(finding) {
            body.push_str(" (reappeared)");
        }
        let evidence = if labels.uncertain.contains(finding) {
            " (Not independently verified.)"
        } else {
            ""
        };
        if write!(summary, "\n- {location} \u{2014} ").is_err() {
            break;
        }
        if writeln!(summary, "{body}{evidence}").is_err() {
            break;
        }
        mapped
            .ends
            .push((summary.len(), finding.severity, finding.category));
    }
}

/// A partial review cannot reconcile threads or persist new comment IDs.
/// Keep complete messages in the body, with confirmed blockers first.
#[expect(clippy::pub_with_shorthand, reason = "shared with the review pipeline")]
pub(super) fn render_partial(out: &ReviewOutput, note: &str) -> (String, ReviewEvent) {
    let findings: Vec<_> = unique_findings(&out.findings).collect();
    let count = findings.len();
    let (ranked, _) = rank_and_cap(findings, count, |_| false);
    let mut mapped = MappedFindings {
        duplicates: out.findings.len().saturating_sub(count),
        ..Default::default()
    };
    append_summary_findings(
        &mut mapped,
        &format!("Verified findings ({count})"),
        ranked,
        &Annotations::default(),
    );
    let (body, published) = render_body(out, note, mapped, "", "", "");
    let event = if published.errors > 0 {
        ReviewEvent::RequestChanges
    } else {
        ReviewEvent::Comment
    };
    (body, event)
}

/// Render the top-level review body: summary, walkthrough and Mermaid
/// sections, capped at [`REVIEW_BODY_MAX_BYTES`].
#[expect(
    clippy::pub_with_shorthand,
    reason = "rustfmt normalizes restricted visibility"
)]
pub(super) fn render_body(
    out: &ReviewOutput,
    preamble: &str,
    mapped: MappedFindings,
    prefix: &str,
    footer: &str,
    since: &str,
) -> (String, PublishedFindings) {
    let mut body = String::from(prefix);
    body.push_str(&preamble.replace("<!--", r"<\!--"));
    if mapped.duplicates > 0 {
        let duplicates = mapped.duplicates;
        let note = format!("\n\nDuplicate findings removed: {duplicates}.");
        body.push_str(&note);
    }
    let limit = REVIEW_BODY_MAX_BYTES.saturating_sub(footer.len());
    let prompt_budget = limit
        .saturating_sub(body.len())
        .saturating_sub(mapped.sections.len())
        .saturating_sub(64);
    body.push_str(&agent_prompt::combined(mapped.prompts, prompt_budget));
    let start = body.len();
    body.push_str(&mapped.sections);
    // Give all findings priority over optional planning advice.
    if let (Some(score @ 1..=5), Some(reason)) =
        (out.review_effort, out.review_effort_reason.as_deref())
    {
        if reason.chars().count() <= 120
            && !reason.contains([
                '\r', '\n', '\u{b}', '\u{c}', '\u{85}', '\u{2028}', '\u{2029}',
            ])
        {
            let escaped = overflow_cell(reason);
            let explanation = escaped.trim();
            let line = format!("\n\nEstimated review effort: {score}/5 \u{2014} {explanation}");
            if !explanation.is_empty()
                && line.len().saturating_add(64) <= limit.saturating_sub(body.len())
            {
                body.push_str(&line);
            }
        }
    }
    // Current findings take priority over potentially long histories.
    body.push_str(&since.replace("<!--", r"<\!--"));
    if !out.walkthrough.is_empty() {
        body.push_str("\n\n## Walkthrough\n\n");
        body.push_str(&out.walkthrough.replace("<!--", r"<\!--"));
    }
    if !out.mermaid.is_empty() {
        body.push_str("\n\n```mermaid\n");
        body.push_str(&out.mermaid.trim().replace("<!--", r"<\!--"));
        body.push_str("\n```");
    }
    let visible = bounded(
        &mut body,
        limit,
        start,
        mapped.sections.len(),
        mapped.overflow_end,
        mapped.ends.iter().map(|entry| entry.0),
    );
    body.push_str(footer);
    let mut counts = PublishedFindings::default();
    for finding in &mapped.posted {
        counts.count(finding.severity, finding.category);
    }
    for (offset, severity, category) in mapped.ends {
        if start.saturating_add(offset) <= visible {
            counts.count(severity, category);
        }
    }
    counts.posted = mapped.posted;
    (body, counts)
}

/// Add a bounded notice before model Markdown so a fenced block cannot hide it.
fn append_withheld_paths(body: &mut String, mut paths: Vec<String>) {
    const OMITTED_PATHS: &str = "\n[additional credential-like paths omitted]\n";
    if paths.is_empty() {
        return;
    }
    paths.sort_unstable();
    paths.dedup();
    let mut notice = String::from("\n\nAuto-review withheld contents for the credential-like paths below. Please confirm that no secrets are committed.\n\n");
    for path in paths {
        let line = format!("    {}\n", path.escape_debug());
        let line_capacity = WITHHELD_PATH_NOTICE_MAX_BYTES
            .saturating_sub(notice.len())
            .saturating_sub(OMITTED_PATHS.len());
        if line.len() > line_capacity {
            notice.push_str(OMITTED_PATHS);
            break;
        }
        notice.push_str(&line);
    }
    body.push_str(&notice);
}

/// Compare blocker prose independently of its optional checklist attribution.
#[expect(
    clippy::pub_with_shorthand,
    reason = "rustfmt normalizes restricted visibility"
)]
pub(super) fn blocker_text(body: &str) -> &str {
    let Some(text) = body.strip_prefix(severity_label(ReviewSeverity::Error)) else {
        return body;
    };
    text.strip_prefix(" [")
        .and_then(|label| label.split_once(']'))
        .map_or(text, |(_, rest)| rest)
}

/// Match prior findings independently of the current checklist configuration.
#[expect(
    clippy::pub_with_shorthand,
    reason = "rustfmt normalizes restricted visibility"
)]
pub(super) fn finding_to_comment(finding: &ReviewFinding) -> ReviewComment {
    publication_comment(finding, None)
}

/// Render the optional attribution only at publication.
fn publication_comment(finding: &ReviewFinding, review: Option<&ReviewSettings>) -> ReviewComment {
    let agent = finding
        .agent
        .as_deref()
        .filter(|name| review.is_some_and(|policy| policy.has_agent(name)));
    ReviewComment {
        path: finding.path.clone(),
        body: escape_fences(&finding_body(finding, agent)).replace("<!--", r"<\!--"),
        old_position: (finding.side == FindingSide::Old).then_some(finding.line_start),
        new_line_end: finding
            .line_end
            .filter(|end| finding.side == FindingSide::New && *end > finding.line_start),
        new_position: (finding.side != FindingSide::Old).then_some(finding.line_start),
    }
}

/// Render the content shared by inline and summary findings.
fn finding_body(finding: &ReviewFinding, agent: Option<&str>) -> String {
    let mut message = finding.message.clone();
    shorten_message(&mut message);
    message = message.replace("<!--", r"<\!--");
    let label = severity_label(finding.severity);
    let attribution = agent.map_or_else(String::new, |name| format!(" [{name}]"));
    let title = sanitize_title(&finding.title);
    let disposition = if finding.severity == ReviewSeverity::Error {
        "blocking"
    } else {
        "non-blocking"
    };
    let prefix = if title.is_empty() {
        format!("{label}{attribution} ({disposition})")
    } else {
        format!("{label}{attribution} ({disposition}) **{title}** —")
    };
    match finding.line_end {
        Some(end) if finding.line_start > 0 && end > finding.line_start => {
            format!(
                "{prefix} **Lines {}–{}:** {message}",
                finding.line_start, end
            )
        }
        _ => format!("{prefix} {message}"),
    }
}

/// Collapse whitespace and controls to keep the bounded headline on one line.
#[expect(clippy::pub_with_shorthand, reason = "shared summary headlines")]
pub(super) fn sanitize_title(raw: &str) -> String {
    let mut title = single_line(raw);
    shorten_title(&mut title);
    title
}

/// Preserve the summary path budget independently of the headline limit.
fn display_path(raw: &str) -> String {
    const LIMIT: usize = 120;
    let path = single_line(raw);
    if path.len() <= LIMIT {
        return path;
    }
    let budget = LIMIT.saturating_sub('\u{2026}'.len_utf8());
    let prefix = char_boundary_prefix(&path, budget).trim_end();
    format!("{prefix}\u{2026}")
}

/// Keep paths and headlines on one line in the review body.
fn single_line(raw: &str) -> String {
    let mut collapsed = String::new();
    let mut pending_space = false;
    for ch in raw.chars() {
        if ch.is_whitespace() || ch.is_control() {
            pending_space = !collapsed.is_empty();
        } else {
            if pending_space {
                collapsed.push(' ');
                pending_space = false;
            }
            collapsed.push(ch);
        }
    }
    collapsed
}

/// Label that opens each inline comment, by severity.
#[expect(
    clippy::non_ascii_literal,
    reason = "the emoji are the exact severity markers posted in review comments; escapes \
              would hide what reviewers see"
)]
fn severity_label(severity: ReviewSeverity) -> &'static str {
    match severity {
        ReviewSeverity::Error => "🔴 **Error:**",
        ReviewSeverity::Warning => "🟡 **Warning:**",
        ReviewSeverity::Note => "💡 **Note:**",
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::fs;

    #[test]
    fn marker_requires_all_three_fingerprints_to_have_their_exact_widths() {
        let marker = |id: &str, anchor: &str, text: &str| {
            parse_marker(&format!(
                "body\n\n<!-- auto-review:finding v1 id={id} a={anchor} t={text} -->"
            ))
            .is_some()
        };
        let id = "a".repeat(32);
        let hash = "b".repeat(12);
        assert!(marker(&id, &hash, &hash));
        assert!(!marker("a", &hash, &hash));
        assert!(!marker(&id, "b", &hash));
        assert!(!marker(&id, &hash, "c"));
        assert!(!marker(&id, &hash, "nothexabcdef"));
    }

    #[test]
    fn partial_reviews_count_file_duplicates_and_label_only_old_blockers() {
        let file = finding(ReviewSeverity::Error, 0, None);
        let mut other = file.clone();
        other.path = "other.rs".into();
        let mut removed = finding(ReviewSeverity::Error, 3, None);
        removed.side = FindingSide::Old;
        let mut warning = finding(ReviewSeverity::Warning, 4, None);
        warning.side = FindingSide::Old;
        let (body, event) = render_partial(
            &output(
                "",
                vec![
                    file,
                    other,
                    removed,
                    warning,
                    finding(ReviewSeverity::Error, 5, None),
                ],
            ),
            "Partial",
        );
        assert_eq!(event, ReviewEvent::RequestChanges);
        assert!(body.contains("Duplicate findings removed: 1."));
        assert!(body.contains("Verified findings (4)"));
        assert!(body.contains("src/x.rs:3 (old)"));
        assert_eq!(body.matches("(old)").count(), 1);
    }

    #[test]
    fn open_matches_affect_the_decision_but_only_new_rows_count_as_published() {
        let mut note = finding(ReviewSeverity::Note, 2, None);
        note.category = FindingCategory::Style;
        let mut warning = finding(ReviewSeverity::Warning, 3, None);
        warning.message = "second warning".into();
        let report = output(
            "",
            vec![finding(ReviewSeverity::Warning, 1, None), warning, note],
        );
        let labels = Annotations {
            deduplicated: vec![ReviewSeverity::Error, ReviewSeverity::Note],
            ..Default::default()
        };
        let (request, _, mapped) = map_review_with_evidence(
            &report,
            &Posting::new("github", "org/repo", 1, "head", ""),
            (false, CheckResult::Pass),
            &labels,
            &ThreadStatus::default(),
            Vec::new(),
            ("", ApprovalInputs::default(), &ApprovalPolicy::default()),
        );
        assert!(request
            .body
            .contains("Blocking findings: 1. Non-blocking findings: 4. Notes: 2."));
        let bytes = mapped.section_bytes();
        let (body, published) = render_body(&report, "", mapped, "", "", "");
        assert_eq!(bytes, body.len());
        assert_eq!(
            (published.errors, published.warnings, published.notes),
            (0, 2, 1)
        );
        assert_eq!(published.category_counts, [2, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1]);
    }

    #[test]
    fn equal_endpoints_and_old_ranges_do_not_request_native_ranges() {
        let mut old = finding(ReviewSeverity::Error, 3, Some(4));
        old.side = FindingSide::Old;
        let report = output(
            "",
            vec![
                finding(ReviewSeverity::Error, 1, Some(1)),
                old,
                finding(ReviewSeverity::Error, 0, Some(2)),
            ],
        );
        let request = request_for_head(&report, "head");
        assert_eq!(request.comments.len(), 2);
        assert!(!request.body.contains("**Lines 0"));
        for comment in request.comments {
            assert_eq!(comment.new_line_end, None);
            assert_eq!(
                comment.body.contains("**Lines "),
                comment.old_position.is_some()
            );
        }
    }

    #[test]
    #[expect(
        clippy::expect_used,
        reason = "invalid model evidence should fail the fixture"
    )]
    fn evidence_rejects_oversized_notes_and_markup_in_verified_paths() {
        let mut blocker = finding(ReviewSeverity::Error, 1, None);
        let [first, second, third]: [u32; 3] = [1, 2, 3];
        blocker.evidence = serde_json::from_value(serde_json::json!([
            {"line":second,"path":"src/x.rs","note":"x".repeat(120)},
            {"line":third,"path":"src/x.rs","note":"y".repeat(121)},
            {"line":first,"path":"src/<file>.rs","note":"markup"}
        ]))
        .expect("valid evidence");
        let patch="diff --git a/src/x.rs b/src/x.rs\nnew file mode 100644\n@@ -0,0 +1,3 @@\n+a\n+b\n+c\ndiff --git a/src/<file>.rs b/src/<file>.rs\nnew file mode 100644\n@@ -0,0 +1 @@\n+d\n";
        let request = output_to_review_request(
            &output("", vec![blocker]),
            &Posting::new("github", "org/repo", 1, "head", patch),
        );
        assert_eq!(request.comments.len(), 1);
        for comment in request.comments {
            assert!(comment.body.contains(&"x".repeat(120)));
            assert!(!comment.body.contains(&"y".repeat(121)));
            assert!(!comment.body.contains("markup"));
        }
    }

    #[test]
    fn withheld_paths_use_the_last_available_byte_before_the_omission_notice() {
        let mut notice = String::new();
        append_withheld_paths(&mut notice, vec!["a".into()]);
        let omitted = "\n[additional credential-like paths omitted]\n";
        let remaining = WITHHELD_PATH_NOTICE_MAX_BYTES
            .saturating_sub(notice.len())
            .saturating_sub(omitted.len());
        let path = format!("a{}", "b".repeat(remaining));
        let mut body = String::new();
        append_withheld_paths(&mut body, vec![path.clone(), "z".into()]);
        assert_eq!(body.len(), WITHHELD_PATH_NOTICE_MAX_BYTES);
        assert!(body.ends_with(&format!("    {path}\n{omitted}")));
    }

    fn request_for_head(out: &ReviewOutput, head: &str) -> CreateReviewRequest {
        let patch = format!(
            "diff --git a/src/x.rs b/src/x.rs\n@@ -0,0 +1,1500 @@\n{}",
            "+line\n".repeat(1500)
        );
        output_to_review_request(out, &Posting::new("forgejo", "org/repo", 1, head, &patch))
    }

    #[test]
    fn default_cap_counts_unique_inline_blockers_and_escapes_overflow() {
        let mut items = vec![finding(ReviewSeverity::Error, 1, None)];
        items.extend((1..=6).map(|line| finding(ReviewSeverity::Error, line, None)));
        let mut last = finding(ReviewSeverity::Error, 7, None);
        let prefix = "directory/".repeat(15);
        last.path = format!("{prefix}a  |b");
        last.message = "check|this\n</details>".into();
        items.push(last);
        let patch = format!("diff --git a/src/x.rs b/src/x.rs\n@@ -0,0 +1,6 @@\n{}diff --git a/{prefix}a  |b b/{prefix}a  |b\n@@ -6,0 +7 @@\n+last\n","+line\n".repeat(6));
        let req = output_to_review_request(
            &output("", items),
            &Posting::new("forgejo", "org/repo", 1, "head", &patch),
        );
        assert_eq!(req.comments.len(), 6);
        assert!(req.body.contains("Blocking findings: 7."));
        assert!(req.body.contains(&format!(
            r"error | {prefix}a  \|b:7 | check\|this &lt;/details&gt;"
        )));
        assert_eq!(req.body.matches("</details>").count(), 2);
    }

    #[test]
    fn overflow_preserves_literal_markdown_and_deletion_locations() {
        let mut removed = finding(ReviewSeverity::Error, 7, None);
        removed.side = FindingSide::Old;
        removed.path = "pkg/__init__/[report](notes.md)".into();
        removed.title = "![chart](image.png) *bold* `name` ~old~".into();
        let mut posting = Posting::new("forgejo", "org/repo", 1, "head", "");
        posting.max_inline_comments = 0;
        let request = output_to_review_request(&output("", vec![removed]), &posting);
        assert_eq!(request.comments.len(), 0);
        assert!(request.body.contains(
            r"error | pkg/\_\_init\_\_/\[report\](notes.md):7 (old) | !\[chart\](image.png) \*bold\* \`name\` \~old\~"
        ));
    }

    #[test]
    fn overflow_omits_header_when_only_the_opening_tag_fits() {
        let item = finding(ReviewSeverity::Error, 1, None);
        let mut mapped = MappedFindings::default();
        append_overflow(&mut mapped, &[&item], &Annotations::default());
        let reserved = "\n\n<details>\n\n[review body truncated]\n".len();
        let preamble = "a".repeat(REVIEW_BODY_MAX_BYTES.saturating_sub(reserved));
        let (body, counts) = render_body(&output("", vec![]), &preamble, mapped, "", "", "");
        assert!(!body.contains("<details>"));
        assert_eq!(counts.errors, 0);
    }

    #[test]
    fn truncated_overflow_keeps_details_closed() {
        let items = (1..=1500)
            .map(|line| finding(ReviewSeverity::Error, line, None))
            .collect();
        let req = request_for_head(&output("", items), "head");
        assert!(req.body.len() <= REVIEW_BODY_MAX_BYTES);
        assert!(req
            .body
            .ends_with("do the thing\n\n</details>\n\n[review body truncated]\n"));
    }

    #[test]
    fn deletion_anchor_uses_preimage_including_context() {
        let patch = "diff --git a/src/x.rs b/src/x.rs\n@@ -1,2 +1,2 @@\n-old\n+new\n context\n";
        let mut removed = finding(ReviewSeverity::Error, 1, Some(2));
        removed.side = FindingSide::Old;
        assert_eq!(anchor_text(patch, None, &removed), "old\ncontext");
    }

    #[test]
    fn moved_anchor_uses_context_and_limits_the_range_to_three_lines() {
        let patch = "diff --git a/src/x.rs b/src/x.rs\n@@ -1,4 +1,4 @@\n-old\n+ first\n second\n third\n fourth\n";
        let code = anchor_text(patch, None, &finding(ReviewSeverity::Error, 1, Some(4)));
        assert_eq!(code, "first\nsecond\nthird");
        let moved = patch.replace("+1,4", "+21,4");
        assert_eq!(
            anchor_text(&moved, None, &finding(ReviewSeverity::Error, 21, Some(24))),
            code
        );
    }

    #[test]
    #[expect(
        clippy::expect_used,
        reason = "fixture setup errors must fail the test"
    )]
    fn missing_context_uses_checkout() {
        let root = tempfile::tempdir().expect("temporary checkout");
        fs::create_dir_all(root.path().join("src")).expect("source directory");
        fs::write(
            root.path().join("src/x.rs"),
            "before\n  start\nend  \nafter",
        )
        .expect("write source");
        let patch = "diff --git a/src/x.rs b/src/x.rs\n@@ -1,0 +2 @@\n+  start\n";
        assert_eq!(
            anchor_text(
                patch,
                Some(root.path()),
                &finding(ReviewSeverity::Error, 2, Some(3))
            ),
            "start\nend"
        );
    }

    #[test]
    #[expect(
        clippy::expect_used,
        reason = "missing expected findings must fail the test"
    )]
    fn posted_matches_unique_inline_comments_even_without_hints() {
        let mut blocker = finding(ReviewSeverity::Error, 2, Some(3));
        blocker.message = "\u{2600}".repeat(300);
        let out = output(
            "",
            vec![
                blocker.clone(),
                blocker,
                finding(ReviewSeverity::Warning, 1, None),
                finding(ReviewSeverity::Error, 0, None),
            ],
        );
        let posting = Posting {
            agent_prompts: true,
            review: None,
            comparison: None,
            diff: "diff --git a/src/x.rs b/src/x.rs\n@@ -1,0 +2,2 @@\n+x\n+y\n",
            head_sha: "abc",
            hint: false,
            max_inline_comments: ReviewSettings::DEFAULT_MAX_INLINE_COMMENTS,
            owner_repo: "o/r",
            pr: 7,
            provider: "github",
            workspace: None,
        };
        let (req, _, findings) = map_review_with_evidence(
            &out,
            &posting,
            (false, CheckResult::Pass),
            &Annotations::default(),
            &ThreadStatus::default(),
            Vec::new(),
            ("", ApprovalInputs::default(), &ApprovalPolicy::default()),
        );
        let posted = findings.posted;
        assert_eq!(posted.len(), 1);
        let entry = posted.first().expect("posted finding");
        assert_eq!(req.comments.len(), 1);
        let comment = req.comments.first().expect("inline comment");
        assert_eq!(entry.message_excerpt, "\u{2600}".repeat(280));
        assert_eq!(
            entry.id,
            finding_id("github", "o/r", 7, "abc", &entry.fp_anchor, &entry.fp_text)
        );
        assert!(comment.body.contains(&entry.id));
        assert!(!comment.body.contains("<sub>"));
        assert_eq!(
            parse_marker(&comment.body).expect("marker").content,
            finding_to_comment(out.findings.first().expect("blocker")).body
        );
    }

    #[test]
    #[expect(clippy::expect_used, reason = "round-trip repost provenance")]
    fn repeated_findings_keep_incremental_comparison_before_predecessor() {
        let item = finding(ReviewSeverity::Error, 1, None);
        let out = output("", vec![item.clone()]);
        let labels = Annotations {
            predecessors: vec![(item, 7, false)],
            ..Annotations::default()
        };
        let mut posting = Posting::new(
            "forgejo",
            "org/repo",
            1,
            "head",
            "diff --git a/src/x.rs b/src/x.rs\n@@ -0,0 +1 @@\n+line\n",
        );
        posting.comparison = Some("0123456789012345678901234567890123456789");
        let (request, _, _) = map_review_with_evidence(
            &out,
            &posting,
            (false, CheckResult::Pass),
            &labels,
            &ThreadStatus::default(),
            Vec::new(),
            ("", ApprovalInputs::default(), &ApprovalPolicy::default()),
        );
        let marker =
            parse_marker(&request.comments.first().expect("comment").body).expect("marker");
        assert_eq!(marker.predecessor, Some(7));
        assert_eq!(marker.comparison, posting.comparison);
    }

    fn output(summary: &str, findings: Vec<ReviewFinding>) -> ReviewOutput {
        ReviewOutput {
            summary: summary.into(),
            walkthrough: String::new(),
            mermaid: String::new(),
            review_effort: None,
            review_effort_reason: None,
            findings,
        }
    }

    fn finding(severity: ReviewSeverity, line_start: u32, line_end: Option<u32>) -> ReviewFinding {
        ReviewFinding {
            agent: None,
            original_message: None,
            evidence: Vec::new(),
            suggestion: None,
            path: "src/x.rs".into(),
            line_start,
            side: FindingSide::New,
            line_end,
            severity,
            message: "do the thing".into(),
            title: String::new(),
            category: ar_prompts::FindingCategory::Correctness,
        }
    }

    fn titled(mut finding: ReviewFinding, title: &str) -> ReviewFinding {
        finding.title = title.into();
        finding
    }

    #[test]
    #[expect(
        clippy::non_ascii_literal,
        reason = "the fixture and expected text hold the exact non-ASCII characters (em dash, ellipsis, emoji, multi-byte letters) the code under test renders or must cut on a character boundary; escapes would edit what the test checks"
    )]
    fn titled_single_line_finding_renders_bold_title_after_severity() {
        let req = request_for_head(
            &output(
                "",
                vec![titled(
                    finding(ReviewSeverity::Warning, 4, None),
                    "Unchecked index",
                )],
            ),
            "x",
        );
        assert!(req
            .body
            .contains("🟡 **Warning:** (non-blocking) **Unchecked index** — do the thing"));
    }

    #[test]
    #[expect(
        clippy::non_ascii_literal,
        reason = "the fixture and expected text hold the exact non-ASCII characters (em dash, ellipsis, emoji, multi-byte letters) the code under test renders or must cut on a character boundary; escapes would edit what the test checks"
    )]
    fn titled_multi_line_finding_renders_title_before_line_range() {
        let req = request_for_head(
            &output(
                "",
                vec![titled(
                    finding(ReviewSeverity::Warning, 5, Some(9)),
                    "Unchecked index",
                )],
            ),
            "x",
        );
        assert!(req.body.contains(
            "🟡 **Warning:** (non-blocking) **Unchecked index** — **Lines 5–9:** do the thing"
        ));
    }

    #[test]
    fn whitespace_only_title_renders_exactly_as_untitled() {
        for (start, end) in [(4, None), (5, Some(9))] {
            let untitled = request_for_head(
                &output("", vec![finding(ReviewSeverity::Note, start, end)]),
                "x",
            );
            let blank = request_for_head(
                &output(
                    "",
                    vec![titled(finding(ReviewSeverity::Note, start, end), " \t\n ")],
                ),
                "x",
            );
            assert_eq!(blank.body, untitled.body);
        }
    }

    #[test]
    #[expect(
        clippy::expect_used,
        reason = "a failed setup, fixture or tool call should fail this test at that line with the labelled message"
    )]
    #[expect(
        clippy::non_ascii_literal,
        reason = "the fixture and expected text hold the exact non-ASCII characters (em dash, ellipsis, emoji, multi-byte letters) the code under test renders or must cut on a character boundary; escapes would edit what the test checks"
    )]
    fn multi_line_and_overlong_title_renders_on_one_line_within_cap() {
        let raw = format!("Unchecked\n\n index\r\t{}", "y".repeat(500));
        let req = request_for_head(
            &output(
                "",
                vec![titled(finding(ReviewSeverity::Warning, 4, None), &raw)],
            ),
            "x",
        );
        let body = req
            .body
            .lines()
            .find(|line| line.contains("Warning:"))
            .expect("suggestion line");
        assert!(!body.contains('\r') && !body.contains('\t'));
        let title = body
            .split_once("🟡 **Warning:** (non-blocking) **")
            .map(|(_, text)| text)
            .and_then(|rest| rest.split_once("** — "))
            .map(|(title, _)| title)
            .expect("title segment");
        assert_eq!(title, "Unchecked index…");
        assert!(body.ends_with("do the thing"));
    }

    #[test]
    #[expect(
        clippy::indexing_slicing,
        reason = "indexes results whose length this test sets up or asserts; an out-of-range index fails the test, as it should"
    )]
    #[expect(
        clippy::min_ident_chars,
        reason = "short bindings are read by this test's assertions; renaming them would edit those assertions"
    )]
    fn category_does_not_affect_review_event() {
        use ar_prompts::FindingCategory;
        for severity in [
            ReviewSeverity::Note,
            ReviewSeverity::Warning,
            ReviewSeverity::Error,
        ] {
            let events: Vec<ReviewEvent> = FindingCategory::ALL
                .iter()
                .map(|category| {
                    let mut finding = finding(severity, 1, None);
                    finding.category = *category;
                    request_for_head(&output("", vec![finding]), "x").event
                })
                .collect();
            assert!(
                events.iter().all(|e| *e == events[0]),
                "{severity:?} gave differing events {events:?}"
            );
        }
    }

    #[test]
    #[expect(
        clippy::assert_is_empty,
        reason = "the emptiness assertion stays as written; this lint-only change leaves assertions unedited"
    )]
    fn clean_output_defaults_to_comment() {
        let req = request_for_head(&output("lgtm", vec![]), "deadbeef");
        assert_eq!(req.event, ReviewEvent::Comment);
        assert!(req.comments.is_empty());
        assert_eq!(
            req.body,
            "**Comment** \u{2014} Blocking findings: 0. Non-blocking findings: 0.\n\nMerge recommendation: Needs human review \u{2014} author or bot identity unavailable"
        );
        assert_eq!(req.commit_id, "deadbeef");
    }

    #[test]
    fn any_error_severity_promotes_to_request_changes() {
        let req = request_for_head(
            &output(
                "issues",
                vec![
                    finding(ReviewSeverity::Note, 1, None),
                    finding(ReviewSeverity::Error, 2, None),
                ],
            ),
            "x",
        );
        assert_eq!(req.event, ReviewEvent::RequestChanges);
        assert!(req
            .body
            .contains("Merge recommendation: Changes requested \u{2014} blocking findings"));
    }

    #[test]
    fn advisory_only_output_is_approved_without_inline_threads() {
        for severity in [ReviewSeverity::Warning, ReviewSeverity::Note] {
            let req = request_for_head(&output("minor", vec![finding(severity, 7, None)]), "x");
            assert_eq!(req.event, ReviewEvent::Comment);
            assert_eq!(req.comments.len(), 0);
            assert!(req.body.contains("Non-blocking suggestions"));
            assert!(req.body.contains("src/x.rs:7"));
            assert!(req.body.contains("do the thing"));
        }
    }

    #[test]
    #[expect(
        clippy::indexing_slicing,
        reason = "indexes results whose length this test sets up or asserts; an out-of-range index fails the test, as it should"
    )]
    fn line_start_becomes_new_position() {
        let req = request_for_head(
            &output("", vec![finding(ReviewSeverity::Error, 17, None)]),
            "x",
        );
        assert_eq!(req.comments[0].new_position, Some(17));
        assert!(req.comments[0].old_position.is_none());
    }

    #[test]
    #[expect(
        clippy::indexing_slicing,
        reason = "indexes results whose length this test sets up or asserts; an out-of-range index fails the test, as it should"
    )]
    #[expect(clippy::single_char_pattern, reason = "the assertion stays as written")]
    fn multi_line_range_is_annotated_in_body() {
        let req = request_for_head(
            &output("", vec![finding(ReviewSeverity::Error, 5, Some(9))]),
            "x",
        );
        let body = &req.comments[0].body;
        assert!(body.contains("Lines 5"));
        assert!(body.contains("9"));
    }

    #[test]
    #[expect(
        clippy::indexing_slicing,
        reason = "indexes results whose length this test sets up or asserts; an out-of-range index fails the test, as it should"
    )]
    fn single_line_range_does_not_include_range_label() {
        let req = request_for_head(
            &output("", vec![finding(ReviewSeverity::Error, 3, Some(3))]),
            "x",
        );
        let body = &req.comments[0].body;
        assert!(!body.contains("Lines"));
    }

    #[test]
    #[expect(
        clippy::indexing_slicing,
        reason = "indexes results whose length this test sets up or asserts; an out-of-range index fails the test, as it should"
    )]
    fn finding_body_includes_severity_label() {
        let req = request_for_head(
            &output("", vec![finding(ReviewSeverity::Error, 1, None)]),
            "x",
        );
        assert!(req.comments[0].body.to_lowercase().contains("error"));
    }

    #[test]
    fn walkthrough_appears_under_a_walkthrough_heading_in_review_body() {
        let out = ReviewOutput {
            summary: "TL;DR".into(),
            walkthrough: "- File `a.rs`: refactored\n- File `b.rs`: new tests".into(),
            mermaid: String::new(),
            review_effort: None,
            review_effort_reason: None,
            findings: vec![],
        };
        let req = request_for_head(&out, "x");
        assert!(req.body.starts_with("**Comment**"));
        assert!(!req.body.contains("TL;DR"));
        assert!(req.body.contains("## Walkthrough"));
        assert!(req.body.contains("a.rs"));
    }

    #[test]
    fn metadata_only_blocker_and_summary_agree() {
        let out = output("Looks good", vec![]);
        let req = map_review(&out, &Posting::new("forgejo", "org/repo", 1, "x", ""), true);
        assert_eq!(req.event, ReviewEvent::RequestChanges);
        assert!(req.body.starts_with("**Changes requested**"));
        assert!(req.body.contains("metadata check also requires changes"));
        assert!(!req.body.contains("Looks good"));
    }

    #[test]
    fn mermaid_diagram_is_rendered_in_a_fenced_block() {
        let out = ReviewOutput {
            summary: "summary".into(),
            walkthrough: String::new(),
            mermaid: "graph TD\nA-->B".into(),
            review_effort: None,
            review_effort_reason: None,
            findings: vec![],
        };
        let req = request_for_head(&out, "x");
        assert!(req.body.contains("```mermaid"));
        assert!(req.body.contains("graph TD"));
        assert!(req.body.contains("A-->B"));
        assert!(req.body.trim_end().ends_with("```"));
    }

    #[test]
    fn walkthrough_is_separated_from_the_posted_verdict() {
        let out = ReviewOutput {
            summary: String::new(),
            walkthrough: "all the details".into(),
            mermaid: String::new(),
            review_effort: None,
            review_effort_reason: None,
            findings: vec![],
        };
        let req = request_for_head(&out, "x");
        assert!(req.body.starts_with("**Comment**"));
        assert!(req
            .body
            .contains("unavailable\n\n## Walkthrough\n\nall the details"));
    }

    #[test]
    fn oversized_body_is_truncated_with_marker() {
        // The schema doesn't bound walkthrough/mermaid length. A large
        // walkthrough can make the forge reject the create_review POST.
        let out = ReviewOutput {
            summary: String::new(),
            walkthrough: "x".repeat(50_000),
            mermaid: String::new(),
            review_effort: None,
            review_effort_reason: None,
            findings: vec![],
        };
        let req = request_for_head(&out, "x");
        assert!(req.body.contains("[review body truncated]"));
        // Bounded by cap + framing.
        assert!(req.body.len() <= REVIEW_BODY_MAX_BYTES + 64);
    }

    #[test]
    #[expect(
        clippy::indexing_slicing,
        reason = "indexes results whose length this test sets up or asserts; an out-of-range index fails the test, as it should"
    )]
    fn oversized_finding_message_is_truncated() {
        let huge = "x".repeat(20_000);
        let finding = ReviewFinding {
            agent: None,
            original_message: None,
            evidence: Vec::new(),
            suggestion: None,
            path: "src/x.rs".into(),
            line_start: 1,
            side: FindingSide::New,
            line_end: None,
            severity: ReviewSeverity::Error,
            message: huge,
            title: String::new(),
            category: ar_prompts::FindingCategory::Correctness,
        };
        let req = request_for_head(&output("ok", vec![finding]), "x");
        let comment_body = parse_marker(&req.comments[0].body).map_or("", |marker| marker.content);
        assert!(comment_body.ends_with(&format!("{}\u{2026}", "x".repeat(599))));
    }

    #[test]
    fn body_under_cap_passes_through_unchanged() {
        let out = ReviewOutput {
            summary: "short summary".into(),
            walkthrough: "brief walkthrough".into(),
            mermaid: String::new(),
            review_effort: None,
            review_effort_reason: None,
            findings: vec![],
        };
        let req = request_for_head(&out, "x");
        assert!(!req.body.contains("[review body truncated]"));
        assert!(req.body.contains("brief walkthrough"));
    }
}
