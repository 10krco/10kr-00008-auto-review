//! Match new candidates against the bot's earlier inline findings.

use crate::mapping::{finding_fingerprints, parse_marker, Marker};
use crate::pipeline::ReviewArgs;
use ar_index::findings::{FindingPr, StoredFinding};
use ar_index::FindingStore;
use ar_prompts::{ReviewFinding, ReviewSeverity};
use core::cmp::Reverse;
use core::time::Duration;
use std::collections::{HashMap, HashSet};
use tokio::time::timeout;

/// How to handle a repeat of a previous report.
#[derive(Clone, Copy)]
enum State {
    /// Already fixed once.
    Addressed,
    /// Explicitly dismissed.
    Dismissed,
    /// Still outstanding.
    Open,
}

/// A prior occurrence while reconciling successive review submissions.
struct Occurrence<'body> {
    /// Fingerprints and original comment.
    marker: Marker<'body>,
    /// Position and outcome.
    report: Report,
    /// Siblings in one review cannot supersede each other.
    review: Option<u64>,
}

/// One prior occurrence with its optional current host position.
#[derive(Clone, Copy)]
struct Report {
    /// Host comment identity.
    id: u64,
    /// One-based start line, when known.
    line: Option<u64>,
    /// Current disposition of the occurrence.
    state: State,
}

/// Per-PR snapshot taken before prompting.
#[derive(Default)]
#[expect(clippy::pub_with_shorthand, reason = "internal review pipeline")]
pub(super) struct History {
    /// Distinct reports at each code location, newest first.
    anchors: HashMap<String, Vec<Report>>,
    /// Occurrences with both fingerprints in common, newest first.
    pairs: HashMap<(String, String), Vec<Report>>,
    /// Distinct reports for each normalized title, newest first.
    texts: HashMap<String, Vec<Report>>,
    /// Headline hints for the fenced prior discussion.
    titles: String,
}

/// Keep display annotations separate from original finding identities.
#[derive(Default)]
#[expect(clippy::pub_with_shorthand, reason = "internal review pipeline")]
pub(super) struct Annotations {
    /// Candidates already reported and still open.
    pub deduplicated: Vec<ReviewSeverity>,
    /// Host comment replaced by each repost, including dismissed reports.
    pub predecessors: Vec<(ReviewFinding, u64)>,
    /// Candidates matching addressed findings.
    pub reappeared: Vec<ReviewFinding>,
    /// Candidates the verifier could not confirm.
    pub uncertain: Vec<ReviewFinding>,
}

impl History {
    /// Prepend hints before the discussion is truncated and fenced.
    pub(super) fn add_titles(&self, discussion: &mut String) {
        discussion.insert_str(0, &self.titles);
    }

    /// Reserve exact anchors before title-only matches, regardless of model order.
    /// Each report can account for at most one current occurrence.
    pub(super) fn reconcile(
        &self,
        args: &ReviewArgs<'_>,
        diff: &str,
        findings: &mut Vec<ReviewFinding>,
        labels: &mut Annotations,
        fallback: impl Fn(&ReviewFinding) -> bool,
    ) {
        if self.anchors.is_empty() {
            findings.retain(fallback);
            return;
        }
        let mut used = HashSet::new();
        let mut candidates: Vec<_> = findings
            .iter()
            .map(|finding| {
                let pair = finding_fingerprints(diff, args.workspace_path, finding);
                let line = u64::from(finding.line_start);
                let matched = claim(self.pairs.get(&pair), Some(line), &mut used);
                (pair, line, matched)
            })
            .collect();
        // A reworded finding at the known position takes precedence over
        // a new copy of the original code and title on another line.
        for candidate in &mut candidates {
            let pair = &candidate.0;
            if candidate.2.is_none() {
                candidate.2 = claim(self.anchors.get(&pair.0), Some(candidate.1), &mut used);
            }
        }
        for candidate in &mut candidates {
            if candidate.2.is_none() {
                candidate.2 = claim(self.pairs.get(&candidate.0), None, &mut used);
            }
        }
        for (index, by_anchor, same_line) in [
            (&self.anchors, true, false),
            (&self.texts, false, true),
            (&self.texts, false, false),
        ] {
            for candidate in &mut candidates {
                let pair = &candidate.0;
                let key = if by_anchor { &pair.0 } else { &pair.1 };
                if candidate.2.is_none() {
                    candidate.2 =
                        claim(index.get(key), same_line.then_some(candidate.1), &mut used);
                }
            }
        }
        let mut matches = candidates.into_iter();
        findings.retain(|finding| {
            let Some((_, _, Some(state))) = matches.next() else {
                return fallback(finding);
            };
            labels.keep(finding, state)
        });
    }
}

impl Annotations {
    /// Apply a single matched report without changing its fingerprint.
    fn keep(&mut self, finding: &ReviewFinding, report: Report) -> bool {
        if !matches!(report.state, State::Open) {
            self.predecessors.push((finding.clone(), report.id));
        }
        match report.state {
            State::Open => {
                self.deduplicated.push(finding.severity);
                false
            }
            State::Addressed => {
                self.reappeared.push(finding.clone());
                true
            }
            State::Dismissed => true,
        }
    }
}

/// Take the newest unassigned report for this fingerprint.
fn claim(
    reports: Option<&Vec<Report>>,
    line: Option<u64>,
    used: &mut HashSet<u64>,
) -> Option<Report> {
    reports?
        .iter()
        .find(|report| (line.is_none() || line == report.line) && used.insert(report.id))
        .copied()
}

/// Absent records fall back to visible marker state.
async fn outcomes(args: &ReviewArgs<'_>, store: &dyn FindingStore) -> Vec<StoredFinding> {
    let pr = FindingPr {
        provider: args.provider.to_owned(),
        owner: args.owner.to_owned(),
        repo: args.repo.to_owned(),
        pr_number: args.pr_number,
    };
    if let Ok(Ok(rows)) = timeout(Duration::from_secs(5), store.findings_for_pr(&pr)).await {
        return rows;
    }
    tracing::warn!("could not load stored finding outcomes");
    Vec::new()
}

/// Read only bot-authored markers. Missing history cannot suppress new findings.
#[expect(clippy::pub_with_shorthand, reason = "internal review pipeline")]
pub(super) async fn load(
    args: &ReviewArgs<'_>,
    bot: &str,
    store: Option<&dyn FindingStore>,
) -> History {
    let mut history = History::default();
    if bot.trim().is_empty() {
        return history;
    }
    let read = args
        .host
        .list_inline_review_comments(args.owner, args.repo, args.pr_number);
    let Ok(Ok(mut comments)) = timeout(Duration::from_secs(5), read).await else {
        tracing::warn!("could not load prior inline findings");
        return history;
    };
    let mut rows = HashMap::new();
    if let Some(source) = store.filter(|_| !comments.is_empty()) {
        for row in outcomes(args, source).await {
            rows.entry(row.finding.finding_id)
                .or_insert_with(HashMap::new)
                .insert(row.review_id, (row.comment_id, row.outcome));
        }
    }
    // Host comment IDs increase in posting order, independent of pagination.
    comments.sort_unstable_by_key(|comment| Reverse(comment.id));
    let mut unique = HashMap::new();
    let mut reports = Vec::new();
    for comment in &comments {
        if !comment.author.eq_ignore_ascii_case(bot.trim()) {
            continue;
        }
        let Some(marker) = parse_marker(comment.body.trim_end()) else {
            continue;
        };
        unique
            .entry(marker.id)
            .and_modify(|single| *single = false)
            .or_insert(true);
        reports.push((comment, marker));
    }
    let retired: HashSet<_> = reports
        .iter()
        .filter_map(|entry| entry.1.predecessor.filter(|id| *id < entry.0.id))
        .collect();
    let mut positions = HashMap::new();
    for (comment, marker) in reports.into_iter().rev() {
        if retired.contains(&comment.id) {
            continue;
        }
        // Repeated runs on the same head can reuse the same finding id.
        // Without a host review id, only an unambiguous row can decide state.
        let outcome = rows
            .get(marker.id)
            .and_then(|runs| match comment.review_id {
                Some(id) => runs.get(&id),
                None => runs.values().find(|row| match row.0 {
                    Some(id) => id == comment.id,
                    None => runs.len() == 1 && unique.get(marker.id) == Some(&true),
                }),
            })
            .map(|row| row.1.as_str());
        // A host resolution closes the conversation, not the finding.
        // Without a stored outcome only an addressed edit retires a marker.
        let state = match outcome {
            Some("addressed") => State::Addressed,
            Some("dismissed_incorrect" | "dismissed_wont_fix") => State::Dismissed,
            None if marker.content.starts_with("\u{2705} **Addressed in ") => State::Addressed,
            _ => State::Open,
        };
        let report = Report {
            id: comment.id,
            line: comment.line,
            state,
        };
        let position = (marker.anchor, comment.line, comment.line_end);
        let siblings = positions.entry(position).or_insert_with(Vec::new);
        record_occurrence(
            siblings,
            Occurrence {
                marker,
                report,
                review: comment.review_id,
            },
        );
    }
    let mut current: Vec<_> = positions.into_values().flatten().collect();
    current.sort_unstable_by_key(|occurrence| Reverse(occurrence.report.id));
    for occurrence in current {
        index_report(&mut history, occurrence);
    }
    history
}

/// Populate both fingerprint indexes and the prompt from current reports.
fn index_report(history: &mut History, occurrence: Occurrence<'_>) {
    let marker = occurrence.marker;
    let report = occurrence.report;
    let pair = (marker.anchor.to_owned(), marker.text.to_owned());
    history.pairs.entry(pair).or_default().push(report);
    if matches!(report.state, State::Open) {
        if let Some((_, headline)) = marker.content.split_once("(blocking) **") {
            if let Some((title, _)) = headline.split_once("** \u{2014}") {
                history
                    .titles
                    .push_str("already reported \u{2014} do not repeat: ");
                history.titles.push_str(title);
                history.titles.push('\n');
            }
        }
    }
    history
        .anchors
        .entry(marker.anchor.to_owned())
        .or_default()
        .push(report);
    history
        .texts
        .entry(marker.text.to_owned())
        .or_default()
        .push(report);
}

/// Replace only the occurrence reposted by a later review. Prefer an
/// unchanged title, then a previously retired finding at this location.
fn record_occurrence<'body>(siblings: &mut Vec<Occurrence<'body>>, next: Occurrence<'body>) {
    // A linked repost has already retired its exact predecessor.
    if next.marker.predecessor.is_some() {
        siblings.push(next);
        return;
    }
    let previous = siblings
        .iter()
        .enumerate()
        .filter(|entry| next.review.is_none() || entry.1.review != next.review)
        .filter(|entry| {
            entry.1.marker.text == next.marker.text || !matches!(entry.1.report.state, State::Open)
        })
        .max_by_key(|entry| (entry.1.marker.text == next.marker.text, entry.1.report.id))
        .map(|entry| entry.0);
    if let Some(index) = previous {
        siblings.swap_remove(index);
    }
    siblings.push(next);
}
