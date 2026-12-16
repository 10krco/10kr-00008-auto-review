//! Match new candidates against the bot's earlier inline findings.

#[path = "later.rs"]
pub mod later;
use crate::mapping::{
    blocker_text, finding_fingerprints, finding_to_comment, parse_marker, Marker, EVIDENCE_MARKER,
    REPLACEMENT_MARKER, UNCERTAINTY_FOOTER,
};
use crate::pipeline::ReviewArgs;
use crate::scope::posted_range;
use alloc::collections::VecDeque;
use ar_forge::DiffSide;
use ar_index::findings::{FindingPr, StoredFinding};
use ar_index::FindingStore;
use ar_prompts::{FindingSide, ReviewFinding, ReviewSeverity};
use core::cmp::{Ordering, Reverse};
use core::iter::successors;
use core::mem::take;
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
    /// Original body and durable identity when available.
    comment: &'body ar_forge::InlineReviewComment,
    /// The host supplies a current line independently of the stored marker.
    has_host_line: bool,
    /// Fingerprints and original comment.
    marker: Marker<'body>,
    /// Position and outcome.
    report: Report,
    /// Siblings in one review cannot supersede each other.
    review: Option<u64>,
    /// The matching store record, if known.
    stored: Option<&'body StoredFinding>,
}

/// One prior occurrence with its optional current host position.
#[derive(Clone, Copy)]
struct Report {
    /// Last line of this occurrence.
    end: Option<u64>,
    /// Host comment identity.
    id: u64,
    /// One-based start line, when known.
    line: Option<u64>,
    /// Coordinate side supplied by the host, absent for projected ranges.
    side: Option<DiffSide>,
    /// Current disposition of the occurrence.
    state: State,
}

/// Per-PR snapshot taken before prompting.
#[derive(Default)]
#[expect(clippy::pub_with_shorthand, reason = "internal review pipeline")]
pub(super) struct History {
    /// Distinct reports at each code location, newest first.
    anchors: HashMap<String, Vec<Report>>,
    /// Earlier finding IDs that new siblings must not reuse.
    ids: HashSet<String>,
    /// Prior messages used only to resolve otherwise equal matches.
    messages: HashMap<u64, String>,
    /// Current open bot postings eligible for later-commit assessment.
    open: Vec<later::Open>,
    /// Occurrences with both fingerprints in common, newest first.
    pairs: HashMap<(String, String), Vec<Report>>,
    /// Distinct reports for each normalized title, newest first.
    texts: HashMap<String, Vec<Report>>,
    /// Headline hints for the fenced prior discussion.
    titles: String,

    /// The bot could not read inline history before this submission.
    unavailable: bool,
}

/// Keep display annotations separate from original finding identities.
#[derive(Default)]
#[expect(clippy::pub_with_shorthand, reason = "internal review pipeline")]
pub(super) struct Annotations {
    /// Open reports corroborated by the current review.
    pub confirmed: HashSet<u64>,
    /// Candidates already reported and still open.
    pub deduplicated: Vec<ReviewSeverity>,
    /// Reports issued while inline history could not be read.
    pub history_unavailable: bool,
    /// First retained occurrence, predecessor comment ID and addressed status.
    pub predecessors: Vec<(ReviewFinding, u64, bool)>,
    /// Earlier finding IDs reserved during stamping.
    pub reserved_ids: HashSet<String>,
    /// Candidates the verifier could not confirm.
    pub uncertain: Vec<ReviewFinding>,
}

impl History {
    /// Prepend hints before the discussion is truncated and fenced.
    pub(super) fn add_titles(&self, discussion: &mut String) {
        discussion.insert_str(0, &self.titles);
    }

    /// Prefer the original position to a copy of the code elsewhere.
    fn choices(
        &self,
        projected: (u64, u64),
        original: Option<(u64, u64)>,
        pair: &(String, String),
        message: &str,
    ) -> Vec<Choice> {
        let exact = self.pairs.get(pair);
        let anchor = self.anchors.get(&pair.0);
        let title = self.texts.get(&pair.1);
        let mut choices = Vec::new();
        let mut seen = HashSet::new();
        for (tier, (reports, positioned)) in [
            (exact, true),
            (anchor, true),
            (exact, false),
            (anchor, false),
            (title, true),
            (title, false),
        ]
        .into_iter()
        .enumerate()
        {
            for report in reports.into_iter().flatten() {
                let coordinates = match report.side {
                    Some(DiffSide::Old) => original,
                    _ => Some(projected),
                };
                let on_line = coordinates.is_some_and(|(line, _)| report.line == Some(line));
                if (!positioned || on_line) && seen.insert(report.id) {
                    choices.push(Choice {
                        same_range: on_line
                            && coordinates
                                .is_some_and(|(_, end)| report.end.or(report.line) == Some(end)),
                        same_message: self
                            .messages
                            .get(&report.id)
                            .is_some_and(|prior| prior == message),
                        report: *report,
                        tier,
                    });
                }
            }
        }
        choices
    }

    /// Reserve exact anchors before title-only matches, regardless of model order.
    /// Each report can account for at most one current occurrence.
    pub(super) fn reconcile(
        &self,
        args: &ReviewArgs<'_>,
        diff: &str,
        findings: &mut Vec<ReviewFinding>,
        labels: &mut Annotations,
        mut fallback: impl FnMut(&ReviewFinding) -> bool,
    ) {
        labels.history_unavailable = self.unavailable;
        if self.anchors.is_empty() {
            findings.retain(fallback);
            return;
        }
        // The mapper can combine suggestions by prose after we know
        // which occurrences are still new.
        for finding in take(findings) {
            if !findings
                .iter()
                .any(|prior| same_occurrence(prior, &finding))
            {
                findings.push(finding);
            }
        }
        labels.reserved_ids.clone_from(&self.ids);
        // Canonical order breaks otherwise equivalent ties independently
        // of the order in which the model returned candidates.
        let mut candidates: Vec<_> = findings
            .iter()
            .enumerate()
            .map(|(index, finding)| {
                (
                    {
                        let (line, end) = posted_range(diff, finding);
                        (u64::from(line), u64::from(end.unwrap_or(line)))
                    },
                    (finding.side == FindingSide::Old).then_some((
                        u64::from(finding.line_start),
                        u64::from(finding.line_end.unwrap_or(finding.line_start)),
                    )),
                    finding_fingerprints(diff, args.workspace_path, finding),
                    finding_to_comment(finding).body,
                    index,
                )
            })
            .collect();
        candidates.sort_unstable();
        let mut matching = Matching::default();
        for (line, original, pair, body, index) in candidates {
            matching.claim(
                index,
                self.choices(line, original, &pair, message_text(&body)),
            );
        }
        let mut matches = (0..findings.len())
            .map(|index| matching.selected.get(&index).map(|choice| choice.report));
        findings.retain(|finding| {
            let Some(Some(state)) = matches.next() else {
                return fallback(finding);
            };
            labels.keep(finding, state)
        });
    }
}

impl Annotations {
    /// Apply a single matched report without changing its fingerprint.
    fn keep(&mut self, finding: &ReviewFinding, report: Report) -> bool {
        if matches!(report.state, State::Open) {
            self.confirmed.insert(report.id);
            self.deduplicated.push(finding.severity);
            return false;
        }
        self.predecessors.push((
            finding.clone(),
            report.id,
            matches!(report.state, State::Addressed),
        ));
        true
    }

    /// Look up the annotation for the surviving candidate.
    pub(super) fn predecessor(&self, finding: &ReviewFinding) -> Option<(u64, bool)> {
        self.predecessors
            .iter()
            .find(|entry| &entry.0 == finding)
            .map(|entry| (entry.1, entry.2))
    }

    /// Only the linked report can identify a recurrence.
    pub(super) fn reappeared(&self, finding: &ReviewFinding) -> bool {
        self.predecessor(finding).is_some_and(|entry| entry.1)
    }
}

/// Report and its strongest match to a particular candidate.
#[derive(Clone, Copy)]
struct Choice {
    /// Prior occurrence.
    report: Report,
    /// Equal rendered message after ignoring headings.
    same_message: bool,
    /// Equal start and end lines.
    same_range: bool,
    /// Index in the preference order returned by `History::choices`.
    tier: usize,
}

/// Changes to match counts, compared lexicographically, strongest first.
type Gain = ([isize; 6], isize, isize);

/// One-to-one maximum weight assignment of reports to candidates.
#[derive(Default)]
struct Matching {
    /// Reports available to each candidate.
    options: HashMap<usize, Vec<Choice>>,
    /// Report ID to assigned candidate index.
    owners: HashMap<u64, usize>,
    /// Candidate index to assigned report.
    selected: HashMap<usize, Choice>,
}

impl Matching {
    /// Find the best alternating path starting at a new candidate.
    /// Taking an occupied report credits the new tier and debits the
    /// displaced tier. An optimal prior assignment has no improving
    /// cycles, so only strictly better paths need to be revisited.
    fn claim(&mut self, index: usize, options: Vec<Choice>) {
        self.options.insert(index, options);
        let mut pending = VecDeque::from([index]);
        let mut parents = HashMap::new();
        let mut gains = HashMap::from([(index, Gain::default())]);
        let mut best = (Gain::default(), index, None);
        while let Some(current) = pending.pop_front() {
            let Some(&gain) = gains.get(&current) else {
                continue;
            };
            // Leaving the last candidate unmatched is also legal.
            if gain > best.0 {
                best = (gain, current, None);
            }
            for choice in self.options.get(&current).into_iter().flatten() {
                let mut score = gain;
                if let Some(count) = score.0.get_mut(choice.tier) {
                    *count = count.saturating_add(1);
                }
                score.1 = score.1.saturating_add(isize::from(choice.same_range));
                score.2 = score.2.saturating_add(isize::from(choice.same_message));
                if let Some(&owner) = self.owners.get(&choice.report.id) {
                    if let Some(prior) = self.selected.get(&owner) {
                        if let Some(count) = score.0.get_mut(prior.tier) {
                            *count = count.saturating_sub(1);
                        }
                        score.1 = score.1.saturating_sub(isize::from(prior.same_range));
                        score.2 = score.2.saturating_sub(isize::from(prior.same_message));
                    }
                    if gains.get(&owner).is_none_or(|old| score > *old) {
                        // Revisiting an ancestor would imply an improving cycle
                        // in the previously optimal matching.
                        debug_assert!(
                            successors(Some(current), |node| {
                                parents.get(node).map(|&(parent, _)| parent)
                            })
                            .all(|ancestor| ancestor != owner),
                            "cycle in history matching path"
                        );
                        gains.insert(owner, score);
                        parents.insert(owner, (current, *choice));
                        pending.push_back(owner);
                    }
                    continue;
                }
                if score > best.0 {
                    best = (score, current, Some(*choice));
                }
            }
        }
        let (_, mut candidate, mut next) = best;
        loop {
            if let Some(choice) = next {
                self.owners.insert(choice.report.id, candidate);
                self.selected.insert(candidate, choice);
            } else {
                self.selected.remove(&candidate);
            }
            let Some((parent, choice)) = parents.remove(&candidate) else {
                return;
            };
            candidate = parent;
            next = Some(choice);
        }
    }
}

/// Live reports indexed by each fingerprint during chronological replay.
#[derive(Default)]
struct Active<'body> {
    /// Comment IDs per code anchor.
    anchors: HashMap<&'body str, HashSet<u64>>,
    /// Current comment for each original occurrence.
    latest: HashMap<u64, u64>,
    /// Reports that have not been superseded.
    reports: HashMap<u64, Occurrence<'body>>,
    /// Original occurrence for each successor, including retired ones.
    roots: HashMap<u64, u64>,
    /// Comment IDs per title.
    titles: HashMap<&'body str, HashSet<u64>>,
}

impl<'body> Active<'body> {
    /// Consult the union for outages and intersection for legacy markers.
    fn predecessor(&self, next: &Occurrence<'_>) -> Option<u64> {
        let anchors = self.anchors.get(next.marker.anchor);
        let titles = self.titles.get(next.marker.text);
        if next.marker.history_unavailable {
            let candidates = anchors.into_iter().flatten().chain(
                titles
                    .into_iter()
                    .flatten()
                    .filter(|id| !anchors.is_some_and(|set| set.contains(*id))),
            );
            return outage_predecessor(candidates.filter_map(|id| self.reports.get(id)), next);
        }
        let siblings = anchors?
            .intersection(titles?)
            .filter_map(|id| self.reports.get(id));
        legacy_predecessor(siblings, next)
    }

    /// Replay in order so predecessors retire their own earlier reports first.
    fn record(&mut self, next: Occurrence<'body>) {
        // Concurrent reviews can both refer to the same older comment.
        // Keep that identity even if the original has since been deleted.
        let prior = next.marker.predecessor.or_else(|| self.predecessor(&next));
        let root = prior.map_or(next.report.id, |id| {
            self.roots.get(&id).copied().unwrap_or(id)
        });
        self.roots.insert(next.report.id, root);
        if let Some(old) = self
            .latest
            .insert(root, next.report.id)
            .and_then(|id| self.reports.remove(&id))
        {
            if let Some(ids) = self.anchors.get_mut(old.marker.anchor) {
                ids.remove(&old.report.id);
            }
            if let Some(ids) = self.titles.get_mut(old.marker.text) {
                ids.remove(&old.report.id);
            }
        }
        self.anchors
            .entry(next.marker.anchor)
            .or_default()
            .insert(next.report.id);
        self.titles
            .entry(next.marker.text)
            .or_default()
            .insert(next.report.id);
        self.reports.insert(next.report.id, next);
    }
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
    let mut history = History {
        unavailable: true,
        ..History::default()
    };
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
    history.unavailable = false;
    let mut rows = HashMap::new();
    if let Some(source) = store.filter(|_| !comments.is_empty()) {
        for row in outcomes(args, source).await {
            rows.entry(row.finding.finding_id.clone())
                .or_insert_with(HashMap::new)
                .insert(row.review_id, row);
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
        history.ids.insert(marker.id.to_owned());
        unique
            .entry(marker.id)
            .and_modify(|single| *single = false)
            .or_insert(true);
        reports.push((comment, marker));
    }
    let mut active = Active::default();
    for (comment, marker) in reports.into_iter().rev() {
        // Repeated runs on the same head can reuse the same finding id.
        // Without a host review id, only an unambiguous row can decide state.
        let stored = rows
            .get(marker.id)
            .and_then(|runs| match comment.review_id {
                Some(id) => runs.get(&id),
                None => runs.values().find(|row| match row.comment_id {
                    Some(id) => id == comment.id,
                    None => runs.len() == 1 && unique.get(marker.id) == Some(&true),
                }),
            });
        let report = positioned_report(comment, &marker, stored);

        let next = Occurrence {
            comment,
            stored,
            has_host_line: comment.line.is_some(),
            marker,
            report,
            review: comment
                .review_id
                .or_else(|| stored.map(|row| row.review_id)),
        };
        active.record(next);
    }
    let mut current: Vec<_> = active.reports.into_values().collect();
    current.sort_unstable_by_key(|occurrence| Reverse(occurrence.report.id));
    for occurrence in current {
        if matches!(occurrence.report.state, State::Open)
            && occurrence.comment.in_reply_to.is_none()
        {
            history.open.push(later::Open::from(&occurrence));
        }
        index_report(&mut history, occurrence);
    }
    history
}

/// A host resolution closes the conversation, not the finding.
/// Without a stored outcome only an addressed edit retires a marker.
fn disposition(outcome: Option<&str>, content: &str) -> State {
    match outcome {
        Some("addressed") => State::Addressed,
        Some("dismissed_incorrect" | "dismissed_wont_fix") => State::Dismissed,
        _ if content.starts_with("\u{2705} **Addressed in ") => State::Addressed,
        _ => State::Open,
    }
}

/// Compare the rendered message without severity, title, or evidence.
fn message_text(rendered: &str) -> &str {
    let content = blocker_text(rendered);
    let text = content
        .split_once("** \u{2014} ")
        .map_or(content, |parts| parts.1);
    let message = text
        .strip_prefix("**Lines ")
        .and_then(|range| range.split_once(":** "))
        .map_or(text, |parts| parts.1);
    let prose = [EVIDENCE_MARKER, REPLACEMENT_MARKER]
        .into_iter()
        .fold(message, |body, separator| {
            body.split_once(separator).map_or(body, |parts| parts.0)
        });
    let verified = prose.strip_suffix(UNCERTAINTY_FOOTER).unwrap_or(prose);
    verified
        .strip_suffix("\n\n**reappeared**")
        .unwrap_or(verified)
}

/// Populate both fingerprint indexes and the prompt from current reports.
fn index_report(history: &mut History, occurrence: Occurrence<'_>) {
    let marker = occurrence.marker;
    let report = occurrence.report;
    history
        .messages
        .insert(report.id, message_text(marker.content).to_owned());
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

/// Evidence and replacement text support a finding without creating
/// another occurrence. Both singleton range encodings mean one line.
fn same_occurrence(left: &ReviewFinding, right: &ReviewFinding) -> bool {
    left.path == right.path
        && left.side == right.side
        && left.line_start == right.line_start
        && left.line_end.unwrap_or(left.line_start) == right.line_end.unwrap_or(right.line_start)
        && left.severity == right.severity
        && left.category == right.category
        && left.title == right.title
        && left.original_message.as_ref().unwrap_or(&left.message)
            == right.original_message.as_ref().unwrap_or(&right.message)
}

/// Numeric positions are comparable only within a coordinate system.
fn different_sides(prior: Report, next: Report) -> bool {
    prior
        .side
        .zip(next.side)
        .is_some_and(|(left, right)| left != right)
}

/// Find a unique best outage match, even if an edit changed one
/// fingerprint or made the original marker position stale.
fn outage_predecessor<'reports, 'body>(
    reports: impl Iterator<Item = &'reports Occurrence<'body>>,
    next: &Occurrence<'_>,
) -> Option<u64>
where
    'body: 'reports,
{
    let message = message_text(next.marker.content);

    let mut best = None;
    let mut selected = None;
    for prior in reports {
        if different_sides(prior.report, next.report) {
            continue;
        }
        // Anonymous comments from a single outage may be siblings even
        // when their rendered prose and both fingerprints are identical.
        let distinct = prior
            .review
            .zip(next.review)
            .map(|(left, right)| left != right);
        // Stamping reserves IDs across siblings in a submission. Reuse
        // therefore proves separate submissions even without review IDs.
        let reused = prior.marker.id == next.marker.id;
        // Same-head submissions can assign the first ordinal to
        // different occurrences. Their original ranges are comparable.
        if reused
            && prior
                .marker
                .line
                .zip(next.marker.line)
                .is_some_and(|(left, right)| {
                    left != right
                        || prior.marker.end.unwrap_or(left) != next.marker.end.unwrap_or(right)
                })
        {
            continue;
        }
        let different_run = distinct.unwrap_or(reused || !prior.marker.history_unavailable);
        let anchor = prior.marker.anchor == next.marker.anchor;
        let title = prior.marker.text == next.marker.text;
        // A moved host position cannot be compared with an original
        // stamp. For a reused ID we checked both original ranges above.
        let stamped = reused
            && prior.has_host_line != next.has_host_line
            && prior.marker.line.is_some()
            && next.marker.line.is_some();
        let line = stamped || prior.report.line == next.report.line;
        if !different_run || !(anchor || title) || (!line && prior.has_host_line) {
            continue;
        }
        let range = stamped
            || line
                && prior.report.end.or(prior.report.line) == next.report.end.or(next.report.line);
        let same_message = !message.is_empty() && message_text(prior.marker.content) == message;
        // A reworded forced review can reuse the original occurrence
        // ID. Prefer exact prose in case the ordinal was reassigned.
        let reworded = range && anchor && title;
        if !(same_message || reworded) {
            continue;
        }
        let rank = Some((range, line, anchor && title, anchor, same_message, reused));
        match rank.cmp(&best) {
            Ordering::Greater => {
                best = rank;
                selected = Some(prior.report.id);
            }
            Ordering::Equal => selected = None,
            Ordering::Less => {}
        }
    }
    selected
}

/// Infer a legacy repost only for the same fingerprints and location.
/// Distinct siblings can share an anchor even without host review IDs.
fn legacy_predecessor<'reports, 'body>(
    siblings: impl Iterator<Item = &'reports Occurrence<'body>>,
    next: &Occurrence<'_>,
) -> Option<u64>
where
    'body: 'reports,
{
    // Without any position evidence, count an unlinked legacy report
    // only once across reviews. Distinct siblings within one review
    // are known to represent separate occurrences.
    // A forced review may repeat just one of several equal-range
    // concerns. Ordinals shift when a sibling is omitted, so prefer
    // matching prose and use the ID to recognize reworded reports.
    let message = message_text(next.marker.content);
    siblings
        .filter_map(|prior| {
            if different_sides(prior.report, next.report)
                || prior.report.line != next.report.line
                || prior.report.end.or(prior.report.line) != next.report.end.or(next.report.line)
            {
                return None;
            }
            let same_review = next.review.is_some() && next.review == prior.review;
            let same_id = prior.marker.id == next.marker.id;
            // Equal fingerprints alone do not prove a repost. Legacy
            // siblings can lack review IDs and share the same range.
            let same_message = !message.is_empty() && message_text(prior.marker.content) == message;
            let unlinked =
                next.marker.line.is_none() && next.review.is_some() && prior.review.is_some();
            (!same_review && (same_id || (unlinked && same_message))).then_some((
                same_message,
                same_id,
                prior.report.id,
            ))
        })
        .max()
        .map(|(_, _, id)| id)
}

/// Retain the stored range when the host omits all or part of it.
fn positioned_report(
    comment: &ar_forge::InlineReviewComment,
    marker: &Marker<'_>,
    stored: Option<&StoredFinding>,
) -> Report {
    let outcome = stored.map(|row| row.outcome.as_str());
    let stored_line = stored.map(|row| u64::from(row.finding.line_start));
    let line = comment.line.or(stored_line).or(marker.line);
    let end = comment.line_end.or_else(|| {
        let original = stored_line.or(marker.line)?;
        let last = stored
            .and_then(|row| row.finding.line_end.map(u64::from))
            .or(marker.end)?;
        line?.checked_add(last.checked_sub(original)?)
    });
    let state = disposition(outcome, marker.content);
    Report {
        end,
        id: comment.id,
        line,
        side: comment.line.and(comment.side),
        state,
    }
}

#[cfg(test)]
mod tests {
    use super::{legacy_predecessor, outage_predecessor, positioned_report, Occurrence};
    use crate::mapping::parse_marker;
    use ar_forge::InlineReviewComment;

    /// Two consecutive reviews with the same original line and fingerprints.
    fn comment(id: u64) -> InlineReviewComment {
        let body = "original\n\n<!-- auto-review:position v1 line=1 -->\n\n<!-- auto-review:finding v1 id=00000000000000000000000000000001 a=000000000002 t=000000000003 -->".into();
        InlineReviewComment {
            author: "bot".into(),
            body,
            path: "src/lib.rs".into(),
            id,
            in_reply_to: None,
            line: Some(1),
            line_end: None,
            resolved: None,
            review_id: Some(id),
            side: None,
        }
    }

    #[expect(
        clippy::expect_used,
        reason = "fixture carries a valid position and marker"
    )]
    fn occurrence(comment: &InlineReviewComment) -> Occurrence<'_> {
        let marker = parse_marker(&comment.body).expect("marker");
        Occurrence {
            comment,
            has_host_line: comment.line.is_some(),
            report: positioned_report(comment, &marker, None),
            marker,
            review: comment.review_id,
            stored: None,
        }
    }

    #[test]
    fn outage_requires_comparable_positions_and_original_ranges() {
        let first = comment(1);
        let second = comment(2);
        let mut unpositioned = occurrence(&second);
        unpositioned.marker.history_unavailable = true;
        let mut moved = occurrence(&first);
        moved.report.line = Some(2);
        assert_eq!(
            outage_predecessor([&moved].into_iter(), &unpositioned),
            None
        );
        unpositioned.has_host_line = false;
        assert_eq!(
            outage_predecessor([&moved].into_iter(), &unpositioned),
            Some(1)
        );
        moved.marker.line = None;
        assert_eq!(
            outage_predecessor([&moved].into_iter(), &unpositioned),
            None
        );
        moved.marker.line = Some(1);
        unpositioned.marker.line = None;
        unpositioned.report.line = None;
        assert_eq!(
            outage_predecessor([&moved].into_iter(), &unpositioned),
            None
        );

        let mut next = occurrence(&second);
        next.marker.history_unavailable = true;
        let prior = occurrence(&first);
        next.marker.line = Some(2);
        assert_eq!(outage_predecessor([&prior].into_iter(), &next), None);
        next.marker.line = Some(1);
        next.marker.end = Some(2);
        assert_eq!(outage_predecessor([&prior].into_iter(), &next), None);
    }

    #[test]
    fn outage_requires_matching_prose_or_both_fingerprints_and_range() {
        let first = comment(1);
        let second = comment(2);
        let prior = occurrence(&first);
        let mut next = occurrence(&second);
        next.marker.history_unavailable = true;
        next.marker.content = "reworded";
        next.marker.id = "00000000000000000000000000000002";
        assert_eq!(outage_predecessor([&prior].into_iter(), &next), Some(1));
        next.report.end = Some(2);
        assert_eq!(outage_predecessor([&prior].into_iter(), &next), None);
        next.report.end = None;
        next.marker.text = "000000000004";
        assert_eq!(outage_predecessor([&prior].into_iter(), &next), None);
        next.marker.content = prior.marker.content;
        assert_eq!(outage_predecessor([&prior].into_iter(), &next), Some(1));
        next.marker.anchor = "000000000005";
        assert_eq!(outage_predecessor([&prior].into_iter(), &next), None);
    }

    #[test]
    fn outage_prefers_both_fingerprints_over_a_reused_id() {
        let first = comment(1);
        let second = comment(2);
        let third = comment(3);
        let mut exact = occurrence(&first);
        exact.marker.id = "00000000000000000000000000000002";
        let mut anchor_only = occurrence(&second);
        anchor_only.marker.text = "000000000004";
        let mut next = occurrence(&third);
        next.marker.history_unavailable = true;
        assert_eq!(
            outage_predecessor([&anchor_only, &exact].into_iter(), &next),
            Some(1)
        );
    }

    #[test]
    fn legacy_reposts_need_matching_ranges_and_known_reviews_for_changed_ids() {
        let first = comment(1);
        let second = comment(2);
        let mut prior = occurrence(&first);
        let mut next = occurrence(&second);
        next.report.end = Some(2);
        assert_eq!(legacy_predecessor([&prior].into_iter(), &next), None);
        next.report.end = None;
        next.marker.line = None;
        next.marker.id = "00000000000000000000000000000002";
        assert_eq!(legacy_predecessor([&prior].into_iter(), &next), Some(1));
        prior.review = None;
        assert_eq!(legacy_predecessor([&prior].into_iter(), &next), None);
    }
}
