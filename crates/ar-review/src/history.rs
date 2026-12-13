//! Match new candidates against the bot's earlier inline findings.

use crate::mapping::{finding_fingerprints, parse_marker};
use crate::pipeline::ReviewArgs;
use ar_index::findings::{FindingPr, StoredFinding};
use ar_index::FindingStore;
use ar_prompts::{ReviewFinding, ReviewSeverity};
use core::cmp::Reverse;
use core::time::Duration;
use std::collections::hash_map::Entry;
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

/// Per-PR snapshot taken before prompting.
#[derive(Default)]
#[expect(clippy::pub_with_shorthand, reason = "internal review pipeline")]
pub(super) struct History {
    /// Distinct reports at each code location, newest first.
    anchors: HashMap<String, Vec<(u64, State)>>,
    /// Newest report for each distinct pair of fingerprints.
    pairs: HashMap<(String, String), (u64, State)>,
    /// Distinct reports for each normalized title, newest first.
    texts: HashMap<String, Vec<(u64, State)>>,
    /// Headline hints for the fenced prior discussion.
    titles: String,
}

/// Keep display annotations separate from original finding identities.
#[derive(Default)]
#[expect(clippy::pub_with_shorthand, reason = "internal review pipeline")]
pub(super) struct Annotations {
    /// Candidates already reported and still open.
    pub deduplicated: Vec<ReviewSeverity>,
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
                let matched = self
                    .pairs
                    .get(&pair)
                    .filter(|entry| used.insert(entry.0))
                    .map(|entry| entry.1);
                (pair, matched)
            })
            .collect();
        // Reserve exact pairs before choosing a report by one fingerprint.
        for candidate in &mut candidates {
            let pair = &candidate.0;
            let anchor = &pair.0;
            let matched = &mut candidate.1;
            if matched.is_none() {
                *matched = claim(self.anchors.get(anchor), &mut used);
            }
        }
        let mut matches = candidates.into_iter();
        findings.retain(|finding| {
            let Some(((_, text), exact)) = matches.next() else {
                return fallback(finding);
            };
            let Some(state) = exact.or_else(|| claim(self.texts.get(&text), &mut used)) else {
                return fallback(finding);
            };
            labels.keep(finding, state)
        });
    }
}

impl Annotations {
    /// Apply a single matched report without changing its fingerprint.
    fn keep(&mut self, finding: &ReviewFinding, state: State) -> bool {
        match state {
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
fn claim(reports: Option<&Vec<(u64, State)>>, used: &mut HashSet<u64>) -> Option<State> {
    reports?
        .iter()
        .find(|entry| used.insert(entry.0))
        .map(|entry| entry.1)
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
    for (comment, marker) in reports {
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
        let pair = (marker.anchor.to_owned(), marker.text.to_owned());
        let Entry::Vacant(slot) = history.pairs.entry(pair) else {
            continue;
        };
        slot.insert((comment.id, state));
        if matches!(state, State::Open) {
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
            .push((comment.id, state));
        history
            .texts
            .entry(marker.text.to_owned())
            .or_default()
            .push((comment.id, state));
    }
    history
}
