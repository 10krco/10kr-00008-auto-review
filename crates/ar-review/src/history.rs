//! Match new candidates against the bot's earlier inline findings.

use crate::mapping::{finding_fingerprints, parse_marker};
use crate::pipeline::ReviewArgs;
use ar_index::findings::{FindingPr, StoredFinding};
use ar_index::FindingStore;
use ar_prompts::{ReviewFinding, ReviewSeverity};
use core::cmp::Reverse;
use core::time::Duration;
use std::collections::HashMap;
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
    /// Newest comment id and outcome per code location.
    anchors: HashMap<String, (u64, State)>,
    /// Newest comment id and outcome per normalized title.
    texts: HashMap<String, (u64, State)>,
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

    /// The newest report matching either fingerprint decides the outcome.
    /// Return None to defer to legacy thread matching.
    pub(super) fn keep(
        &self,
        args: &ReviewArgs<'_>,
        diff: &str,
        finding: &ReviewFinding,
        labels: &mut Annotations,
    ) -> Option<bool> {
        if self.anchors.is_empty() {
            return None;
        }
        let (anchor, text) = finding_fingerprints(diff, args.workspace_path, finding);
        let (_, state) = self
            .anchors
            .get(&anchor)
            .into_iter()
            .chain(self.texts.get(&text))
            .max_by_key(|entry| entry.0)
            .copied()?;
        match state {
            State::Open => {
                labels.deduplicated.push(finding.severity);
                Some(false)
            }
            State::Addressed => {
                labels.reappeared.push(finding.clone());
                Some(true)
            }
            State::Dismissed => Some(true),
        }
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
        if matches!(state, State::Open)
            && !history.anchors.contains_key(marker.anchor)
            && !history.texts.contains_key(marker.text)
        {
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
            .or_insert((comment.id, state));
        history
            .texts
            .entry(marker.text.to_owned())
            .or_insert((comment.id, state));
    }
    history
}
