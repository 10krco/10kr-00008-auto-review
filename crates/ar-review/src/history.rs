//! Match new candidates against the bot's earlier inline findings.

use crate::mapping::{finding_fingerprints, parse_marker};
use crate::pipeline::ReviewArgs;
use ar_index::findings::{FindingPr, StoredFinding};
use ar_index::FindingStore;
use ar_prompts::{ReviewFinding, ReviewSeverity};
use core::time::Duration;
use std::collections::{HashMap, HashSet};
use tokio::time::timeout;

/// Independent indexes allow either fingerprint to identify a repeat.
#[derive(Default)]
struct Index {
    /// Code locations by category.
    anchors: HashSet<String>,
    /// Normalized titles by file.
    texts: HashSet<String>,
}

impl Index {
    /// Match either the location or the description.
    fn matches(&self, anchor: &str, text: &str) -> bool {
        self.anchors.contains(anchor) || self.texts.contains(text)
    }
}

/// Per-PR snapshot taken before prompting.
#[derive(Default)]
#[expect(clippy::pub_with_shorthand, reason = "internal review pipeline")]
pub(super) struct History {
    /// Previous fixes.
    addressed: Index,
    /// Explicitly dismissed reports.
    dismissed: Index,
    /// Still-open reports.
    open: Index,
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

    /// Open matches take precedence over older addressed occurrences.
    /// Return None to defer to legacy thread matching.
    pub(super) fn keep(
        &self,
        args: &ReviewArgs<'_>,
        diff: &str,
        finding: &ReviewFinding,
        labels: &mut Annotations,
    ) -> Option<bool> {
        if self.open.anchors.is_empty()
            && self.addressed.anchors.is_empty()
            && self.dismissed.anchors.is_empty()
        {
            return None;
        }
        let (anchor, text) = finding_fingerprints(diff, args.workspace_path, finding);
        if self.open.matches(&anchor, &text) {
            labels.deduplicated.push(finding.severity);
            Some(false)
        } else if self.addressed.matches(&anchor, &text) {
            labels.reappeared.push(finding.clone());
            Some(true)
        } else {
            self.dismissed.matches(&anchor, &text).then_some(true)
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
    let Ok(Ok(comments)) = timeout(Duration::from_secs(5), read).await else {
        tracing::warn!("could not load prior inline findings");
        return history;
    };
    let mut rows = HashMap::new();
    if let Some(source) = store.filter(|_| !comments.is_empty()) {
        for row in outcomes(args, source).await {
            rows.entry(row.finding.finding_id)
                .or_insert_with(HashMap::new)
                .insert(row.review_id, row.outcome);
        }
    }
    for comment in comments {
        if !comment.author.eq_ignore_ascii_case(bot.trim()) {
            continue;
        }
        let Some(marker) = parse_marker(comment.body.trim_end()) else {
            continue;
        };
        // Repeated runs on the same head can reuse the same finding id.
        // Without a host review id, only an unambiguous row can decide state.
        let outcome = rows
            .get(marker.id)
            .and_then(|runs| match comment.review_id {
                Some(id) => runs.get(&id),
                None if runs.len() == 1 => runs.values().next(),
                None => None,
            })
            .map(String::as_str);
        // A host resolution closes the conversation, not the finding.
        // Without a stored outcome only an addressed edit retires a marker.
        let index = match outcome {
            Some("addressed") => &mut history.addressed,
            Some("dismissed_incorrect" | "dismissed_wont_fix") => &mut history.dismissed,
            None if marker.content.starts_with("\u{2705} **Addressed in ") => {
                &mut history.addressed
            }
            _ => {
                if let Some((_, headline)) = marker.content.split_once("(blocking) **") {
                    if let Some((title, _)) = headline.split_once("** \u{2014}") {
                        history
                            .titles
                            .push_str("already reported \u{2014} do not repeat: ");
                        history.titles.push_str(title);
                        history.titles.push('\n');
                    }
                }
                &mut history.open
            }
        };
        index.anchors.insert(marker.anchor.to_owned());
        index.texts.insert(marker.text.to_owned());
    }
    history
}
