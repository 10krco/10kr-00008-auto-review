//! Assess open postings against a new reviewed revision before publication.
use super::{message_text, Annotations, History, Occurrence};
use crate::addressed::{
    compare_for_judgment, judge_addressed, region_touched, DiffEvidence, Region, Verdict,
    DEFAULT_CONTEXT,
};
use crate::ignored::judgment_diff;
use crate::mapping::{sanitize_title, unique_findings};
use crate::pipeline::{PublicationCounts, ReviewArgs};
use crate::workspace::PreparedWorkspace;
use ar_index::findings::{EvaluationSource, Finding, FindingKey};
use ar_index::sensitive::is_credential_path;
use ar_index::FindingStore;
use ar_llm::{ModelTier, Router};
use ar_prompts::ReviewOutput;
use core::fmt::Write as _;
use core::time::Duration;
use std::collections::HashMap;
use std::time::{SystemTime, UNIX_EPOCH};
use tokio::time::{timeout, Instant};

/// Time spent on optional native thread operations across one publication.
const THREAD_BUDGET: Duration = Duration::from_secs(30);

/// Only created from the active, bot-authored marker set.
#[expect(clippy::pub_with_shorthand, reason = "history internal")]
pub(super) struct Open {
    /// Original Markdown including all marker suffixes.
    body: String,
    /// Compare-and-set guard for an earlier close followed by a reopen.
    final_head: Option<String>,
    /// Evidence for the judge.
    finding: Finding,
    /// Revision where the anchor originated.
    head: Option<String>,
    /// Inline comment ID.
    id: u64,
    /// Unambiguous durable posting.
    key: Option<FindingKey>,
    /// Enclosing review for hosts that group comments by review.
    review_id: Option<u64>,
}

/// Cache misses as well as successful reads for this assessment only.
type Contents = HashMap<(String, String), Option<String>>;

impl From<&Occurrence<'_>> for Open {
    fn from(prior: &Occurrence<'_>) -> Self {
        let marker = &prior.marker;
        let finding = prior.stored.map_or_else(
            || Finding {
                category: String::new(),
                finding_id: marker.id.into(),
                fp_anchor: marker.anchor.into(),
                fp_text: marker.text.into(),
                line_start: marker
                    .line
                    .or(prior.report.line)
                    .and_then(|line| u32::try_from(line).ok())
                    .unwrap_or_default(),
                line_end: marker
                    .end
                    .or(prior.report.end)
                    .and_then(|line| u32::try_from(line).ok()),
                path: prior.comment.path.clone(),
                severity: String::new(),
                message_excerpt: message_text(marker.content).chars().take(280).collect(),
                title: marker
                    .content
                    .split_once(") **")
                    .and_then(|(_, headline)| headline.split_once("** \u{2014}"))
                    .map_or("", |pair| pair.0)
                    .into(),
            },
            |row| row.finding.clone(),
        );
        Self {
            body: prior.comment.body.clone(),
            final_head: prior.stored.and_then(|row| row.final_head_sha.clone()),
            finding,
            head: prior.stored.map(|row| row.head_sha.clone()),
            id: prior.report.id,
            review_id: prior.comment.review_id,
            key: prior.stored.map(|row| FindingKey {
                pr: row.pr.clone(),
                finding_id: marker.id.into(),
                review_id: row.review_id,
            }),
        }
    }
}

impl Open {
    /// Native acknowledgments are best effort after the durable comment edit.
    async fn acknowledge_thread(
        &self,
        args: &ReviewArgs<'_>,
        resolving: &mut bool,
    ) -> Result<(), &'static str> {
        let host = args.host;
        let capabilities = host.capabilities().await;
        if !capabilities.thread_replies || !capabilities.resolve_threads {
            tracing::warn!(
                comment = self.id,
                replies = capabilities.thread_replies,
                resolve = capabilities.resolve_threads,
                "limited native review thread support"
            );
        }
        if capabilities.thread_replies {
            let reply = format!("\u{2705} Addressed in {:.8}", args.head_sha);
            host.reply_to_review_comment(args.owner, args.repo, args.pr_number, self.id, &reply)
                .await
                .map_err(|_error| "could not reply to addressed finding")?;
        }
        if capabilities.resolve_threads {
            *resolving = true;
            host.resolve_review_thread(
                args.owner,
                args.repo,
                args.pr_number,
                self.id,
                self.review_id,
            )
            .await
            .map_err(|_error| "could not resolve addressed finding")?;
        }
        Ok(())
    }

    /// A stalled host must not hold the publication lock indefinitely.
    async fn bounded_acknowledgment(
        &self,
        args: &ReviewArgs<'_>,
        remaining: &mut Duration,
        counts: &mut PublicationCounts,
    ) -> Result<(), &'static str> {
        if remaining.is_zero() {
            return Err("no time left for native thread operations");
        }
        let start = Instant::now();
        // A timeout before the resolve call (e.g. during a reply) is not a resolution attempt.
        let mut resolving = false;
        let result = timeout(*remaining, self.acknowledge_thread(args, &mut resolving))
            .await
            .unwrap_or(Err("native thread operation timed out"));
        *remaining = remaining.saturating_sub(start.elapsed());
        if resolving {
            let counter = if result.is_ok() {
                &mut counts.threads_resolved
            } else {
                &mut counts.thread_resolve_failures
            };
            *counter = counter.saturating_add(1);
        }
        result
    }

    /// Persist only after the snapshot-guarded edit succeeds.
    async fn edit(
        &self,
        args: &ReviewArgs<'_>,
        store: Option<&dyn FindingStore>,
        source: EvaluationSource,
    ) -> bool {
        let body = format!(
            "\u{2705} **Addressed in {:.8}**\n\n{}",
            args.head_sha, self.body
        );
        if args
            .host
            .edit_review_comment(args.owner, args.repo, self.id, &body)
            .await
            .is_err()
        {
            tracing::warn!(comment = self.id, "could not acknowledge finding");
            return false;
        }
        if let (Some(db), Some(key)) = (store, self.key.as_ref()) {
            let at = SystemTime::now()
                .duration_since(UNIX_EPOCH)
                .ok()
                .and_then(|time| i64::try_from(time.as_secs()).ok())
                .unwrap_or_default();
            if db
                .record_addressed(key, source, at, self.final_head.as_deref())
                .await
                .is_err()
            {
                tracing::warn!(comment = self.id, "could not record addressed finding");
            }
        }
        true
    }
}

/// Assess a changed pair only. A missing Cheap provider disables even deterministic edits.
#[expect(clippy::pub_with_shorthand, reason = "review pipeline internal")]
pub(crate) async fn assess(
    history: &History,
    args: &ReviewArgs<'_>,
    llm: &Router,
    delta: Option<&str>,
    workspace: Option<&PreparedWorkspace>,
    labels: &Annotations,
) -> Option<HashMap<u64, EvaluationSource>> {
    let previous = args.previous_review_sha?.trim();
    if previous.is_empty()
        || args.head_sha.trim().is_empty()
        || previous == args.head_sha.trim()
        || history.unavailable
    {
        return None;
    }
    let mut fixes = HashMap::new();
    if llm.provider(ModelTier::Cheap).is_err() || history.open.is_empty() {
        return Some(fixes);
    }
    let evidence = changes(history, args, previous, workspace, delta).await;

    let mut ids = Vec::new();
    let mut items = Vec::new();
    // Retain at most one older comparison and one path’s file bodies.
    let mut open = history
        .open
        .iter()
        .filter(|posting| !labels.confirmed.contains(&posting.id))
        .collect::<Vec<_>>();
    open.sort_by_key(|prior| (&prior.head, &prior.finding.path));
    for revision in open.chunk_by(|left, right| left.head == right.head) {
        let mut older = None;
        for path in revision.chunk_by(|left, right| left.finding.path == right.finding.path) {
            let Some(first) = path.first() else {
                continue;
            };
            let name = &first.finding.path;
            if args.ignored_paths.is_match(name) || is_credential_path(name) {
                continue;
            }
            let recent = evidence.files.contains_key(name);
            let current = if recent {
                &evidence
            } else if let Some(base) = first
                .head
                .as_deref()
                .filter(|base| *base != previous && *base != args.head_sha)
            {
                if older.is_none() {
                    older = Some(changes(history, args, base, workspace, None).await);
                }
                let Some(other) = older.as_ref() else {
                    continue;
                };
                other
            } else {
                continue;
            };
            let Some(file) = current.files.get(name) else {
                continue;
            };
            let mut contents = Contents::new();
            for prior in path {
                let finding = &prior.finding;
                let mut aligned = finding.clone();
                let posted = prior.head.as_deref().unwrap_or(previous);
                if recent && posted != previous && finding.line_start != 0 {
                    relocate(&mut contents, args, &mut aligned, posted, previous).await;
                }
                let candidate = match region_touched(
                    file,
                    aligned.line_start,
                    aligned.line_end,
                    DEFAULT_CONTEXT,
                ) {
                    Region::FileDeleted => {
                        fixes.insert(prior.id, EvaluationSource::Deterministic);
                        continue;
                    }
                    Region::Touched if recent => file
                        .judge_item(aligned)
                        .or_else(|| file.moved_item(finding.clone())),
                    Region::Touched | Region::Untouched
                        if missing(&mut contents, args, finding, posted).await =>
                    {
                        file.moved_item(finding.clone())
                    }
                    Region::Touched | Region::Untouched => None,
                };
                if let Some(item) = candidate {
                    ids.push(prior.id);
                    items.push(item);
                }
            }
        }
    }
    for (id, verdict) in ids.into_iter().zip(judge_addressed(llm, &items).await) {
        if matches!(verdict, Verdict::Addressed(_)) {
            fixes.insert(id, EvaluationSource::LlmJudge);
        }
    }
    Some(fixes)
}

/// Only advertise successfully edited reports. Preserve the original marker byte-for-byte.
#[expect(clippy::pub_with_shorthand, reason = "review pipeline internal")]
pub(crate) async fn since(
    history: &History,
    args: &ReviewArgs<'_>,
    store: Option<&dyn FindingStore>,
    results: Option<HashMap<u64, EvaluationSource>>,
    output: &ReviewOutput,
    labels: &Annotations,
) -> (String, usize, PublicationCounts) {
    let mut counts = PublicationCounts::default();
    let mut summary = String::new();
    let Some(fixes) = results else {
        return (
            summary,
            history.open.len().max(labels.deduplicated.len()),
            counts,
        );
    };
    let mut addressed = String::new();
    let mut open = String::new();
    let mut new = String::new();
    let mut again = String::new();
    let mut remaining = THREAD_BUDGET;
    for prior in &history.open {
        let mut section = &mut open;
        if let Some(source) = fixes.get(&prior.id) {
            if prior.edit(args, store, *source).await {
                counts.addressed = counts.addressed.saturating_add(1);
                section = &mut addressed;
                if let Err(reason) = prior
                    .bounded_acknowledgment(args, &mut remaining, &mut counts)
                    .await
                {
                    tracing::warn!(
                        comment = prior.id,
                        reason,
                        "addressed finding retained its comment edit"
                    );
                }
            }
        }
        list(
            section,
            &prior.finding.path,
            &prior.finding.title,
            &prior.finding.message_excerpt,
            prior.finding.line_start,
        );
    }
    for finding in unique_findings(&output.findings) {
        list(
            if labels.reappeared(finding) {
                &mut again
            } else {
                &mut new
            },
            &finding.path,
            &finding.title,
            &finding.message,
            finding.line_start,
        );
    }
    summary.push_str("\n\n## Since last review");
    for (label, entries) in [
        ("Addressed", addressed),
        ("Still open", open),
        ("New", new),
        ("Reappeared", again),
    ] {
        summary.push_str("\n\n### ");
        summary.push_str(label);
        summary.push_str(if entries.is_empty() {
            "\nNone"
        } else {
            &entries
        });
    }
    (
        summary,
        history
            .open
            .len()
            .saturating_sub(counts.addressed)
            .max(labels.deduplicated.len()),
        counts,
    )
}
/// Recover the same bounded excerpt used for the original report.
fn anchor(old: &str, finding: &Finding) -> String {
    let start = finding.line_start;
    let end = finding
        .line_end
        .unwrap_or(start)
        .clamp(start, start.saturating_add(2));
    old.lines()
        .skip(usize::try_from(start.saturating_sub(1)).unwrap_or(usize::MAX))
        .take(
            usize::try_from(end.saturating_sub(start))
                .unwrap_or_default()
                .saturating_add(1),
        )
        .collect::<Vec<_>>()
        .join("\n")
}

/// Compare pinned revisions and retain only relevant validated edits.
async fn changes(
    history: &History,
    args: &ReviewArgs<'_>,
    previous: &str,
    workspace: Option<&PreparedWorkspace>,
    delta: Option<&str>,
) -> DiffEvidence {
    let local = match workspace {
        Some(repo) => repo.later_diff(previous, args.head_sha, delta).await,
        None => None,
    };
    let raw = if let Some(diff) = local {
        diff
    } else {
        let Ok(direct) = args
            .host
            .get_outcome_diff(args.owner, args.repo, previous, args.head_sha)
            .await
        else {
            return DiffEvidence::default();
        };
        direct.diff.into()
    };
    let safe = judgment_diff(&raw, args.ignored_paths);
    compare_for_judgment(&safe, None, |path| {
        history
            .open
            .iter()
            .any(|posting| posting.finding.path == path)
    })
}

/// Keep each entry to a single line.
fn list(section: &mut String, path: &str, title: &str, message: &str, line: u32) {
    let headline = sanitize_title(if title.trim().is_empty() {
        message
    } else {
        title
    });

    let location = if line == 0 {
        String::new()
    } else {
        format!(" (line {line})")
    };
    if write!(
        section,
        "\n- `{}` {headline}{location}",
        path.replace(['\r', '\n', '`'], " "),
    )
    .is_err()
    {
        tracing::warn!("could not render entry");
    }
}
/// Return at most one snapshot per file and revision.
async fn read<'cache>(
    cache: &'cache mut Contents,
    args: &ReviewArgs<'_>,
    path: &str,
    sha: &str,
) -> Option<&'cache str> {
    use std::collections::hash_map::Entry;
    let file = match cache.entry((path.to_owned(), sha.to_owned())) {
        Entry::Occupied(entry) => entry.into_mut(),
        Entry::Vacant(entry) => entry.insert(
            args.host
                .get_file_content(args.owner, args.repo, path, sha)
                .await
                .ok()
                .flatten()
                .map(|body| body.replace("\r\n", "\n")),
        ),
    };
    file.as_deref()
}

/// Read only to compare anchors locally. File content never enters the prompt.
async fn missing(
    cache: &mut Contents,
    args: &ReviewArgs<'_>,
    finding: &Finding,
    previous: &str,
) -> bool {
    let path = &finding.path;
    let Some(old) = read(cache, args, path, previous).await else {
        return false;
    };
    let anchor = anchor(old, finding);
    let text = anchor.trim();
    if text.is_empty() {
        return false;
    }
    read(cache, args, path, args.head_sha)
        .await
        .is_some_and(|head| !head.contains(text))
}

/// Move the range to the previous revision only when its original anchor
/// has one unambiguous match. Never send file snapshots to the judge.
async fn relocate(
    cache: &mut Contents,
    args: &ReviewArgs<'_>,
    finding: &mut Finding,
    posted: &str,
    previous: &str,
) {
    let path = &finding.path;
    let Some(old) = read(cache, args, path, posted).await else {
        return;
    };
    let text = anchor(old, finding);
    if text.trim().is_empty() {
        return;
    }
    let Some(base) = read(cache, args, path, previous).await else {
        return;
    };
    let mut positions = base.match_indices(&text).filter(|&(offset, _)| {
        let end = offset.saturating_add(text.len());
        base.get(..offset)
            .is_some_and(|prefix| prefix.is_empty() || prefix.ends_with('\n'))
            && base
                .get(end..)
                .is_some_and(|suffix| suffix.is_empty() || suffix.starts_with(['\r', '\n']))
    });
    let Some((offset, _)) = positions.next() else {
        return;
    };
    if positions.next().is_some() {
        return;
    }
    let Some(line) = base
        .get(..offset)
        .and_then(|prefix| u32::try_from(prefix.lines().count()).ok())
        .and_then(|count| count.checked_add(1))
    else {
        return;
    };
    finding.line_end = finding
        .line_end
        .map(|end| line.saturating_add(end.saturating_sub(finding.line_start)));
    finding.line_start = line;
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::pipeline::tests::{
        diagnostics::assert_events, follow_up_router, test_base_ref, thread_args, FakeReviewHost,
    };
    use core::sync::atomic::Ordering;
    use globset::GlobSet;

    fn posting(id: u64, head: &str, path: &str) -> Open {
        Open {
            body: String::new(),
            final_head: None,
            head: Some(head.into()),
            id,
            key: None,
            review_id: None,
            finding: Finding {
                path: path.into(),
                line_start: 1,
                line_end: None,
                category: String::new(),
                severity: String::new(),
                title: "subject".into(),
                message_excerpt: "excerpt".into(),
                finding_id: String::new(),
                fp_anchor: String::new(),
                fp_text: String::new(),
            },
        }
    }

    #[tokio::test]
    async fn blank_revisions_disable_the_summary() {
        let host = FakeReviewHost::default();
        let router = Router::new();
        let base = test_base_ref();
        let ignored = GlobSet::empty();
        let context = crate::ReviewContext::default();
        for (previous, head) in [(" ", "head"), ("previous", " ")] {
            let mut args = thread_args(&host, &router, head, &base, &ignored, &context);
            args.previous_review_sha = Some(previous);
            assert!(assess(
                &History::default(),
                &args,
                &router,
                None,
                None,
                &Annotations::default()
            )
            .await
            .is_none());
        }
    }

    #[tokio::test]
    #[expect(clippy::expect_used, reason = "inspect recorded comparisons")]
    async fn compare_each_eligible_revision_once_and_keep_paths_separate() {
        let host = FakeReviewHost {
        delta: "diff --git a/a.rs b/a.rs\ndeleted file mode 100644\n--- a/a.rs\n+++ /dev/null\n@@ -1 +0,0 @@\n-old\n".into(), ..FakeReviewHost::default()};
        let router = follow_up_router(false, None, None);
        let base = test_base_ref();
        let ignored = GlobSet::empty();
        let context = crate::ReviewContext::default();
        let mut args = thread_args(&host, &router, "head", &base, &ignored, &context);
        args.previous_review_sha = Some("previous");
        let history = History {
            open: vec![
                posting(1, "previous", "a.rs"),
                posting(2, "previous", "b.rs"),
                posting(3, "head", "c.rs"),
                posting(4, "older", "d.rs"),
                posting(5, "older", "e.rs"),
                posting(6, "oldest", "f.rs"),
                posting(7, "excluded", ".env"),
            ],
            ..History::default()
        };
        let fixes = assess(
            &history,
            &args,
            &router,
            None,
            None,
            &Annotations::default(),
        )
        .await
        .expect("assessment");
        assert_eq!(fixes.len(), 1);
        assert!(matches!(
            fixes.get(&1),
            Some(EvaluationSource::Deterministic)
        ));
        assert_eq!(
            host.comparisons.lock().expect("comparisons").as_slice(),
            ["previous", "older", "oldest"]
        );
        assert_eq!(host.reads.load(Ordering::Relaxed), 0);
    }

    #[tokio::test]
    async fn relocation_requires_both_line_boundaries() {
        let host = FakeReviewHost::default();
        let router = Router::new();
        let base = test_base_ref();
        let ignored = GlobSet::empty();
        let context = crate::ReviewContext::default();
        let args = thread_args(&host, &router, "head", &base, &ignored, &context);
        for (line, expected) in [("prefix old", 1), ("old suffix", 1), ("old", 2)] {
            let mut finding = posting(1, "posted", "a.rs").finding;
            let mut cache = Contents::from([
                (("a.rs".into(), "posted".into()), Some("old".into())),
                (
                    ("a.rs".into(), "previous".into()),
                    Some(format!("first\n{line}\n")),
                ),
            ]);
            relocate(&mut cache, &args, &mut finding, "posted", "previous").await;
            assert_eq!(finding.line_start, expected);
        }
    }

    #[test]
    #[expect(
        clippy::expect_used,
        reason = "run thread operations under the local tracing subscriber"
    )]
    fn warn_when_either_native_operation_is_missing() {
        use tokio::runtime::Builder;
        let runtime = Builder::new_current_thread().build().expect("runtime");
        let router = Router::new();
        let base = test_base_ref();
        let ignored = GlobSet::empty();
        let context = crate::ReviewContext::default();
        assert_events(
            || {
                for (id, thread_replies, resolve_threads) in
                    [(1, false, true), (2, true, false), (3, true, true)]
                {
                    let host = FakeReviewHost {
                        capabilities: ar_forge::HostCapabilities {
                            thread_replies,
                            resolve_threads,
                            ..ar_forge::HostCapabilities::all()
                        },
                        ..FakeReviewHost::default()
                    };
                    let args = thread_args(&host, &router, "head", &base, &ignored, &context);
                    let _result = runtime.block_on(
                        posting(id, "previous", "a.rs").acknowledge_thread(&args, &mut false),
                    );
                }
            },
            "comment",
            &[(tracing::Level::WARN, "1"), (tracing::Level::WARN, "2")],
        );
    }
}
