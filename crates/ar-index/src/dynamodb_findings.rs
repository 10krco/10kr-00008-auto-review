//! Repository-partitioned finding state. Each marker item contains one entry
//! per posting review, since a forced rerun may publish the same marker.
#![expect(
    clippy::pattern_type_mismatch,
    reason = "Destructure borrowed enum variants without ref bindings, which clippy::ref_patterns forbids"
)]
use crate::findings::{
    rank, validate_embeddings, Candidate, Evaluation, EvaluationSource, Feedback, FeedbackVerb,
    Finding, FindingEmbedding, FindingKey, FindingPr, FindingStore, ReviewRun, StoredFinding,
    Verdict, FINDING_WINDOW,
};

use crate::sqlite_learnings::vec_f32_to_bytes;
use alloc::collections::BTreeMap;
use alloc::sync::Arc;
use async_trait::async_trait;
use core::fmt::Debug;
use core::mem::size_of_val;
use serde::{Deserialize, Serialize};
use sha2::{Digest as _, Sha256};
use sqlx::Error;

/// Four markers, four chronological items and one run at 400 KiB each
/// leave over 400 KiB for small control and retention keys under 4 MiB.
const BATCH: usize = 4;

/// Chronological item on a reverse query page. The outcome is the payload.
#[expect(
    clippy::exhaustive_structs,
    reason = "transport implementations supply all attributes"
)]
pub struct Recent {
    pub embedding: Option<Vec<u8>>,
    pub embedding_model: Option<String>,
    pub outcome: String,
    pub sk: String,
}

/// Compare-and-swap for a single table item. Missing payload denotes absence.
#[non_exhaustive]
pub struct Change {
    pub after: Option<String>,
    pub before: Option<String>,
    /// Only present on a new chronological item, never repeated on outcome edits.
    pub embedding: Option<FindingEmbedding>,
    pub pk: String,
    pub sk: String,
}

/// The store only needs key queries and atomic conditional writes.
#[async_trait]
pub trait DynamoDbFindingStoreClient: Send + Sync {
    /// All pages of a strongly consistent partition query, indexed by sort key.
    async fn query(
        &self,
        table: &str,
        pk: &str,
        prefix: &str,
    ) -> Result<BTreeMap<String, String>, Error>;
    /// One strongly consistent page of the newest repository postings and run headers.
    async fn recent(
        &self,
        table: &str,
        pk: &str,
        cursor: Option<&str>,
        limit: usize,
    ) -> Result<(Vec<Recent>, Option<String>), Error>;

    /// Commit all changes together. Return false for a failed comparison.
    async fn write(&self, table: &str, changes: Vec<Change>) -> Result<bool, Error>;
}

/// Durable finding state shared across invocations.
pub struct DynamoDbFindingStore {
    /// Transport including pagination and condition checks.
    client: Arc<dyn DynamoDbFindingStoreClient>,
    /// Operator-provisioned table.
    table: String,
}

/// A posted finding with the state needed to adjudicate concurrent updates.
#[derive(Serialize, Deserialize)]
struct Posting {
    /// Transient input for the initial write. Vectors are never serialized into marker JSON.
    #[serde(skip)]
    embedding: Option<FindingEmbedding>,
    /// Position within the posted review.
    position: usize,
    /// Absent on markers written before the chronological index existed.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    recent_key: Option<String>,
    /// Public projection of this posting.
    row: StoredFinding,
    /// Reserved heads, optionally with a cached judgment.
    slots: BTreeMap<String, Option<Evaluation>>,
    /// Author priority and timestamp of the winning reply.
    winner: Option<(bool, i64)>,
}

/// Values within a PR partition.
#[derive(Serialize, Deserialize)]
enum Item {
    /// Marker occurrences in different reviews.
    Findings(Vec<Posting>),
    /// Replies deduplicated per review.
    Replies(BTreeMap<u64, Feedback>),
    /// Revision serializing run registration, evaluations, reservations and purge.
    Revision(u64, Option<Observation>),
    /// Metadata for every posted review, including empty ones.
    Run(
        ReviewRun,
        Phase,
        #[serde(default, skip_serializing_if = "Option::is_none")] Option<String>,
    ),
}

/// A single atomic registration covers every run published by this revision.
#[derive(Serialize, Deserialize, Clone)]
struct Observation {
    /// Evaluated head.
    head: String,
    /// Previous observations still referenced by an evaluated posting.
    prior: BTreeMap<String, (String, u64)>,
    /// Corresponding PR state.
    state: String,
    /// Last eligible publication.
    through: u64,
}

/// Publish a complete run only after all its markers have been staged.
#[derive(Serialize, Deserialize, PartialEq, Eq)]
enum Phase {
    /// No longer visible, still indexed until cleanup completes.
    Deleting,
    /// Fully published.
    Published(u64),
    /// Retryable upload in progress.
    Staging([u8; 32], usize),
}

/// Scoped rows keyed by the complete sort key.
type Rows = BTreeMap<String, Item>;

impl DynamoDbFindingStore {
    /// Retry concurrent writes from fresh state. Cross-marker operations use
    /// a shared revision, read before the query to detect interleaved pages.
    async fn edit<T>(
        &self,
        pr: &FindingPr,
        target: Option<&FindingKey>,
        apply: impl Fn(&mut Rows) -> Result<T, Error> + Send + Sync,
    ) -> Result<T, Error> {
        const ATTEMPTS: usize = 8;
        for _ in 0..ATTEMPTS {
            let old = if let Some(key) = target {
                self.read_posting(pr, key).await?
            } else {
                self.snapshot(pr).await?
            };
            let mut rows = decode(&old)?;
            let result = apply(&mut rows)?;
            if target.is_none() {
                advance(&mut rows, pr);
            }
            let changes = diff(pr, old, &rows)?;
            if changes.is_empty() || self.client.write(&self.table, changes).await? {
                return Ok(result);
            }
        }
        Err(Error::Protocol(
            "concurrent DynamoDB findings edits did not settle".into(),
        ))
    }

    /// Construct a table store with an injectable client.
    #[inline]
    pub fn from_parts(
        client: Arc<dyn DynamoDbFindingStoreClient>,
        table: impl Into<String>,
    ) -> Self {
        Self {
            client,
            table: table.into(),
        }
    }
    /// Use the runtime's configured AWS client.
    #[inline]
    pub fn new(client: aws_sdk_dynamodb::Client, table: impl Into<String>) -> Self {
        Self::from_parts(Arc::new(client), table)
    }

    /// Query only the requested pull request.
    async fn read(&self, pr: &FindingPr) -> Result<BTreeMap<String, String>, Error> {
        self.client
            .query(&self.table, &partition(pr), &prefix(pr))
            .await
    }
    /// Binding comments and writing verdicts must not reread every other
    /// marker in the PR for each inline comment.
    async fn read_posting(
        &self,
        pr: &FindingPr,
        key: &FindingKey,
    ) -> Result<BTreeMap<String, String>, Error> {
        let mut items = BTreeMap::new();
        let pk = partition(pr);
        let base = prefix(pr);
        for sk in [
            format!("{base}RUN#{}", key.review_id),
            format!("{base}FINDING#{}", key.finding_id),
            format!("{base}STATE"),
        ] {
            if let Some(value) = self.client.query(&self.table, &pk, &sk).await?.remove(&sk) {
                items.insert(sk, value);
            }
        }
        Ok(items)
    }
    /// The STATE sort key comes after all markers and runs. Reject a
    /// paginated read that spans publication or retention of any batch.
    async fn snapshot(&self, pr: &FindingPr) -> Result<BTreeMap<String, String>, Error> {
        const RETRIES: usize = 8;
        let cursor = format!("{}STATE", prefix(pr));
        for _ in 0..RETRIES {
            let previous = self
                .client
                .query(&self.table, &partition(pr), &cursor)
                .await?
                .remove(&cursor);
            let items = self.read(pr).await?;
            if previous.as_ref() == items.get(&cursor) {
                return Ok(items);
            }
        }
        Err(Error::Protocol(
            "concurrent changes during DynamoDB findings query".into(),
        ))
    }
}
#[async_trait]
impl FindingStore for DynamoDbFindingStore {
    #[inline]
    async fn begin_evaluation(
        &self,
        pr: &FindingPr,
        head: &str,
        state: &str,
    ) -> Result<Vec<StoredFinding>, Error> {
        self.edit(pr, None, |rows| {
            observe(rows, pr, head, state);
            Ok(ordered(rows))
        })
        .await
    }
    #[inline]
    async fn dismissal_neighbours(
        &self,
        provider: &str,
        owner: &str,
        repo: &str,
        query: &[f32],
        model: &str,
        min_similarity: f32,
        max_age: i64,
        now: i64,
        limit: usize,
    ) -> Result<Vec<(String, u64, String, f32)>, Error> {
        let pk = format!("REPO#{provider}#{owner}/{repo}");
        let mut candidates = Vec::new();
        let mut cursor = None;
        let mut hidden = None;
        let mut remaining = FINDING_WINDOW;
        loop {
            let (page, next) = self
                .client
                .recent(&self.table, &pk, cursor.as_deref(), remaining)
                .await?;
            for item in page {
                if let Some(candidate) = candidate(item, &mut hidden, &mut remaining)? {
                    candidates.push(candidate);
                }
            }
            if next.is_none() || remaining == 0 {
                break;
            }
            cursor = next;
        }
        Ok(rank(
            candidates,
            query,
            model,
            min_similarity,
            max_age,
            now,
            limit,
        ))
    }
    #[inline]
    async fn findings_for_pr(&self, pr: &FindingPr) -> Result<Vec<StoredFinding>, Error> {
        Ok(ordered(&decode(&self.snapshot(pr).await?)?))
    }
    #[inline]
    async fn purge_older_than(&self, cutoff: i64) -> Result<u64, Error> {
        let runs = self.client.query(&self.table, "RUNS", "REPO#").await?;
        let mut total: u64 = 0;
        for (sort, value) in runs {
            let pr = serde_json::from_str(&value).map_err(invalid)?;
            let sk = sort
                .strip_prefix(&format!("{}#", partition(&pr)))
                .ok_or_else(|| invalid(()))?;
            // Skip recent runs before taking a full snapshot. purge_batch
            // repeats this check inside the conditional edit.
            let Some(payload) = self
                .client
                .query(&self.table, &partition(&pr), sk)
                .await?
                .remove(sk)
            else {
                continue;
            };
            let Item::Run(run, phase, _) = serde_json::from_str(&payload).map_err(invalid)? else {
                return Err(invalid(()));
            };
            if run.posted_at >= cutoff && phase != Phase::Deleting {
                continue;
            }
            loop {
                if let Some(deleted) = self
                    .edit(&pr, None, |rows| purge_batch(rows, sk, cutoff))
                    .await?
                {
                    total = total.saturating_add(u64::from(deleted));
                    break;
                }
            }
        }
        Ok(total)
    }
    #[inline]
    async fn record_addressed(
        &self,
        key: &FindingKey,
        source: EvaluationSource,
        at: i64,
        prior_final_head: Option<&str>,
    ) -> Result<(), sqlx::Error> {
        let pr = &key.pr;
        self.edit(pr, Some(key), |rows| {
            if observation(rows, pr, key.review_id).is_some_and(|obs| {
                obs.state == "merged" || Some(obs.head.as_str()) != prior_final_head
            }) {
                return Ok(());
            }
            if let Some(entry) = posting(rows, pr, key) {
                let row = &mut entry.row;
                if row.outcome_source.as_deref() != Some("feedback")
                    && row.pr_state_at_eval.as_deref() != Some("merged")
                    && row.final_head_sha.as_deref() == prior_final_head
                {
                    row.final_head_sha = None;
                    row.pr_state_at_eval = None;
                    row.outcome_reason = None;
                    row.outcome = "addressed".into();
                    row.outcome_source = Some(
                        match source {
                            EvaluationSource::Deterministic => "deterministic",
                            EvaluationSource::LlmJudge => "llm_judge",
                            EvaluationSource::Skipped => "skipped",
                        }
                        .into(),
                    );
                    row.outcome_at = Some(at);
                    advance(rows, pr);
                }
            }
            Ok(())
        })
        .await
    }

    #[inline]
    async fn record_embedded_findings(
        &self,
        run: &ReviewRun,
        findings: &[Finding],
        embeddings: &[FindingEmbedding],
    ) -> Result<(), Error> {
        validate_embeddings(findings, embeddings)?;
        let base = prefix(&run.pr);
        let Some(review_id) = run.review_id else {
            if !findings.is_empty() {
                return Err(invalid(()));
            }
            return self
                .edit(&run.pr, None, |rows| {
                    let version = revision(rows, &run.pr).0.saturating_add(1);
                    rows.insert(
                        format!("{base}RUN#summary#{version}"),
                        Item::Run(run.clone(), Phase::Published(version), None),
                    );
                    Ok(())
                })
                .await;
        };
        let run_key = format!("{base}RUN#{review_id}");
        // Keep every posting even if optional provider data would exceed
        // DynamoDB's 400 KiB item limit. Reserve 2 KiB + 1 KiB for both
        // keys and another KiB for attribute names and any future outcome.
        // Decide before staging so all batches use the same retry identity.
        let accepted = if embeddings.iter().any(|entry| {
            entry
                .embed_text
                .len()
                .saturating_add(entry.embedding_model.len())
                .saturating_add(size_of_val(entry.embedding.as_slice()))
                > 396 * 1024
        }) {
            tracing::warn!(
                "DynamoDB finding embedding too large, recording review without vectors"
            );
            &[]
        } else {
            embeddings
        };
        let digest = upload_digest(run, findings, accepted)?;
        let mut started = false;
        loop {
            let done = self
                .edit(&run.pr, None, |rows| {
                    // A retention pass can remove a staging run between
                    // batches. Only the current run knows its saved position.
                    let start = match rows.get(&run_key) {
                        Some(Item::Run(_, Phase::Published(_), _)) => return Ok(true),
                        Some(Item::Run(_, Phase::Staging(previous, count), _)) => {
                            if *previous != digest {
                                return Err(Error::Protocol(
                                    "mismatched DynamoDB review retry".into(),
                                ));
                            }
                            *count
                        }
                        Some(Item::Run(_, Phase::Deleting, _)) => {
                            return Err(Error::Protocol("review retention in progress".into()))
                        }
                        None if !started => 0,
                        _ => return Err(Error::Protocol("run purged during upload".into())),
                    };
                    let end = start.saturating_add(BATCH).min(findings.len());
                    let batch = findings.get(start..end).ok_or_else(|| invalid(()))?;
                    for (offset, finding) in batch.iter().enumerate() {
                        let position = start.saturating_add(offset);
                        let sk = format!("{base}FINDING#{}", finding.finding_id);
                        let Item::Findings(group) =
                            rows.entry(sk).or_insert_with(|| Item::Findings(Vec::new()))
                        else {
                            return Err(invalid(()));
                        };
                        if !group.iter().any(|entry| entry.row.review_id == review_id) {
                            group.push(pending(
                                run,
                                review_id,
                                finding,
                                position,
                                accepted.get(position),
                            ));
                        }
                    }
                    let phase = if end == findings.len() {
                        Phase::Published(revision(rows, &run.pr).0.saturating_add(1))
                    } else {
                        Phase::Staging(digest, end)
                    };
                    let header = (!findings.is_empty())
                        .then(|| format!("{}RUN", recent_prefix(run, review_id)));
                    rows.insert(run_key.clone(), Item::Run(run.clone(), phase, header));
                    Ok(end == findings.len())
                })
                .await?;
            if done {
                return Ok(());
            }
            started = true;
        }
    }
    #[inline]
    async fn record_feedback(&self, key: &FindingKey, feedback: &Feedback) -> Result<bool, Error> {
        let pr = &key.pr;
        let sk = format!(
            "{}FEEDBACK#{}#{}#{}",
            prefix(pr),
            key.finding_id,
            feedback.actor_login,
            feedback.verb.as_str()
        );
        self.edit(pr, None, |rows| {
            if posting(rows, pr, key).is_none() {
                return Ok(false);
            }
            let Item::Replies(replies) = rows
                .entry(sk.clone())
                .or_insert_with(|| Item::Replies(BTreeMap::new()))
            else {
                return Err(invalid(()));
            };
            if replies.contains_key(&key.review_id) {
                return Ok(false);
            }
            replies.insert(key.review_id, feedback.clone());
            let entry = posting(rows, pr, key).ok_or_else(|| invalid(()))?;
            let rank = (feedback.actor_is_author, feedback.created_at);
            if entry.winner.is_none_or(|prior| rank >= prior) {
                entry.winner = Some(rank);
                entry.row.outcome_source = Some("feedback".into());
                entry.row.outcome = match feedback.verb {
                    FeedbackVerb::Addressed => "addressed",
                    FeedbackVerb::Incorrect => "dismissed_incorrect",
                    FeedbackVerb::Wontfix => "dismissed_wont_fix",
                }
                .into();
                entry.row.outcome_at = Some(feedback.created_at);
                entry.row.outcome_reason.clone_from(&feedback.reason);
            }
            Ok(true)
        })
        .await
    }
    #[inline]
    async fn recorded_judgment_slots(&self, pr: &FindingPr) -> Result<usize, Error> {
        Ok(spent(&decode(&self.snapshot(pr).await?)?))
    }
    #[inline]
    async fn reserve_judgment(
        &self,
        key: &FindingKey,
        final_head_sha: &str,
        limit: usize,
    ) -> Result<bool, Error> {
        let pr = &key.pr;
        self.edit(pr, None, |rows| {
            if spent(rows) >= limit {
                return Ok(false);
            }
            let current =
                observation(rows, pr, key.review_id).map(|observed| observed.head.clone());
            let Some(entry) = posting(rows, pr, key) else {
                return Ok(false);
            };
            if entry.winner.is_some()
                || current.as_deref() != Some(final_head_sha)
                || entry.slots.contains_key(final_head_sha)
            {
                return Ok(false);
            }
            entry.slots.insert(final_head_sha.into(), None);
            Ok(true)
        })
        .await
    }
    #[inline]
    async fn set_comment_id(&self, key: &FindingKey, comment_id: u64) -> Result<(), Error> {
        let pr = &key.pr;
        self.edit(pr, Some(key), |rows| {
            if let Some(entry) = posting(rows, pr, key) {
                entry.row.comment_id = Some(comment_id);
            }
            Ok(())
        })
        .await
    }
    #[inline]
    async fn set_comment_signals(
        &self,
        row: &StoredFinding,
        reactions: Option<(u32, u32)>,
        resolved: Option<bool>,
    ) -> Result<(), Error> {
        let key = FindingKey {
            pr: row.pr.clone(),
            finding_id: row.finding.finding_id.clone(),
            review_id: row.review_id,
        };
        self.edit(&row.pr, Some(&key), |rows| {
            let current =
                observation(rows, &row.pr, key.review_id).map(|observed| observed.head.clone());
            let Some(entry) = posting(rows, &row.pr, &key) else {
                return Ok(());
            };
            if row.comment_id.is_none()
                || entry.row.comment_id != row.comment_id
                || (entry.winner.is_none() && current != row.final_head_sha)
            {
                return Ok(());
            }
            if let Some((positive, negative)) = reactions {
                entry.row.reactions_positive = positive;
                entry.row.reactions_negative = negative;
            }
            if resolved.is_some() {
                entry.row.thread_resolved = resolved;
            }
            advance(rows, &row.pr);
            Ok(())
        })
        .await
    }
    #[inline]
    async fn set_outcome_if_current(
        &self,
        key: &FindingKey,
        evaluation: &Evaluation,
        observed_final_head: Option<&str>,
    ) -> Result<(), Error> {
        let pr = &key.pr;
        self.edit(pr, Some(key), |rows| {
            let current = observation(rows, pr, key.review_id).cloned();
            if let Some(entry) = posting(rows, pr, key) {
                // Visible verdicts must conflict with even the first head
                // registration. A late reserved result only populates the
                // private cache and needs just the marker comparison.
                if evaluate(entry, evaluation, observed_final_head, current.as_ref()) {
                    advance(rows, pr);
                }
            }
            Ok(())
        })
        .await
    }
}
/// Partition for one provider repository.
fn partition(pr: &FindingPr) -> String {
    format!("REPO#{}#{}/{}", pr.provider, pr.owner, pr.repo)
}
/// Include the trailing delimiter even for numbers exceeding ten digits.
fn prefix(pr: &FindingPr) -> String {
    format!("PR#{:010}#", pr.pr_number)
}
/// Error without serializing review content into logs.
fn invalid(_: impl Debug) -> Error {
    Error::Protocol("invalid DynamoDB findings payload".into())
}

/// Decode a complete query.
fn decode(items: &BTreeMap<String, String>) -> Result<Rows, Error> {
    items
        .iter()
        .map(|(sort, value)| Ok((sort.clone(), serde_json::from_str(value).map_err(invalid)?)))
        .collect()
}

/// Keep incomplete uploads and interrupted purges out of all public reads.
fn published(rows: &Rows, pr: &FindingPr, id: u64) -> bool {
    matches!(
        rows.get(&format!("{}RUN#{id}", prefix(pr))),
        Some(Item::Run(_, Phase::Published(_), _))
    )
}

/// Produce public rows in submission order.
fn ordered(rows: &Rows) -> Vec<StoredFinding> {
    let mut postings: Vec<_> = rows
        .values()
        .filter_map(|value| {
            if let Item::Findings(entry) = value {
                Some(entry)
            } else {
                None
            }
        })
        .flatten()
        .filter(|entry| published(rows, &entry.row.pr, entry.row.review_id))
        .collect();
    postings.sort_by_key(|entry| (entry.row.posted_at, entry.row.review_id, entry.position));
    postings
        .into_iter()
        .map(|entry| {
            let mut row = entry.row.clone();
            if let Some(current) = observation(rows, &row.pr, row.review_id) {
                if let Some(head) = &row.final_head_sha {
                    if head == &current.head {
                        row.pr_state_at_eval = Some(current.state.clone());
                        return row;
                    }
                    if let Some((state, through)) = current.prior.get(head) {
                        if matches!(rows.get(&format!("{}RUN#{}", prefix(&row.pr), row.review_id)),
                            Some(Item::Run(_, Phase::Published(version), _)) if version <= through)
                        {
                            row.pr_state_at_eval = Some(state.clone());
                        }
                    }
                }
            }
            row
        })
        .collect()
}

/// Locate a single posting by both dimensions of its identity.
fn posting<'rows>(
    rows: &'rows mut Rows,
    pr: &FindingPr,
    key: &FindingKey,
) -> Option<&'rows mut Posting> {
    if !published(rows, pr, key.review_id) {
        return None;
    }
    let Item::Findings(group) =
        rows.get_mut(&format!("{}FINDING#{}", prefix(pr), key.finding_id))?
    else {
        return None;
    };
    group
        .iter_mut()
        .find(|entry| entry.row.review_id == key.review_id)
}

/// Count every reservation, including unfinished or stale judgments.
fn spent(rows: &Rows) -> usize {
    rows.values()
        .filter_map(|item| {
            if let Item::Findings(entry) = item {
                Some(entry)
            } else {
                None
            }
        })
        .flatten()
        .filter(|entry| published(rows, &entry.row.pr, entry.row.review_id))
        .map(|entry| entry.slots.len())
        .sum()
}

/// Keep a retention index in the same transaction as its run.
fn retention_index(run: &ReviewRun, sk: &str) -> Result<(String, String), Error> {
    let pr = &run.pr;
    let scope = partition(pr);
    let data = serde_json::to_string(pr).map_err(invalid)?;
    Ok((format!("{scope}#{sk}"), data))
}

/// Diff individual items. Compare the entire previous value on every write,
/// so even a feedback insertion racing an automatic evaluation forces a reread.
fn diff(
    pr: &FindingPr,
    mut old: BTreeMap<String, String>,
    rows: &Rows,
) -> Result<Vec<Change>, Error> {
    let pk = partition(pr);
    let mut changes = Vec::new();
    for (sk, value) in rows {
        let before = old.remove(sk);

        let after = serde_json::to_string(value).map_err(invalid)?;
        if before.as_ref() == Some(&after) {
            continue;
        }
        let previous = before
            .as_deref()
            .map(serde_json::from_str)
            .transpose()
            .map_err(invalid)?;
        project(&pk, previous.as_ref(), Some(value), &mut changes);
        if let (None, Item::Run(run, _, _)) = (before.as_ref(), value) {
            let (index_sk, data) = retention_index(run, sk)?;
            changes.push(Change {
                embedding: None,
                pk: "RUNS".into(),
                sk: index_sk,
                before: None,
                after: Some(data),
            });
        }
        changes.push(Change {
            embedding: None,
            pk: pk.clone(),
            sk: sk.clone(),
            before,
            after: Some(after),
        });
    }
    for (sk, before) in old {
        let previous = serde_json::from_str(&before).map_err(invalid)?;
        project(&pk, Some(&previous), None, &mut changes);
        if let Item::Run(run, _, _) = previous {
            let (index_sk, data) = retention_index(&run, &sk)?;
            changes.push(Change {
                embedding: None,
                pk: "RUNS".into(),
                sk: index_sk,
                before: Some(data),
                after: None,
            });
        }
        changes.push(Change {
            embedding: None,
            pk: pk.clone(),
            sk,
            before: Some(before),
            after: None,
        });
    }
    Ok(changes)
}

/// Start a new posting without inheriting an earlier review's feedback.
fn pending(
    run: &ReviewRun,
    review_id: u64,
    finding: &Finding,
    position: usize,
    embedding: Option<&FindingEmbedding>,
) -> Posting {
    Posting {
        embedding: embedding.cloned(),
        recent_key: Some(format!(
            "{}F{}",
            recent_prefix(run, review_id),
            finding.finding_id
        )),
        position,
        winner: None,
        slots: BTreeMap::new(),
        row: StoredFinding {
            pr: run.pr.clone(),
            review_id,
            posted_at: run.posted_at,
            head_sha: run.head_sha.clone(),
            finding: finding.clone(),
            comment_id: None,
            coordinate_version: 1,
            outcome: "pending".into(),
            final_head_sha: None,
            outcome_at: None,
            outcome_reason: None,
            outcome_source: None,
            pr_state_at_eval: None,
            reactions_negative: 0,
            reactions_positive: 0,
            thread_resolved: None,
        },
    }
}
/// Cache paid results by head even when a newer observation has superseded
/// the call. Feedback always owns the visible outcome.
fn evaluate(
    entry: &mut Posting,
    evaluation: &Evaluation,
    observed: Option<&str>,
    current: Option<&Observation>,
) -> bool {
    let head = evaluation.final_head_sha.as_str();
    if matches!(evaluation.outcome_source, EvaluationSource::LlmJudge) {
        if let Some(slot) = entry.slots.get_mut(head) {
            slot.get_or_insert_with(|| evaluation.clone());
        }
    }
    let row = &mut entry.row;
    let previous = row.final_head_sha.as_deref();
    let same = previous == Some(head);
    if row.outcome_source.as_deref() == Some("feedback")
        || current.is_some_and(|value| value.head != head)
        || (!same && previous != observed)
        || (same
            && (row.outcome_source.as_deref() == Some("llm_judge")
                || (matches!(evaluation.outcome_source, EvaluationSource::Deterministic)
                    && matches!(evaluation.outcome, Verdict::Unknown)
                    && (row.outcome_source.as_deref() == Some("skipped")
                        || matches!(row.outcome.as_str(), "pending" | "not_addressed")))))
    {
        return false;
    }
    if let Some(value) = current {
        row.pr_state_at_eval = Some(value.state.clone());
    } else if !same || row.pr_state_at_eval.is_none() {
        row.pr_state_at_eval = Some(evaluation.pr_state_at_eval.clone());
    } else { /* Retain the latest observed state. */
    }
    let result = entry
        .slots
        .get(head)
        .and_then(Option::as_ref)
        .unwrap_or(evaluation);
    row.outcome = match result.outcome {
        Verdict::Addressed => "addressed",
        Verdict::NotAddressed => "not_addressed",
        Verdict::Pending => "pending",
        Verdict::Unknown => "unknown",
    }
    .into();
    row.outcome_source = Some(
        match result.outcome_source {
            EvaluationSource::Deterministic => "deterministic",
            EvaluationSource::LlmJudge => "llm_judge",
            EvaluationSource::Skipped => "skipped",
        }
        .into(),
    );
    row.outcome_at = Some(result.outcome_at);
    row.outcome_reason.clone_from(&result.outcome_reason);
    row.final_head_sha = Some(head.into());
    true
}

/// Include the PR snapshot in this atomic write.
fn advance(rows: &mut Rows, pr: &FindingPr) {
    let (version, head) = revision(rows, pr);
    rows.insert(
        format!("{}STATE", prefix(pr)),
        Item::Revision(version.saturating_add(1), head.cloned()),
    );
}

/// Revision serializing cross-marker changes.
fn revision<'rows>(rows: &'rows Rows, pr: &FindingPr) -> (u64, Option<&'rows Observation>) {
    if let Some(Item::Revision(value, current)) = rows.get(&format!("{}STATE", prefix(pr))) {
        (*value, current.as_ref())
    } else {
        (0, None)
    }
}

/// Don't apply an older evaluation to newly published findings.
fn observation<'rows>(rows: &'rows Rows, pr: &FindingPr, id: u64) -> Option<&'rows Observation> {
    let Some(Item::Run(_, Phase::Published(version), _)) =
        rows.get(&format!("{}RUN#{id}", prefix(pr)))
    else {
        return None;
    };
    revision(rows, pr)
        .1
        .filter(|current| current.through >= *version)
}

/// A delayed close cannot downgrade an already-observed merge.
fn observe(rows: &mut Rows, pr: &FindingPr, requested_head: &str, requested_state: &str) {
    let (through, previous) = revision(rows, pr);
    let postings = ordered(rows);
    let merged = previous
        .filter(|value| value.state == "merged")
        .map(|value| value.head.clone())
        .or_else(|| {
            postings
                .iter()
                .find(|row| row.pr_state_at_eval.as_deref() == Some("merged"))?
                .final_head_sha
                .clone()
        });
    let (head, state) = match (requested_state, merged) {
        ("closed", Some(sha)) => (sha, String::from("merged")),
        _ => (requested_head.into(), requested_state.into()),
    };
    let mut prior = BTreeMap::new();
    if let Some(last) = previous {
        for old in postings.into_iter().filter_map(|row| row.final_head_sha) {
            if old == head {
                continue;
            }
            if old == last.head {
                prior.insert(old, (last.state.clone(), last.through));
                continue;
            }
            if let Some(saved) = last.prior.get(&old) {
                prior.insert(old, saved.clone());
            }
        }
    }
    rows.insert(
        format!("{}STATE", prefix(pr)),
        Item::Revision(
            through,
            Some(Observation {
                head,
                prior,
                state,
                through,
            }),
        ),
    );
}

/// Hide a run in the first transaction. Retain its index until the last
/// batch so a later purge resumes even after an interrupted invocation.
fn purge_batch(rows: &mut Rows, sk: &str, cutoff: i64) -> Result<Option<bool>, Error> {
    let Some(Item::Run(run, phase, _)) = rows.get_mut(sk) else {
        return Ok(Some(false));
    };
    if run.posted_at >= cutoff && *phase != Phase::Deleting {
        return Ok(Some(false));
    }
    *phase = Phase::Deleting;
    let Some(id) = run.review_id else {
        rows.remove(sk);
        return Ok(Some(true));
    };
    let mut count: usize = 0;
    rows.retain(|_, item| {
        if count >= BATCH {
            return true;
        }
        match item {
            Item::Findings(group) => {
                let old = group.len();
                group.retain(|entry| entry.row.review_id != id);
                count = count.saturating_add(usize::from(group.len() != old));
                !group.is_empty()
            }
            Item::Replies(replies) => {
                count = count.saturating_add(usize::from(replies.remove(&id).is_some()));
                !replies.is_empty()
            }
            Item::Run(_, _, _) | Item::Revision(_, _) => true,
        }
    });
    if count >= BATCH {
        return Ok(None);
    }
    rows.remove(sk).ok_or_else(|| invalid(()))?;
    Ok(Some(true))
}

/// Run headers sort before their markers in descending order, even across pages.
fn candidate(
    item: Recent,
    hidden: &mut Option<(i64, u64, u64)>,
    remaining: &mut usize,
) -> Result<Option<Candidate>, Error> {
    let mut parts = item.sk.splitn(5, '#');
    if parts.next() != Some("RECENT") {
        return Err(invalid(()));
    }
    let mut number = || {
        parts
            .next()
            .ok_or_else(|| invalid(()))?
            .parse::<u64>()
            .map_err(invalid)
    };
    let posted_at = i64::MIN
        .checked_add_unsigned(number()?)
        .ok_or_else(|| invalid(()))?;
    let pr_number = number()?;
    let run = (posted_at, pr_number, number()?);
    let suffix = parts.next().ok_or_else(|| invalid(()))?;
    if suffix == "RUN" {
        *hidden = (item.outcome != "published").then_some(run);
        return Ok(None);
    }
    // Budget postings before filtering. A staged upload can span many pages.
    *remaining = remaining.saturating_sub(1);
    if *hidden == Some(run) {
        return Ok(None);
    }
    Ok(Some(Candidate {
        finding_id: suffix.strip_prefix('F').ok_or_else(|| invalid(()))?.into(),
        pr_number,
        posted_at,
        outcome: item.outcome,
        embedding_model: item.embedding_model,
        embedding: item.embedding,
    }))
}

/// An unsigned offset and fixed widths preserve the SQL ordering, including
/// timestamps before 1970. RUN sorts before F... on a descending query.
fn recent_prefix(run: &ReviewRun, review_id: u64) -> String {
    format!(
        "RECENT#{:020}#{:020}#{review_id:020}#",
        run.posted_at.abs_diff(i64::MIN),
        run.pr.pr_number
    )
}

/// Only project the outcome. Identity lives in the sort key, while the
/// marker remains authoritative for all decisions, comparisons and feedback.
fn projections(item: Option<&Item>) -> BTreeMap<&str, (&str, Option<&FindingEmbedding>)> {
    match item {
        Some(Item::Findings(postings)) => postings
            .iter()
            .filter_map(|entry| {
                Some((
                    entry.recent_key.as_deref()?,
                    (entry.row.outcome.as_str(), entry.embedding.as_ref()),
                ))
            })
            .collect(),
        Some(Item::Run(_, phase, Some(key))) => {
            let status = match phase {
                Phase::Published(_) => "published",
                Phase::Staging(_, _) => "staging",
                Phase::Deleting => "deleting",
            };
            BTreeMap::from([(key.as_str(), (status, None))])
        }
        _ => BTreeMap::new(),
    }
}

/// Derive both sides from the conditional marker or run edit. This handles
/// every outcome writer, repeated markers and partial removal in one place.
fn project(pk: &str, old: Option<&Item>, new: Option<&Item>, changes: &mut Vec<Change>) {
    let mut previous = projections(old);
    for (key, (outcome, embedding)) in projections(new) {
        let before = previous.remove(key).map(|value| value.0);
        if before != Some(outcome) {
            changes.push(Change {
                pk: pk.into(),
                sk: key.into(),
                before: before.map(String::from),
                after: Some(outcome.into()),
                embedding: embedding.cloned(),
            });
        }
    }
    for (key, (outcome, _)) in previous {
        changes.push(Change {
            pk: pk.into(),
            sk: key.into(),
            before: Some(outcome.into()),
            after: None,
            embedding: None,
        });
    }
}

/// Keep the original digest for unembedded uploads. Fixed-size digests separate
/// fields and postings so retries must carry the same ordered batch.
fn upload_digest(
    run: &ReviewRun,
    findings: &[Finding],
    embeddings: &[FindingEmbedding],
) -> Result<[u8; 32], Error> {
    let mut hash = Sha256::new();
    hash.update(serde_json::to_vec(&(run, findings)).map_err(invalid)?);
    for entry in embeddings {
        let bytes = vec_f32_to_bytes(&entry.embedding);
        for field in [
            entry.embed_text.as_bytes(),
            entry.embedding_model.as_bytes(),
            bytes.as_slice(),
        ] {
            hash.update(Sha256::digest(field));
        }
    }
    Ok(hash.finalize().into())
}
