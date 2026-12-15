//! State for posted findings, separate from incremental review history.
use async_trait::async_trait;
use std::path::{Path, PathBuf};

use crate::{embed::cosine_similarity, sqlite_learnings::bytes_to_vec_f32};
use core::mem::size_of_val;
/// Bound the candidate window before applying model or outcome filters.
#[expect(clippy::pub_with_shorthand, reason = "shared between finding backends")]
pub(crate) const FINDING_WINDOW: usize = 5000;

/// Source of an automated verdict.
#[derive(serde::Serialize, serde::Deserialize, Clone, Copy, Debug, sqlx::Type)]
#[sqlx(rename_all = "snake_case")]
pub enum EvaluationSource {
    Deterministic,
    LlmJudge,
    /// No model judgment attempted because evidence or allowance was missing.
    Skipped,
}

/// Supported feedback replies.
#[derive(serde::Serialize, serde::Deserialize, Clone, Copy, Debug, PartialEq, Eq, sqlx::Type)]
#[sqlx(rename_all = "snake_case")]
pub enum FeedbackVerb {
    Addressed,
    Incorrect,
    Wontfix,
}

impl FeedbackVerb {
    /// Canonical chat spelling and stored value.
    #[inline]
    #[must_use = "the spelling is returned without side effects"]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Addressed => "addressed",
            Self::Incorrect => "incorrect",
            Self::Wontfix => "wontfix",
        }
    }
}

/// Automated verdicts. Human dismissals require a feedback record.
#[derive(serde::Serialize, serde::Deserialize, Clone, Copy, Debug, sqlx::Type)]
#[sqlx(rename_all = "snake_case")]
pub enum Verdict {
    Addressed,
    NotAddressed,
    Pending,
    Unknown,
}

/// Only fields needed for feedback matching. Keep full finding text out of reads.
#[derive(sqlx::FromRow)]
#[expect(
    clippy::exhaustive_structs,
    reason = "finding stores construct the complete input by name"
)]
pub struct Candidate {
    /// Little-endian f32 components.
    pub embedding: Option<Vec<u8>>,
    /// Model used for the vector.
    pub embedding_model: Option<String>,
    /// Stable marker.
    pub finding_id: String,
    /// Ranking considers `addressed`, `dismissed_wont_fix` and `dismissed_incorrect`.
    pub outcome: String,
    /// Unix seconds.
    pub posted_at: i64,
    /// Originating pull request.
    pub pr_number: u64,
}

/// Automatic assessment. Feedback is written separately.
#[derive(serde::Serialize, serde::Deserialize, Clone, Debug)]
#[expect(
    clippy::exhaustive_structs,
    reason = "cross-crate callers construct the complete input by name"
)]
pub struct Evaluation {
    pub final_head_sha: String,
    pub outcome: Verdict,
    pub outcome_at: i64,
    pub outcome_reason: Option<String>,
    pub outcome_source: EvaluationSource,
    pub pr_state_at_eval: String,
}

/// A human reply and its provenance.
#[derive(serde::Serialize, serde::Deserialize, Clone, Debug)]
#[expect(
    clippy::exhaustive_structs,
    reason = "cross-crate callers construct the complete input by name"
)]
pub struct Feedback {
    pub actor_is_author: bool,
    pub actor_login: String,
    pub created_at: i64,
    pub reason: Option<String>,
    pub source_comment_id: u64,
    pub verb: FeedbackVerb,
}

/// One inline finding as submitted, before any evaluation.
#[derive(serde::Serialize, serde::Deserialize, Clone, Debug, sqlx::FromRow)]
#[expect(
    clippy::exhaustive_structs,
    reason = "cross-crate callers construct the complete input by name"
)]
pub struct Finding {
    pub category: String,
    pub finding_id: String,
    pub fp_anchor: String,
    pub fp_text: String,
    pub line_end: Option<u32>,
    pub line_start: u32,
    pub message_excerpt: String,
    pub path: String,
    pub severity: String,
    pub title: String,
}

/// A marker may repeat in a forced rerun of the same head.
#[derive(Debug)]
#[expect(
    clippy::exhaustive_structs,
    reason = "cross-crate callers construct the complete input by name"
)]
pub struct FindingKey {
    pub finding_id: String,
    pub pr: FindingPr,
    pub review_id: u64,
}

/// Provider-scoped pull request identity.
#[derive(serde::Serialize, serde::Deserialize, Clone, Debug, sqlx::FromRow)]
#[expect(
    clippy::exhaustive_structs,
    reason = "cross-crate callers construct the complete input by name"
)]
pub struct FindingPr {
    pub owner: String,
    pub pr_number: u64,
    pub provider: String,
    pub repo: String,
}

/// Usage and posting metadata for a single successful review.
#[derive(serde::Serialize, serde::Deserialize, Clone, Debug)]
#[expect(
    clippy::exhaustive_structs,
    reason = "cross-crate callers construct the complete input by name"
)]
pub struct ReviewRun {
    pub cost_usd: f64,
    pub errors: u32,
    /// Withheld before verification and disclosed separately from posted findings.
    #[serde(default)]
    pub feedback_suppressed: u32,
    pub findings_posted: u32,
    pub head_sha: String,
    pub incremental: bool,
    pub notes: u32,
    pub posted_at: i64,
    pub pr: FindingPr,
    /// None for a summary-only run without a forge review.
    pub review_id: Option<u64>,
    pub verifier_dropped: u32,
    pub warnings: u32,
}

/// Posted identity, review context and the current evaluation.
#[derive(serde::Serialize, serde::Deserialize, Clone, Debug, sqlx::FromRow)]
#[non_exhaustive]
pub struct StoredFinding {
    pub comment_id: Option<u64>,
    /// Version 1 stores posted-head coordinates. Earlier rows may use either side.
    #[sqlx(default)]
    pub coordinate_version: u32,
    pub final_head_sha: Option<String>,
    #[sqlx(flatten)]
    pub finding: Finding,
    pub head_sha: String,
    pub outcome: String,
    pub outcome_at: Option<i64>,
    pub outcome_reason: Option<String>,
    pub outcome_source: Option<String>,
    pub posted_at: i64,
    #[sqlx(flatten)]
    pub pr: FindingPr,
    pub pr_state_at_eval: Option<String>,
    pub reactions_negative: u32,
    pub reactions_positive: u32,
    pub review_id: u64,
    pub thread_resolved: Option<bool>,
}

/// Model input and output for one posted finding.
#[derive(Clone, Debug, PartialEq)]
#[expect(
    clippy::exhaustive_structs,
    reason = "constructed by the review pipeline"
)]
pub struct FindingEmbedding {
    pub embed_text: String,
    pub embedding: Vec<f32>,
    pub embedding_model: String,
}

/// State shared by review dispatch and operator maintenance.
#[async_trait]
pub trait FindingStore: Send + Sync {
    /// Register state and snapshot findings atomically before external work.
    /// A later evaluation of the same head owns its state, even if an older
    /// model response arrives last.
    async fn begin_evaluation(
        &self,
        pr: &FindingPr,
        head: &str,
        state: &str,
    ) -> Result<Vec<StoredFinding>, sqlx::Error>;
    /// Load the newest repository postings once for comparison across a review.
    async fn dismissal_history(
        &self,
        provider: &str,
        owner: &str,
        repo: &str,
    ) -> Result<DismissalHistory, sqlx::Error>;

    /// Rank addressed and explicitly dismissed postings in the newest 5,000
    /// repository findings. Age is measured from posting, in Unix seconds,
    /// with an exclusive upper bound. Return ID, PR, outcome and cosine score.
    #[expect(
        clippy::too_many_arguments,
        reason = "explicit repository and similarity query parameters"
    )]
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
    ) -> Result<Vec<(String, u64, String, f32)>, sqlx::Error> {
        let history = self.dismissal_history(provider, owner, repo).await?;
        Ok(history.rank(query, model, min_similarity, max_age, now, limit))
    }
    /// Return only this provider and PR, in posting order.
    async fn findings_for_pr(&self, pr: &FindingPr) -> Result<Vec<StoredFinding>, sqlx::Error>;
    /// Remove runs and their findings and feedback strictly before the Unix cutoff.
    async fn purge_older_than(&self, cutoff: i64) -> Result<u64, sqlx::Error>;
    /// Record a provisional fix without consuming a close-time evaluation or overriding feedback.
    async fn record_addressed(
        &self,
        key: &FindingKey,
        source: EvaluationSource,
        at: i64,
        prior_final_head: Option<&str>,
    ) -> Result<(), sqlx::Error>;
    /// Atomically persist a review and its embeddings in finding order.
    /// An empty embedding slice means embedding was disabled or unavailable.
    async fn record_embedded_findings(
        &self,
        run: &ReviewRun,
        findings: &[Finding],
        embeddings: &[FindingEmbedding],
    ) -> Result<(), sqlx::Error>;
    /// Insert only for this provider and PR. Return true only for a new reply. Author replies outrank other actors.
    async fn record_feedback(
        &self,
        key: &FindingKey,
        feedback: &Feedback,
    ) -> Result<bool, sqlx::Error>;
    /// Record the run and its pending findings atomically, preserving state on retries.
    #[inline]
    async fn record_findings(
        &self,
        run: &ReviewRun,
        findings: &[Finding],
    ) -> Result<(), sqlx::Error> {
        self.record_embedded_findings(run, findings, &[]).await
    }
    /// Record a run without inline findings.
    #[inline]
    async fn record_run(&self, run: &ReviewRun) -> Result<(), sqlx::Error> {
        self.record_findings(run, &[]).await
    }
    /// Count spent slots for work planning. Only a reservation authorizes a call.
    async fn recorded_judgment_slots(&self, pr: &FindingPr) -> Result<usize, sqlx::Error>;
    /// Reserve only for the latest head registered by `begin_evaluation`.
    /// A reservation survives
    /// feedback and process failure until the finding itself expires.
    async fn reserve_judgment(
        &self,
        key: &FindingKey,
        final_head_sha: &str,
        limit: usize,
    ) -> Result<bool, sqlx::Error>;
    /// Bind an inline comment to a posted marker.
    async fn set_comment_id(&self, key: &FindingKey, comment_id: u64) -> Result<(), sqlx::Error>;
    /// Refresh observations without changing the verdict. Missing observations retain their previous values.
    async fn set_comment_signals(
        &self,
        row: &StoredFinding,
        reactions: Option<(u32, u32)>,
        resolved: Option<bool>,
    ) -> Result<(), sqlx::Error>;
    /// Set the first automatic outcome or update one on the same head.
    #[inline]
    async fn set_outcome(
        &self,
        key: &FindingKey,
        evaluation: &Evaluation,
    ) -> Result<(), sqlx::Error> {
        self.set_outcome_if_current(key, evaluation, None).await
    }
    /// Change heads only when the stored SHA is still the one observed
    /// before comparison and no other head has superseded this request.
    /// Preserve feedback and same-head judgments.
    async fn set_outcome_if_current(
        &self,
        key: &FindingKey,
        evaluation: &Evaluation,
        observed_final_head: Option<&str>,
    ) -> Result<(), sqlx::Error>;
}

/// Bounded provider and repository history for one or more similarity queries.
pub struct DismissalHistory(Vec<Candidate>);

impl DismissalHistory {
    /// Keep the first 5,000 postings from a single repository, newest first.
    /// Supply rows in that order before filtering on model, outcome or age.
    #[inline]
    #[must_use = "rank the history against candidate embeddings"]
    pub fn new(mut rows: Vec<Candidate>) -> Self {
        rows.truncate(FINDING_WINDOW);
        Self(rows)
    }

    /// Rank explicit dismissals and addressed findings. Ties stay newest first.
    #[inline]
    #[must_use = "use the ranked matches for the decision"]
    pub fn rank(
        &self,
        query: &[f32],
        model: &str,
        min_similarity: f32,
        max_age: i64,
        now: i64,
        limit: usize,
    ) -> Vec<(String, u64, String, f32)> {
        if limit == 0 || !query.iter().any(|&component| component != 0.0) {
            return Vec::new();
        }
        let mut matches: Vec<_> = self
            .0
            .iter()
            .filter_map(|row| {
                if row.embedding_model.as_deref() != Some(model)
                    || !matches!(
                        row.outcome.as_str(),
                        "addressed" | "dismissed_wont_fix" | "dismissed_incorrect"
                    )
                    || !(0..max_age).contains(&now.saturating_sub(row.posted_at))
                {
                    return None;
                }
                let bytes = row.embedding.as_deref()?;
                if bytes.len() != size_of_val(query) {
                    return None;
                }
                let vector = bytes_to_vec_f32(bytes);
                if !vector.iter().any(|&component| component != 0.0) {
                    return None;
                }
                let score = cosine_similarity(query, &vector);
                (score.is_finite() && score >= min_similarity).then(|| {
                    (
                        row.finding_id.clone(),
                        row.pr_number,
                        row.outcome.clone(),
                        score,
                    )
                })
            })
            .collect();
        matches.sort_by(|left, right| right.3.total_cmp(&left.3));
        matches.truncate(limit);
        matches
    }
}

/// Reject incomplete batches before writing any part of a review.
#[expect(clippy::pub_with_shorthand, reason = "shared between finding backends")]
pub(crate) fn validate_embeddings(
    findings: &[Finding],
    embeddings: &[FindingEmbedding],
) -> Result<(), sqlx::Error> {
    if !embeddings.is_empty() && embeddings.len() != findings.len() {
        return Err(sqlx::Error::Protocol(
            "incomplete finding embedding batch".into(),
        ));
    }
    Ok(())
}

/// Use a sibling of the history database unless explicitly configured.
/// An ephemeral history has no directory, so inherit its opt-out.
#[inline]
#[must_use = "select the same backing for dispatch and purge"]
pub fn resolve_findings_path(history: &Path, configured: Option<&str>) -> Option<PathBuf> {
    let path = match configured.map(str::trim).filter(|value| !value.is_empty()) {
        Some(value) => PathBuf::from(value),
        None if history == Path::new(":memory:") => return None,
        None => history.with_file_name("findings.db"),
    };
    (path != Path::new(":memory:")).then_some(path)
}
