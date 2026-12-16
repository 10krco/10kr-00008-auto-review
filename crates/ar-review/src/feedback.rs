//! Evaluate repository feedback before verification.
use crate::mapping::{overflow_cell, PostedFinding};
use crate::pipeline::router_with_usage_log;
use crate::review_core::ReviewDraft;
use crate::scope::PrScope;
use crate::summary::REVIEW_BODY_MAX_BYTES;
use ar_index::findings::{FindingEmbedding, FindingStore};
use ar_llm::{ModelTier, Router};
use ar_prompts::{FindingCategory, ReviewFinding, ReviewSeverity};
use core::time::Duration;
use std::collections::HashSet;
use std::time::SystemTime;
use tokio::task::yield_now;
use tokio::time::timeout;

/// Operator-only thresholds. The repository can opt out of the stage.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Policy {
    /// Exclusive upper bound in seconds.
    max_age: i64,
    /// Lower bound for dismissals and veto threshold for addressed matches.
    min_matches: usize,
    /// Configured operator mode.
    mode: &'static str,
    /// Inclusive lower bound on cosine similarity.
    similarity: f32,
}

// Construction excludes NaN.
impl Eq for Policy {}

impl Default for Policy {
    #[inline]
    fn default() -> Self {
        Self {
            max_age: 15_552_000,
            min_matches: 3,
            mode: "shadow",
            similarity: 0.85,
        }
    }
}

impl Policy {
    /// Apply operator overrides, preserving defaults for absent values.
    ///
    /// # Errors
    ///
    /// Names the invalid operator setting and its expected range.
    #[inline]
    pub fn configured(
        mode: Option<&str>,
        similarity: Option<f32>,
        min_matches: Option<usize>,
        days: Option<i64>,
    ) -> Result<Self, &'static str> {
        let mut policy = Self {
            mode: match mode {
                None | Some("shadow") => "shadow",
                Some("off") => "off",
                Some("enforce") => "enforce",
                Some(_) => return Err("AR_FEEDBACK_SUPPRESSION must be off, shadow or enforce"),
            },
            ..Self::default()
        };
        if let Some(value) = similarity {
            if !(0.0..=1.0).contains(&value) {
                return Err("AR_FEEDBACK_SIMILARITY must be between 0 and 1");
            }
            policy.similarity = value;
        }
        if let Some(matches) = min_matches {
            if matches == 0 {
                return Err("AR_FEEDBACK_MIN_MATCHES must be positive");
            }
            policy.min_matches = matches;
        }
        if let Some(age) = days {
            policy.max_age = age.checked_mul(86_400).filter(|seconds| *seconds > 0)
                .ok_or("AR_FEEDBACK_MAX_AGE_DAYS must be a positive number of days representable in seconds")?;
        }
        Ok(policy)
    }

    /// Configured mode, or the reason the stage is unavailable.
    #[inline]
    #[must_use = "report the mode in the runtime snapshot"]
    pub const fn mode(self, embedding: bool) -> &'static str {
        if embedding {
            self.mode
        } else {
            "unavailable_no_embedding_tier"
        }
    }

    /// Skip feedback decisions while keeping posted vectors.
    #[inline]
    #[must_use = "use the returned policy for the review"]
    pub fn off() -> Self {
        Self {
            mode: "off",
            ..Self::default()
        }
    }
}

/// Finding ID, PR number, stored outcome and cosine similarity, in descending score order.
type Neighbour = (String, u64, String, f32);

/// Evidence for a single candidate after the severity floor.
#[derive(Debug, PartialEq, Eq)]
enum Decision {
    /// Preserve the candidate.
    Keep,
    /// Record the qualifying evidence.
    Suppress {
        /// Similar addressed findings.
        addressed: usize,
        /// Explicit negative outcomes.
        dismissed: usize,
        /// PRs containing those dismissals.
        distinct_prs: usize,
    },
}

/// The presence of a batch records an attempt, including failures. Never retry at publication.
#[derive(Clone, Debug, Default)]
#[non_exhaustive]
pub struct Batch {
    /// Include the optional batch in stored spend, outside the published cost footer.
    cost: f64,
    /// Complete collapsed section for summary and fallback publication.
    disclosure: String,
    /// Candidates actually removed before verification.
    suppressed: usize,
    /// Validated input/vector associations.
    vectors: Vec<FindingEmbedding>,
    /// Shadow decisions made before verification.
    would_suppress: usize,
}

impl Batch {
    /// Resolve by input because verification, ranking and deduplication can reorder findings.
    fn attach(&self, texts: &[String], posted: &mut [PostedFinding]) {
        if texts.len() == posted.len() {
            for (finding, text) in posted.iter_mut().zip(texts) {
                finding.embedding = self
                    .vectors
                    .iter()
                    .find(|item| item.embed_text == *text)
                    .cloned();
            }
        }
    }

    /// The full section, or an empty string when nothing was withheld.
    pub(crate) fn disclosure(batch: Option<&Self>) -> &str {
        batch.map_or("", |item| item.disclosure.as_str())
    }

    /// Obtain a batch from the configured tier. Fail open without logging provider payloads.
    async fn embed(llm: &Router, texts: &[String]) -> Self {
        let mut batch = Self::default();
        let Ok(provider) = llm.provider(ModelTier::Embedding) else {
            return batch;
        };
        if texts.is_empty() {
            return batch;
        }
        let (embedder, usage) = router_with_usage_log(llm);
        let Ok(Ok(vectors)) = timeout(
            Duration::from_secs(5),
            embedder.embed(ModelTier::Embedding, texts),
        )
        .await
        else {
            // Provider errors may include private request or response text.
            tracing::warn!("finding embedding failed, continuing review without vectors");
            return batch;
        };
        // Include the batch in stored spend without editing the published cost footer.
        if let Ok(entries) = usage.lock() {
            if let Some(entry) = entries.last() {
                batch.cost = llm
                    .prices()
                    .estimate_call_usd(entry.0, &entry.1, &entry.2, entry.3, entry.4)
                    .unwrap_or_default();
            }
        }
        // A missing vector could shift every subsequent association.
        let dimensions = vectors.first().map_or(0, Vec::len);
        if vectors.len() != texts.len()
            || dimensions == 0
            || vectors.iter().any(|vector| {
                vector.len() != dimensions || vector.iter().any(|value| !value.is_finite())
            })
        {
            tracing::warn!("invalid finding embedding batch, continuing review without vectors");
            return batch;
        }
        let model = provider.embedding_model_name();

        batch.vectors = texts
            .iter()
            .cloned()
            .zip(vectors)
            .map(|(embed_text, embedding)| FindingEmbedding {
                embed_text,
                embedding,
                embedding_model: model.clone(),
            })
            .collect();
        batch
    }

    /// Remove only candidates with room for a complete disclosure. The 32 KiB
    /// body also needs space for the verdict, metadata checks and cost footer.
    fn enforce(
        &mut self,
        candidates: &mut Vec<ReviewFinding>,
        decisions: Vec<Decision>,
        (scope, paths): (&PrScope<'_>, &[String]),
    ) {
        let budget = disclosure_budget(candidates);
        let mut remaining = decisions.into_iter();
        let mut rows = String::new();
        candidates.retain(|candidate| {
            let Some(Decision::Suppress { addressed, dismissed, distinct_prs }) = remaining.next() else {
                return true;
            };
            // Disclosure is publication. Apply the same patch and changed-path
            // checks as the final review, including the empty-list fallback.
            if !scope.contains_finding(candidate)
                || (!paths.is_empty() && !paths.contains(&candidate.path))
            {
                return true;
            }
            let severity = match candidate.severity {
                ReviewSeverity::Error => return true,
                ReviewSeverity::Warning => "warning",
                ReviewSeverity::Note => "note",
            };
            let path = overflow_cell(&candidate.path);
            let line = candidate.line_start;
            let excerpt = overflow_cell(&candidate.message.chars().take(160).collect::<String>());
            let row = format!("- {severity} | {path}:{line} | {excerpt} | {dismissed} dismissed on {distinct_prs} PRs, {addressed} addressed\n");
            if rows.len().saturating_add(row.len()) > budget {
                return true;
            }
            rows.push_str(&row);
            self.suppressed = self.suppressed.saturating_add(1);
            false
        });
        if self.suppressed > 0 {
            self.disclosure = format!("\n\n<details><summary>auto-review held back {} findings that closely match feedback this repository dismissed before</summary>\n\n{rows}\n</details>", self.suppressed);
        }
    }

    /// Attach vectors once, embedding only posted findings when calibration was skipped.
    #[expect(
        clippy::float_arithmetic,
        reason = "include the batch in the stored total"
    )]
    pub(crate) async fn finish(
        draft: &ReviewDraft,
        router: &Router,
        texts: &[String],
        posted: &mut [PostedFinding],
        total: &mut f64,
    ) {
        let batch = match draft.feedback.as_ref() {
            Some(batch) => batch,
            None => &Self::embed(router, texts).await,
        };
        batch.attach(texts, posted);
        *total += batch.cost;
    }

    /// Number actually withheld and disclosed.
    pub(crate) const fn suppressed(&self) -> usize {
        self.suppressed
    }

    /// Number of qualifying candidates before verification.
    pub(crate) const fn would_suppress(&self) -> usize {
        self.would_suppress
    }
}

/// Inputs available only for hosted reviews with a findings store.
#[expect(
    clippy::pub_with_shorthand,
    reason = "rustfmt normalizes crate visibility to pub(crate)"
)]
pub(crate) struct History<'run> {
    /// Budget-scoped router without review footer collectors.
    pub llm: &'run Router,
    /// Repository owner.
    pub owner: &'run str,
    /// PR being reviewed.
    pub pr_number: u64,
    /// Forge namespace.
    pub provider: &'run str,
    /// Repository name.
    pub repo: &'run str,
    /// Provider-scoped feedback.
    pub store: &'run dyn FindingStore,
}

impl History<'_> {
    /// Compare in candidate order and fail open on any unfinished suffix.
    pub(crate) async fn apply(
        &self,
        candidates: &mut Vec<ReviewFinding>,
        policy: Policy,
        scope: (&PrScope<'_>, &[String]),
    ) -> Option<Batch> {
        if policy.mode == "off" {
            return None;
        }
        if self.llm.budget_error().is_some() {
            return Some(Batch::default());
        }
        // Preserve the post-publication charge's independence from the verdict.
        let texts = candidates.iter().map(embedding_text).collect::<Vec<_>>();
        let mut batch = Batch::embed(&self.llm.for_review(None, None), &texts).await;
        let now = SystemTime::now()
            .duration_since(SystemTime::UNIX_EPOCH)
            .map_or(0, |duration| duration.as_secs().cast_signed());
        let mut decisions = Vec::new();
        if timeout(
            Duration::from_secs(5),
            self.compare(candidates, policy, now, &mut batch, &mut decisions),
        )
        .await
        .is_err()
        {
            tracing::warn!("feedback lookup deadline reached, skipping remaining comparisons");
        }
        if policy.mode == "enforce" {
            batch.enforce(candidates, decisions, scope);
        }
        Some(batch)
    }

    /// Share the lookup deadline across candidates and retain completed observations.
    async fn compare(
        &self,
        candidates: &[ReviewFinding],
        policy: Policy,
        now: i64,
        batch: &mut Batch,
        decisions: &mut Vec<Decision>,
    ) {
        if batch.vectors.is_empty() || candidates.iter().all(protected) {
            return;
        }
        let Ok(history) = self
            .store
            .dismissal_history(self.provider, self.owner, self.repo)
            .await
        else {
            tracing::warn!("feedback lookup failed, continuing without a decision");
            return;
        };
        for (candidate, vector) in candidates.iter().zip(&batch.vectors) {
            if protected(candidate) {
                decisions.push(Decision::Keep);
                continue;
            }
            // Let the shared deadline interrupt scoring between candidates.
            yield_now().await;
            let neighbours = history.rank(
                &vector.embedding,
                &vector.embedding_model,
                policy.similarity,
                policy.max_age,
                now,
                usize::MAX,
            );
            let decision = decide_suppression(candidate, &neighbours, policy);
            if policy.mode == "enforce" {
                decisions.push(decision);
                continue;
            }
            if let Decision::Suppress {
                addressed,
                dismissed,
                distinct_prs,
            } = decision
            {
                batch.would_suppress = batch.would_suppress.saturating_add(1);
                tracing::info!(
                    provider = ?self.provider,
                    owner = ?self.owner,
                    repo = ?self.repo,
                    pr_number = self.pr_number,
                    path = ?candidate.path,
                    line_start = candidate.line_start,
                    top_similarity = neighbours.first().map(|item| item.3),
                    addressed,
                    dismissed,
                    distinct_prs,
                    "feedback would suppress finding"
                );
            }
        }
    }
}

/// Leave half the body for the verdict, metadata, receipts and footer. When
/// protected findings are present, reserve every candidate ahead of disclosure.
/// Verification may retain them all, including rows before a protected one.
fn disclosure_budget(candidates: &[ReviewFinding]) -> usize {
    const MAX_ROWS_BYTES: usize = 8 * 1024;
    const HEADER_BYTES: usize = 16 * 1024;
    // Allow for severity, range, markup and verification labels on each row.
    const LABEL_BYTES: usize = 256;
    if !candidates.iter().any(protected) {
        return MAX_ROWS_BYTES;
    }
    let mut remaining = REVIEW_BODY_MAX_BYTES.saturating_sub(HEADER_BYTES);
    for candidate in candidates {
        remaining = remaining.saturating_sub(LABEL_BYTES);
        for text in [&candidate.path, &candidate.title, &candidate.message] {
            remaining = remaining.saturating_sub(overflow_cell(text).len().max(text.len()));
        }
    }
    remaining.min(MAX_ROWS_BYTES)
}

/// Always pass protected findings through to verification.
fn protected(candidate: &ReviewFinding) -> bool {
    candidate.severity == ReviewSeverity::Error
        || matches!(
            candidate.category,
            FindingCategory::Security | FindingCategory::Correctness
        )
}

/// Count only explicit dismissals. Addressed matches veto suppression.
fn decide_suppression(
    candidate: &ReviewFinding,
    neighbours: &[Neighbour],
    policy: Policy,
) -> Decision {
    if protected(candidate) || policy.mode == "off" {
        return Decision::Keep;
    }
    let mut prs = HashSet::new();
    let mut addressed: usize = 0;
    let mut dismissed: usize = 0;
    for neighbour in neighbours {
        match neighbour.2.as_str() {
            "dismissed_wont_fix" | "dismissed_incorrect" => {
                prs.insert(neighbour.1);
                dismissed = dismissed.saturating_add(1);
            }
            "addressed" => addressed = addressed.saturating_add(1),
            _ => {}
        }
    }
    if dismissed >= policy.min_matches && prs.len() >= 2 && addressed < policy.min_matches {
        Decision::Suppress {
            addressed,
            dismissed,
            distinct_prs: prs.len(),
        }
    } else {
        Decision::Keep
    }
}

/// A single canonical input for candidate and posted-vector association.
#[expect(
    clippy::pub_with_shorthand,
    reason = "rustfmt normalizes crate visibility to pub(crate)"
)]
pub(crate) fn embedding_text(finding: &ReviewFinding) -> String {
    format!("{}: {}", finding.category.as_str(), finding.message)
}

#[cfg(test)]
mod tests {
    use super::{
        decide_suppression, disclosure_budget, Batch, Decision, FindingEmbedding, History,
        Neighbour, Policy, PrScope, Router,
    };
    use ar_prompts::{FindingCategory, FindingSide, ReviewFinding, ReviewSeverity};

    fn candidate() -> ReviewFinding {
        ReviewFinding {
            agent: None,
            original_message: None,
            evidence: Vec::new(),
            suggestion: None,
            path: "a.rs".into(),
            line_start: 1,
            side: FindingSide::New,
            line_end: None,
            severity: ReviewSeverity::Warning,
            message: "style nit".into(),
            title: String::new(),
            category: FindingCategory::Style,
        }
    }

    #[test]
    fn operator_thresholds_accept_endpoints_but_reject_invalid_or_empty_windows() {
        for similarity in [0.0, 1.0] {
            assert_eq!(
                Policy::configured(None, Some(similarity), Some(1), Some(1)),
                Ok(Policy {
                    similarity,
                    min_matches: 1,
                    max_age: 86_400,
                    ..Policy::default()
                })
            );
        }
        for similarity in [-0.1, 1.1, f32::NAN] {
            assert_eq!(
                Policy::configured(None, Some(similarity), None, None),
                Err("AR_FEEDBACK_SIMILARITY must be between 0 and 1")
            );
        }
        assert_eq!(
            Policy::configured(None, None, Some(0), None),
            Err("AR_FEEDBACK_MIN_MATCHES must be positive")
        );
        for days in [-1, 0, i64::MAX] {
            assert_eq!(Policy::configured(None, None, None, Some(days)), Err("AR_FEEDBACK_MAX_AGE_DAYS must be a positive number of days representable in seconds"));
        }
    }

    #[tokio::test]
    #[expect(clippy::expect_used, reason = "in-memory history fixture")]
    async fn protected_only_reviews_need_no_comparison_decisions() {
        use ar_index::InMemoryFindingStore;
        let store = InMemoryFindingStore::new().await.expect("store");
        let history = History {
            llm: &Router::new(),
            owner: "o",
            repo: "r",
            provider: "forgejo",
            pr_number: 1,
            store: &store,
        };
        let mut warning = candidate();
        warning.category = FindingCategory::Correctness;
        let mut batch = Batch::default();
        batch.vectors.push(FindingEmbedding {
            embedding: vec![1.0],
            embed_text: super::embedding_text(&warning),
            embedding_model: "fixture".into(),
        });
        let mut decisions = Vec::new();
        history
            .compare(&[warning], Policy::default(), 0, &mut batch, &mut decisions)
            .await;
        assert_eq!(decisions, Vec::<Decision>::new());
    }

    fn suppress() -> Decision {
        Decision::Suppress {
            addressed: 0,
            dismissed: 3,
            distinct_prs: 2,
        }
    }

    #[test]
    fn disclosure_uses_patch_scope_when_the_changed_file_list_is_empty() {
        let scope = PrScope::from_diff(
            "diff --git a/a.rs b/a.rs\n--- a/a.rs\n+++ b/a.rs\n@@ -0,0 +1 @@\n+ok\n",
        );
        for (paths, expected) in [(vec![], 1), (vec!["b.rs".to_owned()], 0)] {
            let mut batch = Batch::default();
            let mut findings = vec![candidate()];
            batch.enforce(&mut findings, vec![suppress()], (&scope, &paths));
            assert_eq!(batch.suppressed(), expected);
            assert_eq!(batch.disclosure.is_empty(), expected == 0);
            assert_eq!(findings.len(), 1 - expected);
        }
    }

    #[test]
    fn disclosure_keeps_a_warning_when_its_complete_row_cannot_fit() {
        let scope = PrScope::from_diff(
            "diff --git a/a.rs b/a.rs\n--- a/a.rs\n+++ b/a.rs\n@@ -0,0 +1 @@\n+ok\n",
        );
        let row = "- warning | a.rs:1 | style nit | 3 dismissed on 2 PRs, 0 addressed\n";
        assert_eq!(disclosure_budget(&[candidate()]), 8192);
        for extra in [0, 1] {
            let mut protected = candidate();
            protected.severity = ReviewSeverity::Error;
            // Reserve 16 KiB for the header, then two 256-byte labels plus both paths and messages.
            protected.title = "x".repeat(
                16 * 1024 - 512 - 2 * ("a.rs".len() + "style nit".len()) - row.len() + extra,
            );
            let mut findings = vec![candidate(), protected.clone()];
            let mut batch = Batch::default();
            batch.enforce(
                &mut findings,
                vec![suppress(), Decision::Keep],
                (&scope, &[]),
            );
            if extra == 0 {
                assert_eq!(findings, [protected]);
                assert!(batch.disclosure.contains(row));
            } else {
                assert_eq!(findings, [candidate(), protected]);
                assert_eq!(batch.disclosure, "");
            }
        }
    }

    fn dismissal(pr: u64) -> Neighbour {
        (format!("id-{pr}"), pr, "dismissed_wont_fix".into(), 0.92)
    }

    #[test]
    fn requires_three_explicit_dismissals_across_two_prs_and_fewer_than_three_addressed() {
        let decide =
            |matches: &[Neighbour]| decide_suppression(&candidate(), matches, Policy::default());
        assert_eq!(
            decide(&[dismissal(1), dismissal(1), dismissal(1)]),
            Decision::Keep
        );
        let mut matches = vec![dismissal(1), dismissal(2)];
        assert_eq!(decide(&matches), Decision::Keep);
        matches.push(("id-3".into(), 3, "not_addressed".into(), 0.92));
        assert_eq!(decide(&matches), Decision::Keep);
        matches.push(("id-4".into(), 2, "dismissed_incorrect".into(), 0.92));
        for addressed in 0..3 {
            assert_eq!(
                decide(&matches),
                Decision::Suppress {
                    addressed,
                    dismissed: 3,
                    distinct_prs: 2
                }
            );
            matches.push((format!("match-{addressed}"), 4, "addressed".into(), 0.92));
        }
        assert_eq!(decide(&matches), Decision::Keep);
    }

    #[test]
    fn protected_classes_always_pass() {
        let matches = [dismissal(1), dismissal(2), dismissal(3)];
        for finding in [
            ReviewFinding {
                severity: ReviewSeverity::Error,
                ..candidate()
            },
            ReviewFinding {
                category: FindingCategory::Security,
                ..candidate()
            },
            ReviewFinding {
                category: FindingCategory::Correctness,
                ..candidate()
            },
        ] {
            assert_eq!(
                decide_suppression(&finding, &matches, Policy::default()),
                Decision::Keep
            );
        }
    }

    #[test]
    #[expect(clippy::expect_used, reason = "all listed modes are valid")]
    fn reporting_distinguishes_unavailable_tier_and_configured_mode() {
        for mode in ["off", "shadow", "enforce"] {
            let policy = Policy::configured(Some(mode), None, None, None).expect("valid");
            assert_eq!(policy.mode(true), mode);
            assert_eq!(policy.mode(false), "unavailable_no_embedding_tier");
        }
    }
}
