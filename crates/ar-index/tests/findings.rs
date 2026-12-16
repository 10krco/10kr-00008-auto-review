//! Persisted finding lifecycle across separate connections.
#![cfg(test)]
use ar_index::{
    findings::{
        Evaluation, EvaluationSource, Finding, FindingEmbedding, FindingKey, FindingPr, ReviewRun,
        Verdict,
    },
    FindingStore, SqliteFindingStore,
};
use core::error::Error;

#[test]
fn storage_path_inherits_history_unless_explicitly_configured() {
    use ar_index::findings::resolve_findings_path;
    use std::path::Path;
    let disk = Path::new("data/history.db");
    let memory = Path::new(":memory:");
    assert_eq!(
        resolve_findings_path(disk, Some("  ")).as_deref(),
        Some(Path::new("data/findings.db"))
    );
    assert_eq!(resolve_findings_path(memory, None), None);
    assert_eq!(resolve_findings_path(disk, Some(" :memory: ")), None);
    assert_eq!(
        resolve_findings_path(memory, Some(" other.db ")).as_deref(),
        Some(Path::new("other.db"))
    );
}

#[tokio::test]
#[expect(clippy::panic_in_result_fn, reason = "fallible storage setup")]
async fn storage_purge_preview_excludes_the_cutoff_and_preserves_rows() -> Result<(), Box<dyn Error>>
{
    let dir = tempfile::tempdir()?;
    let path = dir.path().join("findings.db");
    let store = SqliteFindingStore::open(&path).await?;
    let (run, findings) = fixture();
    store.record_findings(&run, &findings).await?;
    assert_eq!(SqliteFindingStore::count_older_than(&path, 10).await?, 0);
    assert_eq!(SqliteFindingStore::count_older_than(&path, 11).await?, 1);
    assert_eq!(store.purge_older_than(11).await?, 1);
    Ok(())
}

#[tokio::test]
#[expect(clippy::panic_in_result_fn, reason = "fallible storage setup")]
async fn storage_merge_observation_and_judgment_survive_reopen_and_delayed_close(
) -> Result<(), Box<dyn Error>> {
    let dir = tempfile::tempdir()?;
    let path = dir.path().join("findings.db");
    let (run, findings) = fixture();
    let key = FindingKey {
        pr: run.pr.clone(),
        review_id: 2,
        finding_id: "id".into(),
    };
    let store = SqliteFindingStore::open(&path).await?;
    store.record_findings(&run, &findings).await?;
    assert_eq!(store.recorded_judgment_slots(&run.pr).await?, 0);
    store
        .begin_evaluation(&run.pr, "merged-head", "merged")
        .await?;
    assert!(store.reserve_judgment(&key, "merged-head", 2).await?);
    drop(store);
    let reopened = SqliteFindingStore::open(&path).await?;
    reopened.begin_evaluation(&run.pr, "late", "closed").await?;
    assert_eq!(reopened.recorded_judgment_slots(&run.pr).await?, 1);
    assert!(!reopened.reserve_judgment(&key, "late", 2).await?);
    assert!(!reopened.reserve_judgment(&key, "merged-head", 2).await?);
    assert_eq!(reopened.recorded_judgment_slots(&run.pr).await?, 1);
    Ok(())
}

#[tokio::test]
#[expect(clippy::panic_in_result_fn, reason = "fallible storage setup")]
async fn storage_comment_signals_and_feedback_deduplication_survive_reopen(
) -> Result<(), Box<dyn Error>> {
    use ar_index::findings::{Feedback, FeedbackVerb};
    let dir = tempfile::tempdir()?;
    let path = dir.path().join("findings.db");
    let (run, findings) = fixture();
    let key = FindingKey {
        pr: run.pr.clone(),
        review_id: 2,
        finding_id: "id".into(),
    };
    let feedback = Feedback {
        actor_is_author: true,
        actor_login: "author".into(),
        created_at: 11,
        reason: None,
        source_comment_id: 43,
        verb: FeedbackVerb::Incorrect,
    };
    assert_eq!(feedback.verb.as_str(), "incorrect");
    let store = SqliteFindingStore::open(&path).await?;
    store.record_findings(&run, &findings).await?;
    store.set_comment_id(&key, 42).await?;
    let row = store
        .findings_for_pr(&run.pr)
        .await?
        .pop()
        .ok_or("missing finding")?;
    store
        .set_comment_signals(&row, Some((3, 1)), Some(true))
        .await?;
    assert!(store.record_feedback(&key, &feedback).await?);
    drop(store);
    let reopened = SqliteFindingStore::open(&path).await?;
    assert!(!reopened.record_feedback(&key, &feedback).await?);
    let persisted = reopened
        .findings_for_pr(&run.pr)
        .await?
        .pop()
        .ok_or("missing finding")?;
    assert_eq!(
        (
            persisted.reactions_positive,
            persisted.reactions_negative,
            persisted.thread_resolved
        ),
        (3, 1, Some(true))
    );
    Ok(())
}

#[tokio::test]
#[expect(
    clippy::panic_in_result_fn,
    reason = "test assertions while setup errors propagate"
)]
async fn author_feedback_wins_after_reopen() -> Result<(), Box<dyn Error>> {
    let dir = tempfile::tempdir()?;
    let path = dir.path().join("findings.db");
    SqliteFindingStore::open(&path).await?;
    let pool = sqlx::SqlitePool::connect(path.to_str().ok_or("path")?).await?;
    sqlx::raw_sql("INSERT INTO review_runs VALUES ('github','o','r',1,7,'sha',10,0,1,1,0,0,0,0.1,0);
      INSERT INTO review_findings(finding_id,fp_anchor,fp_text,provider,owner,repo,pr_number,review_id,
       head_sha,path,line_start,severity,category,title,message_excerpt,posted_at)
       VALUES ('id','a','t','github','o','r',1,7,'sha','p',2,'error','correctness','t','m',10);
      INSERT INTO finding_feedback(provider,finding_id,review_id,verb,actor_login,actor_is_author,source_comment_id,created_at)
        VALUES ('github','id',7,'incorrect','author',1,1,11),('github','id',7,'addressed','other',0,2,12);")
        .execute(&pool).await?;
    SqliteFindingStore::open(&path).await?;
    let outcome: String = sqlx::query_scalar("SELECT outcome FROM review_findings")
        .fetch_one(&pool)
        .await?;
    assert_eq!(outcome, "dismissed_incorrect");
    Ok(())
}

#[tokio::test]
#[expect(
    clippy::panic_in_result_fn,
    reason = "test assertions while setup errors propagate"
)]
async fn findings_preserve_feedback_and_scope() -> Result<(), Box<dyn Error>> {
    use ar_index::findings::{EvaluationSource, Feedback, FeedbackVerb, Verdict};
    use ar_index::InMemoryFindingStore;
    let dir = tempfile::tempdir()?;
    let disk = SqliteFindingStore::open(&dir.path().join("findings.db")).await?;
    let memory = InMemoryFindingStore::new().await?;
    let stores: [&dyn FindingStore; 2] = [&disk, &memory];
    for store in stores {
        let (mut run, findings) = fixture();
        store.record_findings(&run, &findings).await?;
        let key = FindingKey {
            pr: run.pr.clone(),
            finding_id: "id".into(),
            review_id: 2,
        };
        store
            .record_addressed(&key, EvaluationSource::LlmJudge, 10, None)
            .await?;
        let rows = store.findings_for_pr(&run.pr).await?;
        let provisional = rows.first().ok_or("posting")?;
        assert_eq!(provisional.outcome, "addressed");
        assert_eq!(provisional.final_head_sha, None);
        let mut evaluation = Evaluation {
            final_head_sha: "last".into(),
            outcome: Verdict::NotAddressed,
            outcome_at: 11,
            outcome_reason: None,
            outcome_source: EvaluationSource::LlmJudge,
            pr_state_at_eval: "open".into(),
        };
        store.set_outcome(&key, &evaluation).await?;
        evaluation.outcome = Verdict::Unknown;
        store.set_outcome(&key, &evaluation).await?;
        let [row]: [_; 1] = store
            .findings_for_pr(&run.pr)
            .await?
            .try_into()
            .map_err(|_rows| "expected one posted finding")?;
        assert_eq!(row.outcome, "not_addressed");
        assert_eq!(row.outcome_source.as_deref(), Some("llm_judge"));
        check_reopen(store, &key, &evaluation).await?;
        store.set_comment_id(&key, 9).await?;
        for (author, verb, created) in [
            (false, FeedbackVerb::Addressed, 12),
            (true, FeedbackVerb::Wontfix, 13),
            (false, FeedbackVerb::Incorrect, 14),
        ] {
            let reply = Feedback {
                actor_is_author: author,
                actor_login: author.to_string(),
                verb,
                created_at: created,
                reason: Some("test".into()),
                source_comment_id: 42,
            };
            store.record_feedback(&key, &reply).await?;
        }
        store
            .record_addressed(&key, EvaluationSource::Deterministic, 15, Some("last"))
            .await?;
        store.set_outcome(&key, &evaluation).await?;
        store.record_findings(&run, &findings).await?;
        store.begin_evaluation(&run.pr, "last", "closed").await?;
        store.begin_evaluation(&run.pr, "reopened", "open").await?;
        run.review_id = Some(3);
        run.posted_at = 11;
        store.record_findings(&run, &findings).await?;
        let [old, new]: [_; 2] = store
            .findings_for_pr(&run.pr)
            .await?
            .try_into()
            .map_err(|_rows| "expected both reviews")?;
        assert_eq!(old.outcome, "dismissed_wont_fix");
        assert_eq!(old.outcome_source.as_deref(), Some("feedback"));
        assert_eq!(old.comment_id, Some(9));
        assert_eq!(old.pr_state_at_eval.as_deref(), Some("closed"));
        assert_eq!(new.outcome, "pending");
        run.pr.provider = "forgejo".into();
        assert!(store.findings_for_pr(&run.pr).await?.is_empty());
        assert_eq!(store.purge_older_than(11).await?, 1);
        run.pr.provider = "github".into();
        let [kept]: [_; 1] = store
            .findings_for_pr(&run.pr)
            .await?
            .try_into()
            .map_err(|_rows| "expected rerun only")?;
        assert_eq!(kept.review_id, 3);
        assert_eq!(kept.outcome, "pending");
    }
    let reopened = SqliteFindingStore::open(&dir.path().join("findings.db")).await?;
    assert_eq!(reopened.findings_for_pr(&fixture().0.pr).await?.len(), 1);
    Ok(())
}

/// A single marker which can be reposted by a forced rerun.
fn fixture() -> (ReviewRun, [Finding; 1]) {
    let run = ReviewRun {
        pr: FindingPr {
            provider: "github".into(),
            owner: "o".into(),
            repo: "r".into(),
            pr_number: 1,
        },
        review_id: Some(2),
        head_sha: "head".into(),
        posted_at: 10,
        incremental: false,
        feedback_suppressed: 0,
        findings_posted: 1,
        errors: 1,
        warnings: 0,
        notes: 0,
        verifier_dropped: 2,
        cost_usd: 0.015,
    };
    let findings = [Finding {
        finding_id: "id".into(),
        fp_anchor: "anchor".into(),
        fp_text: "text".into(),
        path: "a.rs".into(),
        line_start: 1,
        line_end: Some(2),
        severity: "error".into(),
        category: "correctness".into(),
        title: "issue".into(),
        message_excerpt: "short".into(),
    }];
    (run, findings)
}

#[tokio::test]
#[expect(clippy::panic_in_result_fn, reason = "fallible setup")]
async fn same_head_unknown_preserves_stronger_evidence_and_state() -> Result<(), Box<dyn Error>> {
    for (source, verdict, expected) in [
        (EvaluationSource::Skipped, Verdict::Unknown, "unknown"),
        (EvaluationSource::Deterministic, Verdict::Pending, "pending"),
        (
            EvaluationSource::Deterministic,
            Verdict::NotAddressed,
            "not_addressed",
        ),
    ] {
        let store = ar_index::InMemoryFindingStore::new().await?;
        let (run, findings) = fixture();
        store.record_findings(&run, &findings).await?;
        let key = FindingKey {
            pr: run.pr.clone(),
            review_id: run.review_id.ok_or("review id")?,
            finding_id: "id".into(),
        };
        let mut evaluation = Evaluation {
            final_head_sha: "last".into(),
            outcome: verdict,
            outcome_source: source,
            outcome_at: 11,
            outcome_reason: None,
            pr_state_at_eval: "closed".into(),
        };
        store.set_outcome(&key, &evaluation).await?;
        evaluation.outcome = Verdict::Unknown;
        evaluation.outcome_source = EvaluationSource::Deterministic;
        evaluation.outcome_at = 12;
        evaluation.pr_state_at_eval = "open".into();
        store.set_outcome(&key, &evaluation).await?;
        let rows = store.findings_for_pr(&run.pr).await?;
        let row = rows.first().ok_or("posting")?;
        assert_eq!(row.outcome, expected);
        assert_eq!(row.outcome_at, Some(11));

        // A stronger result may update the verdict but not reopen the same head.
        evaluation.outcome = Verdict::Addressed;
        store.set_outcome(&key, &evaluation).await?;
        let updated = store.findings_for_pr(&run.pr).await?;
        let addressed = updated.first().ok_or("posting")?;
        assert_eq!(addressed.outcome, "addressed");
        assert_eq!(addressed.pr_state_at_eval.as_deref(), Some("closed"));

        evaluation.final_head_sha = "next".into();
        store
            .set_outcome_if_current(&key, &evaluation, Some("last"))
            .await?;
        let next = store.findings_for_pr(&run.pr).await?;
        assert_eq!(
            next.first().ok_or("next")?.pr_state_at_eval.as_deref(),
            Some("open")
        );
    }
    Ok(())
}

#[tokio::test]
#[expect(clippy::panic_in_result_fn, reason = "fallible setup")]
async fn first_registration_invalidates_an_inflight_outcome() -> Result<(), Box<dyn Error>> {
    use ar_index::findings::{Evaluation, EvaluationSource, FindingKey, Verdict};
    for existing in [false, true] {
        let store = ar_index::InMemoryFindingStore::new().await?;
        let (run, findings) = fixture();
        store.record_findings(&run, &findings).await?;
        let key = FindingKey {
            pr: run.pr.clone(),
            review_id: run.review_id.ok_or("review id")?,
            finding_id: "id".into(),
        };
        let mut evaluation = Evaluation {
            final_head_sha: "old".into(),
            outcome: Verdict::Addressed,
            outcome_source: EvaluationSource::Deterministic,
            outcome_at: 12,
            outcome_reason: None,
            pr_state_at_eval: "open".into(),
        };
        if existing {
            evaluation.outcome_at = 10;
            store.set_outcome(&key, &evaluation).await?;
            evaluation.outcome_at = 12;
        }
        store.begin_evaluation(&run.pr, "current", "open").await?;
        store.set_outcome(&key, &evaluation).await?;
        if existing {
            assert_eq!(
                store
                    .findings_for_pr(&run.pr)
                    .await?
                    .first()
                    .and_then(|row| row.outcome_at),
                Some(10)
            );
            continue;
        }
        evaluation.final_head_sha = "current".into();
        store.set_outcome(&key, &evaluation).await?;
        let rows = store.findings_for_pr(&run.pr).await?;
        assert_eq!(
            rows.first().and_then(|row| row.final_head_sha.as_deref()),
            Some("current")
        );
    }
    Ok(())
}

#[tokio::test]
#[expect(clippy::panic_in_result_fn, reason = "fallible setup")]
async fn feedback_requires_a_published_finding_for_the_same_provider() -> Result<(), Box<dyn Error>>
{
    use ar_index::findings::{Feedback, FeedbackVerb, FindingKey};
    let store = ar_index::InMemoryFindingStore::new().await?;
    let (run, findings) = fixture();
    let mut other = run.clone();
    other.pr.provider = "forgejo".into();
    store.record_findings(&run, &findings).await?;
    let key = FindingKey {
        pr: run.pr.clone(),
        review_id: run.review_id.ok_or("review id")?,
        finding_id: "id".into(),
    };
    let other_key = FindingKey {
        pr: other.pr.clone(),
        finding_id: key.finding_id.clone(),
        review_id: key.review_id,
    };
    let feedback = Feedback {
        actor_is_author: true,
        actor_login: "alice".into(),
        created_at: 12,
        verb: FeedbackVerb::Incorrect,
        reason: None,
        source_comment_id: 7,
    };
    assert!(
        !store.record_feedback(&other_key, &feedback).await?,
        "unpublished PR reply leaked to published PR"
    );
    assert!(store.record_feedback(&key, &feedback).await?);
    assert!(store
        .findings_for_pr(&run.pr)
        .await?
        .iter()
        .any(|row| row.outcome_source.as_deref() == Some("feedback")));
    other.review_id = Some(3);
    store.record_findings(&other, &findings).await?;
    let published = FindingKey {
        review_id: 3,
        ..other_key
    };
    assert!(store.record_feedback(&published, &feedback).await?);
    Ok(())
}

#[tokio::test]
#[expect(clippy::panic_in_result_fn, reason = "fallible setup")]
async fn purged_posting_cannot_redirect_a_late_judgment() -> Result<(), Box<dyn Error>> {
    use ar_index::findings::{Evaluation, EvaluationSource, FindingKey, Verdict};
    let store = ar_index::InMemoryFindingStore::new().await?;
    let (run, findings) = fixture();
    let mut other = run.clone();
    other.pr.provider = "forgejo".into();
    other.review_id = Some(3);
    other.posted_at = 11;
    let key = FindingKey {
        pr: run.pr.clone(),
        review_id: run.review_id.ok_or("review id")?,
        finding_id: "id".into(),
    };
    store.record_findings(&run, &findings).await?;
    store.begin_evaluation(&run.pr, "last", "open").await?;
    assert!(store.reserve_judgment(&key, "last", 1).await?);
    store.record_findings(&other, &findings).await?;
    store.begin_evaluation(&other.pr, "last", "open").await?;
    store.set_comment_id(&key, 42).await?;
    assert!(store
        .findings_for_pr(&run.pr)
        .await?
        .iter()
        .any(|row| row.comment_id == Some(42)));
    assert_eq!(store.purge_older_than(11).await?, 1);
    store
        .set_outcome(
            &key,
            &Evaluation {
                final_head_sha: "last".into(),
                outcome: Verdict::Addressed,
                outcome_at: 12,
                outcome_source: EvaluationSource::LlmJudge,
                outcome_reason: None,
                pr_state_at_eval: "open".into(),
            },
        )
        .await?;
    store.set_comment_id(&key, 999).await?;
    let [row]: [_; 1] = store
        .findings_for_pr(&other.pr)
        .await?
        .try_into()
        .map_err(|_rows| "expected one finding")?;
    assert_eq!(row.outcome, "pending");
    assert_eq!(row.comment_id, None);
    assert!(!store.reserve_judgment(&key, "last", 1).await?);
    Ok(())
}

#[tokio::test]
#[expect(
    clippy::panic_in_result_fn,
    reason = "test assertions while setup errors propagate"
)]
async fn summary_runs_on_the_same_head_have_independent_cost_records() -> Result<(), Box<dyn Error>>
{
    let store = ar_index::InMemoryFindingStore::new().await?;
    let (mut run, findings) = fixture();
    run.review_id = None;
    run.errors = 0;
    run.findings_posted = 0;
    assert!(store.record_findings(&run, &findings).await.is_err());
    store.record_run(&run).await?;
    store.record_run(&run).await?;
    assert!(store.findings_for_pr(&run.pr).await?.is_empty());
    assert_eq!(store.purge_older_than(11).await?, 2);
    assert_eq!(store.purge_older_than(11).await?, 0);
    Ok(())
}

/// A provisional edit on a reopened PR must leave the next close eligible.
async fn check_reopen(
    store: &dyn FindingStore,
    key: &FindingKey,
    evaluation: &Evaluation,
) -> Result<(), Box<dyn Error>> {
    use ar_index::findings::EvaluationSource;
    store.begin_evaluation(&key.pr, "last", "closed").await?;
    store
        .record_addressed(key, EvaluationSource::Deterministic, 12, Some("last"))
        .await?;
    let reopened = store.findings_for_pr(&key.pr).await?;
    let acknowledged = reopened.first().ok_or("reopened")?;
    assert_eq!(acknowledged.outcome, "addressed");
    assert_eq!(acknowledged.final_head_sha, None);
    store.set_outcome(key, evaluation).await?;
    Ok(())
}

#[tokio::test]
#[expect(
    clippy::panic_in_result_fn,
    reason = "assert persisted column types and opt-out"
)]
async fn finding_embeddings_migrate_independently_and_remain_optional() -> Result<(), Box<dyn Error>>
{
    let dir = tempfile::tempdir()?;
    let path = dir.path().join("findings.db");
    let store = SqliteFindingStore::open(&path).await?;
    let (run, findings) = fixture();
    store.record_findings(&run, &findings).await?;
    let pool = sqlx::SqlitePool::connect(path.to_str().ok_or("path")?).await?;
    let columns: Vec<(String, String)> = sqlx::query_as(
        "SELECT name,type FROM pragma_table_info('review_findings')
         WHERE name IN ('embed_text','embedding','embedding_model') ORDER BY name",
    )
    .fetch_all(&pool)
    .await?;
    assert_eq!(
        columns,
        [
            ("embed_text".into(), "TEXT".into()),
            ("embedding".into(), "BLOB".into()),
            ("embedding_model".into(), "TEXT".into()),
        ]
    );
    sqlx::query("ALTER TABLE review_findings DROP COLUMN embedding")
        .execute(&pool)
        .await?;
    SqliteFindingStore::open(&path).await?;
    SqliteFindingStore::open(&path).await?;
    let absent: bool = sqlx::query_scalar(
        "SELECT embed_text IS NULL AND embedding IS NULL AND embedding_model IS NULL FROM review_findings",
    ).fetch_one(&pool).await?;
    assert!(absent);
    Ok(())
}

fn vector(embedding: Vec<f32>) -> FindingEmbedding {
    FindingEmbedding {
        embed_text: "correctness: message".into(),
        embedding,
        embedding_model: "model".into(),
    }
}

#[tokio::test]
#[expect(
    clippy::panic_in_result_fn,
    reason = "assert rejection before publishing any findings"
)]
async fn incomplete_embedding_batches_leave_no_partial_review() -> Result<(), Box<dyn Error>> {
    let (mut run, [first]) = fixture();
    run.findings_posted = 2;
    let second = Finding {
        finding_id: "second".into(),
        ..first.clone()
    };
    let findings = [first, second];
    let embeddings = [vector(vec![1.0])];
    let store = ar_index::InMemoryFindingStore::new().await?;
    assert!(matches!(
        store
            .record_embedded_findings(&run, &findings, &embeddings)
            .await,
        Err(sqlx::Error::Protocol(_))
    ));
    assert!(store.findings_for_pr(&run.pr).await?.is_empty());
    store.record_findings(&run, &findings).await?;
    assert_eq!(store.findings_for_pr(&run.pr).await?.len(), findings.len());
    Ok(())
}

async fn addressed(store: &dyn FindingStore) -> Result<(), Box<dyn Error>> {
    let (run, findings) = fixture();
    store
        .record_embedded_findings(&run, &findings, &[vector(vec![1.0, 0.0])])
        .await?;
    store
        .record_addressed(
            &FindingKey {
                pr: run.pr,
                finding_id: "id".into(),
                review_id: 2,
            },
            EvaluationSource::Deterministic,
            11,
            None,
        )
        .await?;
    Ok(())
}

#[tokio::test]
#[expect(
    clippy::panic_in_result_fn,
    reason = "assert the published neighbourhood"
)]
async fn dismissal_neighbours_follow_feedback_and_purge() -> Result<(), Box<dyn Error>> {
    use ar_index::findings::{Feedback, FeedbackVerb};
    let store = ar_index::InMemoryFindingStore::new().await?;
    addressed(&store).await?;
    let query =
        || store.dismissal_neighbours("github", "o", "r", &[1.0, 0.0], "model", 1.0, 2, 11, 5);
    assert_eq!(query().await?, [("id".into(), 1, "addressed".into(), 1.0)]);
    let (run, findings) = fixture();
    let key = FindingKey {
        pr: run.pr.clone(),
        finding_id: "id".into(),
        review_id: 2,
    };
    for (verb, outcome, author) in [
        (FeedbackVerb::Wontfix, "dismissed_wont_fix", false),
        (FeedbackVerb::Incorrect, "dismissed_incorrect", true),
    ] {
        store
            .record_feedback(
                &key,
                &Feedback {
                    actor_is_author: author,
                    actor_login: author.to_string(),
                    created_at: 12,
                    reason: None,
                    source_comment_id: 42,
                    verb,
                },
            )
            .await?;
        store
            .record_embedded_findings(&run, &findings, &[vector(vec![0.0, 1.0])])
            .await?;
        assert_eq!(query().await?, [("id".into(), 1, outcome.into(), 1.0)]);
    }
    store.purge_older_than(11).await?;
    assert_eq!(query().await?.len(), 0);
    Ok(())
}

#[tokio::test]
#[expect(clippy::panic_in_result_fn, reason = "check exclusion on SQLite")]
async fn neighbours_exclude_another_provider() -> Result<(), Box<dyn Error>> {
    let store = ar_index::InMemoryFindingStore::new().await?;
    addressed(&store).await?;
    assert_eq!(
        store
            .dismissal_neighbours("forgejo", "o", "r", &[1.0, 0.0], "model", 0.9, 2, 11, 5)
            .await?
            .len(),
        0
    );
    Ok(())
}

#[tokio::test]
#[expect(clippy::panic_in_result_fn, reason = "check exclusion on SQLite")]
async fn neighbours_exclude_another_owner() -> Result<(), Box<dyn Error>> {
    let store = ar_index::InMemoryFindingStore::new().await?;
    addressed(&store).await?;
    assert_eq!(
        store
            .dismissal_neighbours("github", "other", "r", &[1.0, 0.0], "model", 0.9, 2, 11, 5)
            .await?
            .len(),
        0
    );
    Ok(())
}

#[tokio::test]
#[expect(clippy::panic_in_result_fn, reason = "check exclusion on SQLite")]
async fn neighbours_exclude_another_repository() -> Result<(), Box<dyn Error>> {
    let store = ar_index::InMemoryFindingStore::new().await?;
    addressed(&store).await?;
    assert_eq!(
        store
            .dismissal_neighbours("github", "o", "other", &[1.0, 0.0], "model", 0.9, 2, 11, 5)
            .await?
            .len(),
        0
    );
    Ok(())
}

#[tokio::test]
#[expect(clippy::panic_in_result_fn, reason = "check exclusion on SQLite")]
async fn neighbours_exclude_another_model() -> Result<(), Box<dyn Error>> {
    let store = ar_index::InMemoryFindingStore::new().await?;
    addressed(&store).await?;
    assert_eq!(
        store
            .dismissal_neighbours("github", "o", "r", &[1.0, 0.0], "model-v2", 0.9, 2, 11, 5)
            .await?
            .len(),
        0
    );
    Ok(())
}

#[tokio::test]
#[expect(clippy::panic_in_result_fn, reason = "check exclusion on SQLite")]
async fn neighbours_exclude_age_boundary() -> Result<(), Box<dyn Error>> {
    let store = ar_index::InMemoryFindingStore::new().await?;
    addressed(&store).await?;
    assert_eq!(
        store
            .dismissal_neighbours("github", "o", "r", &[1.0, 0.0], "model", 0.9, 1, 11, 5)
            .await?
            .len(),
        0
    );
    Ok(())
}

#[tokio::test]
#[expect(clippy::panic_in_result_fn, reason = "check exclusion on SQLite")]
async fn neighbours_exclude_future_posting() -> Result<(), Box<dyn Error>> {
    let store = ar_index::InMemoryFindingStore::new().await?;
    addressed(&store).await?;
    assert_eq!(
        store
            .dismissal_neighbours("github", "o", "r", &[1.0, 0.0], "model", 0.9, 2, 9, 5)
            .await?
            .len(),
        0
    );
    Ok(())
}

#[tokio::test]
#[expect(clippy::panic_in_result_fn, reason = "check exclusion on SQLite")]
async fn neighbours_exclude_below_threshold() -> Result<(), Box<dyn Error>> {
    let store = ar_index::InMemoryFindingStore::new().await?;
    addressed(&store).await?;
    assert_eq!(
        store
            .dismissal_neighbours("github", "o", "r", &[0.6, 0.8], "model", 0.9, 2, 11, 5)
            .await?
            .len(),
        0
    );
    Ok(())
}

#[tokio::test]
#[expect(clippy::panic_in_result_fn, reason = "check exclusion on SQLite")]
async fn neighbours_exclude_dimension_mismatch() -> Result<(), Box<dyn Error>> {
    let store = ar_index::InMemoryFindingStore::new().await?;
    addressed(&store).await?;
    assert_eq!(
        store
            .dismissal_neighbours("github", "o", "r", &[1.0], "model", 0.0, 2, 11, 5)
            .await?
            .len(),
        0
    );
    Ok(())
}

#[tokio::test]
#[expect(clippy::panic_in_result_fn, reason = "check exclusion on SQLite")]
async fn neighbours_exclude_zero_query() -> Result<(), Box<dyn Error>> {
    let store = ar_index::InMemoryFindingStore::new().await?;
    addressed(&store).await?;
    assert_eq!(
        store
            .dismissal_neighbours("github", "o", "r", &[0.0, 0.0], "model", 0.0, 2, 11, 5)
            .await?
            .len(),
        0
    );
    Ok(())
}

#[tokio::test]
#[expect(clippy::panic_in_result_fn, reason = "check exclusion on SQLite")]
async fn neighbours_exclude_zero_limit() -> Result<(), Box<dyn Error>> {
    let store = ar_index::InMemoryFindingStore::new().await?;
    addressed(&store).await?;
    assert_eq!(
        store
            .dismissal_neighbours("github", "o", "r", &[1.0, 0.0], "model", 0.9, 2, 11, 0)
            .await?
            .len(),
        0
    );
    Ok(())
}

#[tokio::test]
#[expect(clippy::panic_in_result_fn, reason = "check pending outcome")]
async fn neighbours_exclude_pending() -> Result<(), Box<dyn Error>> {
    let store = ar_index::InMemoryFindingStore::new().await?;
    let (run, findings) = fixture();
    store
        .record_embedded_findings(&run, &findings, &[vector(vec![1.0, 0.0])])
        .await?;
    assert_eq!(
        store
            .dismissal_neighbours("github", "o", "r", &[1.0, 0.0], "model", 0.9, 2, 11, 5)
            .await?
            .len(),
        0
    );
    Ok(())
}

#[tokio::test]
#[expect(clippy::panic_in_result_fn, reason = "zero placeholders never qualify")]
async fn neighbours_exclude_zero_embedding() -> Result<(), Box<dyn Error>> {
    let store = ar_index::InMemoryFindingStore::new().await?;
    let (run, findings) = fixture();
    store
        .record_embedded_findings(&run, &findings, &[vector(vec![0.0, 0.0])])
        .await?;
    store
        .record_addressed(
            &FindingKey {
                pr: run.pr,
                finding_id: "id".into(),
                review_id: 2,
            },
            EvaluationSource::Deterministic,
            11,
            None,
        )
        .await?;
    assert_eq!(
        store
            .dismissal_neighbours("github", "o", "r", &[1.0, 0.0], "model", 0.0, 2, 11, 5)
            .await?
            .len(),
        0
    );
    Ok(())
}

#[tokio::test]
#[expect(
    clippy::panic_in_result_fn,
    reason = "assert binary layout and newest-first bound"
)]
async fn neighbours_only_search_newest_five_thousand_before_filtering() -> Result<(), Box<dyn Error>>
{
    let dir = tempfile::tempdir()?;
    let path = dir.path().join("findings.db");
    let store = SqliteFindingStore::open(&path).await?;
    addressed(&store).await?;
    let pool = sqlx::SqlitePool::connect(path.to_str().ok_or("path")?).await?;
    let stored: (String, Vec<u8>, String) =
        sqlx::query_as("SELECT embed_text,embedding,embedding_model FROM review_findings")
            .fetch_one(&pool)
            .await?;
    assert_eq!(
        stored,
        (
            "correctness: message".into(),
            vec![0, 0, 128, 63, 0, 0, 0, 0],
            "model".into()
        )
    );
    let (mut run, [finding]) = fixture();
    run.review_id = Some(3);
    run.posted_at = 11;
    let mut newer: Vec<_> = (u32::MIN..4999)
        .map(|n| Finding {
            finding_id: n.to_string(),
            ..finding.clone()
        })
        .collect();
    store.record_findings(&run, &newer).await?;
    let query =
        || store.dismissal_neighbours("github", "o", "r", &[1.0, 0.0], "model", 0.9, 10, 12, 1);
    assert_eq!(query().await?.len(), 1);
    run.review_id = Some(4);
    newer.truncate(1);
    store.record_findings(&run, &newer).await?;
    assert_eq!(query().await?.len(), 0);
    Ok(())
}

#[tokio::test]
#[expect(
    clippy::panic_in_result_fn,
    reason = "assert ranking before truncation"
)]
async fn neighbours_rank_by_similarity_before_limiting() -> Result<(), Box<dyn Error>> {
    let store = ar_index::InMemoryFindingStore::new().await?;
    addressed(&store).await?;
    let (mut run, findings) = fixture();
    run.pr.pr_number = 2;
    run.review_id = Some(3);
    run.posted_at = 11;
    store
        .record_embedded_findings(&run, &findings, &[vector(vec![0.6, 0.8])])
        .await?;
    store
        .record_addressed(
            &FindingKey {
                pr: run.pr,
                finding_id: "id".into(),
                review_id: 3,
            },
            EvaluationSource::Deterministic,
            11,
            None,
        )
        .await?;
    assert_eq!(
        store
            .dismissal_neighbours("github", "o", "r", &[1.0, 0.0], "model", 0.5, 2, 11, 2)
            .await?,
        [
            ("id".into(), 1, "addressed".into(), 1.0),
            ("id".into(), 2, "addressed".into(), 0.6),
        ]
    );
    assert_eq!(
        store
            .dismissal_neighbours("github", "o", "r", &[1.0, 0.0], "model", 0.5, 2, 11, 1)
            .await?,
        [("id".into(), 1, "addressed".into(), 1.0)]
    );
    Ok(())
}

async fn assert_evaluation_excluded(
    outcome: Verdict,
    expected: &str,
) -> Result<(), Box<dyn Error>> {
    let store = ar_index::InMemoryFindingStore::new().await?;
    let (run, findings) = fixture();
    store
        .record_embedded_findings(&run, &findings, &[vector(vec![1.0, 0.0])])
        .await?;
    let key = FindingKey {
        pr: run.pr,
        finding_id: "id".into(),
        review_id: 2,
    };
    store
        .set_outcome(
            &key,
            &Evaluation {
                final_head_sha: "final".into(),
                outcome,
                outcome_at: 11,
                outcome_reason: None,
                outcome_source: EvaluationSource::LlmJudge,
                pr_state_at_eval: "open".into(),
            },
        )
        .await?;
    let rows = store.findings_for_pr(&key.pr).await?;
    assert_eq!(rows.first().ok_or("posting")?.outcome, expected);
    assert_eq!(
        store
            .dismissal_neighbours("github", "o", "r", &[1.0, 0.0], "model", 0.9, 2, 11, 5)
            .await?
            .len(),
        0
    );
    Ok(())
}

#[tokio::test]
async fn neighbours_exclude_not_addressed() -> Result<(), Box<dyn Error>> {
    assert_evaluation_excluded(Verdict::NotAddressed, "not_addressed").await
}

#[tokio::test]
async fn neighbours_exclude_unknown() -> Result<(), Box<dyn Error>> {
    assert_evaluation_excluded(Verdict::Unknown, "unknown").await
}

#[test]
fn external_store_can_construct_a_bounded_dismissal_history() {
    use ar_index::findings::{Candidate, DismissalHistory};

    const WINDOW: usize = 5_000;
    let rows = (0..=WINDOW)
        .map(|index| Candidate {
            embedding: Some(vec![0, 0, 128, 63]), // 1.0 in the documented little-endian format.
            embedding_model: Some("model".into()),
            finding_id: index.to_string(),
            outcome: "dismissed_incorrect".into(),
            posted_at: 1,
            pr_number: 7,
        })
        .collect();
    let history = DismissalHistory::new(rows);
    let ranked = history.rank(&[1.0], "model", 0.9, 60, 2, usize::MAX);
    assert_eq!(ranked.len(), WINDOW);
    assert_eq!(ranked.first().map(|row| row.0.as_str()), Some("0"));
    assert_eq!(ranked.last().map(|row| row.0.as_str()), Some("4999"));
}

#[tokio::test]
#[expect(clippy::panic_in_result_fn, reason = "fallible setup")]
async fn judgment_budget_counts_distinct_heads_across_retries() -> Result<(), Box<dyn Error>> {
    let store = ar_index::InMemoryFindingStore::new().await?;
    let (run, findings) = fixture();
    store.record_findings(&run, &findings).await?;
    let key = FindingKey {
        pr: run.pr.clone(),
        review_id: 2,
        finding_id: "id".into(),
    };
    assert_eq!(store.recorded_judgment_slots(&run.pr).await?, 0);
    for (head, allowed) in [("a", true), ("a", false), ("b", true), ("c", false)] {
        store.begin_evaluation(&run.pr, head, "open").await?;
        assert_eq!(store.reserve_judgment(&key, head, 2).await?, allowed);
    }
    assert_eq!(store.recorded_judgment_slots(&run.pr).await?, 2);
    Ok(())
}

#[tokio::test]
#[expect(clippy::panic_in_result_fn, reason = "fallible setup")]
async fn comment_signals_require_a_bound_current_comment_and_head() -> Result<(), Box<dyn Error>> {
    let store = ar_index::InMemoryFindingStore::new().await?;
    let (run, findings) = fixture();
    store.record_findings(&run, &findings).await?;
    let key = FindingKey {
        pr: run.pr.clone(),
        review_id: 2,
        finding_id: "id".into(),
    };
    let read = || async {
        store
            .findings_for_pr(&run.pr)
            .await?
            .pop()
            .ok_or_else(|| sqlx::Error::Protocol("missing posting".into()))
    };
    store
        .set_comment_signals(&read().await?, Some((9, 9)), None)
        .await?;
    assert_eq!(read().await?.reactions_positive, 0);
    store.set_comment_id(&key, 41).await?;
    let old = read().await?;
    store.set_comment_id(&key, 42).await?;
    store.set_comment_signals(&old, Some((8, 8)), None).await?;
    assert_eq!(read().await?.reactions_positive, 0);
    let current = read().await?;
    store
        .set_comment_signals(&current, Some((3, 1)), Some(true))
        .await?;
    store.begin_evaluation(&run.pr, "next", "open").await?;
    store
        .set_comment_signals(&current, Some((0, 0)), Some(false))
        .await?;
    let row = read().await?;
    assert_eq!(
        (
            row.reactions_positive,
            row.reactions_negative,
            row.thread_resolved
        ),
        (3, 1, Some(true))
    );
    Ok(())
}

#[tokio::test]
#[expect(clippy::panic_in_result_fn, reason = "fallible setup")]
async fn delayed_updates_preserve_the_observed_state_for_each_head() -> Result<(), Box<dyn Error>> {
    let store = ar_index::InMemoryFindingStore::new().await?;
    let (run, findings) = fixture();
    store.record_findings(&run, &findings).await?;
    let key = FindingKey {
        pr: run.pr.clone(),
        review_id: 2,
        finding_id: "id".into(),
    };
    let evaluation = Evaluation {
        final_head_sha: "first".into(),
        outcome: Verdict::NotAddressed,
        outcome_source: EvaluationSource::Deterministic,
        outcome_at: 11,
        outcome_reason: None,
        pr_state_at_eval: "open".into(),
    };
    store.set_outcome(&key, &evaluation).await?;
    store.begin_evaluation(&run.pr, "first", "closed").await?;
    store.begin_evaluation(&run.pr, "second", "open").await?;
    store
        .record_addressed(&key, EvaluationSource::Deterministic, 12, Some("first"))
        .await?;
    let rows = store.findings_for_pr(&run.pr).await?;
    let prior = rows.first().ok_or("prior")?;
    assert_eq!(prior.outcome, "not_addressed");
    assert_eq!(prior.pr_state_at_eval.as_deref(), Some("closed"));
    store.begin_evaluation(&run.pr, "first", "merged").await?;
    let merged = store.begin_evaluation(&run.pr, "second", "closed").await?;
    // Even after a delayed close the merged head owns new reservations.
    assert!(store.reserve_judgment(&key, "first", 1).await?);
    assert_eq!(
        merged.first().ok_or("merged")?.pr_state_at_eval.as_deref(),
        Some("merged")
    );
    Ok(())
}
