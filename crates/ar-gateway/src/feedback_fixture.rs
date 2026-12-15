//! Posted finding shared by provider tests.

use ar_index::findings::FindingPr;

#[expect(clippy::unwrap_used, reason = "the test requires a posted finding")]
pub async fn posted_finding(
    store: &dyn ar_index::FindingStore,
    provider: &str,
    pr_number: u64,
    comment_id: u64,
) -> FindingPr {
    use ar_index::findings::{Finding, FindingKey, ReviewRun};
    let run = ReviewRun {
        pr: FindingPr {
            provider: provider.into(),
            owner: "o".into(),
            repo: "r".into(),
            pr_number,
        },
        review_id: Some(42),
        head_sha: "deadbeef".into(),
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
        finding_id: "abcdef01".repeat(4),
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
    store.record_findings(&run, &findings).await.unwrap();
    store
        .set_comment_id(
            &FindingKey {
                pr: run.pr.clone(),
                finding_id: "abcdef01".repeat(4),
                review_id: 42,
            },
            comment_id,
        )
        .await
        .unwrap();
    run.pr
}
