//! Stats uses the same schema as a live gateway, without needing a forge.
#![cfg(test)]
#![expect(
    clippy::default_numeric_fallback,
    reason = "JSON assertions compare numeric values"
)]

use ar_index::{findings::FindingPr, FindingStore as _, SqliteFindingStore};
use core::error::Error;
use serde_json::{json, Value};
use sqlx::{Connection as _, SqliteConnection};
use std::path::Path;
use std::process::Command;

/// Reuse the gateway schema and copy in-memory fixture rows into the CLI's file.
async fn seed(db: &Path) -> Result<(), Box<dyn Error>> {
    let mut conn = SqliteConnection::connect(db.to_str().ok_or("path")?).await?;
    sqlx::raw_sql(
        "ATTACH ':memory:' AS fixture;
        CREATE TABLE fixture.runs AS SELECT * FROM main.review_runs LIMIT 0;
        CREATE TABLE fixture.findings AS SELECT * FROM main.review_findings LIMIT 0;
        CREATE TABLE fixture.feedback AS SELECT * FROM main.finding_feedback LIMIT 0;
        INSERT INTO fixture.runs VALUES
        ('github','O','R',1,1,'a',unixepoch(),0,1,1,0,0,0,1.0,0),
        ('github','O','R',2,2,'b',unixepoch(),0,4,1,3,0,0,2.0,0),
        ('github','O','R',3,3,'c',unixepoch(),0,1,1,0,0,0,3.0,0),
        ('github','O','R',4,4,'d',unixepoch(),0,0,0,0,0,0,6.0,0),
        ('github','O','R',5,5,'e',1,0,0,0,0,0,0,99.0,0),
        ('forgejo','O','R',1,1,'f',unixepoch(),0,0,0,0,0,0,99.0,0),
        ('github','other','R',1,1,'g',unixepoch(),0,0,0,0,0,0,99.0,0);
        WITH fixture(id,run,severity,category,outcome,state) AS (VALUES
          ('a',1,'error','bug','pending',NULL),
          ('b',2,'error','bug','not_addressed',NULL),
          ('c',2,'warning','style','addressed','merged'),
          ('d',2,'warning','style','unknown','merged'),
          ('e',2,'warning','style','pending','merged'),
          ('f',3,'error','bug','addressed','closed'))
        INSERT INTO fixture.findings(finding_id,fp_anchor,fp_text,provider,owner,repo,pr_number,
          review_id,head_sha,path,line_start,severity,category,title,message_excerpt,posted_at,
          outcome,pr_state_at_eval,reactions_positive,reactions_negative)
          SELECT id,'a','t','github','O','R',run,run,'sha','p',1,severity,category,'t','m',
          unixepoch(),outcome,state,1,2 FROM fixture;
        INSERT INTO fixture.feedback(provider,finding_id,review_id,verb,actor_login,actor_is_author,source_comment_id,created_at)
        VALUES ('github','a',1,'incorrect','other',0,1,1),('github','a',1,'addressed','author',1,2,2);
        INSERT INTO main.review_runs SELECT * FROM fixture.runs;
        INSERT INTO main.review_findings(finding_id,fp_anchor,fp_text,provider,owner,repo,pr_number,
          review_id,head_sha,path,line_start,severity,category,title,message_excerpt,posted_at,
          outcome,pr_state_at_eval,reactions_positive,reactions_negative)
          SELECT finding_id,fp_anchor,fp_text,provider,owner,repo,pr_number,
          review_id,head_sha,path,line_start,severity,category,title,message_excerpt,posted_at,
          outcome,pr_state_at_eval,reactions_positive,reactions_negative FROM fixture.findings;
        UPDATE main.review_findings SET outcome_source='llm_judge', final_head_sha='old'
        WHERE finding_id='f';
        INSERT INTO main.finding_feedback SELECT * FROM fixture.feedback;"
    ).execute(&mut conn).await?;
    Ok(())
}

#[tokio::test]
#[expect(
    clippy::panic_in_result_fn,
    reason = "separate assertions from fixture setup"
)]
async fn stats_reports_the_filtered_review_cohort() -> Result<(), Box<dyn Error>> {
    let dir = tempfile::tempdir()?;
    let db = dir.path().join("findings.db");
    let store = SqliteFindingStore::open(&db).await?;
    seed(&db).await?;
    store
        .begin_evaluation(
            &FindingPr {
                provider: "github".into(),
                owner: "O".into(),
                repo: "R".into(),
                pr_number: 1,
            },
            "final",
            "merged",
        )
        .await?;
    let mut command = Command::new(env!("CARGO_BIN_EXE_auto-review"));
    command
        .env_clear()
        .env("AR_HISTORY_DB", dir.path().join("history.db"))
        .args([
            "stats",
            "--since",
            "30d",
            "--repo",
            "o/r",
            "--provider",
            "github",
            "--json",
        ]);
    let output = command.output()?;
    assert!(
        output.status.success(),
        "{}",
        String::from_utf8_lossy(&output.stderr)
    );
    assert_eq!(
        serde_json::from_slice::<Value>(&output.stdout)?,
        json!({
            "reviews":4,"findings_posted":6,"findings_per_review":{"mean":1.5,"median":1.0},
            "addressed_rate":{"overall":2.0/3.0,"by_severity":{"error":0.5,"warning":1.0},"by_category":{"bug":0.5,"style":1.0}},
            "outcomes":{"addressed":3,"not_addressed":1,"pending":1,"unknown":1},
            "feedback":{"incorrect":1,"addressed":1},"reactions":{"positive":6,"negative":12},
            "cost_usd":{"total":12.0,"mean":3.0,"p95":6.0,"per_addressed_finding":6.0}
        })
    );
    // An earlier automated verdict must not count while the new head is evaluated.
    store
        .begin_evaluation(
            &FindingPr {
                provider: "github".into(),
                owner: "O".into(),
                repo: "R".into(),
                pr_number: 3,
            },
            "new",
            "merged",
        )
        .await?;
    let reopened = command.output()?;
    assert!(reopened.status.success());
    assert_eq!(reopened.stdout, output.stdout);
    // The same review number exists on two hosts and in two repositories.
    let all = Command::new(env!("CARGO_BIN_EXE_auto-review"))
        .env_clear()
        .env("AR_FINDINGS_DB", &db)
        .args(["stats", "--json"])
        .output()?;
    assert!(all.status.success());
    let report: Value = serde_json::from_slice(&all.stdout)?;
    assert_eq!(report.pointer("/reviews").ok_or("reviews")?, 7);
    assert_eq!(report.pointer("/findings_posted").ok_or("posted")?, 6);
    assert_eq!(report.pointer("/reactions/positive").ok_or("positive")?, 6);
    assert_eq!(report.pointer("/feedback/incorrect").ok_or("incorrect")?, 1);
    assert_eq!(report.pointer("/cost_usd/total").ok_or("total")?, 309.0);
    Ok(())
}

#[tokio::test]
#[expect(
    clippy::panic_in_result_fn,
    reason = "separate assertions from fixture setup"
)]
async fn stats_reports_zeroes_for_an_empty_store() -> Result<(), Box<dyn Error>> {
    let dir = tempfile::tempdir()?;
    let path = dir.path().join("empty.db");
    SqliteFindingStore::open(&path).await?;
    let mut command = Command::new(env!("CARGO_BIN_EXE_auto-review"));
    command
        .env_clear()
        .env("AR_FINDINGS_DB", "missing")
        .args(["stats", "--findings-db"])
        .arg(path);
    let text = command.output()?;
    assert!(text.status.success());
    assert!(String::from_utf8(text.stdout)?.contains("reviews: 0"));
    let output = command.arg("--json").output()?;
    assert!(output.status.success());
    assert_eq!(
        serde_json::from_slice::<Value>(&output.stdout)?,
        json!({
           "reviews":0,"findings_posted":0,"findings_per_review":{"mean":0.0,"median":0.0},
           "addressed_rate":{"overall":0.0,"by_severity":{},"by_category":{}},
           "outcomes":{},"feedback":{},"reactions":{"positive":0,"negative":0},
           "cost_usd":{"total":0.0,"mean":0.0,"p95":0.0,"per_addressed_finding":0.0}
        })
    );
    Ok(())
}

#[tokio::test]
#[expect(
    clippy::panic_in_result_fn,
    reason = "separate assertions from fixture setup"
)]
async fn stats_uses_both_middle_counts_and_nearest_rank_cost() -> Result<(), Box<dyn Error>> {
    let dir = tempfile::tempdir()?;
    let path = dir.path().join("ranks.db");
    SqliteFindingStore::open(&path).await?;
    let mut conn = SqliteConnection::connect(path.to_str().ok_or("path")?).await?;
    sqlx::query(
        "WITH RECURSIVE ranks(n) AS (VALUES(1) UNION ALL SELECT n+1 FROM ranks WHERE n<20)
         INSERT INTO review_runs
         SELECT 'forgejo','O','R',n,n,'head',unixepoch(),0,n%2,n%2,0,0,0,n,0 FROM ranks",
    )
    .execute(&mut conn)
    .await?;
    let output = Command::new(env!("CARGO_BIN_EXE_auto-review"))
        .env_clear()
        .args(["stats", "--json", "--findings-db"])
        .arg(path)
        .output()?;
    assert!(output.status.success());
    let report: Value = serde_json::from_slice(&output.stdout)?;
    assert_eq!(report.pointer("/cost_usd/p95").ok_or("p95")?, 19.0);
    assert_eq!(
        report
            .pointer("/findings_per_review/median")
            .ok_or("median")?,
        0.5
    );
    Ok(())
}

#[tokio::test]
#[expect(
    clippy::panic_in_result_fn,
    reason = "separate assertions from fixture setup"
)]
async fn stats_checks_legacy_verdicts_against_older_sibling_merge_evidence(
) -> Result<(), Box<dyn Error>> {
    let dir = tempfile::tempdir()?;
    let path = dir.path().join("legacy.db");
    SqliteFindingStore::open(&path).await?;
    seed(&path).await?;
    let mut conn = SqliteConnection::connect(path.to_str().ok_or("path")?).await?;
    // The run outside the date window proves that PR 3 merged at a different head.
    sqlx::raw_sql(
        "INSERT INTO review_runs VALUES ('github','O','R',3,6,'base',1,0,1,1,0,0,0,99.0,0);
         INSERT INTO review_findings(finding_id,fp_anchor,fp_text,provider,owner,repo,pr_number,
            review_id,head_sha,path,line_start,severity,category,title,message_excerpt,posted_at,
            outcome,pr_state_at_eval,final_head_sha)
         VALUES ('legacy','a','t','github','O','R',3,6,'base','p',1,'error','bug','t','m',1,
                 'addressed','merged','new')",
    )
    .execute(&mut conn)
    .await?;
    let mut cmd = Command::new(env!("CARGO_BIN_EXE_auto-review"));
    cmd.env_clear().env("AR_FINDINGS_DB", &path).args([
        "stats",
        "--json",
        "--since",
        "30d",
        "--provider",
        "github",
        "--repo",
        "O/R",
    ]);
    let output = cmd.output()?;
    assert!(output.status.success());
    let report: Value = serde_json::from_slice(&output.stdout)?;
    assert_eq!(
        report.pointer("/addressed_rate/overall").ok_or("rate")?,
        0.5
    );
    sqlx::query("UPDATE review_findings SET outcome_source='feedback' WHERE finding_id='f'")
        .execute(&mut conn)
        .await?;
    let feedback_output = cmd.output()?;
    assert!(feedback_output.status.success());
    let feedback_report: Value = serde_json::from_slice(&feedback_output.stdout)?;
    assert_eq!(
        feedback_report
            .pointer("/addressed_rate/overall")
            .ok_or("rate")?,
        2.0 / 3.0
    );
    Ok(())
}
