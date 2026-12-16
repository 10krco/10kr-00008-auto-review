//! Operator migrations through the installed command interface, with isolated stores.
#![cfg(test)]

use core::error::Error;
use std::path::Path;
use std::process::{Command, Output};

/// Test steps propagate database and process failures.
type TestResult<T = ()> = Result<T, Box<dyn Error + Send + Sync>>;

/// Run a command against only this test's database.
fn run(db: &Path, args: &[&str]) -> TestResult<Output> {
    Ok(Command::new(env!("CARGO_BIN_EXE_auto-review"))
        .env("AR_LEARNINGS_DB", db)
        .arg("learnings")
        .args(args)
        .output()?)
}

/// Capture successful output with CLI errors visible on failure.
#[expect(
    clippy::panic_in_result_fn,
    reason = "this test helper asserts process success while propagating I/O errors"
)]
fn success(db: &Path, args: &[&str]) -> TestResult<String> {
    let output = run(db, args)?;
    assert!(output.status.success(), "{output:?}");
    Ok(String::from_utf8(output.stdout)?)
}

/// Populate the real schema with legacy, malformed and scoped rows.
async fn fixture(db: &Path) -> TestResult {
    ar_index::SqliteLearningsStore::open(db).await?;
    let pool = sqlx::SqlitePool::connect(db.to_str().ok_or("non-UTF8 path")?).await?;
    sqlx::query(
        "INSERT INTO learnings (text,source,embedding,created_at,repo,origin_pr) VALUES
         ('first','chat',X'0000803F',12,NULL,42),
         ('second','chat',X'',13,NULL,NULL),
         ('third','chat',X'',14,'broken',NULL),
         ('fourth','chat',X'',15,'existing/repo',7)",
    )
    .execute(&pool)
    .await?;
    pool.close().await;
    Ok(())
}

#[expect(
    clippy::panic_in_result_fn,
    reason = "test assertions fail the test while setup errors propagate"
)]
#[tokio::test]
async fn list_labels_unscoped_rows() -> TestResult {
    let dir = tempfile::tempdir()?;
    let db = dir.path().join("learnings.db");
    fixture(&db).await?;
    let table = success(&db, &["list", "--unscoped"])?;
    assert_eq!(table.matches("repo=unscoped").count(), 3, "{table}");
    assert!(table.contains("pr=42"));
    let json = success(&db, &["list", "--unscoped", "--json"])?;
    let rows = json
        .lines()
        .map(serde_json::from_str::<serde_json::Value>)
        .collect::<Result<Vec<_>, _>>()?;
    assert_eq!(rows.len(), 3);
    assert!(rows
        .iter()
        .all(|row| row.get("repo").is_some_and(serde_json::Value::is_null)));
    Ok(())
}

#[expect(
    clippy::panic_in_result_fn,
    reason = "test assertions fail the test while setup errors propagate"
)]
#[tokio::test]
async fn assign_one_then_adopt_remaining_unscoped_rows() -> TestResult {
    let dir = tempfile::tempdir()?;
    let db = dir.path().join("learnings.db");
    fixture(&db).await?;
    success(&db, &["assign", "--id", "1", "--repo", "Acme/One"])?;
    let refused = run(&db, &["assign", "--id", "1", "--repo", "acme/two"])?;
    assert!(!refused.status.success());
    assert!(String::from_utf8(refused.stderr)?.contains("--force"));
    let bulk = ["assign", "--all-unscoped", "--repo", "acme/two"];
    success(&db, &bulk)?;
    success(&db, &bulk)?;
    let json = success(&db, &["list", "--repo", "acme/one", "--json"])?;
    let row: serde_json::Value = serde_json::from_str(&json)?;
    assert_eq!(
        row.get("origin_pr").and_then(serde_json::Value::as_u64),
        Some(42)
    );
    assert_eq!(
        row.get("embedding_dim").and_then(serde_json::Value::as_u64),
        Some(1)
    );
    assert_eq!(
        row.get("text").and_then(serde_json::Value::as_str),
        Some("first")
    );
    assert_eq!(
        row.get("repo").and_then(serde_json::Value::as_str),
        Some("acme/one")
    );
    let table = success(&db, &["list"])?;
    assert_eq!(table.matches("repo=acme/two").count(), 2);
    assert!(table.contains("repo=existing/repo"));
    success(
        &db,
        &["assign", "--id", "1", "--repo", "acme/two", "--force"],
    )?;
    assert_eq!(
        success(&db, &["list", "--repo", "acme/two", "--json"])?
            .lines()
            .count(),
        3
    );
    for args in [
        &["assign", "--id", "99", "--repo", "a/b", "--force"][..],
        &["assign", "--repo", "a/b"],
        &["assign", "--id", "1", "--all-unscoped", "--repo", "a/b"],
        &["assign", "--all-unscoped", "--force", "--repo", "a/b"],
        &["assign", "--all-unscoped", "--repo", "invalid"],
    ] {
        assert!(!run(&db, args)?.status.success(), "{args:?}");
    }
    Ok(())
}

#[expect(
    clippy::panic_in_result_fn,
    reason = "test assertions fail the test while setup errors propagate"
)]
#[tokio::test]
async fn chat_cannot_forget_a_learning_reassigned_after_read() -> TestResult {
    use ar_index::{LearningsError, LearningsStore as _, RepoScope};
    let dir = tempfile::tempdir()?;
    let db = dir.path().join("learnings.db");
    fixture(&db).await?;
    let store = ar_index::SqliteLearningsStore::open(&db).await?;
    success(&db, &["assign", "--id", "1", "--repo", "a/b"])?;
    let scope = RepoScope::new("a", "b");
    assert_eq!(
        store
            .list(ar_index::LearningsFilter::Repo(scope))
            .await?
            .len(),
        1
    );
    success(
        &db,
        &["assign", "--id", "1", "--repo", "new/project", "--force"],
    )?;
    let result = store.remove(1, Some(&RepoScope::new("a", "b"))).await;
    assert!(
        matches!(result, Err(LearningsError::NotFound(1))),
        "{result:?}"
    );
    Ok(())
}

#[test]
#[expect(
    clippy::panic_in_result_fn,
    reason = "test asserts CLI exit codes while propagating process errors"
)]
fn retired_runtime_and_table_options_are_rejected() -> TestResult {
    for args in [
        &["agentcore", "serve", "--help"][..],
        &[
            "learnings",
            "list",
            "--learnings-dynamodb-table",
            "table",
            "--help",
        ],
    ] {
        let output = Command::new(env!("CARGO_BIN_EXE_auto-review"))
            .args(args)
            .output()?;
        assert!(!output.status.success(), "{args:?}");
        let error = String::from_utf8(output.stderr)?;
        assert!(
            error.contains("unrecognized subcommand") || error.contains("unexpected argument"),
            "{error}"
        );
    }
    Ok(())
}
