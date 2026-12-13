//! Exercise pinned dataset validation through the operator CLI.
#![cfg(test)]

use core::error::Error;
use std::fs;
use std::process::Command;
use tempfile::tempdir;

/// Reject changed golden bytes before using any URLs or credentials.
#[test]
#[expect(
    clippy::panic_in_result_fn,
    reason = "assert CLI diagnostics separately from setup errors"
)]
fn rejects_corrupt_golden_cache() -> Result<(), Box<dyn Error>> {
    let root = tempdir()?;
    let golden = root.path().join("golden");
    fs::create_dir_all(&golden)?;
    fs::write(golden.join("cal_dot_com.json.raw"), "[]")?;
    let output = Command::new(env!("CARGO_BIN_EXE_auto-review"))
        .args(["bench", "import-martian", "--cache-dir"])
        .arg(root.path())
        .args(["--github-token-env", "SYNTHETIC_TEST_TOKEN"])
        .env_remove("SYNTHETIC_TEST_TOKEN")
        .env("HTTPS_PROXY", "http://127.0.0.1:1")
        .output()?;
    let error = String::from_utf8(output.stderr)?;
    assert!(!output.status.success());
    assert!(
        error.contains("SHA-256 mismatch") && error.contains("cal_dot_com.json.raw"),
        "{error}"
    );
    Ok(())
}
