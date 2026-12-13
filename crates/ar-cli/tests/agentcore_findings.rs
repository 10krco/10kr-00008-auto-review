//! A configured findings table must work without a local writable database.
#![cfg(test)]
use core::error::Error;
use std::process::Command;

#[test]
#[expect(
    clippy::panic_in_result_fn,
    reason = "test assertions with fallible setup"
)]
fn agentcore_selects_the_findings_table_before_opening_sqlite() -> Result<(), Box<dyn Error>> {
    let dir = tempfile::tempdir()?;
    for flag in [false, true] {
        let mut command = Command::new(env!("CARGO_BIN_EXE_auto-review"));
        command
            .env_clear()
            .env("AWS_ENDPOINT_URL_DYNAMODB", "http://127.0.0.1:1")
            .env("AWS_REGION", "us-east-1")
            .env("AWS_ACCESS_KEY_ID", "fixture")
            .env("AWS_SECRET_ACCESS_KEY", "fixture")
            .env("AR_FINDINGS_DB", dir.path())
            .args(["agentcore", "serve", "--bind", "invalid"]);
        if flag {
            command.args(["--findings-dynamodb-table", "findings"]);
        } else {
            command.env("AGENTCORE_FINDINGS_DYNAMODB_TABLE", "findings");
        }
        let output = command.output()?;
        let error = String::from_utf8(output.stderr)?;
        assert!(error.contains("invalid AgentCore bind address"), "{error}");
    }
    Ok(())
}
