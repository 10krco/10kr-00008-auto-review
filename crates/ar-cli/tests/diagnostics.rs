//! Operator reports against local Forgejo and gateway fixtures.
#![cfg(test)]
#![expect(
    clippy::panic_in_result_fn,
    reason = "propagate fixture errors and assert CLI output"
)]
use core::error::Error;

use std::{env, process::Command};

use serde_json::json;
use wiremock::{
    matchers::{header, method, path},
    Mock, MockServer, ResponseTemplate,
};

type TestResult = Result<(), Box<dyn Error>>;

fn cli() -> Command {
    let mut cmd = Command::new(env!("CARGO_BIN_EXE_auto-review"));
    cmd.env_clear()
        .env("PATH", env::var_os("PATH").unwrap_or_default());
    cmd.arg("ops");
    cmd
}

#[tokio::test]
async fn doctor_distinguishes_reachability_from_authentication() -> TestResult {
    let server = MockServer::start().await;
    Mock::given(method("GET"))
        .and(path("/api/v1/version"))
        .respond_with(ResponseTemplate::new(200).set_body_json(json!({"version":"9.1.2"})))
        .expect(2)
        .mount(&server)
        .await;
    Mock::given(method("GET"))
        .and(path("/api/v1/user"))
        .and(header("Authorization", "token fixture"))
        .respond_with(ResponseTemplate::new(200))
        .expect(1)
        .mount(&server)
        .await;
    let mut cmd = cli();
    cmd.args([
        "doctor",
        "--forgejo-url",
        &server.uri(),
        "--webhook-secret",
        "abcdefghabcdefgh",
    ]);
    let anonymous = cmd.output()?;
    assert!(anonymous.status.success(), "{anonymous:?}");
    let report = String::from_utf8(anonymous.stdout)?;
    assert!(
        report.contains("[WARN] forgejo") && report.contains("reachable (server version 9.1.2)"),
        "{report}"
    );
    assert!(report.contains("[SKIP] llm"));
    assert!(report.contains("[PASS] webhook-secret") && report.contains("16 chars, OK"));
    let git = Command::new("git").arg("--version").output()?;
    let version = String::from_utf8(git.stdout)?;
    if let Some(warning) = ar_review::local_diff_git_version_warning(&version) {
        assert!(report.contains(&warning), "{report}");
    } else {
        assert!(report.contains(version.trim()), "{report}");
    }
    let authenticated = cmd.args(["--token", "fixture"]).output()?;
    assert!(authenticated.status.success(), "{authenticated:?}");
    let result = String::from_utf8(authenticated.stdout)?;
    assert!(
        result.contains("[PASS] forgejo") && result.contains("connected; server version 9.1.2")
    );
    Ok(())
}

#[cfg(target_os = "linux")]
#[test]
fn doctor_distinguishes_disabled_bare_mode_from_invalid_input() -> TestResult {
    let disabled = cli()
        .env("AR_GATEWAY_BARE", " OFF ")
        .arg("doctor")
        .output()?;
    assert!(disabled.status.success());
    assert!(
        String::from_utf8(disabled.stdout)?.contains("gateway will attempt embedded OCI isolation")
    );
    let invalid = cli()
        .env("AR_GATEWAY_BARE", "sometimes")
        .arg("doctor")
        .output()?;
    assert!(!invalid.status.success());
    assert!(
        String::from_utf8(invalid.stderr)?.contains("AR_GATEWAY_BARE has an unrecognized value")
    );
    Ok(())
}

#[tokio::test]
async fn status_reports_decided_success_rate_and_omits_zero_exhaustion() -> TestResult {
    let server = MockServer::start().await;
    for (endpoint, body) in [
        ("/version", r#"{"version":"1.2.3"}"#),
        ("/info", r#"{"bot_login":"reviewer"}"#),
        (
            "/metrics",
            concat!(
                "auto_review_reviews_succeeded_total 2\n",
                "auto_review_reviews_completed_count 3\n",
                "auto_review_reviews_budget_exhausted_total 0\n"
            ),
        ),
    ] {
        Mock::given(method("GET"))
            .and(path(endpoint))
            .respond_with(ResponseTemplate::new(200).set_body_string(body))
            .expect(1)
            .mount(&server)
            .await;
    }
    let output = cli()
        .args(["status", "--gateway-url", &server.uri()])
        .output()?;
    assert!(output.status.success(), "{output:?}");
    let report = String::from_utf8(output.stdout)?;
    for expected in ["1.2.3", "reviewer", "success rate", "66.7%"] {
        assert!(report.contains(expected), "{report}");
    }
    assert!(!report.contains("budget exhausted"));
    Ok(())
}
