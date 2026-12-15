//! A configured findings table must work without a local writable database.
#![cfg(test)]
use core::error::Error;
use serde_json::json;
use std::env;
use std::process::Command;
use tokio::process::{Child, Command as ChildCommand};
use wiremock::matchers::{header, method, path};
use wiremock::{Mock, MockServer, ResponseTemplate};

/// Pull request served by the fixture.
const NUMBER: u64 = 7;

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

/// `AgentCore`, Forgejo, model and `DynamoDB` all communicate on loopback.
async fn services() -> MockServer {
    const REVIEW: u64 = 1234;
    let server = MockServer::start().await;
    for (verb, uri, reply) in [
        (
            "GET",
            "/api/v1/repos/o/r/pulls/7",
            json!({
                "number":NUMBER,"title":"review","body":"","draft":false,"state":"open",
                "head":{"ref":"topic","sha":"deadbeef"},"base":{"ref":"main","sha":"cafef00d"}
            }),
        ),
        (
            "GET",
            "/api/v1/repos/o/r/pulls/7/files",
            json!([{"filename":"src/x.rs","status":"modified"}]),
        ),
        (
            "POST",
            "/api/v1/repos/o/r/issues/7/comments",
            json!({"id":NUMBER}),
        ),
        ("POST", "/api/v1/repos/o/r/statuses/deadbeef", json!({})),
        (
            "POST",
            "/api/v1/repos/o/r/pulls/7/reviews",
            json!({"id":REVIEW,"state":"REQUEST_CHANGES"}),
        ),
        (
            "POST",
            "/v1/chat/completions",
            json!({
                "choices":[{"message":{"content":r#"{"summary":"one issue","findings":[{"path":"src/x.rs","line_start":1,"severity":"error","message":"WIDGET-FINDING"}]}"#}}]
            }),
        ),
    ] {
        Mock::given(method(verb))
            .and(path(uri))
            .respond_with(ResponseTemplate::new(200).set_body_json(reply))
            .mount(&server)
            .await;
    }
    Mock::given(path("/api/v1/repos/o/r/pulls/7.diff"))
        .respond_with(
            ResponseTemplate::new(200)
                .set_body_string("diff --git a/src/x.rs b/src/x.rs\n@@ -1 +1 @@\n-old\n+new\n"),
        )
        .mount(&server)
        .await;
    for action in ["Query", "TransactWriteItems"] {
        Mock::given(header(
            "x-amz-target",
            format!("DynamoDB_20120810.{action}"),
        ))
        .respond_with(ResponseTemplate::new(200).set_body_json(json!({})))
        .mount(&server)
        .await;
    }
    server
}

/// Start a runtime backed by the loopback services.
async fn runtime(
    server: &MockServer,
    configured: bool,
) -> Result<(Child, reqwest::Client, String), Box<dyn Error>> {
    use core::time::Duration;
    use std::net::TcpListener;
    use tokio::time::{sleep, timeout};

    let address = TcpListener::bind("127.0.0.1:0")?.local_addr()?;
    let mut command = ChildCommand::new(env!("CARGO_BIN_EXE_auto-review"));

    let process = command
        .env_clear()
        .envs(configured.then_some(("AGENTCORE_FINDINGS_DYNAMODB_TABLE", "findings")))
        .envs(env::var_os("SSL_CERT_FILE").map(|path| ("SSL_CERT_FILE", path)))
        .env("AWS_ENDPOINT_URL_DYNAMODB", server.uri())
        .env("AWS_REGION", "us-east-1")
        .env("AWS_ACCESS_KEY_ID", "fixture")
        .env("AWS_SECRET_ACCESS_KEY", "fixture")
        .args([
            "agentcore",
            "serve",
            "--bind",
            &address.to_string(),
            "--forgejo-url",
            &server.uri(),
            "--token",
            "fixture",
            "--llm-base-url",
            &server.uri(),
        ])
        .kill_on_drop(true)
        .spawn()?;
    let client = reqwest::Client::builder()
        .no_proxy()
        .timeout(Duration::from_secs(15))
        .build()?;
    timeout(Duration::from_secs(15), async {
        while client
            .get(format!("http://{address}/ping"))
            .send()
            .await
            .is_err()
        {
            sleep(Duration::from_millis(20)).await;
        }
    })
    .await?;
    Ok((process, client, format!("http://{address}/invocations")))
}

#[tokio::test]
#[expect(
    clippy::panic_in_result_fn,
    reason = "fallible runtime setup with assertions"
)]
async fn outcome_evaluation_uses_host_state_and_allows_close_after_open(
) -> Result<(), Box<dyn Error>> {
    let server = services().await;
    let payload = json!({"provider":"forgejo","kind":"outcome_evaluation","owner":"o","repo":"r","pr_number":NUMBER});
    let (mut process, client, url) = runtime(&server, true).await?;
    let open = client.post(&url).json(&payload).send().await?;
    assert_eq!(open.status(), reqwest::StatusCode::CONFLICT);
    let body = open.json::<serde_json::Value>().await?;
    assert_eq!(
        body.get("error").ok_or("error")?,
        "pull_request_open",
        "{body}"
    );
    for merged in [false, true] {
        Mock::given(path("/api/v1/repos/o/r/pulls/7"))
            .respond_with(ResponseTemplate::new(200).set_body_json(json!({
                "number":NUMBER,"title":"review","body":"","draft":false,"state":"closed","merged":merged,
                "head":{"ref":"topic","sha":"final"},"base":{"ref":"main","sha":"cafef00d"}
            }))).with_priority(1).up_to_n_times(1).mount(&server).await;
        let response = client
            .post(&url)
            .json(&payload)
            .send()
            .await?
            .json::<serde_json::Value>()
            .await?;
        assert_eq!(
            response.get("status").ok_or("status")?,
            "completed",
            "{response}"
        );
        assert_eq!(
            response.get("message").ok_or("message")?,
            if merged {
                "evaluated merged pull request"
            } else {
                "evaluated closed pull request"
            }
        );
    }
    process.kill().await?;
    let requests = server.received_requests().await.ok_or("requests")?;
    assert!(requests
        .iter()
        .any(|request| String::from_utf8_lossy(&request.body).contains("REPO#forgejo#o/r")));
    Ok(())
}

#[tokio::test]
#[expect(
    clippy::panic_in_result_fn,
    reason = "fallible runtime setup with assertions"
)]
async fn unconfigured_close_skips_host_and_review_still_requires_head() -> Result<(), Box<dyn Error>>
{
    let server = services().await;
    let (mut process, client, url) = runtime(&server, false).await?;
    let mut payload = json!({"provider":"forgejo","kind":"semantic_review","owner":"o","repo":"r","pr_number":NUMBER});
    let review = client.post(&url).json(&payload).send().await?;
    assert_eq!(review.status(), reqwest::StatusCode::BAD_REQUEST);
    *payload.get_mut("kind").ok_or("kind")? = json!("outcome_evaluation");
    let response = client
        .post(url)
        .json(&payload)
        .send()
        .await?
        .error_for_status()?
        .json::<serde_json::Value>()
        .await?;
    assert_eq!(response.get("status").ok_or("status")?, "not_configured");
    assert!(server
        .received_requests()
        .await
        .ok_or("requests")?
        .is_empty());
    process.kill().await?;
    Ok(())
}

#[tokio::test]
#[expect(
    clippy::panic_in_result_fn,
    reason = "fallible runtime setup with assertions"
)]
async fn semantic_review_sends_posted_findings_to_the_configured_table(
) -> Result<(), Box<dyn Error>> {
    let server = services().await;
    let (mut process, client, url) = runtime(&server, true).await?;
    client
        .post(url)
        .json(&json!({
            "provider":"forgejo","kind":"semantic_review","owner":"o","repo":"r",
            "pr_number":NUMBER,"head_sha":"deadbeef","force":true
        }))
        .send()
        .await?
        .error_for_status()?;
    process.kill().await?;
    let requests = server.received_requests().await.ok_or("requests")?;
    let transaction = requests
        .iter()
        .find_map(|request| {
            let body = serde_json::from_slice::<serde_json::Value>(&request.body).ok()?;
            body.get("TransactItems").cloned()
        })
        .ok_or("missing DynamoDB write")?;
    let items = transaction.as_array().ok_or("items")?;
    for prefix in ["PR#0000000007#RUN#1234", "PR#0000000007#FINDING#"] {
        assert!(
            items.iter().any(|entry| {
                entry
                    .pointer("/Update/TableName")
                    .and_then(serde_json::Value::as_str)
                    == Some("findings")
                    && entry
                        .pointer("/Update/Key/pk/S")
                        .and_then(serde_json::Value::as_str)
                        == Some("REPO#forgejo#o/r")
                    && entry
                        .pointer("/Update/Key/sk/S")
                        .and_then(serde_json::Value::as_str)
                        .is_some_and(|sk| sk.starts_with(prefix))
            }),
            "missing {prefix} in {transaction}"
        );
    }
    Ok(())
}

/// Report exhaustion separately from success and leave the commit status pending.
#[tokio::test]
#[expect(
    clippy::panic_in_result_fn,
    reason = "fallible runtime setup with assertions"
)]
async fn exhausted_review_once_reports_pending_status() -> Result<(), Box<dyn Error>> {
    let server = services().await;
    let output = ChildCommand::new(env!("CARGO_BIN_EXE_auto-review"))
        .env_clear()
        .envs(env::var_os("SSL_CERT_FILE").map(|path| ("SSL_CERT_FILE", path)))
        .env("FORGEJO_BASE_URL", server.uri())
        .env("FORGEJO_TOKEN", "fixture")
        .env("LLM_BASE_URL", format!("{}/v1", server.uri()))
        .env("AR_REVIEW_TOKEN_CAP", "0")
        .args(["review", "once", "--owner", "o", "--repo", "r", "--pr", "7"])
        .output()
        .await?;
    assert!(output.status.success(), "{output:?}");
    let stdout = String::from_utf8(output.stdout)?;
    assert!(
        stdout.contains("Review budget exhausted.") && !stdout.contains("posted review"),
        "{stdout}"
    );
    let requests = server.received_requests().await.ok_or("requests")?;
    let posted = |suffix: &str| {
        requests
            .iter()
            .rev()
            .find(|request| {
                request.method.as_str() == "POST" && request.url.path().ends_with(suffix)
            })
            .and_then(|request| serde_json::from_slice::<serde_json::Value>(&request.body).ok())
    };
    let review = posted("/pulls/7/reviews").ok_or("missing exhaustion note")?;
    assert_eq!(review.get("event"), Some(&json!("COMMENT")));
    assert!(review
        .get("body")
        .and_then(serde_json::Value::as_str)
        .is_some_and(|body| body.contains("Budget exhausted (token cap): 0 findings")));
    let status = posted("/statuses/deadbeef").ok_or("missing pending status")?;
    assert_eq!(status.get("state"), Some(&json!("pending")));
    assert_eq!(
        status.get("description"),
        Some(&json!("auto_review: budget exhausted (token cap)"))
    );
    Ok(())
}
