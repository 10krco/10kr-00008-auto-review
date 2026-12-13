//! A configured findings table must work without a local writable database.
#![cfg(test)]
use core::error::Error;
use serde_json::json;
use std::env;
use std::process::Command;
use tokio::process::Command as ChildCommand;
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

#[tokio::test]
#[expect(
    clippy::panic_in_result_fn,
    reason = "fallible runtime setup with assertions"
)]
async fn semantic_review_sends_posted_findings_to_the_configured_table(
) -> Result<(), Box<dyn Error>> {
    use core::time::Duration;
    use std::net::TcpListener;
    use tokio::time::{sleep, timeout};
    let server = services().await;
    let address = TcpListener::bind("127.0.0.1:0")?.local_addr()?;
    let mut process = ChildCommand::new(env!("CARGO_BIN_EXE_auto-review"))
        .env_clear()
        .envs(env::var_os("SSL_CERT_FILE").map(|path| ("SSL_CERT_FILE", path)))
        .env("AWS_ENDPOINT_URL_DYNAMODB", server.uri())
        .env("AWS_REGION", "us-east-1")
        .env("AWS_ACCESS_KEY_ID", "fixture")
        .env("AWS_SECRET_ACCESS_KEY", "fixture")
        .env("AGENTCORE_FINDINGS_DYNAMODB_TABLE", "findings")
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
    client
        .post(format!("http://{address}/invocations"))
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
