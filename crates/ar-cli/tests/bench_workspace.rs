//! Exercise verifier selection through the public CLI with a local provider.
#![cfg(test)]

use core::error::Error;
use serde_json::{json, Value};
use std::fs;
use std::process::Command;
use tempfile::tempdir;
use tokio::task::spawn_blocking;
use wiremock::matchers::body_partial_json;
use wiremock::{Mock, MockServer, ResponseTemplate};

/// Replay a labelled finding and inspect the cheap-tier prompt.
#[tokio::test]
#[expect(
    clippy::panic_in_result_fn,
    clippy::indexing_slicing,
    clippy::default_numeric_fallback,
    reason = "Use direct assertions on JSON keys and small integers in mock responses. Setup errors propagate separately."
)]
async fn bench_selects_workspace_tools() -> Result<(), Box<dyn Error + Send + Sync>> {
    let root = tempdir()?;
    fs::create_dir_all(root.path().join("snapshot"))?;
    fs::write(
        root.path().join("fixture.json"),
        json!({
            "name":"workspace","pr_title":"Update caller","workspace":"snapshot",
            "diff":"@@ -1 +1 @@\n-before\n+after\n", "changed_files":["caller.py"]
        })
        .to_string(),
    )?;
    let server = MockServer::start().await;
    for (model, reply) in [
        (
            "gpt-4o",
            json!({"summary":"review","findings":[{"path":"caller.py","line_start":1,"severity":"warning","message":"missing check"}]}),
        ),
        (
            "gpt-4o-mini",
            json!({"tool":"verdict","keep":false,"reason":"guarded"}),
        ),
    ] {
        Mock::given(body_partial_json(json!({"model":model})))
            .respond_with(ResponseTemplate::new(200).set_body_json(json!({
                "choices":[{"message":{"content":reply.to_string()}}],
                "usage":{"prompt_tokens":100,"completion_tokens":10}
            })))
            .mount(&server)
            .await;
    }
    let url = server.uri();
    let output = spawn_blocking(move || {
        Command::new(env!("CARGO_BIN_EXE_auto-review"))
            .args([
                "bench",
                "run",
                "--json",
                "--llm-base-url",
                &url,
                "--llm-model",
                "gpt-4o",
                "--llm-cheap-model",
                "gpt-4o-mini",
                "--verify-mode",
                "agentic",
            ])
            .arg(root.path())
            .env_remove("LLM_API_KEY")
            .output()
    })
    .await??;
    assert!(
        output.status.success(),
        "{}",
        String::from_utf8_lossy(&output.stderr)
    );
    let requests = server
        .received_requests()
        .await
        .ok_or("request recording disabled")?;
    let verifier = requests
        .last()
        .ok_or("no verifier request")?
        .body_json::<Value>()?;
    assert_eq!(verifier["model"], "gpt-4o-mini");
    assert!(verifier["messages"].to_string().contains("read_file"));
    let report: Value = serde_json::from_slice(&output.stdout)?;
    assert_eq!(report["total_findings_initial"], 1);
    assert_eq!(report["total_findings_after_verify"], 0);
    Ok(())
}
