//! Exercise verifier selection through the public CLI with a local provider.
#![cfg(test)]

use core::error::Error;
use core::time::Duration;
use serde_json::{json, Value};
use std::fs;
#[cfg(unix)]
use std::os::unix::fs::symlink;
use std::process::Command;
use tempfile::tempdir;
use tokio::task::spawn_blocking;
use wiremock::matchers::{body_partial_json, body_string_contains, method};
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
    fs::write(root.path().join("snapshot/config.json"), "{}")?;
    fs::write(root.path().join("martian-adjudications.json"), "{}")?;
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
    assert_eq!(report["fixtures"], 1);
    assert_eq!(report["total_findings_initial"], 1);
    assert_eq!(report["total_findings_after_verify"], 0);
    let row = &report["results"][0];
    assert_eq!(row["verify_mode_used"], "agentic");
    // Both requests contribute 100 input and 10 output tokens each.
    assert_eq!(row["estimated_cost_usd"], report["estimated_cost_usd"]);
    assert!((row["estimated_cost_usd"].as_f64().ok_or("missing cost")? - 0.000_671).abs() < 1e-10);
    Ok(())
}

/// Compare against a pre-cost baseline and enforce a zero p99 budget.
#[tokio::test]
#[expect(
    clippy::default_numeric_fallback,
    reason = "Mock counters are small JSON integers."
)]
async fn bench_falls_back_and_obeys_latency_budget() -> Result<(), Box<dyn Error + Send + Sync>> {
    for usage in [
        Value::Null,
        json!({"prompt_tokens": 100}),
        json!({"completion_tokens": 10}),
    ] {
        check_unpriced_fallback(usage).await?;
    }
    Ok(())
}

#[expect(
    clippy::indexing_slicing,
    clippy::default_numeric_fallback,
    reason = "Assert the CLI JSON shape directly using small fixture numbers."
)]
async fn check_unpriced_fallback(usage: Value) -> Result<(), Box<dyn Error + Send + Sync>> {
    let root = tempdir()?;
    fs::write(
        root.path().join("fixture.json"),
        json!({
            "name":"plain","pr_title":"Update caller","diff":"+after","changed_files":["caller.py"]
        })
        .to_string(),
    )?;
    fs::write(root.path().join("baseline"),json!({
        "fixtures":1,"successes":1,"failures":0,"total_findings_initial":0,
        "total_findings_after_verify":0,"mean_latency_ms":0,"median_latency_ms":0,"p99_latency_ms":0
    }).to_string())?;
    let server = MockServer::start().await;
    Mock::given(body_partial_json(json!({"model":"gpt-4o"})))
        .respond_with(
            ResponseTemplate::new(200)
                .set_delay(Duration::from_millis(12))
                .set_body_json(
                    json!({"usage":usage,"choices":[{"message":{"content":r#"{"summary":"ok","findings":[{"path":"caller.py","line_start":1,"severity":"warning","message":"missing check"}]}"#}}]}),
                ),
        )
        .mount(&server)
        .await;
    Mock::given(body_partial_json(json!({"model":"gpt-4o-mini"})))
        .respond_with(ResponseTemplate::new(200).set_body_json(json!({"usage":{"prompt_tokens":10,"completion_tokens":10},"choices":[{"message":{"content":r#"{"verdicts":[{"finding_index":0,"keep":false}]}"#}}]})))
        .expect(1)
        .mount(&server).await;
    let url = server.uri();
    let output = spawn_blocking(move || {
        Command::new(env!("CARGO_BIN_EXE_auto-review"))
            .current_dir(root.path())
            .args([
                "bench",
                "run",
                ".",
                "--json",
                "--llm-base-url",
                &url,
                "--llm-model",
                "gpt-4o",
                "--llm-cheap-model",
                "gpt-4o-mini",
                "--verify-mode",
                "agentic",
                "--baseline",
                "baseline",
                "--fail-on-regression",
                "--latency-budget-ms",
                "0",
            ])
            .env_remove("LLM_API_KEY")
            .output()
    })
    .await??;
    assert!(!output.status.success());
    assert!(
        String::from_utf8_lossy(&output.stderr).contains("regression vs baseline"),
        "{}",
        String::from_utf8_lossy(&output.stderr)
    );
    let report: Value = serde_json::from_slice(&output.stdout)?;
    assert_eq!(report["successes"], 1);
    assert_eq!(report["total_findings_initial"], 1);
    assert_eq!(report["total_findings_after_verify"], 0);
    assert_eq!(report.get("estimated_cost_usd"), Some(&Value::Null));
    assert_eq!(
        report["results"][0].get("estimated_cost_usd"),
        Some(&Value::Null)
    );
    assert_eq!(report["results"][0]["verify_mode_used"], "simple");
    assert_eq!(
        report["comparison"].get("estimated_cost_usd_delta"),
        Some(&Value::Null)
    );
    Ok(())
}

/// Invalid snapshots never reach the provider, and no cheap tier means no verifier.
#[tokio::test]
#[expect(
    clippy::panic_in_result_fn,
    clippy::indexing_slicing,
    clippy::default_numeric_fallback,
    reason = "The CLI result array follows sorted fixture names. Setup errors propagate separately."
)]
async fn bench_without_cheap_model_skips_verification() -> Result<(), Box<dyn Error + Send + Sync>>
{
    let root = tempdir()?;
    let fixtures = root.path().join("fixtures");
    fs::create_dir_all(fixtures.join("workspace"))?;
    fs::create_dir_all(root.path().join("outside"))?;
    #[cfg(unix)]
    symlink(root.path().join("outside"), fixtures.join("link"))?;
    for (name, workspace) in [
        ("a", "workspace"),
        ("b", "../outside"),
        #[cfg(unix)]
        ("c", "link"),
    ] {
        fs::write(fixtures.join(format!("{name}.json")),json!({"name":name,"pr_title":"Change","workspace":workspace,"diff":"+line","changed_files":["caller.py"]}).to_string())?;
    }
    let server = MockServer::start().await;
    Mock::given(body_partial_json(json!({"model":"gpt-4o"})))
        .respond_with(ResponseTemplate::new(200).set_body_json(
            json!({"choices":[{"message":{"content":r#"{"summary":"ok","findings":[]}"#}}]}),
        ))
        .expect(1)
        .mount(&server)
        .await;
    let url = server.uri();
    let output = spawn_blocking(move || {
        Command::new(env!("CARGO_BIN_EXE_auto-review"))
            .args([
                "bench",
                "run",
                "--json",
                "--llm-model",
                "gpt-4o",
                "--llm-base-url",
                &url,
                "--verify-mode",
                "agentic",
            ])
            .arg(fixtures)
            .env_remove("LLM_API_KEY")
            .env_remove("LLM_CHEAP_MODEL")
            .output()
    })
    .await??;
    assert!(
        output.status.success(),
        "{}",
        String::from_utf8_lossy(&output.stderr)
    );
    let report: Value = serde_json::from_slice(&output.stdout)?;
    assert_eq!(report["successes"], 1);
    assert_eq!(report["failures"], if cfg!(unix) { 2 } else { 1 });
    let rows = &report["results"];
    assert!(rows[1]["error"]
        .as_str()
        .is_some_and(|error| error.contains("beneath")));
    #[cfg(unix)]
    assert!(rows[2]["error"]
        .as_str()
        .is_some_and(|error| error.contains("beneath")));
    assert_eq!(rows[0].get("verify_mode_used"), Some(&Value::Null));
    Ok(())
}

/// A malformed baseline must fail before a paid provider call.
#[tokio::test]
#[expect(
    clippy::panic_in_result_fn,
    reason = "Assert the CLI error and request count directly."
)]
async fn bench_checks_baseline_before_replay() -> Result<(), Box<dyn Error + Send + Sync>> {
    let root = tempdir()?;
    fs::write(
        root.path().join("fixture.json"),
        json!({"name":"plain","pr_title":"Update","diff":"+after","changed_files":["caller.py"]})
            .to_string(),
    )?;
    fs::write(root.path().join("baseline"), "bad JSON")?;
    let server = MockServer::start().await;
    let url = server.uri();
    let output = spawn_blocking(move || {
        Command::new(env!("CARGO_BIN_EXE_auto-review"))
            .current_dir(root.path())
            .args([
                "bench",
                "run",
                ".",
                "--json",
                "--llm-base-url",
                &url,
                "--baseline",
                "baseline",
            ])
            .env_remove("LLM_API_KEY")
            .output()
    })
    .await??;
    assert!(!output.status.success());
    assert!(String::from_utf8_lossy(&output.stderr).contains("parse baseline"));
    assert!(server
        .received_requests()
        .await
        .is_some_and(|calls| calls.is_empty()));
    Ok(())
}

/// Capture the finding the first verifier drops, then verify it again without generation.
#[tokio::test]
#[expect(
    clippy::indexing_slicing,
    clippy::default_numeric_fallback,
    clippy::panic_in_result_fn,
    reason = "Assert JSON keys directly with small fixture numbers after fallible setup."
)]
async fn bench_records_before_verification_and_replays_only_cheap_calls(
) -> Result<(), Box<dyn Error + Send + Sync>> {
    let root = tempdir()?;
    fs::write(root.path().join("fixture.json"),json!({
        "name":"caller","pr_title":"Change contract","diff":"+after","changed_files":["caller.py"],
        "expected":[{"path":"caller.py","line":1}]
    }).to_string())?;
    let server = MockServer::start().await;
    let generated = json!({"summary":"review","findings":[{"path":"caller.py","line_start":1,"severity":"warning","message":"missing check"}]});
    for (model, reply, calls) in [
        ("gpt-4o", generated, 1),
        (
            "gpt-4o-mini",
            json!({"verdicts":[{"finding_index":0,"keep":false}]}),
            2,
        ),
    ] {
        Mock::given(body_partial_json(json!({"model":model})))
            .respond_with(ResponseTemplate::new(200).set_body_json(json!({
                "choices":[{"message":{"content":reply.to_string()}}],
                "usage":{"prompt_tokens":100,"completion_tokens":10}
            })))
            .expect(calls)
            .mount(&server)
            .await;
    }
    for flag in ["--record-findings", "--replay-findings"] {
        let dir = root.path().to_owned();
        let url = server.uri();
        let output = spawn_blocking(move || {
            Command::new(env!("CARGO_BIN_EXE_auto-review"))
                .current_dir(dir)
                .args([
                    "bench",
                    "run",
                    "fixture.json",
                    "--json",
                    "--llm-base-url",
                    &url,
                    "--llm-model",
                    "gpt-4o",
                    "--llm-cheap-model",
                    "gpt-4o-mini",
                    flag,
                    "out.json",
                ])
                .env_remove("LLM_API_KEY")
                .output()
        })
        .await??;
        assert!(
            output.status.success(),
            "{}",
            String::from_utf8_lossy(&output.stderr)
        );
        let report: Value = serde_json::from_slice(&output.stdout)?;
        assert_eq!(report["total_findings_initial"], 1);
        assert_eq!(report["total_findings_after_verify"], 0);
        if flag == "--replay-findings" {
            assert!(
                (report["estimated_cost_usd"]
                    .as_f64()
                    .ok_or("missing cost")?
                    - 0.000_021)
                    .abs()
                    < 1e-10
            );
        }
    }
    let requests = server.received_requests().await.ok_or("missing requests")?;
    assert_eq!(
        requests[1].body_json::<Value>()?,
        requests[2].body_json::<Value>()?
    );
    for (model, message) in [
        ("unavailable", "incomplete verifier verdicts"),
        (" ", "LLM_CHEAP_MODEL"),
    ] {
        let dir = root.path().to_owned();
        let url = server.uri();
        let output = spawn_blocking(move || {
            Command::new(env!("CARGO_BIN_EXE_auto-review"))
                .current_dir(dir)
                .args([
                    "bench",
                    "run",
                    "fixture.json",
                    "--json",
                    "--llm-base-url",
                    &url,
                    "--replay-findings",
                    "out.json",
                ])
                .env("LLM_CHEAP_MODEL", model)
                .env_remove("LLM_API_KEY")
                .output()
        })
        .await??;
        assert!(!output.status.success(), "{model} unexpectedly succeeded");
        assert!(String::from_utf8_lossy(&output.stderr).contains(message));
    }
    Ok(())
}

/// Billable turns do not establish that a verifier reached a verdict.
#[tokio::test]
#[expect(
    clippy::default_numeric_fallback,
    clippy::panic_in_result_fn,
    reason = "Use small integers in mock responses and propagate setup errors."
)]
async fn bench_replay_requires_a_verdict_for_every_candidate(
) -> Result<(), Box<dyn Error + Send + Sync>> {
    let root = tempdir()?;
    fs::create_dir_all(root.path().join("snapshot"))?;
    fs::write(root.path().join("snapshot/caller.py"), "after")?;
    fs::write(root.path().join("fixture.json"),json!({
        "name":"caller","pr_title":"Change contract","diff":"+after","changed_files":["caller.py"],"workspace":"snapshot"
    }).to_string())?;
    fs::write(root.path().join("record.json"),json!({"caller":{
        "diff_sha256":"a195d2a1323e444deabe568f4de41e35bc34f9f5842e813fcb5e573fcfe3162b",
        "findings":[{"path":"caller.py","line_start":1,"severity":"warning","category":"style","message":"missing check"}]
    }}).to_string())?;
    for (mode, content, expected_calls) in [
        ("agentic", r#"{"tool":"read_file","path":"caller.py"}"#, 2),
        ("simple", "invalid", 1),
        ("simple", r#"{"verdicts":[]}"#, 1),
    ] {
        let server = MockServer::start().await;
        // The second agentic request receives wiremock's default 404.
        Mock::given(body_partial_json(json!({"model":"gpt-4o-mini"})))
            .respond_with(ResponseTemplate::new(200).set_body_json(json!({
                "choices":[{"message":{"content":content}}],
                "usage":{"prompt_tokens":100,"completion_tokens":10}
            })))
            .up_to_n_times(1)
            .expect(1)
            .mount(&server)
            .await;
        let dir = root.path().to_owned();
        let url = server.uri();
        let output = spawn_blocking(move || {
            Command::new(env!("CARGO_BIN_EXE_auto-review"))
                .current_dir(dir)
                .args([
                    "bench",
                    "run",
                    "fixture.json",
                    "--json",
                    "--llm-base-url",
                    &url,
                    "--llm-cheap-model",
                    "gpt-4o-mini",
                    "--verify-mode",
                    mode,
                    "--replay-findings",
                    "record.json",
                ])
                .env_remove("LLM_API_KEY")
                .output()
        })
        .await??;
        assert_eq!(
            server
                .received_requests()
                .await
                .ok_or("missing calls")?
                .len(),
            expected_calls
        );
        assert!(
            !output.status.success(),
            "{mode} scored an incomplete replay"
        );
        assert!(String::from_utf8_lossy(&output.stderr).contains("incomplete verifier verdicts"));
    }
    Ok(())
}

/// Listing only neutral locations still makes other findings spurious.
#[tokio::test]
#[expect(
    clippy::default_numeric_fallback,
    clippy::indexing_slicing,
    clippy::panic_in_result_fn,
    reason = "Assert JSON keys and small fixture counts directly after fallible setup."
)]
async fn bench_scores_neutral_only_fixtures() -> Result<(), Box<dyn Error + Send + Sync>> {
    let root = tempdir()?;
    fs::write(root.path().join("fixture.json"),json!({
        "name":"neutral","pr_title":"Change contract","diff":"+one\n+two","changed_files":["caller.py"],
        "also_valid":[{"path":"caller.py","line":1}]
    }).to_string())?;
    let server = MockServer::start().await;
    let generated = json!({"summary":"review","findings":[
        {"path":"caller.py","line_start":1,"severity":"warning","message":"neutral"},
        {"path":"caller.py","line_start":2,"severity":"warning","message":"spurious"}
    ]});
    Mock::given(body_partial_json(json!({"model":"gpt-4o"})))
        .respond_with(ResponseTemplate::new(200).set_body_json(json!({
            "choices":[{"message":{"content":generated.to_string()}}]
        })))
        .expect(1)
        .mount(&server)
        .await;
    let url = server.uri();
    let output = spawn_blocking(move || {
        Command::new(env!("CARGO_BIN_EXE_auto-review"))
            .current_dir(root.path())
            .args([
                "bench",
                "run",
                "fixture.json",
                "--json",
                "--llm-base-url",
                &url,
                "--llm-model",
                "gpt-4o",
            ])
            .env_remove("LLM_API_KEY")
            .env_remove("LLM_CHEAP_MODEL")
            .output()
    })
    .await??;
    assert!(output.status.success());
    let report: Value = serde_json::from_slice(&output.stdout)?;
    assert_eq!(report["total_findings_after_verify"], 2);
    assert_eq!(
        report["results"][0]["label_match"],
        json!({"expected":0,"matched":0,"missed":0,"spurious":1})
    );
    assert_eq!(report["label_score"]["spurious_total"], 1);
    Ok(())
}

/// A missing judge must be detected before generating even unlabelled fixtures.
#[tokio::test]
#[expect(
    clippy::panic_in_result_fn,
    clippy::indexing_slicing,
    reason = "Check the CLI diagnostic and absence of calls."
)]
async fn martian_requires_judge_before_generation() -> Result<(), Box<dyn Error + Send + Sync>> {
    let root = tempdir()?;
    let fixtures = root.path().to_owned();
    for name in ["a", "b"] {
        let mut fixture =
            json!({"name":name,"pr_title":"Change","diff":"+line","changed_files":["caller.py"]});
        if name == "b" {
            fixture["expected_issues"] =
                json!([{"category":"bug","comment":"broken","severity":"high"}]);
        }
        fs::write(fixtures.join(format!("{name}.json")), fixture.to_string())?;
    }
    let server = MockServer::start().await;
    let url = server.uri();
    let output = spawn_blocking(move || {
        Command::new(env!("CARGO_BIN_EXE_auto-review"))
            .args(["bench", "run", "--json", "--llm-base-url", &url])
            .arg(fixtures)
            .env_remove("LLM_API_KEY")
            .env_remove("LLM_CHEAP_MODEL")
            .output()
    })
    .await??;
    assert!(!output.status.success());
    assert!(String::from_utf8_lossy(&output.stderr).contains("--judge-model"));
    assert!(server
        .received_requests()
        .await
        .unwrap_or_default()
        .is_empty());
    Ok(())
}

/// A fixture carrying both location and semantic labels.
fn labelled_fixture() -> Value {
    json!({
        "name":"semantic","pr_title":"Change","diff":"diff --git a/caller.py b/caller.py\n--- a/caller.py\n+++ b/caller.py\n@@ -0,0 +1,3 @@\n+one\n+two\n+three\n","changed_files":["caller.py"],
        "expected":[{"path":"caller.py","line":1}],
        "expected_issues":[{"category":"perf","comment":"slow","severity":"high"},
        {"category":"bug","comment":"broken","severity":"high"}]
    })
}

/// Run one labelled fixture with a separate judge and check credential isolation.
#[expect(
    clippy::default_numeric_fallback,
    clippy::indexing_slicing,
    reason = "Inspect the public JSON contract and mocked requests after fallible setup."
)]
async fn judge_report(
    shared: bool,
    overlay: Option<Value>,
) -> Result<Value, Box<dyn Error + Send + Sync>> {
    let root = tempdir()?;
    fs::write(
        root.path().join("fixture.json"),
        labelled_fixture().to_string(),
    )?;
    let review = MockServer::start().await;
    let judge = MockServer::start().await;
    let mut generated = json!({"summary":"review","findings":[
        {"path":"caller.py","line_start":1,"severity":"warning","message":"expensive loop"}
    ]});
    if shared {
        generated["findings"].as_array_mut().ok_or("missing findings")?.push(
            json!({"path":"caller.py","line_start":2,"severity":"warning","message":"unrelated"}));
    }
    if let Some(decisions) = overlay.as_ref() {
        fs::write(root.path().join("overlay.json"), decisions.to_string())?;
        generated["findings"].as_array_mut().ok_or("missing findings")?.push(
            json!({"path":"caller.py","line_start":3,"severity":"warning","message":"unrelated noise"}));
    }
    Mock::given(method("POST"))
        .respond_with(ResponseTemplate::new(200).set_body_json(json!({
            "choices":[{"message":{"content":generated.to_string()}}]
        })))
        .expect(1)
        .mount(&review)
        .await;
    let verdicts = if shared {
        [("expensive loop", true), ("unrelated", false)]
    } else {
        [("slow", true), ("broken", false)]
    };
    for (comment, matched) in verdicts {
        let verdict = json!({"reasoning":"checked","match":matched,"confidence":0.9});
        Mock::given(body_partial_json(
            json!({"model":"judge","temperature":0.0}),
        ))
        .and(body_string_contains(comment))
        .respond_with(ResponseTemplate::new(200).set_body_json(json!({
            "choices":[{"message":{"content":verdict.to_string()}}]
        })))
        .expect(if overlay.is_some() && !matched {
            4
        } else if shared {
            2
        } else {
            1
        })
        .mount(&judge)
        .await;
    }
    let url = review.uri();
    let endpoint = judge.uri();
    let dir = root.path().to_owned();
    let output = spawn_blocking(move || {
        let mut command = Command::new(env!("CARGO_BIN_EXE_auto-review"));
        command.current_dir(dir).args(["bench", "run"]);
        if overlay.is_some() {
            command.args([
                "--adjudications",
                "overlay.json",
                "--dump-unmatched",
                "dump.json",
            ]);
        }
        command
            .args([
                ".",
                "--json",
                "--llm-base-url",
                &url,
                "--judge-base-url",
                &endpoint,
                "--judge-model",
                "judge",
            ])
            .env("LLM_API_KEY", "synthetic")
            .env_remove("LLM_CHEAP_MODEL")
            .env("LLM_OMIT_TEMPERATURE", "true")
            .output()
    })
    .await??;
    assert!(
        output.status.success(),
        "{}",
        String::from_utf8_lossy(&output.stderr)
    );
    let mut report: Value = serde_json::from_slice(&output.stdout)?;
    for request in judge.received_requests().await.unwrap_or_default() {
        assert!(!request.headers.contains_key("authorization"));
    }
    let dump = root.path().join("dump.json");
    if dump.exists() {
        report["dump"] = serde_json::from_slice(&fs::read(dump)?)?;
    }
    Ok(report)
}

/// The overlay excludes only valid unmatched posts, leaving golden recall intact.
#[tokio::test]
#[expect(
    clippy::default_numeric_fallback,
    clippy::indexing_slicing,
    clippy::panic_in_result_fn,
    reason = "Assert the CLI JSON contract after fallible setup."
)]
async fn martian_adjudications() -> Result<(), Box<dyn Error + Send + Sync>> {
    use ar_review::fingerprint::{fp_anchor, fp_text};
    let valid = fp_text("caller.py", "unrelated");
    let invalid = fp_text("caller.py", "unrelated noise");
    let report = judge_report(
        true,
        Some(json!({
            (valid.clone()):"valid_unlisted", (invalid.clone()):"invalid",
            (fp_text("caller.py", "expensive loop")):"valid_unlisted"
        })),
    )
    .await?;
    assert_eq!(
        report["dump"],
        json!([
            {"fixture":"semantic","path":"caller.py","line":2,"message":"unrelated","severity":"warning",
            "fp_anchor":fp_anchor("caller.py","correctness","two"),"fp_text":valid},
            {"fixture":"semantic","path":"caller.py","line":3,"message":"unrelated noise","severity":"warning",
            "fp_anchor":fp_anchor("caller.py","correctness","three"),"fp_text":invalid}
        ])
    );
    assert_eq!(report["fixtures"], 1);
    for profile in ["all", "core", "strict"] {
        let score = &report["issue_score"][profile];
        assert_eq!(score["adjudicated_valid"], 1);
        assert_eq!(score["false_positive"], 1);
        assert_eq!(score["precision"], 0.5);
        assert_eq!(score["precision_without_adjudications"], 1.0 / 3.0);
        assert_eq!(score["recall"], 1.0);
    }
    Ok(())
}

/// The judge sees every posted finding and receives no review token on a separate endpoint.
#[tokio::test]
#[expect(
    clippy::default_numeric_fallback,
    clippy::indexing_slicing,
    clippy::panic_in_result_fn,
    reason = "Inspect the public JSON contract and mocked requests after fallible setup."
)]
async fn martian_profiles() -> Result<(), Box<dyn Error + Send + Sync>> {
    let report = judge_report(false, None).await?;
    let score = &report["issue_score"];
    assert_eq!(score["judge_model"], "judge");
    assert_eq!(score["findings_per_pr"], 1.0);
    assert_eq!(score["strict"]["false_positive"], 0);
    assert_eq!(score["strict"]["matched"], 0);
    assert_eq!(
        score["core"],
        json!({"adjudicated_valid":0,"precision_without_adjudications":1.0,"matched":1,"missed":1,"false_positive":0,"precision":1.0,"recall":0.5,"f1":2.0/3.0,"f2":5.0/9.0})
    );
    assert_eq!(score["all"], score["core"]);
    assert_eq!(report["label_score"]["matched_total"], 1);
    Ok(())
}

/// One post can address both issues, but only half the posts are addressed.
#[tokio::test]
#[expect(
    clippy::default_numeric_fallback,
    clippy::indexing_slicing,
    clippy::panic_in_result_fn,
    reason = "Inspect the public JSON contract and mocked requests after fallible setup."
)]
async fn martian_shared_winner() -> Result<(), Box<dyn Error + Send + Sync>> {
    let report = judge_report(true, None).await?;
    let score = &report["issue_score"];
    assert_eq!(score["core"]["matched"], 2);
    assert_eq!(score["core"]["false_positive"], 1);
    assert_eq!(score["core"]["precision"], 0.5);
    assert_eq!(score["core"]["recall"], 1.0);
    assert_eq!(score["core"]["f1"], 2.0 / 3.0);
    assert_eq!(score["core"]["f2"], 5.0 / 6.0);
    Ok(())
}

/// An empty posted review has zero recall. Only drops beyond five points fail.
#[tokio::test]
#[expect(
    clippy::default_numeric_fallback,
    clippy::indexing_slicing,
    clippy::panic_in_result_fn,
    reason = "Inspect the public JSON contract and mocked requests after fallible setup."
)]
async fn martian_gate() -> Result<(), Box<dyn Error + Send + Sync>> {
    let root = tempdir()?;
    fs::write(
        root.path().join("fixture.json"),
        json!({
            "name":"empty","pr_title":"Change","diff":"+one","changed_files":["caller.py"],
            "expected_issues":[{"category":"bug","comment":"broken","severity":"high"}]
        })
        .to_string(),
    )?;
    let review = MockServer::start().await;
    Mock::given(method("POST"))
        .respond_with(ResponseTemplate::new(200).set_body_json(json!({
            "choices":[{"message":{"content":r#"{"summary":"ok","findings":[]}"#}}]
        })))
        .expect(4)
        .mount(&review)
        .await;
    let url = review.uri();
    let mut baseline = Value::Null;
    for (prior, gate, success) in [
        (None, false, true),
        (Some(0.05), true, true),
        (Some(0.051), false, true),
        (Some(0.051), true, false),
    ] {
        let mut command = Command::new(env!("CARGO_BIN_EXE_auto-review"));
        command
            .current_dir(root.path())
            .args([
                "bench",
                "run",
                "fixture.json",
                "--json",
                "--llm-base-url",
                &url,
            ])
            .env_remove("LLM_API_KEY")
            .env("LLM_CHEAP_MODEL", "cheap");
        if let Some(score) = prior {
            // Prior reports may predate the adjudication fields.
            for profile in ["strict", "core", "all"] {
                let fields = baseline["issue_score"][profile]
                    .as_object_mut()
                    .ok_or("missing profile")?;
                fields.remove("precision_without_adjudications");
                fields.remove("adjudicated_valid");
            }
            baseline["issue_score"]["core"]["f1"] = json!(score);
            fs::write(root.path().join("prior.json"), baseline.to_string())?;
            command.args(["--baseline", "prior.json"]);
        }
        if gate {
            command.arg("--martian-gate");
        }
        let output = spawn_blocking(move || command.output()).await??;
        let stderr = String::from_utf8_lossy(&output.stderr);
        assert_eq!(output.status.success(), success, "{stderr}");
        if !success {
            assert!(stderr.contains("core F1"));
        }
        baseline = serde_json::from_slice(&output.stdout)?;
        assert_eq!(baseline["issue_score"]["judge_model"], "cheap");
        assert_eq!(baseline["issue_score"]["core"]["missed"], 1);
    }
    Ok(())
}

/// Three of five goldens found by one post yields F1 of 0.75. Both sides round.
#[tokio::test]
#[expect(
    clippy::default_numeric_fallback,
    clippy::indexing_slicing,
    clippy::panic_in_result_fn,
    reason = "Compare the gate result with a rounded baseline from the CLI."
)]
async fn martian_nonzero_boundary() -> Result<(), Box<dyn Error + Send + Sync>> {
    let root = tempdir()?;
    let issues: Vec<_> = ["first", "second", "third", "fourth", "fifth"]
        .map(|comment| json!({"category":"bug","comment":comment,"severity":"high"}))
        .into();
    fs::write(root.path().join("fixture.json"),json!({"name":"rounding","pr_title":"Change","diff":"+one","changed_files":["caller.py"],"expected_issues":issues}).to_string())?;
    let review = MockServer::start().await;
    let generated = json!({"summary":"review","findings":[{"path":"caller.py","line_start":1,"severity":"warning","message":"shared"}]});
    Mock::given(body_partial_json(json!({"model":"review"})))
        .respond_with(
            ResponseTemplate::new(200)
                .set_body_json(json!({"choices":[{"message":{"content":generated.to_string()}}]})),
        )
        .expect(2)
        .mount(&review)
        .await;
    for (comment, matched) in [
        ("first", true),
        ("second", true),
        ("third", true),
        ("fourth", false),
        ("fifth", false),
    ] {
        let verdict = json!({"reasoning":"checked","match":matched,"confidence":0.9});
        Mock::given(body_partial_json(json!({"model":"judge"})))
            .and(body_string_contains(comment))
            .respond_with(
                ResponseTemplate::new(200).set_body_json(
                    json!({"choices":[{"message":{"content":verdict.to_string()}}]}),
                ),
            )
            .expect(2)
            .mount(&review)
            .await;
    }
    for gated in [false, true] {
        let mut command = Command::new(env!("CARGO_BIN_EXE_auto-review"));
        command
            .current_dir(root.path())
            .args([
                "bench",
                "run",
                "fixture.json",
                "--json",
                "--llm-base-url",
                &review.uri(),
                "--llm-model",
                "review",
                "--judge-model",
                "judge",
            ])
            .env_remove("LLM_API_KEY")
            .env_remove("LLM_CHEAP_MODEL");
        if gated {
            command.args(["--martian-gate", "--baseline", "prior.json"]);
        }
        let output = spawn_blocking(move || command.output()).await??;
        assert!(
            output.status.success(),
            "{}",
            String::from_utf8_lossy(&output.stderr)
        );
        let mut report: Value = serde_json::from_slice(&output.stdout)?;
        assert_eq!(report["issue_score"]["core"]["matched"], 3);
        // Four of five distinct posts and goldens matched in the prior run.
        report["issue_score"]["core"]["f1"] = json!(2.0 * 0.8 * 0.8 / (0.8 + 0.8));
        fs::write(root.path().join("prior.json"), report.to_string())?;
    }
    Ok(())
}

/// The judge has a fixed temperature even when generation omits it.
#[test]
#[expect(
    clippy::panic_in_result_fn,
    reason = "Assert the public help after spawning the CLI."
)]
fn martian_help() -> Result<(), Box<dyn Error + Send + Sync>> {
    let output = Command::new(env!("CARGO_BIN_EXE_auto-review"))
        .args(["bench", "run", "--help"])
        .output()?;
    assert!(output.status.success());
    let help = String::from_utf8(output.stdout)?
        .split_whitespace()
        .collect::<Vec<_>>()
        .join(" ");
    assert!(help.contains("The judge always sends temperature zero"));
    Ok(())
}

/// A regression is informational by default, including a failed fixture.
#[tokio::test]
#[expect(
    clippy::panic_in_result_fn,
    reason = "Fixture setup propagates errors and CLI behavior uses assertions."
)]
async fn bench_reports_named_rows_and_regression_without_failing(
) -> Result<(), Box<dyn Error + Send + Sync>> {
    let root = tempdir()?;
    fs::write(root.path().join("broken.json"), "{")?;
    fs::write(root.path().join("valid.json"), json!({
        "name":"update-caller","pr_title":"Update caller","diff":"+after","changed_files":["caller.py"]
    }).to_string())?;
    fs::write(
        root.path().join("baseline"),
        r#"{
        "fixtures":2,"successes":2,"failures":0,"total_findings_initial":1,
        "total_findings_after_verify":1,"mean_latency_ms":0,"median_latency_ms":0,"p99_latency_ms":0
    }"#,
    )?;
    let server = MockServer::start().await;
    Mock::given(method("POST"))
        .respond_with(ResponseTemplate::new(200).set_body_json(
            json!({"choices":[{"message":{"content":r#"{"summary":"ok","findings":[]}"#}}]}),
        ))
        .expect(1)
        .mount(&server)
        .await;
    let url = server.uri();
    let output = spawn_blocking(move || {
        Command::new(env!("CARGO_BIN_EXE_auto-review"))
            .current_dir(root.path())
            .args([
                "bench",
                "run",
                ".",
                "--llm-base-url",
                &url,
                "--llm-model",
                "gpt-4o",
                "--baseline",
                "baseline",
            ])
            .env_remove("LLM_API_KEY")
            .env_remove("LLM_CHEAP_MODEL")
            .output()
    })
    .await??;
    assert!(
        output.status.success(),
        "{}",
        String::from_utf8_lossy(&output.stderr)
    );
    let report = String::from_utf8(output.stdout)?;
    let rows: Vec<_> = report
        .lines()
        .map(|line| line.split_whitespace().collect::<Vec<_>>().join(" "))
        .collect();
    for expected in [
        "broken.json ERROR",
        "update-caller 0 findings",
        "Aggregate",
        "successes: 1",
        "failures: 1",
        "Comparison vs baseline (baseline)",
        "success rate -50.00pp",
        "total findings -1",
        "REGRESSION:",
    ] {
        assert!(
            rows.iter().any(|row| row.contains(expected)),
            "{expected} missing from {report}"
        );
    }
    Ok(())
}
