//! Exercise per-check statuses on the wire through both real host adapters.
#![expect(
    clippy::expect_used,
    reason = "fail at the broken fixture or malformed status"
)]

extern crate alloc;

#[cfg(test)]
mod tests {
    use alloc::sync::Arc;
    use ar_forge::ReviewHost;
    use ar_github::{Client, InstallationReviewHost};
    use ar_llm::{testing::ScriptedProvider, ModelTier, Router};
    use ar_orchestrator::{run_review_job, InMemoryReviewHistory, ReviewJob};
    use serde_json::{json, Value};
    use wiremock::matchers::{body_partial_json, header, method, path};
    use wiremock::{Mock, MockServer, ResponseTemplate};

    /// The first status write fails. All subsequent writes must still happen.
    const POLICY: &str = "
pr_metadata_check: false
pre_merge_checks:
  custom:
    - {name: first, instructions: ok, mode: error}
    - {name: disabled, instructions: ignored, mode: off}
    - {name: docs, instructions: docs, mode: error}
    - {name: tests, instructions: tests, mode: error}
    - {name: style, instructions: style}
    - {name: readme, instructions: readme}
    - {name: changelog, instructions: changelog}
";

    /// Minimal repository endpoints shared by both adapters.
    #[expect(clippy::default_numeric_fallback, reason = "numbers in JSON fixtures")]
    async fn mount_repo(server: &MockServer, repo: &str, config: &str) {
        let pr = format!("{repo}/pulls/7");
        Mock::given(method("GET"))
            .and(path(&pr))
            .respond_with(ResponseTemplate::new(200).set_body_json(json!({
                "number":7,"title":"Update","body":"","draft":false,"state":"open",
                "head":{"ref":"topic","sha":"deadbeef"},"base":{"ref":"main","sha":"cafef00d"}
            })))
            .mount(server)
            .await;
        Mock::given(method("GET"))
            .and(path(format!("{pr}/files")))
            .respond_with(ResponseTemplate::new(200).set_body_json(json!([
                {"filename":"src/x.rs","status":"modified","additions":1,"deletions":1,"changes":2}
            ])))
            .mount(server)
            .await;
        Mock::given(method("GET"))
            .and(path(format!("{repo}/{config}/.auto_review.yaml")))
            .respond_with(ResponseTemplate::new(200).set_body_string(POLICY))
            .mount(server)
            .await;
        Mock::given(method("POST"))
            .and(path(format!("{pr}/reviews")))
            .respond_with(
                ResponseTemplate::new(201).set_body_json(json!({"id":99,"state":"COMMENTED"})),
            )
            .expect(1)
            .mount(server)
            .await;
        let statuses = format!("{repo}/statuses/deadbeef");
        Mock::given(method("POST"))
            .and(path(&statuses))
            .and(body_partial_json(
                json!({"context":"auto_review/check/first"}),
            ))
            .respond_with(ResponseTemplate::new(422))
            .with_priority(1)
            .mount(server)
            .await;
        Mock::given(method("POST"))
            .and(path(statuses))
            .respond_with(ResponseTemplate::new(201).set_body_json(json!({})))
            .mount(server)
            .await;
    }

    /// Simple review and all six enabled combinations.
    async fn review(server: &MockServer, host: &dyn ReviewHost, repo: &str, advisory: &str) {
        const PASS: &str = r#"{"status":"pass","explanation":"ok","evidence":[]}"#;
        const FAIL: &str = r#"{"status":"fail","explanation":"missing","evidence":[]}"#;
        const UNKNOWN: &str = r#"{"status":"inconclusive","explanation":"unknown","evidence":[]}"#;
        let checks = Arc::new(ScriptedProvider::new(vec![
            PASS, FAIL, UNKNOWN, FAIL, UNKNOWN, PASS,
        ]));
        let llm = Router::new()
            .with(
                ModelTier::Reasoning,
                Arc::new(ScriptedProvider::new(vec![
                    r#"{"summary":"ok","findings":[]}"#,
                ])),
            )
            .with(ModelTier::Cheap, Arc::<ScriptedProvider>::clone(&checks));
        run_review_job(
            host,
            &llm,
            "",
            "",
            &InMemoryReviewHistory::new(),
            None,
            None,
            None,
            None,
            ReviewJob {
                base_sha: None,
                force: false,
                head_sha: "deadbeef".to_owned(),
                owner: "o".to_owned(),
                pr_body: String::new(),
                pr_number: 7,
                pr_title: "Update".to_owned(),
                repo: "r".to_owned(),
            },
        )
        .await;
        assert_eq!(checks.call_count(), 6, "only enabled policies should run");
        let statuses: Vec<Value> = server
            .received_requests()
            .await
            .expect("requests")
            .iter()
            .filter(|request| {
                request.method.as_str() == "POST"
                    && request.url.path() == format!("{repo}/statuses/deadbeef")
            })
            .map(|request| request.body_json().expect("status"))
            .collect();
        assert_eq!(statuses.len(), 8, "{statuses:?}");
        // On a same-head rerun the previous check results can still be green.
        // Keep the aggregate pending until all new results have been attempted.
        let pending = statuses.first().expect("initial status");
        let complete = statuses.last().expect("final status");
        assert_eq!(pending["context"], "auto_review");
        assert_eq!(pending["state"], "pending");
        assert_eq!(complete["context"], "auto_review");
        assert_eq!(complete["state"], "success");
        for (context, state, prefix) in [
            ("auto_review/check/first", "success", ""),
            ("auto_review/check/docs", "failure", ""),
            ("auto_review/check/tests", "error", "could not evaluate"),
            ("auto_review/check/style", advisory, "warning:"),
            ("auto_review/check/readme", advisory, "inconclusive:"),
            ("auto_review/check/changelog", "success", ""),
        ] {
            assert!(
                statuses
                    .iter()
                    .any(|status| status.get("context") == Some(&json!(context))
                        && status.get("state") == Some(&json!(state))
                        && status
                            .get("description")
                            .and_then(Value::as_str)
                            .is_some_and(|description| description.starts_with(prefix)
                                && description.chars().count() <= 140)),
                "{context}: {statuses:?}"
            );
        }
    }

    /// Unified patch shared by both endpoints.
    fn patch() -> ResponseTemplate {
        ResponseTemplate::new(200)
            .set_body_string("diff --git a/src/x.rs b/src/x.rs\n@@ -1 +1 @@\n-old\n+new\n")
    }

    #[tokio::test]
    async fn github_advisories_stay_green() {
        let server = MockServer::start().await;
        let repo = "/repos/o/r";
        Mock::given(method("GET"))
            .and(path(format!("{repo}/pulls/7")))
            .and(header("accept", "application/vnd.github.v3.diff"))
            .respond_with(patch())
            .with_priority(1)
            .mount(&server)
            .await;
        mount_repo(&server, repo, "contents").await;
        let host = InstallationReviewHost::new(
            Client::new(&server.uri(), "jwt").expect("client"),
            "token",
        );
        review(&server, &host, repo, "success").await;
    }

    #[tokio::test]
    async fn forgejo_advisories_warn() {
        let server = MockServer::start().await;
        let repo = "/api/v1/repos/o/r";
        Mock::given(method("GET"))
            .and(path(format!("{repo}/pulls/7.diff")))
            .respond_with(patch())
            .mount(&server)
            .await;
        mount_repo(&server, repo, "raw").await;
        let host = ar_forgejo::Client::new(&server.uri(), "token").expect("client");
        review(&server, &host, repo, "warning").await;
    }
}
