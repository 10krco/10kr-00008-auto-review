//! Long-lived GitHub App review host used by the always-on gateway.

use ar_github::{AppReviewHost, Client, GitHubAppJwt};
use core::error::Error;
use serde_json::json;
use wiremock::matchers::{body_json, header, header_regex, method, path};
use wiremock::{Mock, MockServer, ResponseTemplate};

type TestResult<T = ()> = Result<T, Box<dyn Error>>;

/// The test RSA key, read from the PEM block embedded in `app_jwt.rs`.
fn test_private_key() -> TestResult<String> {
    const BEGIN: &str = "-----BEGIN PRIVATE KEY-----";
    const END: &str = "-----END PRIVATE KEY-----";
    let source = include_str!("app_jwt.rs");
    let (_, after_begin) = source.split_once(BEGIN).ok_or("key start")?;
    let (key_body, _) = after_begin.split_once(END).ok_or("key end")?;
    Ok(format!("{BEGIN}{key_body}{END}"))
}

fn app_client(base: &str) -> TestResult<Client> {
    let signer = GitHubAppJwt::from_rsa_pem(12345, test_private_key()?.as_bytes())?;
    Ok(Client::with_app_signer(base, signer)?)
}

fn pr_json() -> serde_json::Value {
    json!({
        "number": 7,
        "title": "feat: thing",
        "body": "details",
        "draft": false,
        "state": "open",
        "head": {"ref": "feature", "sha": "head-sha"},
        "base": {"ref": "main", "sha": "base-sha"}
    })
}

#[expect(
    clippy::tests_outside_test_module,
    reason = "files under tests/ are separate integration-test crates built only by cargo test; a #[cfg(test)] module wrapper would add nothing"
)]
#[expect(
    clippy::default_numeric_fallback,
    reason = "serde_json::json! numbers here are untyped JSON wire values in the mocked GitHub payload; type suffixes would edit the fixture without changing the bytes sent"
)]
#[expect(
    clippy::panic_in_result_fn,
    reason = "the test reports setup and request failures through `?` and its checks through the assertions, which stay as written"
)]
#[expect(
    clippy::needless_raw_strings,
    reason = "the authorization header_regex matchers stay as written, in the same raw-string form as the escaped JWT pattern beside them"
)]
#[tokio::test]
async fn app_review_host_resolves_installation_and_reuses_scoped_token() -> TestResult {
    let github = MockServer::start().await;
    Mock::given(method("GET"))
        .and(path("/repos/owner/repo/installation"))
        .and(header_regex(
            "authorization",
            r"^Bearer ey[A-Za-z0-9_\-]+\.[A-Za-z0-9_\-]+\.[A-Za-z0-9_\-]+$",
        ))
        .respond_with(ResponseTemplate::new(200).set_body_json(json!({"id": 42})))
        .expect(1)
        .mount(&github)
        .await;
    Mock::given(method("POST"))
        .and(path("/app/installations/42/access_tokens"))
        .and(header_regex("authorization", r"^Bearer ey"))
        .and(body_json(json!({
            "repositories": ["repo"],
            "permissions": {
                "contents": "read",
                "issues": "write",
                "pull_requests": "write",
                "statuses": "write"
            }
        })))
        .respond_with(ResponseTemplate::new(201).set_body_json(json!({
            "token": "ghs_installation",
            "expires_at": "2099-01-01T00:00:00Z"
        })))
        .expect(1)
        .mount(&github)
        .await;
    Mock::given(method("GET"))
        .and(path("/repos/owner/repo/pulls/7"))
        .and(header("authorization", "Bearer ghs_installation"))
        .respond_with(ResponseTemplate::new(200).set_body_json(pr_json()))
        .expect(2)
        .mount(&github)
        .await;

    let app_host = AppReviewHost::new(app_client(&github.uri())?);
    let host: &dyn ar_forge::ReviewHost = &app_host;

    let first = host.get_pull_request("owner", "repo", 7).await?;
    let second = host.get_pull_request("owner", "repo", 7).await?;

    assert_eq!(first.head.sha, "head-sha");
    assert_eq!(second.title, "feat: thing");
    Ok(())
}

#[expect(
    clippy::tests_outside_test_module,
    reason = "files under tests/ are separate integration-test crates built only by cargo test; a #[cfg(test)] module wrapper would add nothing"
)]
#[expect(
    clippy::panic_in_result_fn,
    reason = "the test reports setup and request failures through `?` and its checks through the assertions, which stay as written"
)]
#[tokio::test]
async fn app_review_host_uses_webhook_reported_installation_without_lookup() -> TestResult {
    let github = MockServer::start().await;
    Mock::given(method("GET"))
        .and(path("/repos/owner/repo/installation"))
        .respond_with(ResponseTemplate::new(500))
        .expect(0)
        .mount(&github)
        .await;
    Mock::given(method("POST"))
        .and(path("/app/installations/77/access_tokens"))
        .respond_with(ResponseTemplate::new(201).set_body_json(json!({
            "token": "ghs_from_webhook",
            "expires_at": "2099-01-01T00:00:00Z"
        })))
        .expect(1)
        .mount(&github)
        .await;

    let host = AppReviewHost::new(app_client(&github.uri())?);
    host.remember_installation("Owner", "Repo", 77).await;

    let token = host.installation_token_for("owner", "repo").await?;

    assert_eq!(token, "ghs_from_webhook");
    Ok(())
}

#[expect(
    clippy::tests_outside_test_module,
    reason = "files under tests/ are separate integration-test crates built only by cargo test; a #[cfg(test)] module wrapper would add nothing"
)]
#[expect(
    clippy::default_numeric_fallback,
    reason = "serde_json::json! numbers here are untyped JSON wire values in the mocked GitHub payload; type suffixes would edit the fixture without changing the bytes sent"
)]
#[expect(
    clippy::panic_in_result_fn,
    reason = "the test reports setup and request failures through `?` and its checks through the assertions, which stay as written"
)]
#[expect(
    clippy::needless_raw_strings,
    reason = "the authorization header_regex matcher stays as written, in the raw-string form the other JWT matchers in this file use"
)]
#[tokio::test]
async fn authenticated_app_reports_bot_login_from_slug() -> TestResult {
    let github = MockServer::start().await;
    Mock::given(method("GET"))
        .and(path("/app"))
        .and(header_regex("authorization", r"^Bearer ey"))
        .respond_with(ResponseTemplate::new(200).set_body_json(json!({
            "id": 12345,
            "slug": "auto-review",
            "name": "Auto Review"
        })))
        .expect(1)
        .mount(&github)
        .await;

    let app = app_client(&github.uri())?.get_authenticated_app().await?;

    assert_eq!(app.slug, "auto-review");
    assert_eq!(app.bot_login(), "auto-review[bot]");
    Ok(())
}

#[expect(
    clippy::tests_outside_test_module,
    reason = "files under tests/ are separate integration-test crates built only by cargo test; a #[cfg(test)] module wrapper would add nothing"
)]
#[expect(
    clippy::panic_in_result_fn,
    reason = "the test reports setup and request failures through `?` and its checks through the assertions, which stay as written"
)]
#[tokio::test]
async fn app_review_host_get_pr_diff_assembles_per_file_patches_when_the_diff_is_too_large(
) -> TestResult {
    let github = MockServer::start().await;
    Mock::given(method("POST"))
        .and(path("/app/installations/77/access_tokens"))
        .respond_with(ResponseTemplate::new(201).set_body_json(json!({
            "token": "ghs_installation",
            "expires_at": "2099-01-01T00:00:00Z"
        })))
        .mount(&github)
        .await;
    Mock::given(method("GET"))
        .and(path("/repos/owner/repo/pulls/7"))
        .and(header("accept", "application/vnd.github.v3.diff"))
        .respond_with(ResponseTemplate::new(406).set_body_string(
            r#"{"message":"Sorry, the diff exceeded the maximum number of lines (20000)","errors":[{"resource":"PullRequest","field":"diff","code":"too_large"}],"status":"406"}"#,
        ))
        .expect(1)
        .mount(&github)
        .await;
    Mock::given(method("GET"))
        .and(path("/repos/owner/repo/pulls/7/files"))
        .and(header("authorization", "Bearer ghs_installation"))
        .respond_with(ResponseTemplate::new(200).set_body_json(json!([
            {"filename": "src/lib.rs", "status": "modified", "patch": "@@ -1 +1 @@\n-old\n+new"},
            {"filename": "assets/big.bin", "status": "added"}
        ])))
        .expect(1)
        .mount(&github)
        .await;
    let app_host = AppReviewHost::new(app_client(&github.uri())?);
    app_host.remember_installation("owner", "repo", 77).await;
    let host: &dyn ar_forge::ReviewHost = &app_host;

    let diff = host.get_pr_diff("owner", "repo", 7).await?;

    assert!(
        diff.contains("diff --git a/src/lib.rs b/src/lib.rs\n") && diff.contains("+new\n"),
        "{diff}"
    );
    assert!(
        diff.contains("diff --git a/assets/big.bin b/assets/big.bin\n"),
        "{diff}"
    );
    Ok(())
}

async fn host(server: &MockServer) -> TestResult<AppReviewHost> {
    Mock::given(method("POST"))
        .and(path("/app/installations/77/access_tokens"))
        .respond_with(
            ResponseTemplate::new(201)
                .set_body_json(json!({"token":"installation","expires_at":"2099-01-01T00:00:00Z"})),
        )
        .mount(server)
        .await;
    let host = AppReviewHost::new(app_client(&server.uri())?);
    host.remember_installation("owner", "repo", 77).await;
    Ok(host)
}

#[cfg(test)]
#[expect(
    clippy::panic_in_result_fn,
    reason = "request errors propagate with ?, assertions report unexpected status ownership"
)]
#[expect(clippy::default_numeric_fallback, reason = "untyped JSON fixture IDs")]
mod statuses {
    use super::{host, TestResult};
    use ar_forge::{CommitStatus, CommitStatusState, ReviewHost as _};
    use ar_github::ReviewWaitEnd;
    use serde_json::{json, Value};
    use wiremock::matchers::{body_json, header, method, path, query_param};
    use wiremock::{Mock, MockServer, ResponseTemplate};

    const CANCELED: &str = "auto_review watch canceled; no review ran";
    const TIMED_OUT: &str = "auto_review watch timed out; use the re-review command to retry";

    async fn history(server: &MockServer, page: &str, statuses: Value) {
        Mock::given(method("GET"))
            .and(path("/repos/owner/repo/commits/head/statuses"))
            .and(query_param("page", page))
            .and(query_param("per_page", "100"))
            .respond_with(ResponseTemplate::new(200).set_body_json(statuses))
            .expect(1)
            .mount(server)
            .await;
    }

    async fn expect_write(server: &MockServer, state: &str, description: &str) {
        Mock::given(method("POST"))
            .and(path("/repos/owner/repo/statuses/head"))
            .and(header("authorization", "Bearer installation"))
            .and(body_json(
                json!({"state":state,"context":"auto_review","description":description}),
            ))
            .respond_with(ResponseTemplate::new(201).set_body_json(json!({"id":91})))
            .expect(1)
            .mount(server)
            .await;
    }

    fn prior(state: &str, description: &str, login: &str) -> Value {
        json!({"context":"AUTO_REVIEW","id":71,"state":state,"description":description,"creator":{"login":login}})
    }

    #[tokio::test]
    async fn starts_wait_only_when_absent_or_after_own_ended_watch() -> TestResult {
        for statuses in [
            json!([]),
            json!([prior("error", CANCELED, "BOT")]),
            json!([prior("error", TIMED_OUT, "bot")]),
        ] {
            let server = MockServer::start().await;
            history(&server, "1", statuses).await;
            expect_write(&server, "pending", "auto_review waiting for CI").await;
            assert_eq!(
                host(&server)
                    .await?
                    .update_review_wait_status("owner", "repo", "head", "bot", None)
                    .await?,
                Some(91)
            );
        }
        Ok(())
    }

    #[tokio::test]
    async fn leaves_unrelated_status_or_newer_watch_untouched() -> TestResult {
        for (latest, end) in [
            (prior("error", CANCELED, "other"), None),
            (prior("success", CANCELED, "bot"), None),
            (prior("error", "review failed", "bot"), None),
            (
                prior("pending", "waiting", "bot"),
                Some((70, ReviewWaitEnd::Canceled)),
            ),
        ] {
            let server = MockServer::start().await;
            history(
                &server,
                "1",
                json!([latest, prior("error", TIMED_OUT, "bot")]),
            )
            .await;
            Mock::given(method("POST"))
                .and(path("/repos/owner/repo/statuses/head"))
                .respond_with(ResponseTemplate::new(500))
                .expect(0)
                .mount(&server)
                .await;
            assert_eq!(
                host(&server)
                    .await?
                    .update_review_wait_status("owner", "repo", "head", "bot", end)
                    .await?,
                None
            );
        }
        Ok(())
    }

    #[tokio::test]
    async fn ends_matching_wait_on_second_page() -> TestResult {
        for (reason, description) in [
            (ReviewWaitEnd::Canceled, CANCELED),
            (ReviewWaitEnd::TimedOut, TIMED_OUT),
        ] {
            let server = MockServer::start().await;
            history(
                &server,
                "1",
                json!(vec![json!({"context":"ci","state":"success"}); 100]),
            )
            .await;
            history(&server, "2", json!([prior("pending", "waiting", "bot")])).await;
            expect_write(&server, "error", description).await;
            assert_eq!(
                host(&server)
                    .await?
                    .update_review_wait_status("owner", "repo", "head", "bot", Some((71, reason)))
                    .await?,
                Some(91)
            );
        }
        Ok(())
    }

    #[tokio::test]
    async fn review_host_posts_completed_status() -> TestResult {
        let server = MockServer::start().await;
        expect_write(&server, "success", "reviewed").await;
        host(&server)
            .await?
            .post_commit_status(
                "owner",
                "repo",
                "head",
                &CommitStatus {
                    context: "auto_review".into(),
                    description: "reviewed".into(),
                    state: CommitStatusState::Success,
                    target_url: String::new(),
                },
            )
            .await?;
        Ok(())
    }
}

#[cfg(test)]
#[expect(
    clippy::panic_in_result_fn,
    reason = "host errors propagate with ?, assertions compare public results"
)]
#[expect(clippy::default_numeric_fallback, reason = "untyped JSON fixture IDs")]
mod delegation {
    use super::{host, TestResult};
    use ar_forge::ReviewHost;
    use ar_github::{Client, InstallationReviewHost};
    use serde_json::json;
    use wiremock::matchers::{body_json, header, method, path, query_param};
    use wiremock::{Mock, MockServer, ResponseTemplate};

    async fn hosts(server: &MockServer) -> TestResult<[Box<dyn ReviewHost>; 2]> {
        let client = Client::new(&server.uri(), "app-jwt")?;
        Ok([
            Box::new(host(server).await?),
            Box::new(InstallationReviewHost::new(client, "installation")),
        ])
    }

    fn repository_request(verb: &'static str, route: &str) -> wiremock::MockBuilder {
        Mock::given(method(verb))
            .and(path(format!("/repos/owner/repo{route}")))
            .and(header("authorization", "Bearer installation"))
    }

    #[tokio::test]
    async fn both_hosts_report_github_inventory_limits() -> TestResult {
        let server = MockServer::start().await;
        for adapter in hosts(&server).await? {
            assert_eq!(adapter.provider(), "github");
            for (count, capped) in [(2999, false), (3000, true), (3001, true)] {
                assert_eq!(adapter.issue_comments_may_be_capped(count).await, capped);
                assert_eq!(adapter.file_list_may_be_capped(count).await, capped);
            }
        }
        Ok(())
    }

    #[tokio::test]
    async fn both_hosts_read_changed_files_and_content_at_the_requested_revision() -> TestResult {
        let server = MockServer::start().await;
        repository_request("GET", "/pulls/7/files")
            .respond_with(
                ResponseTemplate::new(200)
                    .set_body_json(json!([{"filename":"lib.rs","status":"modified"}])),
            )
            .expect(2)
            .mount(&server)
            .await;
        repository_request("GET", "/contents/lib.rs")
            .and(query_param("ref", "head"))
            .respond_with(ResponseTemplate::new(200).set_body_string("fn main() {}"))
            .expect(2)
            .mount(&server)
            .await;
        for adapter in hosts(&server).await? {
            let files = adapter.list_changed_files("owner", "repo", 7).await?;
            assert_eq!(
                files.first().map(|file| file.filename.as_str()),
                Some("lib.rs")
            );
            assert_eq!(
                adapter
                    .get_file_content("owner", "repo", "lib.rs", "head")
                    .await?
                    .as_deref(),
                Some("fn main() {}")
            );
        }
        Ok(())
    }

    #[tokio::test]
    async fn both_hosts_read_and_post_conversation_comments() -> TestResult {
        let server = MockServer::start().await;
        repository_request("GET", "/issues/7/comments")
            .respond_with(
                ResponseTemplate::new(200)
                    .set_body_json(json!([{"id":25,"body":"check","user":{"login":"alice"}}])),
            )
            .expect(2)
            .mount(&server)
            .await;
        repository_request("POST", "/issues/7/comments")
            .and(body_json(json!({"body":"checked"})))
            .respond_with(ResponseTemplate::new(201).set_body_json(json!({"id":39})))
            .expect(2)
            .mount(&server)
            .await;
        for adapter in hosts(&server).await? {
            let comments = adapter.list_pr_review_comments("owner", "repo", 7).await?;
            assert_eq!(comments.first().map(|comment| comment.id), Some(25));
            assert_eq!(
                adapter
                    .post_issue_comment("owner", "repo", 7, "checked")
                    .await?,
                39
            );
        }
        Ok(())
    }

    #[tokio::test]
    async fn app_reads_reviews_for_display_and_update_and_fetches_inline_comments() -> TestResult {
        let server = MockServer::start().await;
        repository_request("GET", "/pulls/7/reviews")
            .respond_with(
                ResponseTemplate::new(200)
                    .set_body_json(json!([{"id":42,"state":"APPROVED","user":{"login":"alice"}}])),
            )
            .expect(2)
            .mount(&server)
            .await;
        repository_request("GET", "/pulls/7/reviews/42/comments")
            .respond_with(
                ResponseTemplate::new(200)
                    .set_body_json(json!([{"id":48,"body":"ok","user":{"login":"alice"}}])),
            )
            .expect(1)
            .mount(&server)
            .await;
        let app = host(&server).await?;
        for reviews in [
            app.list_pull_reviews("owner", "repo", 7).await?,
            app.list_pull_reviews_for_update("owner", "repo", 7).await?,
        ] {
            assert_eq!(reviews.first().map(|review| review.id), Some(42));
        }
        let inline = app
            .list_pull_review_comments("owner", "repo", 7, 42)
            .await?;
        assert_eq!(inline.first().map(|comment| comment.id), Some(48));
        Ok(())
    }

    #[tokio::test]
    async fn app_fetches_clone_and_compare_inputs() -> TestResult {
        let server = MockServer::start().await;
        repository_request("GET", "")
            .respond_with(
                ResponseTemplate::new(200).set_body_json(
                    json!({"clone_url":"https://github.example.com/owner/repo.git"}),
                ),
            )
            .expect(1)
            .mount(&server)
            .await;
        repository_request("GET", "/compare/base...head")
            .and(header("accept", "application/vnd.github.v3.diff"))
            .respond_with(ResponseTemplate::new(200).set_body_string("+line"))
            .expect(1)
            .mount(&server)
            .await;
        let app = host(&server).await?;
        assert_eq!(
            app.clone_url("owner", "repo").await?,
            "https://x-access-token:installation@github.example.com/owner/repo.git"
        );
        assert_eq!(
            app.get_compare_diff("owner", "repo", "base", "head")
                .await?,
            "+line"
        );
        Ok(())
    }

    #[tokio::test]
    async fn app_patches_only_requested_metadata() -> TestResult {
        let server = MockServer::start().await;
        repository_request("PATCH", "/pulls/7")
            .and(body_json(json!({"title":"Updated"})))
            .respond_with(ResponseTemplate::new(200).set_body_json(json!({})))
            .expect(1)
            .mount(&server)
            .await;
        host(&server)
            .await?
            .update_pull_request("owner", "repo", 7, Some("Updated"), None)
            .await?;
        Ok(())
    }
}
