extern crate alloc;

use alloc::sync::Arc;
use ar_chat::{parse_chat_command, ChatCommand, ChatContext, ChatHandler};
use ar_forgejo::Client as ForgejoClient;
use ar_index::{
    InMemoryLearningsStore, LearningSource, LearningsFilter, LearningsStore as _, RepoScope,
};
use ar_llm::{
    CompleteRequest, CompleteResponse, Error as LlmError, LlmProvider, ModelTier, ResponseFormat,
    Router,
};
use async_trait::async_trait;
use wiremock::matchers::{body_partial_json, method, path, query_param};
use wiremock::{Mock, MockServer, ResponseTemplate};

struct ConstantEmbedder;

/// Cheap-tier stub that answers the handler's two structured calls by schema
/// name: `directed_intent` (what does the user want?) and `override_reason`
/// (did they explain why?). Anything else returns a generic freeform reply.
struct ScriptedCheapProvider {
    /// Reason returned to `override_reason`.
    explanation: &'static str,
    /// Whether `override_reason` reports an explanation.
    has_explanation: bool,
    /// Intent returned to `directed_intent`.
    intent: &'static str,
}

#[async_trait]
impl LlmProvider for ConstantEmbedder {
    #[expect(
        clippy::unimplemented,
        reason = "the tests never ask this fake for this capability; reaching it is a test failure"
    )]
    async fn complete(&self, _: CompleteRequest) -> Result<CompleteResponse, LlmError> {
        unimplemented!()
    }

    async fn embed(&self, texts: &[String]) -> Result<Vec<Vec<f32>>, LlmError> {
        Ok(texts.iter().map(|_| vec![0.5, 0.5]).collect())
    }
}

#[async_trait]
impl LlmProvider for ScriptedCheapProvider {
    async fn complete(&self, req: CompleteRequest) -> Result<CompleteResponse, LlmError> {
        let schema_name = match req.response_format {
            Some(ResponseFormat::JsonSchema {
                name,
                schema: _schema,
            }) => name,
            Some(ResponseFormat::Text) | None => String::new(),
        };
        let content = match schema_name.as_str() {
            "directed_intent" => format!(r#"{{"intent":"{}"}}"#, self.intent),
            "override_reason" => format!(
                r#"{{"has_explanation":{},"explanation":"{}"}}"#,
                self.has_explanation, self.explanation
            ),
            _ => "generic freeform reply".to_owned(),
        };
        Ok(CompleteResponse {
            content,
            input_tokens: 0,
            output_tokens: 0,
        })
    }

    #[expect(
        clippy::unimplemented,
        reason = "the tests never ask this fake for this capability; reaching it is a test failure"
    )]
    async fn embed(&self, _: &[String]) -> Result<Vec<Vec<f32>>, LlmError> {
        unimplemented!()
    }
}

fn quoted_metadata_failure_correction() -> &'static str {
    "\
@auto-review wrote in https://forge.example/alice/widgets/pulls/42#issuecomment-8125:\n\
> PR metadata quality: failed\n\
> The PR title and description are too vague.\n\
\n\
The title and body are adequate for this change; please accept them."
}

fn ctx_with(commenter: &'static str) -> ChatContext<'static> {
    ChatContext {
        pr_author_login: None,
        source_comment_id: None,
        owner: "alice",
        repo: "widgets",
        issue_number: 42,
        commenter_login: commenter,
        bot_login: "auto-review",
        reply_to_comment_id: None,
    }
}

fn ctx() -> ChatContext<'static> {
    ctx_with("carol")
}

/// Mount the standard open-PR GET. `title`/`body` let override tests assert the
/// marker is stamped onto them.
async fn mount_open_pr(server: &MockServer, title: &str, body: &str) {
    mount_pr_by(server, title, body, "pr-author").await;
}

#[expect(
    clippy::default_numeric_fallback,
    reason = "serde_json::json! numbers here are untyped JSON wire values in the mocked Forgejo payload; type suffixes would edit the fixture without changing the bytes sent"
)]
async fn mount_pr_by(server: &MockServer, title: &str, body: &str, author: &str) {
    Mock::given(method("GET"))
        .and(path("/api/v1/repos/alice/widgets/pulls/42"))
        .respond_with(ResponseTemplate::new(200).set_body_json(serde_json::json!({
            "number": 42,
            "state": "open",
            "title": title,
            "body": body,
            "draft": false,
            "user": {"login": author},
            "head": {"ref": "topic", "sha": "deadbeef"},
            "base": {"ref": "main", "sha": "feedbeef"}
        })))
        .mount(server)
        .await;
}

async fn mount_thread_inventory_identity(server: &MockServer) {
    let bot_user_id: u64 = 42;
    for (endpoint, body) in [
        ("/api/v1/version", serde_json::json!({"version": "18.0.0"})),
        (
            "/api/v1/user",
            serde_json::json!({"id": bot_user_id, "login": "auto-review"}),
        ),
    ] {
        Mock::given(method("GET"))
            .and(path(endpoint))
            .respond_with(ResponseTemplate::new(200).set_body_json(body))
            .mount(server)
            .await;
    }
}

async fn mount_base_config(server: &MockServer, yaml: &'static str) {
    Mock::given(method("GET"))
        .and(path("/api/v1/repos/alice/widgets/raw/.auto_review.yaml"))
        .and(query_param("ref", "main"))
        .respond_with(ResponseTemplate::new(200).set_body_string(yaml))
        .mount(server)
        .await;
}

#[expect(clippy::expect_used, reason = "fixture failures report their cause")]
async fn assert_chat_approval_denied(
    body: &str,
    commenter: &'static str,
    base_config: &'static str,
) {
    let server = MockServer::start().await;
    let forgejo = ForgejoClient::new(&server.uri(), "tok").expect("client");
    let learnings = InMemoryLearningsStore::new();
    let llm = Router::new()
        .with(ModelTier::Embedding, Arc::new(ConstantEmbedder))
        .with(
            ModelTier::Cheap,
            Arc::new(ScriptedCheapProvider {
                intent: "approval_request",
                has_explanation: true,
                explanation: "n/a",
            }),
        );

    mount_open_pr(&server, "fix: describe the change", "Improve parsing.").await;
    mount_thread_inventory_identity(&server).await;
    mount_base_config(&server, base_config).await;
    let reviews = "/api/v1/repos/alice/widgets/pulls/42/reviews";
    let comments = "/api/v1/repos/alice/widgets/issues/42/comments";
    Mock::given(method("GET"))
        .and(path(reviews))
        .respond_with(ResponseTemplate::new(200).set_body_json(serde_json::json!([])))
        .mount(&server)
        .await;
    for endpoint in [reviews, comments] {
        let response_id: u64 = 99;
        Mock::given(method("POST"))
            .and(path(endpoint))
            .respond_with(
                ResponseTemplate::new(201).set_body_json(serde_json::json!({"id": response_id})),
            )
            .mount(&server)
            .await;
    }

    ChatHandler {
        findings: None,
        host: &forgejo,
        llm: &llm,
        learnings: &learnings,
        dispatcher: None,
    }
    .handle(ctx_with(commenter), parse_chat_command(body, "auto-review"))
    .await
    .expect("handle approval request");

    let received = server.received_requests().await.expect("requests");
    let reviews_posted = received
        .iter()
        .filter(|request| request.method.as_str() == "POST" && request.url.path() == reviews)
        .count();
    assert_eq!(
        reviews_posted, 0,
        "unlisted commenters cannot obtain a review"
    );

    let reply_request = received
        .iter()
        .find(|request| request.method.as_str() == "POST" && request.url.path() == comments)
        .expect("the handler should reply to the denied request");
    let reply_json: serde_json::Value = reply_request.body_json().expect("reply body JSON");
    let reply = reply_json
        .get("body")
        .and_then(serde_json::Value::as_str)
        .expect("chat reply text");
    for guidance in [
        "Only users listed under",
        "`override_approvers`",
        "`.auto_review.yaml`",
        "base branch",
    ] {
        assert!(reply.contains(guidance), "missing {guidance} in {reply}");
    }

    let stored = learnings.list(LearningsFilter::All).await.expect("list");
    assert_eq!(stored.len(), 1, "the correction should still be remembered");
    let feedback = body
        .lines()
        .last()
        .expect("the fixture contains user feedback")
        .trim_start_matches("@auto-review ");
    assert!(
        stored.iter().any(|learning| {
            learning.source == LearningSource::Chat
                && learning.repo == Some(RepoScope::new("alice", "widgets"))
                && learning.origin_pr == Some(42)
                && learning.text.ends_with(feedback)
        }),
        "the saved learning should retain the correction and its chat provenance"
    );
}

#[tokio::test]
#[expect(clippy::tests_outside_test_module, reason = "integration test crate")]
async fn unlisted_pr_author_cannot_obtain_freeform_approval() {
    assert_chat_approval_denied(
        "@auto-review Please approve this change.",
        "pr-author",
        "override_approvers:\n  - carol\n",
    )
    .await;
}

#[tokio::test]
#[expect(clippy::tests_outside_test_module, reason = "integration test crate")]
async fn empty_base_allow_list_denies_quote_reply_approval() {
    assert_chat_approval_denied(
        quoted_metadata_failure_correction(),
        "carol",
        "override_approvers: []\n",
    )
    .await;
}

/// Mount a metadata-only block, with no inline threads that need resolution.
#[expect(
    clippy::default_numeric_fallback,
    reason = "serde_json::json! numbers here are untyped JSON wire values in the mocked Forgejo payload; type suffixes would edit the fixture without changing the bytes sent"
)]
async fn mount_metadata_block(server: &MockServer) {
    Mock::given(method("GET"))
        .and(path("/api/v1/repos/alice/widgets/pulls/42/reviews"))
        .respond_with(ResponseTemplate::new(200).insert_header("x-total-count", "1").set_body_json(serde_json::json!([
            {"id": 5, "comments_count": 0, "state": "REQUEST_CHANGES", "user": {"login": "auto-review"}}
        ])))
        .mount(server)
        .await;
    Mock::given(method("GET"))
        .and(path(
            "/api/v1/repos/alice/widgets/pulls/42/reviews/5/comments",
        ))
        .respond_with(ResponseTemplate::new(200).set_body_json(serde_json::json!([])))
        .mount(server)
        .await;
}

#[test]
#[expect(
    clippy::tests_outside_test_module,
    reason = "files under tests/ are separate integration-test crates built only by cargo test; a #[cfg(test)] module wrapper would add nothing"
)]
fn forgejo_quote_of_metadata_failure_with_user_correction_routes_to_review_correction() {
    assert_eq!(
        parse_chat_command(quoted_metadata_failure_correction(), "auto-review"),
        ChatCommand::ReviewCorrection(
            "The title and body are adequate for this change; please accept them.".into()
        )
    );
}

#[tokio::test]
#[expect(
    clippy::default_numeric_fallback,
    reason = "serde_json::json! numbers here are untyped JSON wire values in the mocked Forgejo payload; type suffixes would edit the fixture without changing the bytes sent"
)]
#[expect(
    clippy::expect_used,
    reason = "a failed setup, request or decode step should fail this test at the named step; the asserted values stay as written"
)]
#[expect(
    clippy::tests_outside_test_module,
    reason = "files under tests/ are separate integration-test crates built only by cargo test; a #[cfg(test)] module wrapper would add nothing"
)]
async fn directed_approval_with_unconfirmed_thread_state_does_not_approve() {
    let server = MockServer::start().await;
    let forgejo = ForgejoClient::new(&server.uri(), "tok").expect("client");
    let learnings = InMemoryLearningsStore::new();
    let llm = Router::new().with(
        ModelTier::Cheap,
        Arc::new(ScriptedCheapProvider {
            intent: "approval_request",
            has_explanation: true,
            explanation: "n/a",
        }),
    );
    mount_open_pr(&server, "fix: a thing", "Because reasons.").await;
    mount_base_config(&server, "override_approvers:\n  - carol\n").await;
    Mock::given(method("POST"))
        .and(path("/api/v1/repos/alice/widgets/pulls/42/reviews"))
        .respond_with(ResponseTemplate::new(200).set_body_json(serde_json::json!({"id": 99})))
        .expect(0)
        .mount(&server)
        .await;
    Mock::given(method("POST"))
        .and(path("/api/v1/repos/alice/widgets/issues/42/comments"))
        .respond_with(ResponseTemplate::new(200).set_body_json(serde_json::json!({"id": 99})))
        .mount(&server)
        .await;
    ChatHandler {
        findings: None,
        host: &forgejo,
        llm: &llm,
        learnings: &learnings,
        dispatcher: None,
    }
    .handle(
        ctx(),
        ChatCommand::ReviewCorrection("Please approve.".into()),
    )
    .await
    .expect("ok");
    server.verify().await;
}

#[tokio::test]
#[expect(
    clippy::default_numeric_fallback,
    reason = "untyped JSON fixture numbers"
)]
#[expect(clippy::expect_used, reason = "fixture failures report their cause")]
#[expect(clippy::indexing_slicing, reason = "index follows a length assertion")]
#[expect(clippy::tests_outside_test_module, reason = "integration test crate")]
async fn directed_approval_with_nothing_outstanding_approves_and_stores_learning() {
    let server = MockServer::start().await;
    let forgejo = ForgejoClient::new(&server.uri(), "tok").expect("client");
    let learnings = InMemoryLearningsStore::new();
    let cheap = Arc::new(ScriptedCheapProvider {
        intent: "approval_request",
        has_explanation: true,
        explanation: "n/a",
    });
    let llm = Router::new()
        .with(ModelTier::Embedding, Arc::new(ConstantEmbedder))
        .with(ModelTier::Cheap, cheap);

    mount_open_pr(&server, "fix: a thing", "Because reasons.").await;
    mount_base_config(&server, "override_approvers:\n  - pr-author\n").await;
    mount_thread_inventory_identity(&server).await;
    // No blocking bot review -> nothing to override.
    Mock::given(method("GET"))
        .and(path("/api/v1/repos/alice/widgets/pulls/42/reviews"))
        .respond_with(ResponseTemplate::new(200).set_body_json(serde_json::json!([])))
        .mount(&server)
        .await;
    Mock::given(method("POST"))
        .and(path("/api/v1/repos/alice/widgets/pulls/42/reviews"))
        .and(body_partial_json(serde_json::json!({
            "commit_id": "deadbeef",
            "event": "APPROVED"
        })))
        .respond_with(ResponseTemplate::new(200).set_body_json(serde_json::json!({"id": 99})))
        .mount(&server)
        .await;

    let handler = ChatHandler {
        findings: None,
        host: &forgejo,
        llm: &llm,
        learnings: &learnings,
        dispatcher: None,
    };
    handler
        .handle(
            ctx_with("pr-author"),
            ChatCommand::ReviewCorrection("Looks good, please approve.".into()),
        )
        .await
        .expect("ok");

    let stored = learnings.list(LearningsFilter::All).await.expect("list");
    assert_eq!(stored.len(), 1);
    assert_eq!(stored[0].source, LearningSource::Chat);
    assert_eq!(stored[0].repo, Some(RepoScope::new("alice", "widgets")));
    assert_eq!(stored[0].origin_pr, Some(42));
    assert!(
        !stored[0].text.starts_with("Repository "),
        "scope lives in the repo field, not a text prefix: {}",
        stored[0].text
    );
    assert!(!stored[0].text.contains("Repository alice/widgets only."));
    assert!(stored[0]
        .text
        .starts_with("Review correction from PR feedback: "));
    assert!(stored[0]
        .text
        .ends_with("User feedback: Looks good, please approve."));

    let received = server.received_requests().await.expect("requests");
    let approvals = received
        .iter()
        .filter(|request| {
            request.method.as_str() == "POST"
                && request.url.path() == "/api/v1/repos/alice/widgets/pulls/42/reviews"
        })
        .count();
    assert_eq!(approvals, 1, "must approve when nothing is outstanding");
}

#[tokio::test]
#[expect(
    clippy::default_numeric_fallback,
    reason = "serde_json::json! numbers here are untyped JSON wire values in the mocked Forgejo payload; type suffixes would edit the fixture without changing the bytes sent"
)]
#[expect(
    clippy::expect_used,
    reason = "a failed setup, request or decode step should fail this test at the named step; the asserted values stay as written"
)]
#[expect(
    clippy::tests_outside_test_module,
    reason = "files under tests/ are separate integration-test crates built only by cargo test; a #[cfg(test)] module wrapper would add nothing"
)]
async fn metadata_override_by_authorized_user_with_reason_approves_and_stamps_marker() {
    let server = MockServer::start().await;
    let forgejo = ForgejoClient::new(&server.uri(), "tok").expect("client");
    let learnings = InMemoryLearningsStore::new();
    let cheap = Arc::new(ScriptedCheapProvider {
        intent: "approval_request",
        has_explanation: true,
        explanation: "Release PRs use terse titles by convention here.",
    });
    let llm = Router::new()
        .with(ModelTier::Embedding, Arc::new(ConstantEmbedder))
        .with(ModelTier::Cheap, cheap);

    mount_open_pr(&server, "chore(release): v0.8.1", "chore(release): v0.8.1").await;
    mount_thread_inventory_identity(&server).await;
    mount_metadata_block(&server).await;
    // carol is on the allow-list.
    mount_base_config(&server, "override_approvers:\n  - carol\n").await;
    Mock::given(method("POST"))
        .and(path("/api/v1/repos/alice/widgets/pulls/42/reviews"))
        .and(body_partial_json(
            serde_json::json!({ "event": "APPROVED" }),
        ))
        .respond_with(ResponseTemplate::new(200).set_body_json(serde_json::json!({"id": 199})))
        .mount(&server)
        .await;
    Mock::given(method("PATCH"))
        .and(path("/api/v1/repos/alice/widgets/pulls/42"))
        .respond_with(ResponseTemplate::new(200).set_body_json(serde_json::json!({"number": 42})))
        .mount(&server)
        .await;

    let handler = ChatHandler {
        findings: None,
        host: &forgejo,
        llm: &llm,
        learnings: &learnings,
        dispatcher: None,
    };
    handler
        .handle(
            ctx_with("carol"),
            ChatCommand::ReviewCorrection(
                "This is a release PR, the terse body is expected; please approve.".into(),
            ),
        )
        .await
        .expect("ok");

    let received = server.received_requests().await.expect("requests");
    let approvals = received
        .iter()
        .filter(|request| {
            request.method.as_str() == "POST"
                && request.url.path() == "/api/v1/repos/alice/widgets/pulls/42/reviews"
        })
        .count();
    assert_eq!(approvals, 1, "authorized override with reason must approve");

    let patch = received
        .iter()
        .find(|request| request.method.as_str() == "PATCH")
        .expect("must stamp the override marker via PATCH");
    let patch_body: serde_json::Value =
        serde_json::from_slice(&patch.body).expect("patch body json");
    let title = patch_body
        .get("title")
        .and_then(serde_json::Value::as_str)
        .expect("patched title");
    assert!(
        title.starts_with("[override-approved] "),
        "title must carry the override marker, got: {title}"
    );
    let body = patch_body
        .get("body")
        .and_then(serde_json::Value::as_str)
        .expect("patched body");
    assert!(
        body.contains("## Approval override") && body.contains("Reason:"),
        "body must carry the override section with the reason, got: {body}"
    );
}

#[tokio::test]
#[expect(
    clippy::default_numeric_fallback,
    reason = "serde_json::json! numbers here are untyped JSON wire values in the mocked Forgejo payload; type suffixes would edit the fixture without changing the bytes sent"
)]
#[expect(
    clippy::expect_used,
    reason = "a failed setup, request or decode step should fail this test at the named step; the asserted values stay as written"
)]
#[expect(
    clippy::tests_outside_test_module,
    reason = "files under tests/ are separate integration-test crates built only by cargo test; a #[cfg(test)] module wrapper would add nothing"
)]
async fn override_by_unauthorized_user_declines_without_approving() {
    let server = MockServer::start().await;
    let forgejo = ForgejoClient::new(&server.uri(), "tok").expect("client");
    let learnings = InMemoryLearningsStore::new();
    let cheap = Arc::new(ScriptedCheapProvider {
        intent: "approval_request",
        has_explanation: true,
        explanation: "whatever",
    });
    let llm = Router::new()
        .with(ModelTier::Embedding, Arc::new(ConstantEmbedder))
        .with(ModelTier::Cheap, cheap);

    mount_open_pr(&server, "chore(release): v0.8.1", "chore(release): v0.8.1").await;
    mount_metadata_block(&server).await;
    // No `.auto_review.yaml` (default 404) -> empty allow-list -> nobody may override.
    Mock::given(method("POST"))
        .and(path("/api/v1/repos/alice/widgets/issues/42/comments"))
        .respond_with(ResponseTemplate::new(201).set_body_json(serde_json::json!({"id": 7})))
        .mount(&server)
        .await;

    let handler = ChatHandler {
        findings: None,
        host: &forgejo,
        llm: &llm,
        learnings: &learnings,
        dispatcher: None,
    };
    handler
        .handle(
            ctx_with("mallory"),
            ChatCommand::ReviewCorrection("Just approve it.".into()),
        )
        .await
        .expect("ok");

    let received = server.received_requests().await.expect("requests");
    let approvals = received
        .iter()
        .filter(|request| {
            request.method.as_str() == "POST"
                && request.url.path() == "/api/v1/repos/alice/widgets/pulls/42/reviews"
        })
        .count();
    assert_eq!(approvals, 0, "unauthorized user must not get an approval");
    let declines = received
        .iter()
        .filter(|request| {
            request.method.as_str() == "POST"
                && request.url.path() == "/api/v1/repos/alice/widgets/issues/42/comments"
        })
        .count();
    assert_eq!(declines, 1, "must post a decline comment");
}

#[tokio::test]
#[expect(
    clippy::default_numeric_fallback,
    reason = "serde_json::json! numbers here are untyped JSON wire values in the mocked Forgejo payload; type suffixes would edit the fixture without changing the bytes sent"
)]
#[expect(
    clippy::expect_used,
    reason = "a failed setup, request or decode step should fail this test at the named step; the asserted values stay as written"
)]
#[expect(
    clippy::tests_outside_test_module,
    reason = "files under tests/ are separate integration-test crates built only by cargo test; a #[cfg(test)] module wrapper would add nothing"
)]
async fn authorized_override_without_a_reason_asks_for_why_and_does_not_approve() {
    let server = MockServer::start().await;
    let forgejo = ForgejoClient::new(&server.uri(), "tok").expect("client");
    let learnings = InMemoryLearningsStore::new();
    let cheap = Arc::new(ScriptedCheapProvider {
        intent: "approval_request",
        has_explanation: false,
        explanation: "",
    });
    let llm = Router::new()
        .with(ModelTier::Embedding, Arc::new(ConstantEmbedder))
        .with(ModelTier::Cheap, cheap);

    mount_open_pr(&server, "feat: thing", "does the thing").await;
    mount_thread_inventory_identity(&server).await;
    mount_metadata_block(&server).await;
    mount_base_config(&server, "override_approvers:\n  - carol\n").await;
    Mock::given(method("POST"))
        .and(path("/api/v1/repos/alice/widgets/issues/42/comments"))
        .respond_with(ResponseTemplate::new(201).set_body_json(serde_json::json!({"id": 8})))
        .mount(&server)
        .await;

    let handler = ChatHandler {
        findings: None,
        host: &forgejo,
        llm: &llm,
        learnings: &learnings,
        dispatcher: None,
    };
    handler
        .handle(
            ctx_with("carol"),
            ChatCommand::ReviewCorrection("approve please".into()),
        )
        .await
        .expect("ok");

    let received = server.received_requests().await.expect("requests");
    let approvals = received
        .iter()
        .filter(|request| {
            request.method.as_str() == "POST"
                && request.url.path() == "/api/v1/repos/alice/widgets/pulls/42/reviews"
        })
        .count();
    assert_eq!(approvals, 0, "must not approve without a stated reason");
    let reply_request = received
        .iter()
        .find(|request| {
            request.method.as_str() == "POST"
                && request.url.path() == "/api/v1/repos/alice/widgets/issues/42/comments"
        })
        .expect("the handler should ask for a reason");
    let reply: serde_json::Value = reply_request.body_json().expect("reply body JSON");
    assert!(reply
        .get("body")
        .and_then(serde_json::Value::as_str)
        .is_some_and(|body| body.contains("Please reply explaining why")));
}

#[cfg(test)]
mod policy {
    use super::{
        ctx_with, method, mount_base_config, mount_pr_by, mount_thread_inventory_identity,
        parse_chat_command, path, Arc, ChatHandler, ConstantEmbedder, ForgejoClient,
        InMemoryLearningsStore, Mock, MockServer, ModelTier, ResponseTemplate, Router,
        ScriptedCheapProvider,
    };
    use core::slice::from_ref;

    #[derive(Clone, Copy)]
    enum Change {
        ApprovalWithoutDismissalRights,
        DuringApproval,
        DuringPrRead,
        DuringThreadScan,
        ThreadFailureAfterWrite,
    }

    async fn mount_review_inventory(
        server: &MockServer,
        reviews: &'static str,
        inventory: &[serde_json::Value],
        initial: Option<(&[serde_json::Value], Change)>,
        refused: bool,
    ) {
        if refused {
            Mock::given(method("POST"))
                .and(path(format!("{reviews}/{}/dismissals", u64::MAX)))
                .respond_with(ResponseTemplate::new(403))
                .mount(server)
                .await;
        }
        let fail_after_write = matches!(initial, Some((_, Change::ThreadFailureAfterWrite)));
        if let Some((first, change)) = initial {
            let reads: u64 = match change {
                Change::DuringThreadScan => 1,
                Change::DuringPrRead => 2,
                Change::DuringApproval
                | Change::ThreadFailureAfterWrite
                | Change::ApprovalWithoutDismissalRights => 3,
            };
            Mock::given(method("GET"))
                .and(path(reviews))
                .respond_with(
                    ResponseTemplate::new(200)
                        .insert_header("x-total-count", first.len().to_string())
                        .set_body_json(first),
                )
                .up_to_n_times(reads)
                .mount(server)
                .await;
        }
        let mut visible = inventory.to_vec();
        if initial.is_none() {
            Mock::given(method("GET"))
                .and(path(reviews))
                .respond_with(
                    ResponseTemplate::new(200)
                        .insert_header("x-total-count", inventory.len().to_string())
                        .set_body_json(inventory),
                )
                .up_to_n_times(3)
                .mount(server)
                .await;
            visible.push(chat_receipt(u64::MAX));
        }
        Mock::given(method("GET"))
            .and(path(reviews))
            .respond_with(
                ResponseTemplate::new(200)
                    .insert_header("x-total-count", visible.len().to_string())
                    .set_body_json(&visible),
            )
            .mount(server)
            .await;
        for review in &visible {
            let comments = format!("{reviews}/{}/comments", review["id"]);
            let clean = Mock::given(method("GET"))
                .and(path(comments.clone()))
                .respond_with(ResponseTemplate::new(200).set_body_json(serde_json::json!([])));
            if fail_after_write {
                clean.up_to_n_times(1).mount(server).await;
                Mock::given(method("GET"))
                    .and(path(comments))
                    .respond_with(ResponseTemplate::new(403))
                    .mount(server)
                    .await;
            } else {
                clean.mount(server).await;
            }
        }
        Mock::given(method("POST"))
            .respond_with(
                ResponseTemplate::new(201).set_body_json(serde_json::json!({"id":u64::MAX})),
            )
            .mount(server)
            .await;
    }

    fn chat_receipt(id: u64) -> serde_json::Value {
        use ar_review::outstanding::CHAT_APPROVAL_RECEIPT;
        serde_json::json!({
            "id": id, "user": {"login": "Auto-Review"}, "state": "APPROVED",
            "commit_id": "deadbeef", "comments_count": u64::MIN,
            "body": CHAT_APPROVAL_RECEIPT
        })
    }

    // Digest of the standard fixture title and body, with the title byte length prefixed.
    fn policy_review(id: u64, recommendation: &str) -> serde_json::Value {
        serde_json::json!({
            "id": id, "user": {"login": "Auto-Review"}, "state": "COMMENT",
            "commit_id": "deadbeef", "comments_count": u64::MIN,
            "body": format!("**Comment** \u{2014} Blocking findings: 0. Non-blocking findings: 0.\n\nMerge recommendation: {recommendation}\nReviewed base: `main` at `feedbeef`\nReviewed metadata: `f41d1f5b9a339a39216937fcd34960ec124d6af8038c7fc3e457922feb016026`")
        })
    }

    async fn chat_policy_response(
        commenter: &'static str,
        config: &'static str,
        inventory: &[serde_json::Value],
    ) -> (String, serde_json::Value) {
        policy_with_first_read("pr-author", commenter, config, inventory, None, None).await
    }

    #[tokio::test]
    #[expect(clippy::indexing_slicing, reason = "fixed JSON fixtures")]
    async fn chat_policy_checks_linked_summary() {
        use core::slice::from_ref;
        let mut review = policy_review(7, "Ready");
        let body = review["body"].as_str().unwrap_or_default();
        let summary = format!("<!-- auto-review:summary v1 -->\n\n{body}");
        review["body"] = format!("{body}\n\n[Review summary](#issuecomment-42)").into();
        let declined = summary.replace("Ready", "Changes requested \u{2014} blocking findings");
        let linked_id: u64 = 42;
        for (id, login, content, allowed) in [
            (linked_id, "auto-review", declined.as_str(), false),
            (42, "someone", &summary, false),
            (43, "auto-review", &summary, false),
            (42, "auto-review", "missing marker", false),
            (42, "auto-review", &summary, true),
        ] {
            let comments =
                serde_json::json!([{"id": id, "user": {"login":login}, "body": content}]);
            let (endpoint, response) = policy_with_comments(
                "pr-author",
                "carol",
                "approval: {mode: on}",
                from_ref(&review),
                None,
                None,
                Some(comments),
            )
            .await;
            assert_eq!(endpoint.ends_with("/reviews"), allowed, "{response}");
        }
        // A failed read must also veto approval.
        let (endpoint, _) = policy_with_comments(
            "pr-author",
            "carol",
            "approval: {mode: on}",
            &[review],
            None,
            None,
            None,
        )
        .await;
        assert!(endpoint.ends_with("/comments"));
    }

    #[tokio::test]
    async fn chat_policy_checks_standalone_summary() {
        let id: u64 = 42;
        let withdrawn = serde_json::json!([{
            "id": id, "user": {"login":"auto-review"},
            "body": "<!-- auto-review:summary v1 -->\n\nMerge recommendation: Changes requested \u{2014} blocking findings"
        }]);
        for comments in [Some(withdrawn), None] {
            let (endpoint, response) = policy_with_comments(
                "pr-author",
                "carol",
                "approval: {mode: on}",
                &[policy_review(7, "Ready")],
                None,
                None,
                comments,
            )
            .await;
            assert!(endpoint.ends_with("/comments"), "{response}");
        }
    }

    async fn policy_with_first_read(
        author: &str,
        commenter: &'static str,
        config: &'static str,
        inventory: &[serde_json::Value],
        initial: Option<(&[serde_json::Value], Change)>,
        update: Option<(&str, &str, &str)>,
    ) -> (String, serde_json::Value) {
        policy_with_comments(
            author,
            commenter,
            config,
            inventory,
            initial,
            update,
            Some(serde_json::json!([])),
        )
        .await
    }

    async fn mount_policy_comments(server: &MockServer, comments: Option<serde_json::Value>) {
        if let Some(feed) = comments {
            let limit: u64 = 50;
            for (url, body) in [
                (
                    "/api/v1/settings/api",
                    serde_json::json!({"max_response_items":limit}),
                ),
                ("/api/v1/repos/alice/widgets/issues/42/comments", feed),
            ] {
                Mock::given(method("GET"))
                    .and(path(url))
                    .respond_with(ResponseTemplate::new(200).set_body_json(body))
                    .mount(server)
                    .await;
            }
        }
    }

    #[expect(clippy::expect_used, reason = "fixture failures report their cause")]
    async fn policy_with_comments(
        author: &str,
        commenter: &'static str,
        config: &'static str,
        inventory: &[serde_json::Value],
        initial: Option<(&[serde_json::Value], Change)>,
        update: Option<(&str, &str, &str)>,
        comments: Option<serde_json::Value>,
    ) -> (String, serde_json::Value) {
        let server = MockServer::start().await;
        mount_policy_comments(&server, comments).await;
        let forgejo = ForgejoClient::new(&server.uri(), "tok").expect("client");
        let llm = Router::new()
            .with(ModelTier::Embedding, Arc::new(ConstantEmbedder))
            .with(
                ModelTier::Cheap,
                Arc::new(ScriptedCheapProvider {
                    intent: "approval_request",
                    has_explanation: false,
                    explanation: "",
                }),
            );
        if let Some(change) = update {
            let number: u64 = 42;
            for (name, title, body) in [("main", "fix: a thing", "Because reasons."), change] {
                Mock::given(method("GET"))
                    .and(path("/api/v1/repos/alice/widgets/pulls/42"))
                    .respond_with(ResponseTemplate::new(200).set_body_json(serde_json::json!({
                        "number": number, "state":"open", "title":title, "body":body,
                        "user":{"login":author}, "head":{"ref":"topic","sha":"deadbeef"},
                        "base":{"ref":name,"sha":"feedbeef"}
                    })))
                    .up_to_n_times(1)
                    .mount(&server)
                    .await;
            }
        } else {
            mount_pr_by(&server, "fix: a thing", "Because reasons.", author).await;
        }
        mount_base_config(&server, config).await;
        mount_thread_inventory_identity(&server).await;
        let reviews = "/api/v1/repos/alice/widgets/pulls/42/reviews";
        let refused = matches!(initial, Some((_, Change::ApprovalWithoutDismissalRights)));
        mount_review_inventory(&server, reviews, inventory, initial, refused).await;
        let handled = ChatHandler {
            findings: None,
            host: &forgejo,
            llm: &llm,
            learnings: &InMemoryLearningsStore::new(),
            dispatcher: None,
        }
        .handle(
            ctx_with(commenter),
            parse_chat_command("@auto-review please approve", "auto-review"),
        )
        .await;
        assert_eq!(handled.is_err(), refused, "{handled:?}");
        let received = server.received_requests().await.expect("requests");
        if initial.is_none()
            && inventory
                .iter()
                .any(|item| item["state"] == "REQUEST_CHANGES")
            && inventory.len() == 1
        {
            assert!(
                !received
                    .iter()
                    .any(|request| request.url.path().starts_with(reviews)
                        && request.url.path().ends_with("/comments")),
                "a refusal should skip thread scans"
            );
        }
        let mut writes = received.iter().filter(|req| req.method.as_str() == "POST");
        let response = writes.next().expect("chat must respond");
        if matches!(
            initial,
            Some((
                _,
                Change::DuringApproval
                    | Change::ApprovalWithoutDismissalRights
                    | Change::ThreadFailureAfterWrite
            ))
        ) {
            assert_eq!(response.url.path(), reviews);
            let dismissal = writes.next().expect("withdraw the exact new approval");
            assert_eq!(
                dismissal.url.path(),
                format!("{reviews}/{}/dismissals", u64::MAX)
            );
        }
        if refused {
            let warning = writes.next().expect("warn the maintainer");
            assert!(warning.url.path().ends_with("/comments"));
            assert!(String::from_utf8_lossy(&warning.body)
                .contains(&format!("withdraw approval {}", u64::MAX)));
        }
        assert!(writes.next().is_none(), "unexpected extra response");
        (
            response.url.path().to_owned(),
            response.body_json().expect("response"),
        )
    }

    #[tokio::test]
    #[expect(
        clippy::indexing_slicing,
        reason = "fixed JSON fixtures and required response fields"
    )]
    async fn chat_policy_on_approves_latest_ready_on_current_head() {
        let mut human = policy_review(8, "Needs human review \u{2014} sensitive files");
        human["user"]["login"] = "someone".into();
        let mut stale = policy_review(9, "Changes requested \u{2014} blocking findings");
        stale["commit_id"] = "other".into();
        let mut ready = policy_review(7, "Ready");
        ready["state"] = "APPROVED".into();
        ready["body"] = ready["body"]
            .as_str()
            .unwrap_or_default()
            .replace("**Comment**", "**Approved**")
            .into();
        let mut earlier = policy_review(4, "Changes requested \u{2014} blocking findings");
        earlier["state"] = "REQUEST_CHANGES".into();
        let (endpoint, review) = chat_policy_response(
            "carol",
            "approval: {mode: on}",
            &[stale, ready, human, earlier],
        )
        .await;
        assert!(endpoint.ends_with("/reviews"), "{review}");
        assert_eq!(review["event"], "APPROVED");
        assert_eq!(review["commit_id"], "deadbeef");
    }

    #[tokio::test]
    #[expect(
        clippy::indexing_slicing,
        reason = "fixed JSON fixtures and required response fields"
    )]
    async fn chat_policy_on_reports_latest_reasons_even_after_an_approval() {
        let mut approved = policy_review(2, "Ready");
        approved["state"] = "APPROVED".into();
        let reason = "Needs human review \u{2014} critical path `CODEOWNERS`";
        let (endpoint, reply) = chat_policy_response(
            "carol",
            "approval: {mode: on}",
            &[
                policy_review(3, &format!("{reason}\n\nMerge recommendation: Ready")),
                approved,
            ],
        )
        .await;
        assert!(endpoint.ends_with("/comments"), "{reply}");
        assert!(
            reply["body"]
                .as_str()
                .is_some_and(|body| body.contains(reason)),
            "{reply}"
        );
    }

    #[tokio::test]
    async fn chat_policy_observes_a_newer_recommendation_during_the_thread_scan() {
        let reason = "Needs human review \u{2014} sensitive files";
        let (endpoint, reply) = policy_with_first_read(
            "pr-author",
            "carol",
            "approval: {mode: on}",
            &[policy_review(1, "Ready"), policy_review(2, reason)],
            Some((&[policy_review(1, "Ready")], Change::DuringThreadScan)),
            None,
        )
        .await;
        assert!(endpoint.ends_with("/comments"), "{reply}");
        assert!(
            reply
                .get("body")
                .and_then(serde_json::Value::as_str)
                .is_some_and(|body| body.contains(reason)),
            "{reply}"
        );
    }

    #[tokio::test]
    async fn chat_policy_restricts_ready_to_non_authors_in_on_mode() {
        for (login, mode) in [
            ("PR-AUTHOR", "approval: {mode: on}"),
            ("carol", "approval: {mode: shadow}"),
            ("carol", "approval: {mode: off}"),
        ] {
            let (endpoint, response) =
                chat_policy_response(login, mode, &[policy_review(1, "Ready")]).await;
            assert!(endpoint.ends_with("/comments"), "{response}");
        }
    }

    #[tokio::test]
    #[expect(
        clippy::indexing_slicing,
        reason = "fixed JSON fixtures and required response fields"
    )]
    async fn chat_policy_never_infers_ready() {
        let mut human = policy_review(4, "Ready");
        human["user"]["login"] = "human".into();
        let mut stale = policy_review(3, "Ready");
        stale["commit_id"] = "previous".into();
        let mut dismissed = policy_review(2, "Ready");
        dismissed["dismissed"] = true.into();
        for reviews in [
            vec![human, stale],
            vec![dismissed],
            vec![policy_review(1, "Ready"), policy_review(2, "Ready-ish")],
        ] {
            let (endpoint, response) =
                chat_policy_response("carol", "approval: {mode: on}", &reviews).await;
            assert!(endpoint.ends_with("/comments"), "{response}");
        }
    }

    #[tokio::test]
    #[expect(
        clippy::indexing_slicing,
        reason = "set the submitted review's state and revision in the JSON fixture"
    )]
    async fn chat_policy_explains_summary_only_runs_cannot_authorize_approval() {
        let mut stale = policy_review(3, "Ready");
        stale["commit_id"] = "previous".into();
        stale["state"] = "APPROVED".into();
        let (endpoint, response) =
            chat_policy_response("carol", "approval: {mode: on}", &[stale]).await;
        assert!(endpoint.ends_with("/comments"), "{response}");
        assert!(
            response
                .get("body")
                .and_then(serde_json::Value::as_str)
                .is_some_and(|message| message.contains("summary-only")
                    && message.contains("current commit")),
            "{response}"
        );
    }

    #[tokio::test]
    async fn chat_policy_rejects_bot_author() {
        let (endpoint, response) = policy_with_first_read(
            "AUTO-REVIEW",
            "carol",
            "approval: {mode: on}",
            &[policy_review(1, "Ready")],
            None,
            None,
        )
        .await;
        assert!(endpoint.ends_with("/comments"), "{response}");
        assert!(
            response
                .get("body")
                .and_then(serde_json::Value::as_str)
                .is_some_and(|body| body.contains("authored by the review bot")),
            "{response}"
        );
    }

    #[tokio::test]
    async fn chat_policy_rejects_replacement_even_when_both_reviews_are_ready() {
        let (endpoint, reply) = policy_with_first_read(
            "pr-author",
            "carol",
            "approval: {mode: on}",
            &[policy_review(1, "Ready"), policy_review(2, "Ready")],
            Some((&[policy_review(1, "Ready")], Change::DuringThreadScan)),
            None,
        )
        .await;
        assert!(endpoint.ends_with("/comments"), "{reply}");
        assert!(
            reply
                .get("body")
                .and_then(serde_json::Value::as_str)
                .is_some_and(|body| body.contains("recommendation changed")),
            "{reply}"
        );
    }

    #[tokio::test]
    #[expect(clippy::indexing_slicing, reason = "fixed JSON fixture")]
    async fn chat_policy_rejects_newer_unknown_revision() {
        let mut unknown = policy_review(2, "Needs human review");
        unknown["commit_id"] = serde_json::Value::Null;
        let (endpoint, response) = chat_policy_response(
            "carol",
            "approval: {mode: on}",
            &[policy_review(1, "Ready"), unknown],
        )
        .await;
        assert!(endpoint.ends_with("/comments"), "{response}");
    }

    #[tokio::test]
    #[expect(
        clippy::indexing_slicing,
        reason = "fixed JSON fixtures and response fields"
    )]
    async fn chat_policy_rejects_receipt_after_dismissal() {
        let mut source = policy_review(1, "Ready");
        let (_, approval) =
            chat_policy_response("carol", "approval: {mode: on}", from_ref(&source)).await;
        let mut receipt = policy_review(2, "Ready");
        receipt["state"] = "APPROVED".into();
        receipt["body"] = approval["body"].clone();
        let (live_endpoint, live_response) = chat_policy_response(
            "carol",
            "approval: {mode: on}",
            &[source.clone(), receipt.clone()],
        )
        .await;
        assert!(live_endpoint.ends_with("/reviews"), "{live_response}");
        source["dismissed"] = true.into();
        let (endpoint, response) =
            chat_policy_response("carol", "approval: {mode: on}", &[source, receipt]).await;
        assert!(endpoint.ends_with("/comments"), "{response}");
    }

    #[tokio::test]
    #[expect(
        clippy::indexing_slicing,
        reason = "fixed JSON fixtures and response fields"
    )]
    async fn chat_policy_denies_dismissed_receipts_until_a_new_ready() {
        let source = policy_review(1, "Ready");
        let (_, approval) =
            chat_policy_response("carol", "approval: {mode: on}", from_ref(&source)).await;
        for (state, dismissed) in [("APPROVED", true), ("DISMISSED", false)] {
            let mut receipt = policy_review(2, "Ready");
            receipt["state"] = state.into();
            receipt["dismissed"] = dismissed.into();
            receipt["body"] = approval["body"].clone();
            let mut inventory = vec![source.clone(), receipt];
            let (denied, reason) =
                chat_policy_response("carol", "approval: {mode: on}", &inventory).await;
            assert!(denied.ends_with("/comments"), "{reason}");
            inventory.push(policy_review(3, "Ready"));
            let (accepted, review) =
                chat_policy_response("carol", "approval: {mode: on}", &inventory).await;
            assert!(accepted.ends_with("/reviews"), "{review}");
        }
    }

    #[tokio::test]
    #[expect(clippy::indexing_slicing, reason = "fixed JSON review fixture")]
    async fn chat_policy_requires_current_base_name_and_revision() {
        for recorded in [
            "Reviewed base: `release` at `feedbeef`",
            "Reviewed base: `main` at `earlier`",
            "",
        ] {
            let mut review = policy_review(2, "Ready");
            review["body"] = format!("**Comment** \u{2014} Blocking findings: 0. Non-blocking findings: 0.\n\nMerge recommendation: Ready\n{recorded}\nReviewed metadata: `f41d1f5b9a339a39216937fcd34960ec124d6af8038c7fc3e457922feb016026`").into();
            let (endpoint, response) = chat_policy_response(
                "carol",
                "approval: {mode: on}",
                &[policy_review(1, "Ready"), review],
            )
            .await;
            assert!(endpoint.ends_with("/comments"), "{response}");
            assert!(
                response
                    .get("body")
                    .and_then(serde_json::Value::as_str)
                    .is_some_and(|message| message.contains("request a new review")),
                "{response}"
            );
        }
    }

    #[tokio::test]
    async fn chat_policy_declines_if_retargeted_during_request() {
        let (endpoint, response) = policy_with_first_read(
            "pr-author",
            "carol",
            "approval: {mode: on}",
            &[policy_review(1, "Ready")],
            None,
            Some(("release", "fix: a thing", "Because reasons.")),
        )
        .await;
        assert!(endpoint.ends_with("/comments"), "{response}");
        assert!(
            response
                .get("body")
                .and_then(serde_json::Value::as_str)
                .is_some_and(|message| message.contains("request a new review")),
            "{response}"
        );
    }

    #[tokio::test]
    async fn chat_policy_declines_metadata_edits_during_request() {
        for (title, body) in [("fix: a thing", ""), ("new title", "Because reasons.")] {
            let (endpoint, response) = policy_with_first_read(
                "pr-author",
                "carol",
                "approval: {mode: on}",
                &[policy_review(1, "Ready")],
                None,
                Some(("main", title, body)),
            )
            .await;
            assert!(endpoint.ends_with("/comments"), "{response}");
        }
    }

    #[tokio::test]
    #[expect(clippy::indexing_slicing, reason = "fixed JSON review fixture")]
    async fn chat_policy_declines_when_only_the_reviewed_description_differs() {
        let mut review = policy_review(1, "Ready");
        // Same title and base, but the reviewed body was "Original description."
        review["body"] = "**Comment** \u{2014} Blocking findings: 0. Non-blocking findings: 0.\n\nMerge recommendation: Ready\nReviewed base: `main` at `feedbeef`\nReviewed metadata: `8aa7698e6c6e3ff1eaa268aa9130d48132707ca608704f33ce923704c2d7e10f`".into();
        let (endpoint, response) =
            chat_policy_response("carol", "approval: {mode: on}", &[review]).await;
        assert!(endpoint.ends_with("/comments"), "{response}");
    }

    #[tokio::test]
    #[expect(clippy::indexing_slicing, reason = "fixed JSON review fixture")]
    async fn chat_policy_rechecks_a_dismissal_during_final_pr_read() {
        let mut withdrawn = policy_review(1, "Ready");
        withdrawn["dismissed"] = true.into();
        let (endpoint, response) = policy_with_first_read(
            "pr-author",
            "carol",
            "approval: {mode: on}",
            from_ref(&withdrawn),
            Some((&[policy_review(1, "Ready")], Change::DuringPrRead)),
            None,
        )
        .await;
        assert!(endpoint.ends_with("/comments"), "{response}");
    }

    #[tokio::test]
    #[expect(clippy::indexing_slicing, reason = "fixed JSON review fixture")]
    async fn chat_policy_dismisses_only_its_new_receipt_if_source_withdrawn_during_write() {
        let mut withdrawn = policy_review(1, "Ready");
        withdrawn["dismissed"] = true.into();
        for change in [
            Change::DuringApproval,
            Change::ApprovalWithoutDismissalRights,
        ] {
            let _result = policy_with_first_read(
                "pr-author",
                "carol",
                "approval: {mode: on}",
                &[withdrawn.clone(), chat_receipt(u64::MAX)],
                Some((&[policy_review(1, "Ready")], change)),
                None,
            )
            .await;
        }
    }

    #[tokio::test]
    #[expect(clippy::indexing_slicing, reason = "fixed JSON review fixture")]
    async fn chat_policy_reports_reasons_after_previously_reported_findings() {
        let reason = "Changes requested \u{2014} blocking findings";
        let mut review = policy_review(1, reason);
        review["state"] = "REQUEST_CHANGES".into();
        review["body"] = format!("**Changes requested** \u{2014} Blocking findings: 0. Non-blocking findings: 0.\n\n1 previously reported findings still open\n\nMerge recommendation: {reason}").into();
        let (endpoint, reply) =
            chat_policy_response("carol", "approval: {mode: on}", &[review]).await;
        assert!(endpoint.ends_with("/comments"), "{reply}");
        assert!(
            reply["body"]
                .as_str()
                .is_some_and(|body| body.contains(reason)),
            "{reply}"
        );
    }

    #[tokio::test]
    #[expect(
        clippy::indexing_slicing,
        clippy::expect_used,
        reason = "fixed JSON review fixture"
    )]
    async fn chat_policy_accepts_ready_after_previously_reported_findings() {
        let mut review = policy_review(1, "Ready");
        review["body"] = review["body"]
            .as_str()
            .expect("body")
            .replace(
                "Merge recommendation:",
                "2 previously reported findings still open\n\nMerge recommendation:",
            )
            .into();
        let (endpoint, reply) =
            chat_policy_response("carol", "approval: {mode: on}", &[review]).await;
        assert!(endpoint.ends_with("/reviews"), "{reply}");
    }

    #[tokio::test]
    async fn chat_policy_withdraws_when_thread_check_fails_after_writing() {
        let ready = [policy_review(1, "Ready")];
        let _result = policy_with_first_read(
            "pr-author",
            "carol",
            "approval: {mode: on}",
            &[policy_review(1, "Ready"), chat_receipt(u64::MAX)],
            Some((&ready, Change::ThreadFailureAfterWrite)),
            None,
        )
        .await;
    }

    #[tokio::test]
    async fn chat_policy_reports_recorded_reason_on_bot_authored_pr() {
        let reason = "Needs human review \u{2014} authored by the review bot";
        let (endpoint, response) = policy_with_first_read(
            "AUTO-REVIEW",
            "carol",
            "approval: {mode: on}",
            &[policy_review(1, reason)],
            None,
            None,
        )
        .await;
        assert!(endpoint.ends_with("/comments"), "{response}");
        assert!(
            response
                .get("body")
                .and_then(serde_json::Value::as_str)
                .is_some_and(|body| body.contains(reason)),
            "{response}"
        );
    }

    #[tokio::test]
    #[expect(clippy::indexing_slicing, reason = "fixed JSON fixture")]
    async fn chat_policy_withdraws_when_exact_live_receipt_is_not_visible() {
        let ready = policy_review(1, "Ready");
        let mut invalid = vec![vec![ready.clone()], vec![ready.clone(), chat_receipt(2)]];
        for (field, value) in [
            ("user", serde_json::json!({"login":"someone"})),
            ("commit_id", "other".into()),
            ("state", "COMMENT".into()),
            ("dismissed", true.into()),
            ("body", "different".into()),
        ] {
            let mut receipt = chat_receipt(u64::MAX);
            receipt[field] = value;
            invalid.push(vec![ready.clone(), receipt]);
        }
        for inventory in invalid {
            let _result = policy_with_first_read(
                "pr-author",
                "carol",
                "approval: {mode: on}",
                &inventory,
                Some((from_ref(&ready), Change::DuringApproval)),
                None,
            )
            .await;
        }
    }
}
