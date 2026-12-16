//! Signed Forgejo webhook admission cases.

use super::*;
use crate::dedup::RecentDeliveries;
use crate::feedback_fixture;
use crate::forgejo_review::{recover_submissions, schedule, schedule_comment, Trigger};
use crate::forgejo_submissions::Submissions;
use crate::metrics::MetricsObserver;
use crate::poller::{claim_chat_comment, ChatPoller, CommentCursor, SharedCommentCursors};
use crate::startup::outcome_judge;
use ar_forgejo::Client;
use ar_llm::testing::ScriptedProvider;
use core::future::{ready, Future};
use core::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};
use core::time::Duration;
use serde_json::{json, Value};
use std::path::Path;
use std::sync::Mutex;
use tokio::runtime::Builder;
use tokio::sync::{Notify, OnceCell};
use tokio::time::{advance, pause, resume, sleep, timeout};
use wiremock::matchers::{method, path, query_param};
use wiremock::{Mock, MockServer, Request as MockRequest, ResponseTemplate};

const POLICY: &str = "automatic_review:\n  forgejo_trigger: webhook\n";
const GATED: &str = "automatic_review:\n  forgejo_trigger: webhook\n  required_checks:\n    Test: pass\n    Coverage: complete\n";
const STATUSES: &str = "/api/v1/repos/o/r/statuses/deadbeef";
const RUNS: &str = "/api/v1/repos/o/r/actions/runs";
const JOBS: &str = "/api/v1/repos/o/r/actions/runs/56/jobs";
const PR: u64 = 7;
const ONE: u64 = 1;
const ROOT: u64 = 44;
const NEXT_REVIEW: u64 = 57;
const TWO: u64 = 2;
const PAGE_LIMIT: u64 = 50;
const LATE_REVIEW: u64 = 43;
const RUN: u64 = 56;
const WAIT: u64 = 17;

#[derive(Clone, Copy)]
enum Poll {
    Conversation,
    Inline,
    OtherReview,
}

struct Fixture {
    app: axum::Router,
    recorder: Arc<RecordingDispatcher>,
    server: MockServer,
    state: AppState,
}

impl Fixture {
    async fn actions_run(&self) {
        Mock::given(method("GET"))
            .and(path("/api/v1/version"))
            .respond_with(ResponseTemplate::new(200).set_body_json(json!({"version":"16.0.0"})))
            .mount(&self.server)
            .await;
        let count: usize = 1;
        Mock::given(method("GET")).and(path(RUNS)).and(query_param("head_sha", "deadbeef"))
            .respond_with(ResponseTemplate::new(200).set_body_json(json!({"total_count": count, "workflow_runs": [{
                "id": RUN, "commit_sha": "deadbeef", "event": "pull_request_sync",
                "trigger_event": "pull_request", "prettyref": "#7", "workflow_id": "ci.yaml",
                "event_payload": json!({"number": PR, "pull_request": {"head": {"sha": "deadbeef"}}}).to_string(),
            }]})))
            .mount(&self.server).await;
    }

    async fn event(&self, action: &str, draft: bool, delivery: &str) {
        assert_eq!(
            self.post_event(action, draft, delivery).await.status(),
            StatusCode::ACCEPTED
        );
    }

    async fn has_reply(&self, comments: &str, text: &str) -> bool {
        self.requests().await.iter().any(|request| {
            request.method.as_str() == "POST"
                && request.url.path() == comments
                && request.body_json::<Value>().is_ok_and(|json| {
                    json.get("body")
                        .and_then(Value::as_str)
                        .is_some_and(|body| body.contains(text))
                })
        })
    }

    #[expect(
        clippy::unwrap_used,
        reason = "The Forgejo webhook fixture must complete before checking review scheduling"
    )]
    async fn idle(&self) {
        let deps = self.state.forgejo.as_ref().unwrap();
        eventually(|| deps.review_candidates.is_empty()).await;
    }

    async fn jobs_api(&self, finish: Arc<AtomicBool>) {
        self.actions_run().await;
        Mock::given(method("GET"))
            .and(path(JOBS))
            .respond_with(move |_: &MockRequest| {
                let mut jobs = vec![
                    json!({"name": "Coverage", "status": "failure"}),
                    json!({"name": "test", "status": "success"}),
                ];
                if finish.load(Ordering::SeqCst) {
                    jobs.push(json!({"name": "Test", "status": "skipped"}));
                }
                ResponseTemplate::new(200).set_body_json(jobs)
            })
            .mount(&self.server)
            .await;
    }

    async fn new(policy: &str, live_sha: &'static str, draft: Arc<AtomicBool>) -> Self {
        Self::with_initial_lookup_failure(policy, live_sha, draft, false).await
    }

    #[expect(
        clippy::indexing_slicing,
        reason = "A missing fixture entry fails this exact-shape check"
    )]
    #[expect(
        clippy::unwrap_used,
        reason = "The Forgejo webhook fixture must complete before checking review scheduling"
    )]
    async fn post_event(&self, action: &str, draft: bool, delivery: &str) -> Response {
        let mut payload: Value = serde_json::from_slice(&pr_payload(action, draft)).unwrap();
        if action == "edited" {
            payload["pull_request"]["state"] = json!("open");
            payload["changes"] = json!({"title": {"from": "custom-prefixed title"}});
        }
        self.post_payload("pull_request", payload, delivery).await
    }

    #[expect(
        clippy::unwrap_used,
        reason = "The Forgejo webhook fixture must complete before checking review scheduling"
    )]
    async fn post_payload(&self, event_type: &str, payload: Value, delivery: &str) -> Response {
        let body = serde_json::to_vec(&payload).unwrap();
        let event = match event_type {
            "pull_request_comment" => "issue_comment",
            "pull_request_review_comment" => "pull_request_comment",
            "pull_request_review_approved" => "pull_request_approved",
            "pull_request_review_rejected" => "pull_request_rejected",
            other => other,
        };
        let request = Request::post("/webhooks/forgejo")
            .header(EVENT_HEADER, event)
            .header(EVENT_TYPE_HEADER, event_type)
            .header(DELIVERY_HEADER, delivery)
            .header(SIG_HEADER, sign("s", &body))
            .body(Body::from(body))
            .unwrap();
        self.app.clone().oneshot(request).await.unwrap()
    }

    #[expect(
        clippy::unwrap_used,
        reason = "The Forgejo webhook fixture must complete before checking review scheduling"
    )]
    async fn requests(&self) -> Vec<MockRequest> {
        self.server.received_requests().await.unwrap()
    }

    #[expect(
        clippy::unwrap_used,
        reason = "The Forgejo webhook fixture must complete before checking review scheduling"
    )]
    async fn status_writes(&self) -> Vec<Value> {
        self.requests()
            .await
            .iter()
            .filter(|request| request.method.as_str() == "POST" && request.url.path() == STATUSES)
            .map(|request| serde_json::from_slice::<Value>(&request.body).unwrap())
            .collect()
    }

    #[expect(
        clippy::unwrap_used,
        reason = "The Forgejo webhook fixture must complete before checking review scheduling"
    )]
    async fn use_submission_db(&mut self, path: &Path) {
        let store = Submissions::open(Some(path)).await.unwrap();
        self.state.forgejo.as_mut().unwrap().submissions =
            Arc::new(OnceCell::new_with(Some(store)));
        self.app = build_router(self.state.clone());
    }

    #[expect(
        clippy::indexing_slicing,
        reason = "A missing fixture entry fails this exact-shape check"
    )]
    #[expect(
        clippy::unwrap_used,
        reason = "The Forgejo webhook fixture must complete before checking review scheduling"
    )]
    async fn waiting_status(&self) {
        let latest = Arc::new(Mutex::new(None::<Value>));
        let posted = Arc::clone(&latest);
        Mock::given(method("GET"))
            .and(path(STATUSES))
            .and(query_param("page", "1"))
            .respond_with(move |_: &MockRequest| {
                let row = posted.lock().unwrap();
                let rows: Vec<_> = row.iter().collect();
                ResponseTemplate::new(200).set_body_json(rows)
            })
            .mount(&self.server)
            .await;
        Mock::given(method("POST"))
            .and(path(STATUSES))
            .respond_with(move |request: &MockRequest| {
                let body: Value = serde_json::from_slice(&request.body).unwrap();
                *latest.lock().unwrap() = Some(json!({
                    "id": WAIT, "context": "auto_review", "status": body["state"],
                    "description": body["description"], "creator": {"login": "bot"},
                }));
                ResponseTemplate::new(201).set_body_json(json!({"id":WAIT}))
            })
            .mount(&self.server)
            .await;
        Mock::given(method("GET"))
            .and(path("/api/v1/user"))
            .respond_with(ResponseTemplate::new(200).set_body_json(json!({"login":"bot"})))
            .mount(&self.server)
            .await;
    }

    #[expect(
        clippy::unwrap_used,
        reason = "The Forgejo webhook fixture must complete before checking review scheduling"
    )]
    async fn with_initial_lookup_failure(
        policy: &str,
        live_sha: &'static str,
        draft: Arc<AtomicBool>,
        fail_first_lookup: bool,
    ) -> Self {
        let server = MockServer::start().await;
        if fail_first_lookup {
            Mock::given(method("GET"))
                .and(path("/api/v1/repos/o/r/pulls/7"))
                .respond_with(ResponseTemplate::new(503))
                .up_to_n_times(1)
                .expect(1)
                .mount(&server)
                .await;
        }
        Mock::given(method("GET"))
            .and(path("/api/v1/repos/o/r/pulls/7"))
            .respond_with(move |_: &MockRequest| {
                ResponseTemplate::new(200).set_body_json(json!({
                    "number": PR, "title": "live title", "state": "open", "draft": draft.load(Ordering::SeqCst),
                    "head": {"ref": "topic", "sha": live_sha},
                    "base": {"ref": "main", "sha": "cafef00d"}
                }))
            })
            .mount(&server)
            .await;
        Mock::given(method("GET"))
            .and(path("/api/v1/repos/o/r/raw/.auto_review.yaml"))
            .and(query_param("ref", "main"))
            .respond_with(ResponseTemplate::new(200).set_body_string(policy))
            .mount(&server)
            .await;
        let recorder = RecordingDispatcher::new();
        let client = Arc::new(Client::new(&server.uri(), "forgejo-token").unwrap());
        let state = AppState::new("s", Arc::<RecordingDispatcher>::clone(&recorder))
            .with_forgejo(Arc::clone(&client))
            .with_webhook_dedup(Arc::new(RecentDeliveries::new(8)))
            .with_ci_review_endpoint("action-token", client);
        Self {
            app: build_router(state.clone()),
            recorder,
            server,
            state,
        }
    }
}

async fn eventually<F, P>(mut predicate: F)
where
    F: FnMut() -> P,
    P: Future<Output = bool>,
{
    let milestone = timeout(Duration::from_secs(2), async {
        while !predicate().await {
            sleep(Duration::from_millis(5)).await;
        }
    })
    .await;
    assert!(milestone.is_ok(), "expected Forgejo watch milestone");
}

fn comment_payload() -> Value {
    let comment_id: u64 = 55;
    json!({
        "action": "created", "is_pull": true,
        "issue": {"number": PR},
        "pull_request": {"number": PR},
        "comment": {"id": comment_id, "body": "One more detail", "user": {"login": "alice"}},
        "repository": {"default_branch": "main", "full_name": "o/r", "name": "r", "owner": {"login": "o"}},
        "sender": {"login": "alice", "is_bot": false},
    })
}

#[expect(
    clippy::indexing_slicing,
    reason = "A missing fixture entry fails this exact-shape check"
)]
fn mention_payload(id: u64) -> Value {
    let mut payload = comment_payload();
    payload["comment"]["id"] = id.into();
    payload["comment"]["body"] = "@auto-review help".into();
    payload
}

#[tokio::test]
#[expect(
    clippy::indexing_slicing,
    reason = "A missing fixture entry fails this exact-shape check"
)]
#[expect(
    clippy::unwrap_used,
    reason = "The Forgejo webhook fixture must complete before checking review scheduling"
)]
async fn signed_forgejo_followups_force_live_same_head_reviews() {
    let fixture = Fixture::new(POLICY, "deadbeef", Arc::default()).await;
    let mut edit: Value = serde_json::from_slice(&pr_payload("edited", false)).unwrap();
    edit["changes"] = json!({"body": {"from": "old body"}});
    let mut reply = comment_payload();
    let reply_id: u64 = 56;
    reply["comment"]["id"] = reply_id.into();
    for (index, (event, payload, delivery)) in [
        ("pull_request", edit.clone(), "body"),
        ("issue_comment", comment_payload(), "comment"),
        // Forgejo sends immediate code-thread replies as PR comment deliveries.
        ("pull_request_comment", reply, "reply"),
        ("issue_comment", mention_payload(57), "mention"),
        ("pull_request_comment", mention_payload(58), "mention-reply"),
    ]
    .into_iter()
    .enumerate()
    {
        for status in [StatusCode::ACCEPTED, StatusCode::OK] {
            assert_eq!(
                fixture
                    .post_payload(event, payload.clone(), delivery)
                    .await
                    .status(),
                status
            );
            eventually(|| async { fixture.recorder.jobs().len() > index }).await;
            fixture.idle().await;
            let jobs = fixture.recorder.jobs();
            assert_eq!(jobs.len(), index + 1);
            assert!(jobs[index].force);
            assert_eq!(jobs[index].head_sha, "deadbeef");
            assert_eq!(jobs[index].pr_title, "live title");
        }
    }
    edit["sender"]["is_bot"] = true.into();
    assert_eq!(
        fixture
            .post_payload("pull_request", edit, "bot-edit")
            .await
            .status(),
        StatusCode::ACCEPTED
    );
    for (delivery, key, value) in [
        (
            "other-bot",
            "sender",
            json!({"login": "another-bot", "is_bot": true}),
        ),
        ("edited", "action", json!("edited")),
        (
            "self-bot",
            "sender",
            json!({"login": "auto-review", "is_bot": false}),
        ),
    ] {
        let mut payload = mention_payload(59);
        payload[key] = value;
        assert_eq!(
            fixture
                .post_payload("pull_request_comment", payload, delivery)
                .await
                .status(),
            StatusCode::ACCEPTED
        );
    }
    fixture.idle().await;
    assert_eq!(fixture.recorder.jobs().len(), 5);
}

#[tokio::test]
#[expect(
    clippy::unwrap_used,
    reason = "The Forgejo webhook fixture must complete before checking review scheduling"
)]
async fn forgejo_webhook_admits_followup_independently_of_chat_claim() {
    let mut fixture = Fixture::new(POLICY, "deadbeef", Arc::default()).await;
    let comments = "/api/v1/repos/o/r/issues/7/comments";
    let reply_id: u64 = 99;
    Mock::given(method("POST"))
        .and(path(comments))
        .respond_with(ResponseTemplate::new(201).set_body_json(json!({"id": reply_id})))
        .expect(1)
        .mount(&fixture.server)
        .await;
    let cursors = Arc::default();
    let key = PrKey {
        owner: "o".into(),
        repo: "r".into(),
        pr_number: PR,
    };
    let comment_id: u64 = 57;
    assert!(claim_chat_comment(&cursors, key, comment_id).await);
    fixture.app = build_router(
        fixture
            .state
            .clone()
            .with_chat(crate::ChatDeps {
                forgejo: Arc::new(Client::new(&fixture.server.uri(), "forgejo-token").unwrap()),
                llm: Arc::new(ar_llm::Router::new()),
                learnings: Arc::new(ar_index::InMemoryLearningsStore::new()),
            })
            .with_chat_comment_cursors(cursors),
    );
    for (id, delivery, status) in [
        (comment_id, "poller-first", StatusCode::ACCEPTED),
        (comment_id, "poller-first-replay", StatusCode::OK),
        (comment_id + 1, "webhook-first", StatusCode::ACCEPTED),
        (comment_id + 1, "webhook-first-replay", StatusCode::OK),
    ] {
        let response = fixture
            .post_payload("pull_request_comment", mention_payload(id), delivery)
            .await;
        assert_eq!(response.status(), status);
        fixture.idle().await;
    }
    let jobs = fixture.recorder.jobs();
    assert_eq!(jobs.len(), 2);
    assert!(jobs.iter().all(|job| job.force));
    eventually(|| async {
        fixture
            .requests()
            .await
            .iter()
            .any(|request| request.method.as_str() == "POST" && request.url.path() == comments)
    })
    .await;
}

async fn posted_finding(store: &dyn ar_index::FindingStore) -> FindingPr {
    feedback_fixture::posted_finding(store, "forgejo", PR, ROOT).await
}

#[tokio::test]
async fn forgejo_inline_feedback_does_not_cross_reviews_on_the_same_line() {
    assert_forgejo_chat_comment_jobs_with_draft(
        POLICY,
        "@auto-review incorrect",
        &[],
        "Open findings: `ar:abcdef01`",
        Some(Poll::OtherReview),
        None,
    )
    .await;
}

#[tokio::test]
async fn forgejo_inline_feedback_uses_polled_thread_root() {
    assert_forgejo_chat_comment_jobs_with_draft(
        POLICY,
        "@auto-review incorrect",
        &[],
        "Recorded: incorrect",
        Some(Poll::Inline),
        None,
    )
    .await;
}

#[tokio::test]
async fn forgejo_quoted_feedback_requires_this_instance_and_pr() {
    for link in [
        "https://?#issuecomment-44",
        "https://other.example/o/r/pulls/7#issuecomment-44",
        "{forge}/o/r/pulls/8#issuecomment-44",
        "{forge}/o/other/pulls/7#issuecomment-44",
        "{forge}/o/r/pulls/7#issuecomment-44oops",
    ] {
        assert_forgejo_chat_comment_jobs(
            POLICY,
            &format!("@auto-review wrote in {link}:\n> old\nincorrect"),
            &[],
            "Open findings: `ar:abcdef01`",
            false,
        )
        .await;
    }
}

#[tokio::test]
async fn forgejo_quoted_feedback_uses_anchor() {
    assert_forgejo_chat_comment_jobs(
        POLICY,
        "@auto-review wrote in {forge}/o/r/pulls/7#issuecomment-44:\n> old\nincorrect",
        &[],
        "Recorded: incorrect",
        false,
    )
    .await;
}

#[tokio::test]
#[expect(
    clippy::unwrap_used,
    reason = "fixture requires successful close and merge evaluations"
)]
async fn quality_counts_reconciled_outcomes_on_each_close() {
    let fixture = Fixture::new(POLICY, "deadbeef", Arc::default()).await;
    let store = ar_index::InMemoryFindingStore::new().await.unwrap();
    let pr = posted_finding(&store).await;
    let host = fixture.state.forgejo.as_ref().unwrap().host.as_ref();
    let llm = ar_llm::Router::new();
    let observer = MetricsObserver::new(Arc::clone(&fixture.state.metrics));
    let judge = outcome_judge(&llm).with_observer(&observer);
    for status in ["closed", "merged", "merged"] {
        judge
            .evaluate_pr_outcomes(host, &store, &pr, "deadbeef", status)
            .await
            .unwrap();
    }
    assert!(judge
        .evaluate_pr_outcomes(host, &store, &pr, "stale", "closed")
        .await
        .is_err());
    let text = fixture.state.metrics.render();
    assert!(text.contains("auto_review_outcome_evaluations_total{result=\"failed\"} 1\n"));

    assert!(text.contains(
        "auto_review_finding_outcomes_total{outcome=\"closed_unmerged\",severity=\"error\"} 1\n"
    ));
    assert!(text.contains(
        "auto_review_finding_outcomes_total{outcome=\"not_addressed\",severity=\"error\"} 2\n"
    ));
    assert!(text.contains("auto_review_outcome_evaluations_total{result=\"ok\"} 3\n"));
    assert!(text.contains("auto_review_outcome_judge_calls_total 0\n"));
}

#[tokio::test]
async fn signed_feedback_counts_insert_once_across_delivery_paths() {
    for poller_first in [false, true] {
        assert_forgejo_chat_comment_jobs(
            POLICY,
            "@auto-review incorrect ar:abcdef01",
            &[],
            "Recorded: incorrect",
            poller_first,
        )
        .await;
    }
}

#[tokio::test]
async fn signed_forgejo_feedback_lists_open_findings_without_classification() {
    for poller_first in [false, true] {
        assert_forgejo_chat_comment_jobs(
            POLICY,
            "@auto-review incorrect",
            &[],
            "Open findings: none",
            poller_first,
        )
        .await;
    }
}

#[tokio::test]
async fn signed_forgejo_re_review_dispatches_exactly_one_job() {
    for policy in [POLICY, "automatic_review:\n  forgejo_trigger: ci\n"] {
        assert_forgejo_chat_comment_jobs(
            policy,
            "@auto-review re-review",
            &[],
            "Queued a forced review",
            false,
        )
        .await;
    }
}

#[tokio::test]
async fn signed_forgejo_classified_re_review_dispatches_exactly_one_job() {
    for policy in [POLICY, "automatic_review:\n  forgejo_trigger: ci\n"] {
        assert_forgejo_chat_comment_jobs(
            policy,
            "@auto-review take another look",
            &[r#"{"intent":"re_review"}"#],
            "Queued a forced review",
            false,
        )
        .await;
    }
}

#[tokio::test]
async fn signed_forgejo_classified_re_review_does_not_duplicate_poller_job() {
    assert_forgejo_chat_comment_jobs(
        POLICY,
        "@auto-review take another look",
        &[r#"{"intent":"re_review"}"#],
        "Queued a forced review",
        true,
    )
    .await;
}

#[tokio::test]
async fn signed_forgejo_question_keeps_automatic_followup() {
    for poller_first in [false, true] {
        assert_forgejo_chat_comment_jobs(
            POLICY,
            "@auto-review what changed?",
            &[r#"{"intent":"question"}"#, "The title changed."],
            "The title changed.",
            poller_first,
        )
        .await;
    }
}

#[tokio::test]
async fn signed_forgejo_draft_re_reviews_obey_trusted_admission() {
    for (body, script) in [
        ("@auto-review re-review", [].as_slice()),
        (
            "@auto-review take another look",
            [r#"{"intent":"re_review"}"#].as_slice(),
        ),
    ] {
        for poller_first in [false, true] {
            for allow in [true, false] {
                let policy = format!("{POLICY}  allow_drafts: {allow}\n");
                assert_forgejo_chat_comment_jobs_with_draft(
                    &policy,
                    body,
                    script,
                    "review",
                    poller_first.then_some(Poll::Conversation),
                    Some(allow),
                )
                .await;
            }
        }
    }
}

#[tokio::test]
async fn forgejo_poller_only_draft_re_review_obeys_trusted_admission() {
    for allow in [true, false] {
        let policy = format!("{POLICY}  allow_drafts: {allow}\n");
        assert_forgejo_chat_comment_jobs_with_draft(
            &policy,
            "@auto-review re-review",
            &[],
            "review",
            Some(Poll::Inline),
            Some(allow),
        )
        .await;
    }
}

#[tokio::test]
#[expect(
    clippy::indexing_slicing,
    reason = "A missing fixture entry fails this exact-shape check"
)]
#[expect(
    clippy::unwrap_used,
    reason = "The Forgejo webhook fixture must complete before checking review scheduling"
)]
async fn signed_forgejo_and_poller_share_an_in_flight_re_review_route() {
    let mut fixture = Fixture::new(POLICY, "deadbeef", Arc::default()).await;
    let pr_path = "/api/v1/repos/o/r/pulls/7";
    Mock::given(method("GET"))
        .and(path(pr_path))
        .respond_with(
            ResponseTemplate::new(200)
                .set_body_json(json!({
                    "number": PR, "title": "live title", "state": "open", "draft": true,
                    "head": {"ref": "topic", "sha": "deadbeef"},
                    "base": {"ref": "main", "sha": "cafef00d"}
                }))
                .set_delay(Duration::from_secs(1)),
        )
        .with_priority(1)
        .up_to_n_times(1)
        .expect(1)
        .mount(&fixture.server)
        .await;
    let comments = "/api/v1/repos/o/r/issues/7/comments";
    Mock::given(method("POST"))
        .and(path(comments))
        .respond_with(ResponseTemplate::new(201).set_body_json(json!({"id": PR})))
        .expect(1)
        .mount(&fixture.server)
        .await;
    let chat = crate::ChatDeps {
        forgejo: Arc::clone(&fixture.state.forgejo.as_ref().unwrap().host),
        llm: Arc::new(ar_llm::Router::new()),
        learnings: Arc::new(ar_index::InMemoryLearningsStore::new()),
    };
    let cursors = SharedCommentCursors::default();
    fixture.app = build_router(
        fixture
            .state
            .clone()
            .with_chat(chat.clone())
            .with_chat_comment_cursors(Arc::clone(&cursors)),
    );
    let mut payload = comment_payload();
    payload["comment"]["body"] = "@auto-review re-review".into();
    let comment = &payload["comment"];
    tokio::join!(
        poll_comment(&fixture, &chat, &cursors, comment, Poll::Conversation),
        async {
            eventually(|| async {
                fixture.requests().await.iter().any(|request| {
                    request.method.as_str() == "GET" && request.url.path() == pr_path
                })
            })
            .await;
            let response = fixture
                .post_payload("issue_comment", payload.clone(), "overlap")
                .await;
            assert_eq!(response.status(), StatusCode::ACCEPTED);
        }
    );
    fixture.idle().await;
    let jobs = fixture.recorder.jobs();
    assert_eq!(jobs.len(), 1);
    assert!(jobs.first().unwrap().base_sha.is_some());
}

#[expect(
    clippy::indexing_slicing,
    reason = "A missing fixture entry fails this exact-shape check"
)]
async fn assert_duplicate_vote(fixture: &Fixture, comments: &str, mut payload: Value) {
    // A new comment passes delivery deduplication but repeats the same vote.
    let next_comment: u64 = 2048;
    payload["comment"]["id"] = next_comment.into();
    let response = fixture
        .post_payload("issue_comment", payload, "same-vote")
        .await;
    assert_eq!(response.status(), StatusCode::ACCEPTED);
    eventually(|| fixture.has_reply(comments, "No new feedback recorded")).await;
    fixture.idle().await;
}

async fn assert_forgejo_chat_comment_jobs(
    policy: &str,
    body: &str,
    script: &[&str],
    reply: &str,
    poller_first: bool,
) {
    assert_forgejo_chat_comment_jobs_with_draft(
        policy,
        body,
        script,
        reply,
        poller_first.then_some(Poll::Conversation),
        None,
    )
    .await;
}

#[expect(
    clippy::indexing_slicing,
    reason = "A missing fixture entry fails this exact-shape check"
)]
#[expect(
    clippy::unwrap_used,
    reason = "The Forgejo webhook fixture must complete before checking review scheduling"
)]
async fn assert_forgejo_chat_comment_jobs_with_draft(
    policy: &str,
    body: &str,
    script: &[&str],
    reply: &str,
    poller_only: Option<Poll>,
    draft_allowed: Option<bool>,
) {
    let draft = Arc::new(AtomicBool::new(draft_allowed.is_some()));
    let mut fixture = Fixture::new(policy, "deadbeef", draft).await;
    fixture.state.findings = Some(Arc::new(
        ar_index::InMemoryFindingStore::new().await.unwrap(),
    ));
    let recorded = reply == "Recorded: incorrect";
    let inline_only = matches!(poller_only, Some(Poll::Inline | Poll::OtherReview));
    let repeat = recorded && !inline_only;
    if recorded || inline_only || reply.starts_with("Open findings: `ar:") {
        posted_finding(fixture.state.findings.as_deref().unwrap()).await;
    }
    if draft_allowed.is_some() {
        Mock::given(method("GET"))
            .and(path("/api/v1/repos/o/r/raw/.auto_review.yaml"))
            .and(query_param("ref", "topic"))
            .respond_with(
                ResponseTemplate::new(200)
                    .set_body_string(format!("{POLICY}  allow_drafts: true\n")),
            )
            .expect(0)
            .mount(&fixture.server)
            .await;
    }
    let comments = "/api/v1/repos/o/r/issues/7/comments";
    let reply_id: u64 = 99;
    Mock::given(method("POST"))
        .and(path(comments))
        .respond_with(ResponseTemplate::new(201).set_body_json(json!({"id": reply_id})))
        .expect(if repeat { 2 } else { 1 })
        .mount(&fixture.server)
        .await;
    let provider = Arc::new(ScriptedProvider::new(script.to_vec()));
    let chat = crate::ChatDeps {
        forgejo: Arc::clone(&fixture.state.forgejo.as_ref().unwrap().host),
        llm: Arc::new(ar_llm::Router::new().with(
            ar_llm::ModelTier::Cheap,
            Arc::<ScriptedProvider>::clone(&provider),
        )),
        learnings: Arc::new(ar_index::InMemoryLearningsStore::new()),
    };
    let mut payload = comment_payload();
    payload["comment"]["body"] = body.replace("{forge}", &fixture.server.uri()).into();
    let cursors = SharedCommentCursors::default();
    if let Some(inline) = poller_only {
        poll_before_delayed_webhook(&fixture, &chat, &cursors, &payload, inline).await;
    }
    fixture.app = build_router(
        fixture
            .state
            .clone()
            .with_chat(chat)
            .with_chat_comment_cursors(cursors),
    );
    for (delivery, status) in [("first", StatusCode::ACCEPTED), ("replay", StatusCode::OK)]
        .into_iter()
        .filter(|_| !inline_only)
    {
        let response = fixture
            .post_payload("issue_comment", payload.clone(), delivery)
            .await;
        assert_eq!(response.status(), status);
    }
    eventually(|| async {
        fixture
            .requests()
            .await
            .iter()
            .any(|request| request.method.as_str() == "POST" && request.url.path() == comments)
    })
    .await;
    fixture.idle().await;
    let expected_jobs =
        usize::from(draft_allowed != Some(false) && (!inline_only || draft_allowed.is_some()));
    let jobs = fixture.recorder.jobs();
    assert_eq!(
        jobs.len(),
        expected_jobs,
        "{body}, draft admission: {draft_allowed:?}"
    );
    assert!(jobs
        .iter()
        .all(|job| job.force && job.head_sha == "deadbeef"));
    assert_eq!(provider.call_count(), script.len());
    assert!(
        fixture.has_reply(comments, reply).await,
        "expected reply containing {reply:?}"
    );
    if repeat {
        assert_duplicate_vote(&fixture, comments, payload).await;
    }
    let count = usize::from(recorded);
    assert!(fixture.state.metrics.render().contains(&format!(
        "auto_review_finding_feedback_total{{verb=\"incorrect\"}} {count}\n"
    )));
}

#[expect(
    clippy::unwrap_used,
    reason = "The signed comment fixture must include its numeric ID"
)]
async fn poll_before_delayed_webhook(
    fixture: &Fixture,
    chat: &crate::ChatDeps,
    cursors: &SharedCommentCursors,
    payload: &Value,
    inline: Poll,
) {
    let comment = &payload["comment"];
    poll_comment(fixture, chat, cursors, comment, inline).await;
    let key = PrKey {
        owner: "o".into(),
        repo: "r".into(),
        pr_number: PR,
    };
    let id = comment["id"].as_u64().unwrap();
    // Delay the signed webhook past the old 1,024-route retention limit.
    for newer_id in id.saturating_add(1)..=id.saturating_add(1024) {
        assert!(claim_chat_comment(cursors, key.clone(), newer_id).await);
    }
}

#[expect(
    clippy::indexing_slicing,
    reason = "Inline comment fixture adds fields to a JSON object"
)]
#[expect(
    clippy::unwrap_used,
    reason = "The Forgejo webhook fixture must complete before checking review scheduling"
)]
async fn poll_comment(
    fixture: &Fixture,
    chat: &crate::ChatDeps,
    cursors: &SharedCommentCursors,
    comment: &Value,
    inline: Poll,
) {
    use ar_orchestrator::review_history::{InMemoryReviewHistory, ReviewHistory as _};
    let history = Arc::new(InMemoryReviewHistory::new());
    let key = PrKey {
        owner: "o".into(),
        repo: "r".into(),
        pr_number: PR,
    };
    history.record(&key, "deadbeef").await.unwrap();
    cursors.lock().await.insert(key, CommentCursor::at(0));
    let (conversation, reviews, thread) = if matches!(inline, Poll::Inline | Poll::OtherReview) {
        let mut reply = comment.clone();
        reply["path"] = "a.rs".into();
        reply["position"] = ONE.into();
        reply["created_at"] = "2026-11-20T00:00:01Z".into();
        let root = json!({"id":ROOT, "body":"finding", "user":{"login":"auto-review"}, "path":"a.rs","position":ONE, "created_at":"2026-11-20T00:00:00Z"});
        if matches!(inline, Poll::OtherReview) {
            Mock::given(method("GET"))
                .and(path("/api/v1/repos/o/r/pulls/7/reviews/57/comments"))
                .respond_with(ResponseTemplate::new(200).set_body_json(json!([reply])))
                .mount(&fixture.server)
                .await;
            (
                json!([]),
                json!([{"id": RUN,"state":"COMMENT","comments_count":ONE},{"id":NEXT_REVIEW,"state":"COMMENT","comments_count":ONE}]),
                json!([root]),
            )
        } else {
            (
                json!([]),
                json!([{"id": RUN,"state":"COMMENT","comments_count":TWO}]),
                json!([root, reply]),
            )
        }
    } else {
        (json!([comment]), json!([]), json!([]))
    };
    for (endpoint, response) in [
        ("/api/v1/repos/o/r/issues/7/comments", conversation),
        ("/api/v1/repos/o/r/pulls/7/reviews", reviews),
        ("/api/v1/repos/o/r/pulls/7/reviews/56/comments", thread),
    ] {
        Mock::given(method("GET"))
            .and(path(endpoint))
            .respond_with(ResponseTemplate::new(200).set_body_json(response))
            .mount(&fixture.server)
            .await;
    }
    ChatPoller::new(
        Arc::clone(&chat.forgejo),
        Arc::clone(&chat.llm),
        Arc::clone(&chat.learnings),
        history,
        Arc::<RecordingDispatcher>::clone(&fixture.recorder),
        "auto-review",
        "auto-review",
    )
    .with_cursors(Arc::clone(cursors))
    .with_automatic_admission(fixture.state.clone())
    .poll_once()
    .await
    .unwrap();
}

#[tokio::test]
#[expect(
    clippy::indexing_slicing,
    reason = "A missing fixture entry fails this exact-shape check"
)]
#[expect(
    clippy::unwrap_used,
    reason = "The Forgejo webhook fixture must complete before checking review scheduling"
)]
async fn forgejo_human_review_submissions_trigger_same_head_reconciliation_once() {
    let fixture = Fixture::new(POLICY, "deadbeef", Arc::default()).await;
    let reviews_path = "/api/v1/repos/o/r/pulls/7/reviews";
    Mock::given(method("GET"))
        .and(path("/api/v1/settings/api"))
        .respond_with(ResponseTemplate::new(200).set_body_json(json!({"max_response_items": ONE})))
        .mount(&fixture.server)
        .await;
    // A server can clamp the requested page size and hide drafts after paging.
    // Page 1 is empty but still contributes to the raw total count.
    let reviews = Arc::new(Mutex::new(vec![None]));
    let snapshot = Arc::clone(&reviews);
    Mock::given(method("GET"))
        .and(path(reviews_path))
        .respond_with(move |request: &MockRequest| {
            let page: usize = request
                .url
                .query_pairs()
                .find(|entry| entry.0 == "page")
                .unwrap()
                .1
                .parse()
                .unwrap();
            let rows = snapshot.lock().unwrap();
            let visible: Vec<_> = rows
                .get(page - 1)
                .and_then(Option::as_ref)
                .into_iter()
                .collect();
            ResponseTemplate::new(200)
                .insert_header("x-total-count", rows.len().to_string())
                .set_body_json(visible)
        })
        .mount(&fixture.server)
        .await;
    let mut baseline: Value = serde_json::from_slice(&pr_payload("reviewed", false)).unwrap();
    baseline["review"] = json!({"type": "comment", "content": "review summary"});
    assert_eq!(
        fixture
            .post_payload("pull_request_review_comment", baseline, "baseline")
            .await
            .status(),
        StatusCode::OK
    );
    for (index, (event, review_type, review_state)) in [
        ("pull_request_review_comment", "comment", "COMMENT"),
        ("pull_request_review_approved", "approved", "APPROVED"),
        (
            "pull_request_review_rejected",
            "rejected",
            "REQUEST_CHANGES",
        ),
    ]
    .into_iter()
    .enumerate()
    {
        let mut payload: Value = serde_json::from_slice(&pr_payload("reviewed", false)).unwrap();
        payload["review"] = json!({"type": review_type, "content": "review summary"});
        let delivery = format!("00000000-0000-4000-8000-0000000000{index}0");
        let replay = format!("00000000-0000-4000-8000-0000000000{index}1");
        let next = format!("00000000-0000-4000-8000-0000000000{index}2");
        let previous = index * 2;
        let reviewer_id: u64 = 1;
        let row = |id| json!({"id": id, "state": review_state, "user": {"id": reviewer_id, "login": "u"}});
        reviews.lock().unwrap().push(Some(row(previous + 1)));
        for (uuid, status, count) in [
            (&delivery, StatusCode::ACCEPTED, previous + 1),
            (&delivery, StatusCode::OK, previous + 1),
            (&replay, StatusCode::OK, previous + 1),
            (&next, StatusCode::ACCEPTED, previous + 2),
        ] {
            if uuid == &next {
                // This distinct submission is invisible in the signed payload.
                reviews.lock().unwrap().push(Some(row(previous + 2)));
            }
            assert_eq!(
                fixture
                    .post_payload(event, payload.clone(), uuid)
                    .await
                    .status(),
                status,
                "unexpected delivery status for {event}"
            );
            fixture.idle().await;
            assert_eq!(fixture.recorder.jobs().len(), count);
        }
        let jobs = fixture.recorder.jobs();
        assert!(jobs[previous..]
            .iter()
            .all(|job| job.force && job.head_sha == "deadbeef"));
        payload["sender"]["is_bot"] = true.into();
        assert_eq!(
            fixture
                .post_payload(event, payload, &format!("bot-{event}"))
                .await
                .status(),
            StatusCode::ACCEPTED
        );
        fixture.idle().await;
        assert_eq!(fixture.recorder.jobs().len(), previous + 2);
    }
}

#[tokio::test]
#[expect(
    clippy::indexing_slicing,
    reason = "A missing fixture entry fails this exact-shape check"
)]
#[expect(
    clippy::unwrap_used,
    reason = "The Forgejo webhook fixture must complete before checking review scheduling"
)]
async fn forgejo_submission_reconciles_new_inventory_without_replaying_history() {
    let fixture = Fixture::new(POLICY, "deadbeef", Arc::default()).await;
    let total = Arc::new(AtomicUsize::new(12));
    let snapshot = Arc::clone(&total);
    Mock::given(method("GET"))
        .and(path("/api/v1/repos/o/r/pulls/7/reviews"))
        .respond_with(move |request: &MockRequest| {
            let count = snapshot.load(Ordering::SeqCst);
            let page = request
                .url
                .query_pairs()
                .find(|pair| pair.0 == "page")
                .unwrap()
                .1;
            assert_eq!(page, "1");
            let rows: Vec<_> = (1..=count)
                .map(|id| json!({"id": id, "state": "COMMENT", "user": {"id": ONE, "login": "u"}}))
                .collect();
            ResponseTemplate::new(200)
                .insert_header("x-total-count", count.to_string())
                .set_body_json(rows)
        })
        .mount(&fixture.server)
        .await;
    let mut payload: Value = serde_json::from_slice(&pr_payload("reviewed", false)).unwrap();
    payload["review"] = json!({"type": "comment", "content": "review summary"});
    let post =
        |delivery| fixture.post_payload("pull_request_review_comment", payload.clone(), delivery);
    assert_eq!(post("historical-replay").await.status(), StatusCode::OK);
    fixture.idle().await;
    assert!(
        fixture.recorder.jobs().is_empty(),
        "the initial inventory is a baseline, not work"
    );
    total.store(14, Ordering::SeqCst);
    let mut other_actor = payload.clone();
    other_actor["sender"]["login"] = "other-reviewer".into();
    assert_eq!(
        fixture
            .post_payload("pull_request_review_comment", other_actor, "other-sender")
            .await
            .status(),
        StatusCode::OK,
        "rows from a different actor must not advance progress"
    );
    assert_eq!(post("new-one").await.status(), StatusCode::ACCEPTED);
    fixture.idle().await;
    assert_eq!(post("new-two").await.status(), StatusCode::OK);
    assert_eq!(post("native-replay").await.status(), StatusCode::OK);
    fixture.idle().await;
    assert_eq!(
        fixture.recorder.jobs().len(),
        1,
        "two visible submissions coalesce and reviewing an inventory larger than the delivery LRU must not cause replay"
    );
    Mock::given(method("GET"))
        .and(path("/api/v1/repos/o/r/pulls/7"))
        .respond_with(closed_pr())
        .with_priority(1)
        .up_to_n_times(1)
        .expect(1)
        .mount(&fixture.server)
        .await;
    total.store(15, Ordering::SeqCst);
    assert_eq!(post("closed").await.status(), StatusCode::ACCEPTED);
    fixture.idle().await;
    assert_eq!(recover_submissions(&fixture.state, 0).await, 0);
    fixture.idle().await;
    assert_eq!(
        fixture.recorder.jobs().len(),
        1,
        "closed submission must retire"
    );
}

#[tokio::test]
#[expect(
    clippy::indexing_slicing,
    reason = "A missing fixture entry fails this exact-shape check"
)]
#[expect(
    clippy::unwrap_used,
    reason = "The Forgejo webhook fixture must complete before checking review scheduling"
)]
async fn forgejo_submission_rejects_an_ambiguous_empty_page() {
    let fixture = Fixture::new(POLICY, "deadbeef", Arc::default()).await;
    Mock::given(method("GET"))
        .and(path("/api/v1/repos/o/r/pulls/7/reviews"))
        .respond_with(ResponseTemplate::new(200).set_body_json(json!([])))
        .mount(&fixture.server)
        .await;
    let mut payload: Value = serde_json::from_slice(&pr_payload("reviewed", false)).unwrap();
    payload["review"] = json!({"type": "comment", "content": "review summary"});
    assert_eq!(
        fixture
            .post_payload("pull_request_review_comment", payload, "no-pagination")
            .await
            .status(),
        StatusCode::SERVICE_UNAVAILABLE
    );
}

#[tokio::test]
#[expect(
    clippy::indexing_slicing,
    reason = "A missing fixture entry fails this exact-shape check"
)]
#[expect(
    clippy::unwrap_used,
    reason = "The Forgejo webhook fixture must complete before checking review scheduling"
)]
async fn forgejo_submission_recovers_pending_wakeup_and_checkpoint_after_restart() {
    let dir = tempfile::tempdir().unwrap();
    let db = dir.path().join("dedup.sqlite");
    let mut fixture =
        Fixture::with_initial_lookup_failure(POLICY, "deadbeef", Arc::default(), true).await;
    fixture.use_submission_db(&db).await;
    // A Link response can have an empty first page. Do not follow its URL;
    // fetch only the next page on the configured Forgejo origin.
    let newest = Arc::new(AtomicU64::new(4));
    let inventory = |latest: Arc<AtomicU64>| {
        Mock::given(method("GET")).and(path("/api/v1/repos/o/r/pulls/7/reviews"))
            .respond_with(move |request: &MockRequest| {
                let page = request.url.query_pairs().find(|pair| pair.0 == "page").unwrap().1;
                if page == "1" {
                    ResponseTemplate::new(200).insert_header("link", "<https://unrelated.invalid/api/v1/repos/o/r/pulls/7/reviews?page=2>; rel=\"next\", <https://unrelated.invalid/api/v1/repos/o/r/pulls/7/reviews?page=2>; rel=\"last\"").set_body_json(json!([]))
                } else {
                    assert_eq!(page, "2");
                    let rows: Vec<_> = (4..=latest.load(Ordering::SeqCst))
                        .map(|id| json!({"id": id, "state": "COMMENT", "user": {"login": "u"}})).collect();
                    ResponseTemplate::new(200).set_body_json(rows)
                }
            })
    };
    inventory(Arc::clone(&newest)).mount(&fixture.server).await;
    let mut payload: Value = serde_json::from_slice(&pr_payload("reviewed", false)).unwrap();
    payload["review"] = json!({"type": "comment", "content": "review summary"});
    assert_eq!(
        fixture
            .post_payload("pull_request_review_comment", payload.clone(), "baseline")
            .await
            .status(),
        StatusCode::OK
    );
    newest.store(5, Ordering::SeqCst);
    assert_eq!(
        fixture
            .post_payload("pull_request_review_comment", payload.clone(), "submit")
            .await
            .status(),
        StatusCode::ACCEPTED
    );
    fixture.idle().await;
    assert!(fixture.recorder.jobs().is_empty());
    drop(fixture);

    let mut restarted = Fixture::new(POLICY, "deadbeef", Arc::default()).await;
    restarted.use_submission_db(&db).await;
    inventory(newest).mount(&restarted.server).await;
    assert_eq!(recover_submissions(&restarted.state, 0).await, 0);
    restarted.idle().await;
    assert_eq!(restarted.recorder.jobs().len(), 1);
    assert_eq!(
        restarted
            .post_payload("pull_request_review_comment", payload, "native-replay")
            .await
            .status(),
        StatusCode::OK
    );
    restarted.idle().await;
    assert_eq!(restarted.recorder.jobs().len(), 1);
}

#[test]
#[expect(
    clippy::indexing_slicing,
    reason = "A missing fixture entry fails this exact-shape check"
)]
#[expect(
    clippy::unwrap_used,
    reason = "The Forgejo webhook fixture must complete before checking review scheduling"
)]
fn forgejo_submission_recovers_review_interrupted_after_admission() {
    let dir = tempfile::tempdir().unwrap();
    let db = dir.path().join("dedup.sqlite");
    let runtime = || Builder::new_current_thread().enable_all().build().unwrap();
    let total = Arc::new(AtomicU64::new(ONE));
    let inventory = || {
        let observed_total = Arc::clone(&total);
        Mock::given(method("GET"))
            .and(path("/api/v1/repos/o/r/pulls/7/reviews"))
            .respond_with(move |_: &MockRequest| {
                let count = observed_total.load(Ordering::SeqCst);
                let rows: Vec<_> = (1..=count)
                    .map(|id| json!({"id": id, "state": "COMMENT", "user": {"login": "u"}}))
                    .collect();
                ResponseTemplate::new(200)
                    .insert_header("x-total-count", count.to_string())
                    .set_body_json(rows)
            })
    };
    let mut payload: Value = serde_json::from_slice(&pr_payload("reviewed", false)).unwrap();
    payload["review"] = json!({"type": "comment", "content": "review summary"});
    let first = runtime();
    let _interrupted = first.block_on(async {
        let mut fixture = Fixture::new(POLICY, "deadbeef", Arc::default()).await;
        let host = Arc::clone(&fixture.state.forgejo.as_ref().unwrap().host);
        fixture.state.dispatcher = Arc::new(ar_orchestrator::SpawningDispatcher::new(
            host,
            Arc::new(ar_llm::Router::new()),
            fixture.server.uri(),
            "forgejo-token",
        ));
        fixture.use_submission_db(&db).await;
        inventory().mount(&fixture.server).await;
        let running = Arc::new(Notify::new());
        let started = Arc::clone(&running);
        let stalled = Mock::given(method("POST"))
            .and(path(STATUSES))
            .respond_with(move |request: &MockRequest| {
                let body: Value = serde_json::from_slice(&request.body).unwrap();
                assert_eq!(body["state"], "pending");
                started.notify_one();
                ResponseTemplate::new(201).set_delay(Duration::from_secs(60))
            })
            .mount_as_scoped(&fixture.server)
            .await;
        assert_eq!(
            fixture
                .post_payload("pull_request_review_comment", payload.clone(), "baseline")
                .await
                .status(),
            StatusCode::OK
        );
        total.fetch_add(ONE, Ordering::SeqCst);
        assert_eq!(
            fixture
                .post_payload("pull_request_review_comment", payload.clone(), "submit")
                .await
                .status(),
            StatusCode::ACCEPTED
        );
        assert!(
            timeout(Duration::from_secs(10), running.notified())
                .await
                .is_ok(),
            "admitted review must start its pending status request"
        );
        // The watch must release its slot while the unfinished submission
        // remains in flight. Waiting for all submissions here would deadlock.
        let deps = fixture.state.forgejo.as_ref().unwrap();
        eventually(|| deps.review_candidates.watches_finished()).await;
        assert!(!deps.review_candidates.is_empty().await);
        (fixture, stalled)
    });
    drop(first);

    runtime().block_on(async {
        let mut restarted = Fixture::new(POLICY, "deadbeef", Arc::default()).await;
        restarted.use_submission_db(&db).await;
        inventory().mount(&restarted.server).await;
        assert_eq!(recover_submissions(&restarted.state, 0).await, 0);
        restarted.idle().await;
        assert_eq!(
            restarted.recorder.jobs().len(),
            1,
            "startup must recover the admitted but unfinished review"
        );
        assert!(restarted.recorder.jobs()[0].force);
        assert_eq!(recover_submissions(&restarted.state, 0).await, 0);
        assert_eq!(
            restarted
                .post_payload("pull_request_review_comment", payload, "native-replay")
                .await
                .status(),
            StatusCode::OK
        );
        restarted.idle().await;
        assert_eq!(restarted.recorder.jobs().len(), 1);
    });
}

#[tokio::test]
#[expect(
    clippy::indexing_slicing,
    reason = "A missing fixture entry fails this exact-shape check"
)]
#[expect(
    clippy::unwrap_used,
    reason = "The Forgejo webhook fixture must complete before checking review scheduling"
)]
async fn forgejo_submission_recovery_leaves_expired_watch_status_in_place() {
    let dir = tempfile::tempdir().unwrap();
    let mut fixture = Fixture::new(GATED, "deadbeef", Arc::default()).await;
    fixture
        .use_submission_db(&dir.path().join("dedup.sqlite"))
        .await;
    fixture.waiting_status().await;
    fixture.jobs_api(Arc::default()).await;
    let total = Arc::new(AtomicU64::new(ONE));
    let observed_total = Arc::clone(&total);
    Mock::given(method("GET"))
        .and(path("/api/v1/repos/o/r/pulls/7/reviews"))
        .respond_with(move |_: &MockRequest| {
            let count = observed_total.load(Ordering::SeqCst);
            let rows: Vec<_> = (1..=count)
                .map(|id| json!({"id": id, "state": "COMMENT", "user": {"login": "u"}}))
                .collect();
            ResponseTemplate::new(200)
                .insert_header("x-total-count", count.to_string())
                .set_body_json(rows)
        })
        .mount(&fixture.server)
        .await;
    let mut payload: Value = serde_json::from_slice(&pr_payload("reviewed", false)).unwrap();
    payload["review"] = json!({"type": "comment", "content": "review summary"});
    let post =
        |delivery| fixture.post_payload("pull_request_review_comment", payload.clone(), delivery);
    assert_eq!(post("baseline").await.status(), StatusCode::OK);
    total.fetch_add(ONE, Ordering::SeqCst);
    assert_eq!(post("submit").await.status(), StatusCode::ACCEPTED);
    eventually(|| async {
        fixture
            .requests()
            .await
            .iter()
            .any(|request| request.url.path() == JOBS)
    })
    .await;

    pause();
    advance(Duration::from_hours(2)).await;
    resume();
    fixture.idle().await;
    let statuses = fixture.status_writes().await;
    assert_eq!(statuses.len(), 2);
    assert_eq!(statuses[0]["state"], "pending");
    assert_eq!(statuses[1]["state"], "error");
    let description = statuses[1]["description"].as_str().unwrap();
    assert!(description.contains("timed out") && description.contains("re-review"));

    assert_eq!(recover_submissions(&fixture.state, 0).await, 0);
    let deps = fixture.state.forgejo.as_ref().unwrap();
    eventually(|| async {
        deps.review_candidates.is_empty().await
            || fixture.status_writes().await.len() > statuses.len()
    })
    .await;
    assert_eq!(
        fixture.status_writes().await,
        statuses,
        "recovery must not replace the timeout status"
    );
    assert!(fixture.recorder.jobs().is_empty());
}

#[tokio::test]
#[expect(
    clippy::indexing_slicing,
    reason = "A missing fixture entry fails this exact-shape check"
)]
#[expect(
    clippy::unwrap_used,
    reason = "The Forgejo webhook fixture must complete before checking review scheduling"
)]
async fn forgejo_submission_uses_raw_page_width_for_sparse_legacy_inventory() {
    let fixture = Fixture::new(POLICY, "deadbeef", Arc::default()).await;
    Mock::given(method("GET"))
        .and(path("/api/v1/settings/api"))
        .respond_with(
            ResponseTemplate::new(200).set_body_json(json!({"max_response_items": PAGE_LIMIT})),
        )
        .mount(&fixture.server)
        .await;
    Mock::given(method("GET"))
        .and(path("/api/v1/repos/o/r/pulls/7/reviews"))
        .respond_with(|request: &MockRequest| {
            let page = request
                .url
                .query_pairs()
                .find(|pair| pair.0 == "page")
                .unwrap()
                .1;
            let rows = if page == "3" {
                json!([{"id": LATE_REVIEW, "state": "COMMENT", "user": {"login": "u"}}])
            } else {
                assert!(
                    matches!(page.as_ref(), "1" | "2"),
                    "unexpected inventory page: {page}"
                );
                json!([])
            };
            ResponseTemplate::new(200)
                .insert_header("x-total-count", "101")
                .set_body_json(rows)
        })
        .expect(3)
        .mount(&fixture.server)
        .await;
    let mut payload: Value = serde_json::from_slice(&pr_payload("reviewed", false)).unwrap();
    payload["review"] = json!({"type": "comment", "content": "review summary"});
    assert_eq!(
        fixture
            .post_payload("pull_request_review_comment", payload, "sparse")
            .await
            .status(),
        StatusCode::OK
    );
    assert!(fixture.recorder.jobs().is_empty());
}

#[tokio::test]
#[expect(
    clippy::unwrap_used,
    reason = "The Forgejo webhook fixture must complete before checking review scheduling"
)]
async fn forgejo_pr_edit_can_be_redelivered_after_candidate_saturation() {
    let fixture = Fixture::new(POLICY, "deadbeef", Arc::default()).await;
    let candidates = &fixture.state.forgejo.as_ref().unwrap().review_candidates;
    let post = || fixture.post_event("edited", false, "retry-full");
    candidates.set_candidate_queue_full(true).await;
    assert_eq!(post().await.status(), StatusCode::SERVICE_UNAVAILABLE);
    assert!(fixture.recorder.metadata.lock().unwrap().is_empty());
    candidates.set_candidate_queue_full(false).await;
    assert_eq!(post().await.status(), StatusCode::ACCEPTED);
    fixture.idle().await;
    assert_eq!(post().await.status(), StatusCode::OK);
    fixture.idle().await;
    assert_eq!(fixture.recorder.metadata.lock().unwrap().len(), 1);
    let jobs = fixture.recorder.jobs();
    assert_eq!(jobs.len(), 1);
    assert!(jobs.first().unwrap().force);
}

#[tokio::test]
#[expect(
    clippy::unwrap_used,
    reason = "The Forgejo webhook fixture must complete before checking review scheduling"
)]
async fn forgejo_comment_can_be_redelivered_after_lookup_saturation() {
    let fixture = Fixture::new(POLICY, "deadbeef", Arc::default()).await;
    let full = fixture
        .state
        .forgejo
        .as_ref()
        .unwrap()
        .review_candidates
        .fill_lookup_pool()
        .unwrap();
    let post = || fixture.post_payload("issue_comment", mention_payload(57), "retry-full");
    assert_eq!(post().await.status(), StatusCode::SERVICE_UNAVAILABLE);
    drop(full);
    assert_eq!(post().await.status(), StatusCode::ACCEPTED);
    fixture.idle().await;
    assert_eq!(fixture.recorder.jobs().len(), 1);
}

#[tokio::test]
#[expect(
    clippy::unwrap_used,
    reason = "The Forgejo webhook fixture must complete before checking review scheduling"
)]
async fn forgejo_comment_survives_transient_head_lookup() {
    let fixture =
        Fixture::with_initial_lookup_failure(POLICY, "deadbeef", Arc::default(), true).await;
    for status in [StatusCode::ACCEPTED, StatusCode::OK] {
        assert_eq!(
            fixture
                .post_payload("issue_comment", comment_payload(), "retry-head")
                .await
                .status(),
            status
        );
    }
    fixture.idle().await;
    let jobs = fixture.recorder.jobs();
    assert_eq!(jobs.len(), 1, "accepted comment must survive a 503 lookup");
    assert!(jobs.first().unwrap().force);
}

#[tokio::test]
async fn forgejo_comment_replay_with_fresh_delivery_id_is_a_duplicate() {
    let fixture = Fixture::new(POLICY, "deadbeef", Arc::default()).await;
    let first = fixture
        .post_payload("pull_request_comment", comment_payload(), "native-first")
        .await;
    assert_eq!(first.status(), StatusCode::ACCEPTED);
    fixture.idle().await;
    assert_eq!(fixture.recorder.jobs().len(), 1);

    let replay = fixture
        .post_payload("pull_request_comment", comment_payload(), "native-replay")
        .await;
    fixture.idle().await;
    assert_eq!(
        fixture.recorder.jobs().len(),
        1,
        "native replay must not force another review"
    );
    assert_eq!(replay.status(), StatusCode::OK);
}

#[tokio::test]
async fn invalid_named_gate_does_not_reenable_legacy_callback() {
    let fixture = Fixture::new(
        "automatic_review:\n  forgejo_trigger: webhook\n  required_checks:\n    Test: typo\n",
        "deadbeef",
        Arc::new(AtomicBool::new(false)),
    )
    .await;
    let response = fixture
        .app
        .clone()
        .oneshot(legacy_ci_request(PR))
        .await
        .unwrap();
    assert_eq!(response.status(), StatusCode::ACCEPTED);
    fixture.event("opened", false, "bad-policy").await;
    fixture.idle().await;
    assert!(
        fixture.recorder.jobs().is_empty(),
        "invalid gates must not restore legacy dispatch"
    );
}

#[tokio::test]
#[expect(
    clippy::indexing_slicing,
    reason = "A missing fixture entry fails this exact-shape check"
)]
async fn signed_reopen_and_sync_each_start_review_on_their_own() {
    for action in ["reopened", "synchronized"] {
        let fixture = Fixture::new(POLICY, "deadbeef", Arc::default()).await;
        fixture.event(action, false, action).await;
        fixture.idle().await;
        let jobs = fixture.recorder.jobs();
        assert_eq!(jobs.len(), 1, "{action} should start its own review");
        assert_eq!(jobs[0].pr_title, "live title");
        assert!(!jobs[0].force, "{action} should keep same-head suppression");
    }
}

#[tokio::test]
#[expect(
    clippy::unwrap_used,
    reason = "The Forgejo webhook fixture must complete before checking review scheduling"
)]
async fn duplicate_signed_delivery_does_not_start_a_second_review() {
    let fixture = Fixture::new(POLICY, "deadbeef", Arc::default()).await;
    fixture.event("opened", false, "same-delivery").await;
    fixture.idle().await;
    assert_eq!(fixture.recorder.jobs().len(), 1);

    // Replay after the first watch exits so watch coalescing cannot hide missing dedup.
    let response = fixture.post_event("opened", false, "same-delivery").await;
    assert_eq!(response.status(), StatusCode::OK);
    let body = response.into_body().collect().await.unwrap().to_bytes();
    assert_eq!(body, "duplicate");
    fixture.idle().await;
    assert_eq!(fixture.recorder.jobs().len(), 1);
}

#[tokio::test]
async fn draft_title_edit_rechecks_live_state_and_admits_same_head() {
    let draft = Arc::new(AtomicBool::new(true));
    let fixture = Fixture::new(POLICY, "deadbeef", Arc::clone(&draft)).await;
    fixture.event("opened", true, "draft").await;
    fixture.idle().await;
    assert!(fixture.recorder.jobs().is_empty());
    draft.store(false, Ordering::SeqCst);
    fixture.event("edited", false, "ready").await;
    fixture.idle().await;
    assert_eq!(fixture.recorder.jobs().len(), 1);
}

#[tokio::test]
async fn allows_live_drafts_only_with_opt_in_and_rejects_stale_heads() {
    let policy = format!("{POLICY}  allow_drafts: true\n");
    for (live_sha, expected) in [("deadbeef", 1), ("aaaa", 0)] {
        let fixture = Fixture::new(&policy, live_sha, Arc::new(AtomicBool::new(true))).await;
        fixture.event("synchronized", true, "sync").await;
        fixture.idle().await;
        assert_eq!(fixture.recorder.jobs().len(), expected);
    }
}

#[tokio::test]
#[expect(
    clippy::indexing_slicing,
    reason = "A missing fixture entry fails this exact-shape check"
)]
#[expect(
    clippy::unwrap_used,
    reason = "The Forgejo webhook fixture must complete before checking review scheduling"
)]
async fn gates_require_exact_names_and_publish_pending_before_ci() {
    let fixture = Fixture::new(GATED, "deadbeef", Arc::default()).await;
    let finish = Arc::new(AtomicBool::new(false));
    fixture.waiting_status().await;
    fixture.jobs_api(Arc::clone(&finish)).await;
    fixture.event("opened", false, "initial-open").await;
    assert_eq!(
        fixture
            .post_payload("pull_request_comment", comment_payload(), "gated-reply")
            .await
            .status(),
        StatusCode::ACCEPTED
    );
    eventually(|| async {
        fixture
            .requests()
            .await
            .iter()
            .any(|request| request.url.path() == JOBS)
    })
    .await;
    fixture.event("reopened", false, "reopen").await;
    // A ready result can trigger a second read during worker admission.
    // A third read proves the watcher kept polling the wrong-case result.
    eventually(|| async {
        fixture
            .requests()
            .await
            .iter()
            .filter(|request| request.url.path() == JOBS)
            .count()
            >= 3
    })
    .await;
    assert!(
        fixture.recorder.jobs().is_empty(),
        "lowercase Test must not satisfy the gate"
    );
    finish.store(true, Ordering::SeqCst);
    fixture.idle().await;
    let jobs = fixture.recorder.jobs();
    assert_eq!(jobs.len(), 1);
    assert!(jobs[0].force);
    let requests = fixture.requests().await;
    let pending = requests
        .iter()
        .position(|request| request.method.as_str() == "POST" && request.url.path() == STATUSES)
        .unwrap();
    let ci = requests
        .iter()
        .position(|request| request.url.path() == RUNS)
        .unwrap();
    assert!(pending < ci);
}

#[tokio::test]
#[expect(
    clippy::indexing_slicing,
    reason = "A missing fixture entry fails this exact-shape check"
)]
#[expect(
    clippy::unwrap_used,
    reason = "The Forgejo webhook fixture must complete before checking review scheduling"
)]
async fn unsupported_actions_gates_time_out_without_dispatch() {
    let fixture = Fixture::new(GATED, "deadbeef", Arc::default()).await;
    fixture.waiting_status().await;
    Mock::given(method("GET"))
        .and(path("/api/v1/version"))
        .respond_with(ResponseTemplate::new(200).set_body_json(json!({"version":"15.0.0"})))
        .mount(&fixture.server)
        .await;
    fixture.event("opened", false, "open").await;
    eventually(|| async {
        fixture
            .requests()
            .await
            .iter()
            .any(|request| request.url.path() == "/api/v1/version")
    })
    .await;
    pause();
    advance(Duration::from_hours(2)).await;
    resume();
    fixture.idle().await;
    let requests = fixture.requests().await;
    assert!(requests.iter().all(|request| request.url.path() != RUNS));
    let terminal = requests
        .iter()
        .filter(|request| request.method.as_str() == "POST" && request.url.path() == STATUSES)
        .map(|request| serde_json::from_slice::<Value>(&request.body).unwrap())
        .find(|body| body["state"] == "error");
    assert!(terminal.is_some(), "timeout should retire owned pending");
    assert!(terminal.unwrap()["description"]
        .as_str()
        .unwrap()
        .contains("re-review"));
    assert!(fixture.recorder.jobs().is_empty());
}

#[tokio::test]
#[expect(
    clippy::indexing_slicing,
    reason = "A missing fixture entry fails this exact-shape check"
)]
#[expect(
    clippy::unwrap_used,
    reason = "The Forgejo webhook fixture must complete before checking review scheduling"
)]
async fn unreadable_required_actions_jobs_time_out_without_dispatch() {
    let fixture = Fixture::new(GATED, "deadbeef", Arc::default()).await;
    fixture.waiting_status().await;
    fixture.actions_run().await;
    Mock::given(method("GET"))
        .and(path(JOBS))
        .respond_with(ResponseTemplate::new(200).set_body_raw("[", "application/json"))
        .mount(&fixture.server)
        .await;

    fixture.event("opened", false, "unreadable-jobs").await;
    eventually(|| async {
        fixture
            .requests()
            .await
            .iter()
            .filter(|request| request.url.path() == JOBS)
            .count()
            >= 2
    })
    .await;
    assert!(fixture.recorder.jobs().is_empty());

    pause();
    advance(Duration::from_hours(2)).await;
    resume();
    fixture.idle().await;

    let statuses: Vec<Value> = fixture
        .requests()
        .await
        .iter()
        .filter(|request| request.method.as_str() == "POST" && request.url.path() == STATUSES)
        .map(|request| serde_json::from_slice(&request.body).unwrap())
        .collect();
    assert_eq!(statuses.len(), 2);
    assert_eq!(statuses[0]["state"], "pending");
    assert_eq!(statuses[1]["state"], "error");
    let description = statuses[1]["description"].as_str().unwrap();
    assert!(description.contains("timed out") && description.contains("re-review"));
    assert!(fixture.recorder.jobs().is_empty());
}

#[tokio::test]
#[expect(
    clippy::unwrap_used,
    clippy::default_numeric_fallback,
    reason = "fixture requires a persisted finding"
)]
async fn forgejo_finding_reactions_and_resolution_at_close() {
    use ar_index::FindingStore as _;
    let fixture = Fixture::new(POLICY, "deadbeef", Arc::default()).await;
    let store = ar_index::InMemoryFindingStore::new().await.unwrap();
    let pr = posted_finding(&store).await;
    for (endpoint, body) in [
        ("user", json!({"login":"bot"})),
        (
            "repos/o/r/pulls/7/reviews",
            json!([{"id":42,"comments_count":1}]),
        ),
        (
            "repos/o/r/pulls/7/reviews/42/comments",
            json!([{"id":ROOT,"resolver":{"login":"user"},"path":"a.rs","body":"finding"}]),
        ),
        (
            "repos/o/r/issues/comments/44/reactions",
            json!([
                {"content":"+1","user":{"login":"user"}},
                {"content":"heart","user":{"login":"another"}},
                {"content":"-1","user":{"login":"user2"}},
                {"content":"-1","user":{"login":"bot"}}
            ]),
        ),
    ] {
        Mock::given(method("GET"))
            .and(path(format!("/api/v1/{endpoint}")))
            .respond_with(
                ResponseTemplate::new(200)
                    .insert_header("x-total-count", "1")
                    .set_body_json(body),
            )
            .up_to_n_times(1)
            .mount(&fixture.server)
            .await;
    }
    let host = fixture.state.forgejo.as_ref().unwrap().host.as_ref();
    let llm = ar_llm::Router::new();
    let observer = MetricsObserver::new(Arc::clone(&fixture.state.metrics));
    outcome_judge(&llm)
        .with_observer(&observer)
        .evaluate_pr_outcomes(host, &store, &pr, "deadbeef", "merged")
        .await
        .unwrap();
    let row = store.findings_for_pr(&pr).await.unwrap().pop().unwrap();
    assert_eq!(row.outcome, "not_addressed");
    assert_eq!(
        (
            row.reactions_positive,
            row.reactions_negative,
            row.thread_resolved
        ),
        (2, 1, Some(true))
    );
    let text = fixture.state.metrics.render();
    for (polarity, count) in [("positive", 2), ("negative", 1)] {
        assert!(text.contains(&format!(
            "auto_review_finding_reactions_total{{polarity=\"{polarity}\"}} {count}\n"
        )));
    }
    for (response, expected) in [
        (ResponseTemplate::new(403), (2, 1)),
        (ResponseTemplate::new(200).set_body_json(json!([])), (0, 0)),
    ] {
        Mock::given(method("GET"))
            .and(path("/api/v1/repos/o/r/issues/comments/44/reactions"))
            .respond_with(response)
            .up_to_n_times(1)
            .mount(&fixture.server)
            .await;
        outcome_judge(&llm)
            .with_observer(&observer)
            .evaluate_pr_outcomes(host, &store, &pr, "deadbeef", "merged")
            .await
            .unwrap();
        let refreshed = store.findings_for_pr(&pr).await.unwrap().pop().unwrap();
        assert_eq!(
            (refreshed.reactions_positive, refreshed.reactions_negative),
            expected
        );
        assert_eq!(refreshed.thread_resolved, Some(true));
        for line in text
            .lines()
            .filter(|line| line.starts_with("auto_review_finding_reactions_total{"))
        {
            assert!(fixture
                .state
                .metrics
                .render()
                .lines()
                .any(|new| new == line));
        }
    }
}

#[tokio::test]
#[expect(
    clippy::unwrap_used,
    reason = "fixture requires a successful verdict despite stalled sampling"
)]
async fn stalled_finding_reactions_do_not_delay_close_past_sampling_budget() {
    use ar_index::FindingStore as _;
    let fixture = Fixture::new(POLICY, "deadbeef", Arc::default()).await;
    let store = ar_index::InMemoryFindingStore::new().await.unwrap();
    let pr = posted_finding(&store).await;
    Mock::given(method("GET"))
        .and(path("/api/v1/user"))
        .respond_with(ResponseTemplate::new(200).set_body_json(json!({"login":"bot"})))
        .mount(&fixture.server)
        .await;
    let requested = Arc::new(Notify::new());
    let started = Arc::clone(&requested);
    Mock::given(method("GET"))
        .and(path("/api/v1/repos/o/r/issues/comments/44/reactions"))
        .respond_with(move |_: &MockRequest| {
            started.notify_one();
            ResponseTemplate::new(200).set_delay(Duration::from_secs(60))
        })
        .mount(&fixture.server)
        .await;
    let host = fixture.state.forgejo.as_ref().unwrap().host.as_ref();
    let llm = ar_llm::Router::new();
    let judge = outcome_judge(&llm);
    let evaluation = judge.evaluate_pr_outcomes(host, &store, &pr, "deadbeef", "merged");
    tokio::pin!(evaluation);
    // Keep the clock running through real database and HTTP setup.
    let reached = tokio::select! {
        () = requested.notified() => true,
        _ = &mut evaluation => false,
    };
    assert!(reached);
    pause();
    let result = timeout(Duration::from_secs(16), evaluation).await;
    resume();
    result.unwrap().unwrap();
    let row = store.findings_for_pr(&pr).await.unwrap().pop().unwrap();
    assert_eq!(row.outcome, "not_addressed");
}

fn closed_pr() -> ResponseTemplate {
    ResponseTemplate::new(200).set_body_json(json!({
        "number": PR, "title": "closed", "state": "closed",
        "head": {"ref": "topic", "sha": "deadbeef"},
        "base": {"ref": "main", "sha": "cafef00d"}
    }))
}

#[tokio::test]
async fn forgejo_comment_stops_on_closed_or_missing_pull_request() {
    for response in [closed_pr(), ResponseTemplate::new(404)] {
        let fixture = Fixture::new(POLICY, "deadbeef", Arc::default()).await;
        // Any second lookup would see the ordinary open PR and dispatch.
        Mock::given(method("GET"))
            .and(path("/api/v1/repos/o/r/pulls/7"))
            .respond_with(response)
            .with_priority(1)
            .up_to_n_times(1)
            .expect(1)
            .mount(&fixture.server)
            .await;
        assert_eq!(
            fixture
                .post_payload("issue_comment", comment_payload(), "terminal")
                .await
                .status(),
            StatusCode::ACCEPTED
        );
        fixture.idle().await;
        assert!(fixture.recorder.jobs().is_empty());
    }
}

#[tokio::test]
#[expect(
    clippy::expect_used,
    reason = "Require configured scheduler and valid fixture payloads"
)]
async fn forgejo_invalid_targets_never_start_background_work() {
    let fixture = Fixture::new(POLICY, "deadbeef", Arc::default()).await;
    let deps = fixture.state.forgejo.as_ref().expect("Forgejo enabled");
    let candidates = &deps.review_candidates;
    schedule_comment(
        &fixture.state,
        deps.clone(),
        "o".into(),
        "bad/path".into(),
        PR,
        candidates.reserve_comment().expect("lookup slot"),
    );
    assert!(candidates.is_empty().await);
    for (repo, sha) in [("bad/path", "deadbeef"), ("r", ""), ("r", "invalid")] {
        let mut event: ar_forgejo::PullRequestEvent =
            serde_json::from_slice(&pr_payload("opened", false)).expect("PR fixture");
        event.repository.name = repo.into();
        event.pull_request.head.sha = sha.into();
        assert!(schedule(
            &fixture.state,
            deps.clone(),
            event,
            Trigger::Push,
            ready(false)
        )
        .await
        .is_ok());
        assert!(candidates.is_empty().await, "{repo} {sha}");
    }
    assert!(fixture.requests().await.is_empty());
}

#[tokio::test]
#[expect(
    clippy::expect_used,
    reason = "Require configured scheduler and valid fixture payloads"
)]
async fn forgejo_transition_retries_an_obsolete_watch_but_push_does_not() {
    for (trigger, expected) in [(Trigger::Transition, 1), (Trigger::Push, 0)] {
        let fixture = Fixture::new(POLICY, "deadbeef", Arc::default()).await;
        Mock::given(method("GET"))
            .and(path("/api/v1/repos/o/r/pulls/7"))
            .respond_with(closed_pr())
            .with_priority(1)
            .up_to_n_times(1)
            .expect(1)
            .mount(&fixture.server)
            .await;
        let deps = fixture.state.forgejo.as_ref().expect("Forgejo enabled");
        // Queue both events before yielding to the watch on this current-thread runtime.
        for reason in [Trigger::Push, trigger] {
            let event = serde_json::from_slice(&pr_payload("opened", false)).expect("PR fixture");
            assert!(
                schedule(&fixture.state, deps.clone(), event, reason, ready(false))
                    .await
                    .is_ok()
            );
        }
        fixture.idle().await;
        assert_eq!(fixture.recorder.jobs().len(), expected);
    }
}

#[tokio::test]
#[expect(
    clippy::indexing_slicing,
    clippy::expect_used,
    reason = "The signed review fixture requires a repository name"
)]
async fn forgejo_routing_rejects_invalid_submission_paths_before_inventory() {
    let fixture = Fixture::new(POLICY, "deadbeef", Arc::default()).await;
    for (owner, name) in [("..", "r"), ("o", "r/extra")] {
        let mut event: Value =
            serde_json::from_slice(&pr_payload("reviewed", false)).expect("review");
        event["repository"]["owner"]["login"] = owner.into();
        event["repository"]["name"] = name.into();
        assert_eq!(
            fixture
                .post_payload("pull_request_review_comment", event, owner)
                .await
                .status(),
            StatusCode::ACCEPTED
        );
    }
    assert!(fixture.requests().await.is_empty());
}

#[tokio::test]
#[expect(
    clippy::expect_used,
    reason = "Only one close is eligible for the outcome queue"
)]
async fn forgejo_routing_queues_only_a_safe_close_with_a_hex_head() {
    use tokio::sync::mpsc;
    let (tx, mut queue) = mpsc::channel(8);
    let mut state = AppState::new("unused", Arc::new(NoOpDispatcher));
    state.outcomes = Some(tx);
    for (owner, name, head) in [
        ("..", "r", "abcd"),
        ("o", "r/r", "abcd"),
        ("o", "r", ""),
        ("o", "r", "xyz"),
        ("o", "r", "deadbeef"),
    ] {
        assert_eq!(
            accept_close(
                &state,
                "forgejo",
                owner.into(),
                name.into(),
                PR,
                head.into(),
                true
            )
            .status(),
            StatusCode::ACCEPTED
        );
    }
    let (key, head, outcome) = queue.try_recv().expect("valid close");
    assert_eq!(key.pr_number, PR);
    assert_eq!(head, "deadbeef");
    assert_eq!(outcome, "merged");
    assert!(queue.is_empty());
}

#[test]
#[expect(clippy::expect_used, reason = "Fixture pull requests must deserialize")]
fn forgejo_routing_announces_only_actionable_non_drafts() {
    use std::io::sink;
    use tracing::subscriber::set_default;
    let announcements = Arc::new(AtomicUsize::default());
    let count = Arc::clone(&announcements);
    let _guard = set_default(
        tracing_subscriber::fmt()
            .with_max_level(tracing::Level::INFO)
            .with_writer(move || {
                count.fetch_add(1, Ordering::Relaxed);
                sink()
            })
            .finish(),
    );
    for (payload, announced) in [
        (pr_payload("opened", false), true),
        (pr_payload("opened", true), false),
        (pr_payload("assigned", false), false),
        (
            review_requested_pr_payload("Auto-Review", false, "open"),
            true,
        ),
        (review_requested_pr_payload("other", false, "open"), false),
        (
            review_requested_pr_payload("auto-review", false, "closed"),
            false,
        ),
    ] {
        let event = serde_json::from_slice(&payload).expect("pull request");
        assert_eq!(
            accept_without_review(&event, "auto-review").status(),
            StatusCode::ACCEPTED
        );
        assert_eq!(
            announcements.swap(0, Ordering::Relaxed),
            usize::from(announced)
        );
    }
}

#[tokio::test]
#[expect(
    clippy::expect_used,
    reason = "The webhook fixture must have a Forgejo client and a valid mention"
)]
async fn forgejo_routing_pending_chat_needs_a_follow_up_to_join_the_poller() {
    use std::io::sink;
    use tracing::subscriber::set_default;
    let fixture = Fixture::new(POLICY, "deadbeef", Arc::default()).await;
    let cursors = SharedCommentCursors::default();
    let key = PrKey {
        owner: "o".into(),
        repo: "r".into(),
        pr_number: PR,
    };
    let route = match claim_chat_route(&cursors, key, ROOT).await {
        ChatClaim::Owned(route) => Some(route),
        ChatClaim::Pending(_) | ChatClaim::SelectedReReview | ChatClaim::Skipped => None,
    }
    .expect("poller owns the initial claim");
    let holders = Arc::strong_count(&route);
    let state = chat_state(&fixture).with_chat_comment_cursors(cursors);
    let mention = || serde_json::from_value(mention_payload(ROOT)).expect("mention");
    let diagnostics = Arc::new(AtomicUsize::default());
    let count = Arc::clone(&diagnostics);
    let guard = set_default(
        tracing_subscriber::fmt()
            .with_max_level(tracing::Level::DEBUG)
            .with_writer(move || {
                count.fetch_add(1, Ordering::Relaxed);
                sink()
            })
            .finish(),
    );
    route_comment_chat(&state, mention(), ChatCommand::Help, None::<fn()>).await;
    drop(guard);
    assert_eq!(diagnostics.load(Ordering::Relaxed), 1);
    // On this current-thread runtime no spawned classifier can run before we yield.
    assert_eq!(
        Arc::strong_count(&route),
        holders,
        "no extra classifier holds the route"
    );
    let (tx, rx) = oneshot::channel();
    route_comment_chat(
        &state,
        mention(),
        ChatCommand::Help,
        Some(move || {
            let _sent = tx.send(());
        }),
    )
    .await;
    timeout(Duration::from_secs(2), rx)
        .await
        .expect("follow-up deadline")
        .expect("follow-up");
    assert!(route.get().is_some());
    assert!(fixture.requests().await.is_empty());
}

#[expect(
    clippy::expect_used,
    reason = "The signed mention fixture requires a Forgejo client"
)]
fn chat_state(fixture: &Fixture) -> AppState {
    fixture.state.clone().with_chat(crate::ChatDeps {
        forgejo: Arc::clone(&fixture.state.forgejo.as_ref().expect("forgejo").host),
        llm: Arc::new(ar_llm::Router::new()),
        learnings: Arc::new(ar_index::InMemoryLearningsStore::new()),
    })
}

#[tokio::test]
async fn forgejo_routing_without_a_poller_admits_help_and_its_follow_up() {
    let mut fixture = Fixture::new(POLICY, "deadbeef", Arc::default()).await;
    let comments = "/api/v1/repos/o/r/issues/7/comments";
    Mock::given(method("POST"))
        .and(path(comments))
        .respond_with(ResponseTemplate::new(201).set_body_json(json!({"id":ROOT})))
        .expect(1)
        .mount(&fixture.server)
        .await;
    fixture.app = build_router(chat_state(&fixture));
    assert_eq!(
        fixture
            .post_payload("issue_comment", mention_payload(ROOT), "help")
            .await
            .status(),
        StatusCode::ACCEPTED
    );
    eventually(|| async {
        fixture
            .requests()
            .await
            .iter()
            .any(|request| request.url.path() == comments)
    })
    .await;
    fixture.idle().await;
    assert_eq!(fixture.recorder.jobs().len(), 1);
}
