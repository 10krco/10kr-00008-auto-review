//! Bot-owned blocking review threads through both GitHub review hosts.

use ar_forge::{DiffSide, OwnedReviewThread, ReviewHost, ReviewThreadAnchor, ReviewThreadRevision};
use ar_github::{AppReviewHost, Client, GitHubAppJwt, InstallationReviewHost};
use core::error::Error;
use core::slice::from_ref;
use serde_json::{json, Value};
use wiremock::matchers::{body_json, body_partial_json, header, method, path, query_param};
use wiremock::{Mock, MockServer, Request, ResponseTemplate};

const TOKEN: &str = "Bearer installation-token";
const BLOCKER: &str = "\u{1f534} **Error:** (blocking) Problem";
const KEY_BEGIN: &str = "-----BEGIN PRIVATE KEY-----";
const KEY_END: &str = "-----END PRIVATE KEY-----";

type TestResult<T = ()> = Result<T, Box<dyn Error>>;

#[expect(
    clippy::default_numeric_fallback,
    reason = "integer fields are mock JSON wire values"
)]
async fn identity(server: &MockServer, app_auth: impl wiremock::Match + 'static) {
    Mock::given(method("GET"))
        .and(path("/app"))
        .and(app_auth)
        .respond_with(
            ResponseTemplate::new(200).set_body_json(json!({"id": 12345, "slug": "trusted"})),
        )
        .mount(server)
        .await;
    Mock::given(method("GET"))
        .and(path("/users/trusted%5Bbot%5D"))
        .and(header("authorization", TOKEN))
        .respond_with(
            ResponseTemplate::new(200)
                .set_body_json(json!({"id": 77, "login": "trusted[bot]", "type": "Bot"})),
        )
        .mount(server)
        .await;
}

async fn graphql(
    server: &MockServer,
    operation: &'static str,
    variables: Value,
    response: Value,
    count: u64,
) {
    Mock::given(method("POST"))
        .and(path("/graphql"))
        .and(header("authorization", TOKEN))
        .and(move |req: &Request| {
            req.body_json::<Value>().is_ok_and(|body| {
                body.get("operationName").and_then(Value::as_str)
                    == operation.split_once(' ').map(|(_, name)| name)
                    && body
                        .get("query")
                        .and_then(Value::as_str)
                        .is_some_and(|query| {
                            query.contains(operation)
                                && (operation != "query ReviewThreads"
                                    || query.contains("databaseId: fullDatabaseId"))
                        })
                    && body.get("variables") == Some(&variables)
            })
        })
        .respond_with(ResponseTemplate::new(200).set_body_json(response))
        .expect(count)
        .mount(server)
        .await;
}

fn comment(id: &str, kind: &str, account: u64, body: &str, parent: Option<&str>) -> Value {
    json!({"id": id, "body": body, "author": {"__typename": kind, "databaseId": account},
        "replyTo": parent.map(|parent_id| json!({"id": parent_id}))})
}

fn connection(nodes: Vec<Value>, count: usize, next: Option<&str>) -> Value {
    json!({"nodes": Value::Array(nodes), "totalCount": count,
        "pageInfo": {"hasNextPage": next.is_some(), "endCursor": next}})
}

fn thread(id: &str, resolved: bool, comments: &Value) -> Value {
    json!({"id": id, "isResolved": resolved, "path": "src/lib.rs", "comments": comments})
}

fn at_current_line(mut thread: Value, side: &str) -> Value {
    const LINE: u32 = 8;
    if let Some(row) = thread.as_object_mut() {
        row.extend([
            ("diffSide".to_owned(), json!(side)),
            ("isOutdated".to_owned(), json!(false)),
            ("line".to_owned(), json!(LINE + 1)),
            ("startLine".to_owned(), json!(LINE)),
        ]);
    }
    thread
}

fn historical_range(id: &str, comments: &Value, start: u32) -> Value {
    let mut node = at_current_line(thread(id, false, comments), "RIGHT");
    if let Some(row) = node.as_object_mut() {
        row.insert("originalStartLine".to_owned(), json!(start));
    }
    node
}

fn threads(nodes: Vec<Value>, count: usize, next: Option<&str>) -> Value {
    json!({"data": {"repository": {"pullRequest": {
        "headRefOid": "head", "baseRefOid": "base", "state": "OPEN",
        "reviewThreads": connection(nodes, count, next)
    }}}})
}

#[expect(
    clippy::default_numeric_fallback,
    reason = "PR number is a mock JSON wire value"
)]
async fn inventory(server: &MockServer, after: Option<&str>, response: Value, count: u64) {
    graphql(
        server,
        "query ReviewThreads",
        json!({"owner": "o", "repo": "r", "number": 5, "after": after}),
        response,
        count,
    )
    .await;
}

fn installation_host(server: &MockServer) -> TestResult<InstallationReviewHost> {
    Ok(
        InstallationReviewHost::new(Client::new(&server.uri(), "app-jwt")?, "installation-token")
            .with_bot_login("wrong[bot]"),
    )
}

#[expect(
    clippy::default_numeric_fallback,
    reason = "installation ID is a mock JSON wire value"
)]
async fn app_host(server: &MockServer) -> TestResult<AppReviewHost> {
    Mock::given(method("GET"))
        .and(path("/repos/o/r/installation"))
        .respond_with(ResponseTemplate::new(200).set_body_json(json!({"id": 42})))
        .mount(server)
        .await;
    Mock::given(method("POST"))
        .and(path("/app/installations/42/access_tokens"))
        .respond_with(ResponseTemplate::new(201).set_body_json(json!({
            "token": "installation-token", "expires_at": "2099-01-01T00:00:00Z"
        })))
        .mount(server)
        .await;
    let (_, after_begin) = include_str!("app_jwt.rs")
        .split_once(KEY_BEGIN)
        .ok_or("key start")?;
    let (key, _) = after_begin.split_once(KEY_END).ok_or("key end")?;
    let signer =
        GitHubAppJwt::from_rsa_pem(12345, format!("{KEY_BEGIN}{key}{KEY_END}").as_bytes())?;
    Ok(
        AppReviewHost::new(Client::with_app_signer(&server.uri(), signer)?)
            .with_bot_login("wrong[bot]"),
    )
}

async fn review_host(server: &MockServer, per_repository: bool) -> TestResult<Box<dyn ReviewHost>> {
    if per_repository {
        identity(server, |req: &Request| {
            req.headers
                .get("authorization")
                .and_then(|value| value.to_str().ok())
                .is_some_and(|value| value.starts_with("Bearer ey"))
        })
        .await;
        Ok(Box::new(app_host(server).await?))
    } else {
        identity(server, header("authorization", "Bearer app-jwt")).await;
        Ok(Box::new(installation_host(server)?))
    }
}

#[expect(
    clippy::panic_in_result_fn,
    clippy::tests_outside_test_module,
    reason = "integration tests use assertions for detailed failures and Result for setup"
)]
#[tokio::test]
async fn both_hosts_inventory_and_resolve_only_the_owned_blocking_root() -> TestResult {
    for per_repository in [false, true] {
        let server = MockServer::start().await;
        let host = review_host(&server, per_repository).await?;
        let human = thread(
            "human",
            false,
            &connection(
                vec![comment("h", "User", 88, BLOCKER, None)],
                2,
                Some("human-reply"),
            ),
        );
        graphql(
            &server,
            "query ThreadComments",
            json!({"id": "human", "after": "human-reply"}),
            json!({"data": {"node": thread("human", false, &connection(vec![comment("b", "Bot", 77, BLOCKER, Some("h"))], 2, None))}}),
            0,
        )
        .await;
        let other_bot = thread(
            "other-bot",
            false,
            &connection(vec![comment("other", "Bot", 12345, BLOCKER, None)], 1, None),
        );
        let advisory = thread(
            "advisory",
            false,
            &connection(
                vec![comment("note", "Bot", 77, "Just a note", None)],
                1,
                None,
            ),
        );
        let resolved = thread(
            "resolved",
            true,
            &connection(vec![comment("old", "Bot", 77, BLOCKER, None)], 1, None),
        );
        inventory(
            &server,
            None,
            threads(vec![human, other_bot, advisory, resolved], 5, Some("later")),
            2,
        )
        .await;
        let addressed = format!("\u{2705} **Addressed in deadbeef**\n\n{BLOCKER}");
        let body = if per_repository { &addressed } else { BLOCKER };
        let owned_root = thread(
            "owned",
            false,
            &connection(
                vec![comment("root", "Bot", 77, body, None)],
                2,
                Some("reply"),
            ),
        );
        let side = if per_repository { "LEFT" } else { "RIGHT" };
        let anchored_root = at_current_line(owned_root, side);
        inventory(
            &server,
            Some("later"),
            threads(vec![anchored_root], 5, None),
            2,
        )
        .await;
        graphql(&server, "query ThreadComments", json!({"id": "owned", "after": "reply"}),
            json!({"data": {"node": thread("owned", false, &connection(vec![comment("reply", "User", 88, "Fixed the condition", Some("root"))], 2, None))}}), 2).await;
        graphql(&server, "mutation ResolveThread", json!({"id": "owned"}),
            json!({"data": {"resolveReviewThread": {"thread": {"id": "owned", "isResolved": true}}}}), 1).await;

        let owned = host.unresolved_owned_review_threads("o", "r", 5).await?;
        let mut expected = OwnedReviewThread::new(
            "owned".into(),
            "src/lib.rs".into(),
            body.into(),
            vec!["Fixed the condition".into()],
        );
        expected.anchor = Some(if per_repository {
            ReviewThreadAnchor::old_side("head".to_owned(), "base".to_owned(), 8)
        } else {
            ReviewThreadAnchor::new_side("head".to_owned(), 8)
        });
        expected.revision = Some(ReviewThreadRevision::new("base".into(), "head".into()));
        assert_eq!(owned, from_ref(&expected));
        host.resolve_owned_review_thread("o", "r", 5, &expected)
            .await?;
        server.verify().await;
    }
    Ok(())
}

#[expect(
    clippy::panic_in_result_fn,
    clippy::tests_outside_test_module,
    reason = "integration tests use assertions for detailed failures and Result for setup"
)]
#[tokio::test]
async fn inventory_keeps_original_root_coordinates_separate_from_current_dedup() -> TestResult {
    const ORIGINAL: &str = "1234567890abcdef1234567890abcdef12345678";
    const ORIGINAL_LINE: u32 = 21;
    const BOT_ID: u64 = 77;

    let server = MockServer::start().await;
    identity(&server, header("authorization", "Bearer app-jwt")).await;
    let historical_comment = |id: &str, parent: Option<&str>, line: Option<u32>, file: &str| {
        json!({"id": id, "body": BLOCKER, "author": {"__typename": "Bot", "databaseId": BOT_ID},
            "replyTo": parent.map(|parent_id| json!({"id": parent_id})),
            "originalCommit": {"oid": ORIGINAL}, "originalLine": line.map(|n| n.saturating_add(1)), "path": file})
    };
    let root = historical_comment("root", None, Some(ORIGINAL_LINE), "src/lib.rs");
    let comments = connection(vec![root], 1, None);
    let mut outdated = historical_range("outdated", &comments, ORIGINAL_LINE);
    outdated
        .as_object_mut()
        .ok_or("outdated thread fixture")?
        .extend([
            ("isOutdated".to_owned(), json!(true)),
            ("line".to_owned(), Value::Null),
        ]);

    let reply = historical_comment("reply", Some("root"), Some(ORIGINAL_LINE), "src/lib.rs");
    let missing = connection(
        vec![historical_comment("root", None, None, "src/lib.rs")],
        2,
        Some("next"),
    );
    graphql(
        &server,
        "query ThreadComments",
        json!({"id": "missing", "after": "next"}),
        json!({"data": {"node": thread("missing", false, &connection(vec![reply], 2, None))}}),
        1,
    )
    .await;
    let mismatched = connection(
        vec![historical_comment(
            "root",
            None,
            Some(ORIGINAL_LINE),
            "src/renamed.rs",
        )],
        1,
        None,
    );
    inventory(
        &server,
        None,
        threads(
            vec![
                outdated,
                historical_range("current", &comments, ORIGINAL_LINE),
                at_current_line(thread("left", false, &comments), "LEFT"),
                at_current_line(thread("missing", false, &missing), "RIGHT"),
                at_current_line(thread("mismatched", false, &mismatched), "RIGHT"),
            ],
            5,
            None,
        ),
        1,
    )
    .await;

    let owned = installation_host(&server)?
        .unresolved_owned_review_threads("o", "r", 5)
        .await?;
    let current = ReviewThreadAnchor::new_side("head".to_owned(), 8);
    let left = ReviewThreadAnchor::old_side("head".into(), "base".into(), 8);
    let historical = ReviewThreadAnchor::new_side(ORIGINAL.to_owned(), ORIGINAL_LINE);
    assert_eq!(
        owned
            .iter()
            .map(|thread| (
                thread.id.as_str(),
                thread.anchor.as_ref(),
                thread.historical_anchor.as_ref()
            ))
            .collect::<Vec<_>>(),
        [
            ("outdated", None, Some(&historical)),
            ("current", Some(&current), Some(&historical)),
            ("left", Some(&left), None),
            ("missing", Some(&current), None),
            ("mismatched", Some(&current), None),
        ]
    );
    let requests = server.received_requests().await.ok_or("request log")?;
    let body = requests
        .iter()
        .filter_map(|request| request.body_json::<Value>().ok())
        .find(|body| body.get("operationName").and_then(Value::as_str) == Some("ReviewThreads"))
        .ok_or("inventory GraphQL request")?;
    let query = body
        .get("query")
        .and_then(Value::as_str)
        .ok_or("inventory query text")?;
    assert!(query.contains("originalCommit { oid } originalLine path"));
    assert!(query.contains("path line diffSide startLine originalStartLine"));
    Ok(())
}

#[expect(
    clippy::panic_in_result_fn,
    clippy::tests_outside_test_module,
    reason = "integration tests use assertions for detailed failures and Result for setup"
)]
#[tokio::test]
async fn partial_graphql_data_cannot_be_a_complete_inventory() -> TestResult {
    let server = MockServer::start().await;
    identity(&server, header("authorization", "Bearer app-jwt")).await;
    let mut partial = threads(vec![], 0, None);
    partial
        .as_object_mut()
        .ok_or("invalid stub response")?
        .insert("errors".into(), json!([{"message": "Permission denied"}]));
    inventory(&server, None, partial, 1).await;
    let error = installation_host(&server)?
        .unresolved_owned_review_threads("o", "r", 5)
        .await
        .err()
        .ok_or("partial data must not be accepted")?;
    assert!(error.message().contains("GraphQL"), "{error}");
    Ok(())
}

#[expect(
    clippy::panic_in_result_fn,
    clippy::tests_outside_test_module,
    reason = "integration tests use assertions for detailed failures and Result for setup"
)]
#[tokio::test]
async fn pagination_cannot_finish_with_missing_replies_or_a_stalled_cursor() -> TestResult {
    for missing_replies in [false, true] {
        let server = MockServer::start().await;
        identity(&server, header("authorization", "Bearer app-jwt")).await;
        let comments = connection(
            vec![comment("root", "Bot", 77, BLOCKER, None)],
            2,
            Some("reply"),
        );
        if missing_replies {
            let root = thread("owned", false, &comments);
            inventory(&server, None, threads(vec![root], 1, None), 1).await;
            graphql(
                &server,
                "query ThreadComments",
                json!({"id": "owned", "after": "reply"}),
                json!({"data": {"node": thread("owned", false, &connection(vec![], 2, None))}}),
                1,
            )
            .await;
        } else {
            let resolved = thread("already-resolved", true, &connection(vec![], 0, None));
            inventory(
                &server,
                None,
                threads(vec![resolved], 3, Some("stalled")),
                1,
            )
            .await;
            let also_resolved = thread("also-resolved", true, &connection(vec![], 0, None));
            inventory(
                &server,
                Some("stalled"),
                threads(vec![also_resolved], 3, Some("stalled")),
                1,
            )
            .await;
        }
        let error = installation_host(&server)?
            .unresolved_owned_review_threads("o", "r", 5)
            .await
            .err()
            .ok_or("incomplete pagination must not produce a snapshot")?;
        let reason = if missing_replies {
            "nodes do not match its total"
        } else {
            "repeated pagination cursor"
        };
        assert!(error.message().contains(reason), "{error}");
        server.verify().await;
    }
    Ok(())
}

#[expect(
    clippy::panic_in_result_fn,
    clippy::tests_outside_test_module,
    reason = "integration tests use assertions for detailed failures and Result for setup"
)]
#[tokio::test]
async fn denied_resolution_preserves_permission_diagnostic_with_null_payload() -> TestResult {
    let server = MockServer::start().await;
    identity(&server, header("authorization", "Bearer app-jwt")).await;
    let root = thread(
        "target",
        false,
        &connection(vec![comment("root", "Bot", 77, BLOCKER, None)], 1, None),
    );
    inventory(&server, None, threads(vec![root], 1, None), 2).await;
    graphql(
        &server,
        "mutation ResolveThread",
        json!({"id": "target"}),
        json!({"data": {"resolveReviewThread": null}, "errors": [
            {"type": "FORBIDDEN", "message": "arbitrary server text must not be logged"}
        ]}),
        1,
    )
    .await;
    let host = installation_host(&server)?;
    let owned = host.unresolved_owned_review_threads("o", "r", 5).await?;
    let target = owned.first().ok_or("expected the owned blocker")?;
    let error = host
        .resolve_owned_review_thread("o", "r", 5, target)
        .await
        .err()
        .ok_or("GitHub denial must not confirm resolution")?;
    assert!(error.message().contains("ResolveThread"), "{error}");
    assert!(error.message().contains("FORBIDDEN"), "{error}");
    assert!(error.message().contains("Contents: write"), "{error}");
    assert!(
        !error.message().contains("arbitrary server text"),
        "{error}"
    );
    server.verify().await;
    Ok(())
}

#[expect(
    clippy::panic_in_result_fn,
    clippy::tests_outside_test_module,
    reason = "integration tests use assertions for detailed failures and Result for setup"
)]
#[tokio::test]
async fn resolve_refuses_unowned_roots_and_requires_positive_confirmation() -> TestResult {
    for still_owned in [false, true] {
        let server = MockServer::start().await;
        identity(&server, header("authorization", "Bearer app-jwt")).await;
        let root_kind = if still_owned { "Bot" } else { "User" };
        let root = thread(
            "target",
            false,
            &connection(vec![comment("root", root_kind, 77, BLOCKER, None)], 1, None),
        );
        inventory(&server, None, threads(vec![root], 1, None), 1).await;
        graphql(&server, "mutation ResolveThread", json!({"id": "target"}),
            json!({"data": {"resolveReviewThread": {"thread": {"id": "target", "isResolved": false}}}}), u64::from(still_owned)).await;
        let mut asserted =
            OwnedReviewThread::new("target".into(), "src/lib.rs".into(), BLOCKER.into(), vec![]);
        asserted.revision = Some(ReviewThreadRevision::new("base".into(), "head".into()));
        assert!(installation_host(&server)?
            .resolve_owned_review_thread("o", "r", 5, &asserted)
            .await
            .is_err());
        server.verify().await;
    }
    Ok(())
}

#[expect(
    clippy::default_numeric_fallback,
    clippy::panic_in_result_fn,
    clippy::tests_outside_test_module,
    reason = "integration assertions use JSON wire numbers and Result for setup"
)]
#[tokio::test]
async fn both_hosts_list_inline_review_comments_across_pages() -> TestResult {
    for per_repository in [false, true] {
        let server = MockServer::start().await;
        let host = review_host(&server, per_repository).await?;
        let first: Vec<_> = (1..=100)
            .map(|id| {
                json!({"id": id, "body": "finding", "path": "lib.rs", "line": 12,
                    "side":"RIGHT", "start_line": 9, "user": {"login": "bot"}, "pull_request_review_id": 7})
            })
            .collect();
        let second = vec![
            json!({"id": 101, "body": "reply", "path": "lib.rs", "line": 9, "side":"LEFT",
                "start_line": null, "user": {"login": "human"}, "in_reply_to_id": 1,
                "pull_request_review_id": 8}),
            json!({"id": 102, "body": "outdated", "path": "old.rs", "line": null,
                "start_line": null, "original_line": 2, "user": null}),
        ];
        for (page, rows) in [("1", first), ("2", second)] {
            Mock::given(method("GET"))
                .and(path("/repos/o/r/pulls/5/comments"))
                .and(header("authorization", TOKEN))
                .and(query_param("per_page", "100"))
                .and(query_param("page", page))
                .respond_with(ResponseTemplate::new(200).set_body_json(rows))
                .expect(1)
                .mount(&server)
                .await;
        }

        let rows = host.list_inline_review_comments("o", "r", 5).await?;
        assert_eq!(rows.len(), 102);
        let root = rows.first().ok_or("missing root")?;
        assert_eq!(root.id, 1);
        assert_eq!(root.body, "finding");
        assert_eq!(root.author, "bot");
        assert_eq!(root.path, "lib.rs");
        assert_eq!((root.line, root.line_end), (Some(9), Some(12)));
        assert_eq!(root.review_id, Some(7));
        assert_eq!(root.in_reply_to, None);
        assert_eq!(root.resolved, None);
        let reply = rows.get(100).ok_or("missing reply")?;
        assert_eq!((reply.line, reply.line_end), (root.line, None));
        assert_eq!(root.side, Some(DiffSide::New));
        assert_eq!(reply.side, Some(DiffSide::Old));
        assert_eq!(reply.in_reply_to, Some(1));
        assert_eq!(reply.author, "human");
        let outdated = rows.last().ok_or("missing outdated")?;
        assert_eq!((outdated.line, outdated.line_end), (None, None));
        assert_eq!(outdated.author, "");
        assert_eq!(outdated.side, None);
    }
    Ok(())
}

#[expect(
    clippy::panic_in_result_fn,
    clippy::tests_outside_test_module,
    reason = "integration assertions use Result for setup"
)]
#[tokio::test]
async fn inline_review_comments_distinguish_full_and_capped_last_page() -> TestResult {
    const PAGES: u32 = 30;
    const ROWS: u32 = 100;
    for capped in [true, false] {
        let server = MockServer::start().await;
        let host = installation_host(&server)?;
        for page in 1..=PAGES {
            let rows: Vec<_> = (0..ROWS)
                .map(|id| json!({"id": (page - 1) * ROWS + id + 1, "body":"ok", "path":"a"}))
                .collect();
            let link = if page < PAGES || capped {
                format!(
                    r#"<https://api.github.com/comments?page={}>; rel="next""#,
                    page + 1
                )
            } else {
                r#"<https://api.github.com/comments?page=29>; rel="prev""#.to_owned()
            };
            Mock::given(method("GET"))
                .and(path("/repos/o/r/pulls/5/comments"))
                .and(query_param("page", page.to_string()))
                .respond_with(
                    ResponseTemplate::new(200)
                        .insert_header("link", link)
                        .set_body_json(rows),
                )
                .expect(1)
                .mount(&server)
                .await;
        }
        let result = host.list_inline_review_comments("o", "r", 5).await;
        if capped {
            assert!(result.is_err());
        } else {
            assert_eq!(result?.len(), 3000);
        }
    }
    Ok(())
}

#[expect(
    clippy::panic_in_result_fn,
    clippy::tests_outside_test_module,
    reason = "integration assertions use Result for setup"
)]
#[tokio::test]
async fn both_hosts_list_finding_reactions_across_pages() -> TestResult {
    for per_repository in [false, true] {
        let server = MockServer::start().await;
        let host = review_host(&server, per_repository).await?;
        let first = vec![json!({"content":"heart","user":{"login":"alice"}}); 100];
        let second = vec![json!({"content":"-1","user":{"login":"bob"}})];
        for (page, rows) in [("1", first), ("2", second)] {
            Mock::given(method("GET"))
                .and(path("/repos/o/r/pulls/comments/123/reactions"))
                .and(header("authorization", TOKEN))
                .and(query_param("per_page", "100"))
                .and(query_param("page", page))
                .respond_with(ResponseTemplate::new(200).set_body_json(rows))
                .expect(1)
                .mount(&server)
                .await;
        }
        let reactions = host.list_comment_reactions("o", "r", 123).await?;
        assert_eq!(reactions.len(), 101);
        let last = reactions.last().ok_or("missing reaction")?;
        assert_eq!(last.user_login, "bob");
        assert_eq!(last.content, "-1");
    }
    Ok(())
}

async fn resolution_token(server: &MockServer) {
    Mock::given(method("POST"))
        .and(path("/app/installations/42/access_tokens"))
        .and(body_partial_json(
            json!({"permissions":{"contents":"write"}}),
        ))
        .respond_with(ResponseTemplate::new(201).set_body_json(json!({
            "token":"resolution-token", "expires_at":"2099-01-01T00:00:00Z"
        })))
        .with_priority(1)
        .mount(server)
        .await;
}

#[expect(
    clippy::tests_outside_test_module,
    clippy::indexing_slicing,
    clippy::default_numeric_fallback,
    reason = "mock wire values and known JSON fields"
)]
#[tokio::test]
async fn addressed_advisory_uses_rest_and_only_resolves_an_eligible_bot_root() -> TestResult {
    for per_repository in [false, true] {
        let server = MockServer::start().await;
        if per_repository {
            resolution_token(&server).await;
        }
        let host = review_host(&server, per_repository).await?;
        let body = "\u{2705} Addressed in deadbeef";
        Mock::given(method("POST"))
            .and(path("/repos/o/r/pulls/5/comments/12/replies"))
            .and(header("authorization", TOKEN))
            .and(body_json(json!({"body":body})))
            .respond_with(ResponseTemplate::new(201).set_body_json(json!({"id":99})))
            .expect(1)
            .mount(&server)
            .await;
        host.reply_to_review_comment("o", "r", 5, 12, body).await?;
        let mut rows = Vec::new();
        for (id, kind, account, allowed, resolved, parent) in [
            (8, "User", 77, true, false, None),
            (9, "Bot", 78, true, false, None),
            (10, "Bot", 77, false, false, None),
            (11, "Bot", 77, true, true, None),
            (13, "Bot", 77, true, false, Some("other")),
            (14, "Bot", 77, true, false, None),
            (12, "Bot", 77, true, false, None),
        ] {
            let finding = if id == 14 {
                "advisory"
            } else {
                "\u{2705} **Addressed in deadbeef**\n\nadvisory"
            };
            let mut root = comment("root", kind, account, finding, parent);
            root["databaseId"] = if id == 12 && per_repository {
                json!("4904597513")
            } else {
                json!(id)
            };
            let mut row = thread(
                &format!("thread-{id}"),
                resolved,
                &connection(vec![root], 1, None),
            );
            // Inventory and mutation tokens can report opposite permissions.
            row["viewerCanResolve"] = json!(allowed != per_repository);
            if per_repository && matches!(id, 10 | 12) {
                let node = format!("thread-{id}");
                Mock::given(method("POST"))
                    .and(path("/graphql"))
                    .and(header("authorization", "Bearer resolution-token"))
                    .and(body_partial_json(
                        json!({"operationName":"ThreadPermission","variables":{"id":node}}),
                    ))
                    .respond_with(ResponseTemplate::new(200).set_body_json(json!({
                        "data":{"node":{"id":node,"isResolved":false,"viewerCanResolve":allowed}}
                    })))
                    .expect(1)
                    .mount(&server)
                    .await;
            }
            rows.push(row);
        }
        inventory(&server, None, threads(rows, 7, None), 7).await;
        let auth = if per_repository {
            "Bearer resolution-token"
        } else {
            TOKEN
        };
        Mock::given(method("POST"))
            .and(path("/graphql"))
            .and(header("authorization", auth))
            .and(body_partial_json(json!({"operationName":"ResolveThread","variables":{"id":"thread-12"}})))
            .respond_with(ResponseTemplate::new(200).set_body_json(json!({"data":{"resolveReviewThread":{"thread":{"id":"thread-12","isResolved":true}}}})))
            .expect(1).mount(&server).await;
        Mock::given(method("POST"))
            .and(path("/graphql"))
            .and(|request: &Request| {
                request.body_json::<Value>().is_ok_and(|payload| {
                    payload["operationName"] == "ResolveThread"
                        && payload["variables"]["id"] != "thread-12"
                })
            })
            .respond_with(ResponseTemplate::new(403))
            .expect(0)
            .mount(&server)
            .await;
        for id in [8, 9, 10, 11, 13, 14] {
            host.resolve_review_thread("o", "r", 5, id, None)
                .await
                .err()
                .ok_or("unexpected success")?;
        }
        let target = if per_repository { 4_904_597_513 } else { 12 };
        host.resolve_review_thread("o", "r", 5, target, None)
            .await?;
        server.verify().await;
    }
    Ok(())
}

#[expect(
    clippy::panic_in_result_fn,
    clippy::default_numeric_fallback,
    clippy::tests_outside_test_module,
    reason = "integration assertions and fallible mock setup with numeric JSON fields"
)]
#[tokio::test]

async fn ownership_rest_comment_binds_id_author_and_pull_request() -> TestResult {
    for (id, kind, login, pull, owned) in [
        (9, "Bot", "Trusted[bot]", 5, true),
        (8, "Bot", "trusted[bot]", 5, false),
        (9, "User", "trusted[bot]", 5, false),
        (9, "Bot", "other[bot]", 5, false),
        (9, "Bot", "trusted[bot]", 6, false),
    ] {
        let server = MockServer::start().await;
        let comment = json!({
            "id": id,
            "user": {"type": kind, "login": login},
            "pull_request_url": format!("{}/repos/O/R/pulls/{pull}", server.uri())
        });
        Mock::given(method("GET"))
            .and(path("/repos/o/r/pulls/comments/9"))
            .and(header("authorization", TOKEN))
            .respond_with(ResponseTemplate::new(200).set_body_json(comment))
            .expect(1)
            .mount(&server)
            .await;
        let client = Client::new(&server.uri(), "app-jwt")?;
        assert_eq!(
            client
                .is_owned_review_comment("o", "r", 5, 9, "trusted[bot]", "installation-token")
                .await?,
            owned,
            "{id} {kind} {login} {pull}"
        );
    }
    Ok(())
}

#[expect(
    clippy::panic_in_result_fn,
    clippy::default_numeric_fallback,
    clippy::tests_outside_test_module,
    reason = "integration assertions and fallible mock setup with numeric JSON fields"
)]
#[tokio::test]

async fn ownership_requires_valid_app_and_bot_identity() -> TestResult {
    for (id, slug, bot_id, login, query_bot) in [
        (0, "trusted", 77, "trusted[bot]", false),
        (1, "bad.slug", 77, "trusted[bot]", false),
        (1, "trusted", 0, "trusted[bot]", true),
        (1, "trusted", 77, "other[bot]", true),
    ] {
        let server = MockServer::start().await;
        Mock::given(path("/app"))
            .respond_with(ResponseTemplate::new(200).set_body_json(json!({"id": id, "slug": slug})))
            .mount(&server)
            .await;
        Mock::given(path("/users/trusted%5Bbot%5D"))
            .respond_with(
                ResponseTemplate::new(200)
                    .set_body_json(json!({"id": bot_id, "type": "Bot", "login": login})),
            )
            .expect(u64::from(query_bot))
            .mount(&server)
            .await;
        let err = installation_host(&server)?
            .unresolved_owned_review_threads("o", "r", 5)
            .await
            .err()
            .ok_or("invalid identity")?;
        assert!(
            err.message().contains(if query_bot {
                "bot account could not be confirmed"
            } else {
                "App identity is invalid"
            }),
            "{err}"
        );
    }
    Ok(())
}

#[expect(
    clippy::tests_outside_test_module,
    reason = "integration assertions and fallible mock setup with numeric JSON fields"
)]
#[tokio::test]
async fn ownership_requires_complete_inventory() -> TestResult {
    let root = comment("root", "Bot", 77, BLOCKER, None);
    let node = thread("owned", false, &connection(vec![root], 1, None));
    let mut closed = threads(vec![], 0, None);
    *closed
        .pointer_mut("/data/repository/pullRequest/state")
        .ok_or("state")? = json!("CLOSED");
    let mut empty_head = threads(vec![], 0, None);
    *empty_head
        .pointer_mut("/data/repository/pullRequest/headRefOid")
        .ok_or("head")? = json!("");
    for (response, reason) in [
        (empty_head, "PR is not open"),
        (closed, "PR is not open"),
        (threads(vec![], 1, Some("next")), "empty page"),
        (
            threads(vec![node.clone(), node], 2, None),
            "repeated thread ID",
        ),
        (
            json!({"errors":[{"type":"FORBIDDEN"}]}),
            "ReviewThreads returned errors",
        ),
    ] {
        assert_inventory_error(response, reason).await?;
    }
    Ok(())
}

async fn assert_inventory_error(response: Value, reason: &str) -> TestResult {
    let server = MockServer::start().await;
    let host = review_host(&server, false).await?;
    inventory(&server, None, response, 1).await;
    let err = host
        .unresolved_owned_review_threads("o", "r", 5)
        .await
        .err()
        .ok_or(reason.to_owned())?;
    assert!(err.message().contains(reason), "{err}");
    Ok(())
}

#[expect(
    clippy::tests_outside_test_module,
    reason = "integration assertions and fallible mock setup with numeric JSON fields"
)]
#[tokio::test]
async fn ownership_rejects_unbound_comments() -> TestResult {
    let root = comment("root", "Bot", 77, BLOCKER, None);
    for (comments, reason) in [
        (
            vec![comment("root", "Bot", 77, BLOCKER, Some("unknown"))],
            "missing review thread root",
        ),
        (
            vec![comment("root", "Bot", 0, BLOCKER, None)],
            "missing bot root account ID",
        ),
        (
            vec![
                root.clone(),
                comment("reply", "User", 12, "reply", Some("unknown")),
            ],
            "unbound thread reply",
        ),
        (
            vec![root, comment("root", "User", 12, "reply", Some("root"))],
            "repeated, or unbound",
        ),
    ] {
        let count = comments.len();
        let node = thread("owned", false, &connection(comments, count, None));
        assert_inventory_error(threads(vec![node], 1, None), reason).await?;
    }
    Ok(())
}

#[expect(
    clippy::panic_in_result_fn,
    clippy::tests_outside_test_module,
    reason = "integration assertions and fallible mock setup with numeric JSON fields"
)]
#[tokio::test]
async fn ownership_rejects_changed_thread_on_reply_page() -> TestResult {
    let server = MockServer::start().await;
    let host = review_host(&server, false).await?;
    let node = thread(
        "owned",
        false,
        &connection(
            vec![comment("root", "Bot", 77, BLOCKER, None)],
            2,
            Some("next"),
        ),
    );
    inventory(&server, None, threads(vec![node], 1, None), 1).await;
    let changed = thread(
        "owned",
        true,
        &connection(
            vec![comment("reply", "User", 1, "yes", Some("root"))],
            2,
            None,
        ),
    );
    graphql(
        &server,
        "query ThreadComments",
        json!({"id":"owned","after":"next"}),
        json!({"data":{"node":changed}}),
        1,
    )
    .await;
    let err = host
        .unresolved_owned_review_threads("o", "r", 5)
        .await
        .err()
        .ok_or("resolved thread")?;
    assert!(err.message().contains("thread changed"), "{err}");
    Ok(())
}

#[expect(
    clippy::panic_in_result_fn,
    clippy::default_numeric_fallback,
    clippy::tests_outside_test_module,
    reason = "integration assertions and fallible mock setup with numeric JSON fields"
)]
#[tokio::test]

async fn ownership_omits_invalid_original_and_current_coordinates() -> TestResult {
    let server = MockServer::start().await;
    let host = review_host(&server, false).await?;
    let mut nodes = Vec::new();
    for (id, oid, start) in [
        ("short", "a".repeat(39), 1),
        ("invalid", "x".repeat(40), 1),
        ("zero", "a".repeat(40), 0),
    ] {
        let mut root = comment("root", "Bot", 77, BLOCKER, None);
        root.as_object_mut().ok_or("root")?.extend([
            ("originalCommit".to_owned(), json!({"oid":oid})),
            ("originalLine".to_owned(), json!(3)),
            ("path".to_owned(), json!("src/lib.rs")),
        ]);
        let mut node = historical_range(id, &connection(vec![root], 1, None), start);
        *node.get_mut("startLine").ok_or("start")? = json!(0);
        nodes.push(node);
    }
    inventory(&server, None, threads(nodes, 3, None), 1).await;
    let owned = host.unresolved_owned_review_threads("o", "r", 5).await?;
    assert_eq!(owned.len(), 3);
    assert!(owned
        .iter()
        .all(|row| row.anchor.is_none() && row.historical_anchor.is_none()));
    Ok(())
}
