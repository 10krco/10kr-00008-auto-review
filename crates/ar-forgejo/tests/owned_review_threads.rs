//! Strict bot-owned review thread inventory and mutation over Forgejo REST.

#[cfg(test)]
#[expect(
    clippy::default_numeric_fallback,
    clippy::indexing_slicing,
    reason = "Wiremock JSON fixtures use small JSON numbers and known object keys"
)]
mod tests {
    use ar_forge::{DiffSide, OwnedReviewThread, ReviewHost, ReviewThreadAnchor};
    use ar_forgejo::Client;
    use core::slice;
    use serde_json::{json, Value};
    use wiremock::matchers::{body_json, header, method, path, query_param};
    use wiremock::{Mock, MockServer, ResponseTemplate};

    const REVIEWS: &str = "/api/v1/repos/acme/demo/pulls/7/reviews";
    const RESOLVE: &str = "/api/v1/repos/acme/demo/pulls/comments/10/resolve";
    const FINDING: &str = "\u{1f534} **Error:** (blocking) Unchecked index";
    #[tokio::test]
    async fn addressed_advisory_requires_every_finding_on_a_shared_bot_thread() {
        let edited = "\u{2705} **Addressed in deadbeef**\n\nadvisory";
        for (id, author, first, second, allowed) in [
            (10, 42, "advisory", edited, false),
            (11, 42, edited, "advisory", false),
            (10, 42, edited, "advisory", false),
            (11, 42, "advisory", edited, false),
            (11, 51, edited, edited, false),
            (10, 42, edited, edited, true),
            (11, 42, edited, edited, true),
        ] {
            let (server, client) = setup("18.0.0", json!({"id":42,"login":"actual-bot"})).await;
            let mut note = root();
            note["user"]["id"] = json!(author);
            note["body"] = json!(first);
            let mut other = comment(1, 11, 42, 8, "2026-11-20T00:00:01Z");
            other["body"] = json!(second);
            let mut human = comment(1, 12, 51, 8, "2026-11-20T00:00:02Z");
            human["body"] = json!("Human discussion");
            reviews(
                &server,
                "1",
                ResponseTemplate::new(200)
                    .insert_header("x-total-count", "1")
                    .set_body_json(json!([{"id":1,"comments_count":3}])),
            )
            .await;
            review_comments(&server, 1, json!([note, other, human])).await;
            note["resolver"] = json!({"id":42});
            Mock::given(method("POST"))
                .and(path(RESOLVE))
                .respond_with(ResponseTemplate::new(200).set_body_json(note))
                .expect(u64::from(allowed))
                .mount(&server)
                .await;
            assert_eq!(
                client
                    .resolve_review_thread("acme", "demo", 7, id, Some(1))
                    .await
                    .is_ok(),
                allowed
            );
        }
    }

    #[tokio::test]
    #[expect(clippy::expect_used, reason = "public thread operation results")]
    async fn addressed_advisory_uses_only_v18_threads() {
        let body = "\u{2705} Addressed in deadbeef";
        let (old, v17) = setup("17.0.0", json!({"id":42})).await;
        forbid_writes(&old).await;
        v17.reply_to_review_comment("acme", "demo", 7, 10, body)
            .await
            .expect_err("no replies");
        v17.resolve_review_thread("acme", "demo", 7, 10, Some(1))
            .await
            .expect_err("no resolution");

        let (server, client) = setup("18.0.0", json!({"id":42,"login":"actual-bot"})).await;
        Mock::given(method("POST"))
            .and(path("/api/v1/repos/acme/demo/pulls/7/comments/10/replies"))
            .and(body_json(json!({"body":body})))
            .respond_with(ResponseTemplate::new(201).set_body_json(json!({"id":11})))
            .expect(1)
            .mount(&server)
            .await;
        let mut note = root();
        note["body"] = json!("advisory");
        reviews(
            &server,
            "1",
            ResponseTemplate::new(200)
                .insert_header("x-total-count", "2")
                .set_body_json(json!([{"id":2,"comments_count":1},{"id":1,"comments_count":2}])),
        )
        .await;
        let mut reply = comment(1, 11, 42, 8, "2026-11-20T00:00:01Z");
        reply["body"] = json!(body);
        review_comments(&server, 1, json!([note, reply])).await;
        Mock::given(method("POST"))
            .and(path(RESOLVE))
            .respond_with(ResponseTemplate::new(403))
            .expect(0)
            .mount(&server)
            .await;
        client
            .reply_to_review_comment("acme", "demo", 7, 10, body)
            .await
            .expect("reply");
        client
            .resolve_review_thread("acme", "demo", 7, 10, Some(1))
            .await
            .expect_err("target no longer has the addressed edit");
    }

    #[tokio::test]
    #[expect(
        clippy::expect_used,
        reason = "require both public listings to include the next review"
    )]
    async fn review_listings_continue_after_a_full_page_without_fetching_api_settings() {
        let (server, client) = setup("15.0.0", json!({})).await;
        let full: Vec<_> = (1..=50).map(|id| json!({"id":id})).collect();
        for (page, rows) in [("1", json!(full)), ("2", json!([{"id":51}]))] {
            reviews(
                &server,
                page,
                ResponseTemplate::new(200)
                    .insert_header("x-total-count", "51")
                    .set_body_json(rows),
            )
            .await;
        }
        let regular = ReviewHost::list_pull_reviews(&client, "acme", "demo", 7)
            .await
            .expect("display listing");
        let update = client
            .list_pull_reviews_for_update("acme", "demo", 7)
            .await
            .expect("submission inventory");
        for rows in [regular, update] {
            assert!(rows.iter().map(|row| row.id).eq(1..=51));
        }
    }

    async fn page_limit(server: &MockServer, limit: usize) {
        Mock::given(method("GET"))
            .and(path("/api/v1/settings/api"))
            .respond_with(
                ResponseTemplate::new(200).set_body_json(json!({"max_response_items":limit})),
            )
            .mount(server)
            .await;
    }

    #[tokio::test]
    #[expect(
        clippy::expect_used,
        reason = "require all visible reviews through the last allowed page"
    )]
    async fn pending_reviews_can_hide_every_row_except_the_last_allowed_page() {
        let (server, client) = setup("15.0.0", json!({})).await;
        page_limit(&server, 1).await;
        reviews(
            &server,
            "100",
            ResponseTemplate::new(200)
                .insert_header("x-total-count", "100")
                .set_body_json(json!([{"id":100}])),
        )
        .await;
        Mock::given(method("GET"))
            .and(path(REVIEWS))
            .respond_with(
                ResponseTemplate::new(200)
                    .insert_header("x-total-count", "100")
                    .set_body_json(json!([])),
            )
            .with_priority(10)
            .expect(99)
            .mount(&server)
            .await;
        let rows = client
            .list_pull_reviews_for_update("acme", "demo", 7)
            .await
            .expect("total includes hidden pending reviews");
        assert!(rows.iter().map(|row| row.id).eq([100]));
    }

    #[tokio::test]
    #[expect(
        clippy::expect_used,
        reason = "reject oversized inventories before requesting another page"
    )]
    async fn submission_inventory_rejects_oversized_pages_and_excessive_page_counts() {
        let oversized: Vec<_> = (1..=51).map(|id| json!({"id":id})).collect();
        for (limit, count, rows) in [
            (50, "51", json!(oversized)),
            (1, "3", json!([{"id":1},{"id":2}])),
            (1, "101", json!([])),
        ] {
            let (server, client) = setup("15.0.0", json!({})).await;
            page_limit(&server, limit).await;
            reviews(
                &server,
                "1",
                ResponseTemplate::new(200)
                    .insert_header("x-total-count", count)
                    .set_body_json(rows),
            )
            .await;
            let error = client
                .list_pull_reviews_for_update("acme", "demo", 7)
                .await
                .expect_err("inventory exceeds a pagination limit");
            assert_eq!(
                error.message(),
                "incomplete Forgejo review inventory",
                "total {count}"
            );
        }
    }

    #[tokio::test]
    #[expect(
        clippy::expect_used,
        reason = "distinguish invalid links from an unmocked page"
    )]
    async fn submission_inventory_rejects_inconsistent_page_links() {
        for links in [
            "<?page=3>; rel=\"next\", <?page=3>; rel=\"last\"",
            "<?page=2>; rel=\"next\", <?page=1>; rel=\"last\"",
            "<?page=2>; rel=\"next\", <?page=101>; rel=\"last\"",
            "<?page=2>; rel=\"last\"",
        ] {
            let (server, client) = setup("16.0.0", json!({})).await;
            reviews(
                &server,
                "1",
                ResponseTemplate::new(200)
                    .insert_header("Link", links)
                    .set_body_json(json!([{"id":1}])),
            )
            .await;
            let error = client
                .list_pull_reviews_for_update("acme", "demo", 7)
                .await
                .expect_err("cannot verify the next page");
            assert_eq!(
                error.message(),
                "incomplete Forgejo review inventory",
                "{links}"
            );
        }
    }

    #[tokio::test]
    #[expect(clippy::expect_used, reason = "assert public host response")]
    async fn inline_review_comments_reject_ambiguous_empty_page() {
        let (server, client) = setup("15.0.0", json!({})).await;
        // A pending review can be hidden after pagination, leaving an empty first page.
        for (page, rows) in [
            ("1", json!([])),
            ("2", json!([{"id":51,"comments_count":1}])),
        ] {
            reviews(
                &server,
                page,
                ResponseTemplate::new(200).set_body_json(rows),
            )
            .await;
        }
        client
            .list_inline_review_comments("acme", "demo", 7)
            .await
            .expect_err("cannot prove the inventory is complete");
    }

    #[tokio::test]
    #[expect(clippy::expect_used, reason = "assert public host response")]
    async fn inline_review_comments_follow_clamped_review_pages() {
        let (server, client) = setup("16.0.0", json!({})).await;
        for (page, id, count, links) in [
            ("1", 1, 1, "<https://example.test/reviews?page=2>; rel=\"next\", <https://example.test/reviews?page=2>; rel=\"last\""),
            ("2", 2, 2, "<https://example.test/reviews?page=1>; rel=\"prev\", <https://example.test/reviews?page=2>; rel=\"last\""),
        ] {
            reviews(
                &server,
                page,
                ResponseTemplate::new(200)
                    .insert_header("x-total-count", "2")
                    .insert_header("Link", links)
                    .set_body_json(json!([{"id":id, "comments_count":count}])),
            )
            .await;
        }
        let mut range = root();
        range["extra_lines_count"] = json!(2);
        range["resolver"] = json!({"id":51});
        review_comments(&server, 1, json!([range])).await;
        review_comments(
            &server,
            2,
            json!([{
                "id":11, "user":{"login":"human"}, "path":"src/lib.rs", "position":0, "original_position":8, "extra_lines_count":0, "body":"reply"
            },{
                "id":12, "path":"src/lib.rs", "position":0, "original_position":0, "body":"file comment"
            }]),
        )
        .await;
        let rows = client
            .list_inline_review_comments("acme", "demo", 7)
            .await
            .expect("inventory");
        assert_eq!(rows.len(), 3);
        assert_eq!(rows[2].line, None);
        assert_eq!(rows[2].side, None);
        let first = &rows[0];
        let second = &rows[1];
        assert_eq!(first.id, 10);
        assert_eq!(first.path, "src/lib.rs");
        assert_eq!(first.body, FINDING);
        assert_eq!(first.author, "mentions-only");
        assert_eq!(first.line, Some(8));
        assert_eq!(first.line_end, Some(10));
        assert_eq!(first.review_id, Some(1));
        assert_eq!(first.in_reply_to, None);
        assert_eq!(first.resolved, Some(true));
        assert_eq!(second.author, "human");
        assert_eq!(second.path, first.path);
        assert_eq!(second.line, first.line);
        assert_eq!(first.side, Some(DiffSide::New));
        assert_eq!(second.side, Some(DiffSide::Old));
        assert_eq!(second.line_end, None);
        assert_eq!(second.review_id, Some(2));
        assert_eq!(second.resolved, Some(false));
    }

    #[expect(clippy::expect_used, reason = "failed mock setup should fail the test")]
    async fn setup(version: &str, user: Value) -> (MockServer, Client) {
        let server = MockServer::start().await;
        for (endpoint, body) in [("version", json!({"version": version})), ("user", user)] {
            Mock::given(method("GET"))
                .and(path(format!("/api/v1/{endpoint}")))
                .and(header("Authorization", "token tok"))
                .respond_with(ResponseTemplate::new(200).set_body_json(body))
                .mount(&server)
                .await;
        }
        let client = Client::new(&server.uri(), "tok")
            .expect("client")
            .with_bot_login("mentions-only");
        (server, client)
    }

    async fn reviews(server: &MockServer, page: &str, response: ResponseTemplate) {
        Mock::given(method("GET"))
            .and(path(REVIEWS))
            .and(query_param("page", page))
            .and(query_param("limit", "50"))
            .respond_with(response)
            .mount(server)
            .await;
    }

    async fn review_comments(server: &MockServer, review_id: u64, rows: Value) {
        Mock::given(method("GET"))
            .and(path(format!("{REVIEWS}/{review_id}/comments")))
            .and(|request: &wiremock::Request| request.url.query().is_none())
            .respond_with(ResponseTemplate::new(200).set_body_json(rows))
            .expect(1)
            .mount(server)
            .await;
    }

    fn comment(review: u64, id: u64, author: u64, line: i64, date: &str) -> Value {
        json!({
            "id": id, "user": {"id": author, "login": "mentions-only"},
            "body": FINDING, "created_at": date, "pull_request_review_id": review,
            "path": "src/lib.rs", "position": line.max(0),
            "original_position": line.saturating_neg().max(0), "resolver": null
        })
    }

    fn root() -> Value {
        comment(1, 10, 42, 8, "2026-11-20T00:00:00Z")
    }

    async fn forbid_writes(server: &MockServer) {
        for verb in ["POST", "PATCH"] {
            Mock::given(method(verb))
                .respond_with(ResponseTemplate::new(500))
                .expect(0)
                .mount(server)
                .await;
        }
    }

    #[tokio::test]
    #[expect(clippy::expect_used, reason = "require the complete conversation")]
    async fn thread_order_uses_utc_seconds_then_comment_ids_across_calendar_boundaries() {
        for (previous, today) in [
            ("1900-02-28", "1900-03-01"),
            ("2000-02-29", "2000-03-01"),
            ("2024-02-29", "2024-03-01"),
            ("1900-12-31", "1901-01-01"),
            ("2000-12-31", "2001-01-01"),
            ("2024-12-31", "2025-01-01"),
        ] {
            let (server, client) = setup("18.0.0", json!({"id":42})).await;
            reviews(
                &server,
                "1",
                ResponseTemplate::new(200)
                    .insert_header("X-Total-Count", "1")
                    .set_body_json(json!([{"id":1, "comments_count":4}])),
            )
            .await;
            // IDs 10, 11 and 12 denote the same instant. The smallest ID is one second later.
            let mut rows = Vec::new();
            for (id, time, body) in [
                (9, format!("{today}T00:01:00Z"), "later"),
                (12, format!("{today}T23:59:59+23:59"), "east"),
                (11, format!("{previous}T00:01:59-23:59"), "west"),
            ] {
                let mut reply = comment(1, id, 51, 8, &time);
                reply["body"] = json!(body);
                rows.push(reply);
            }
            rows.push(comment(1, 10, 42, 8, &format!("{today}T00:00:59Z")));
            review_comments(&server, 1, json!(rows)).await;

            let threads = client
                .unresolved_owned_review_threads("acme", "demo", 7)
                .await
                .expect("valid calendar boundary");
            assert_eq!(threads.len(), 1, "{today}");
            assert_eq!(threads[0].id, "10", "{today}");
            assert_eq!(threads[0].replies, ["west", "east", "later"], "{today}");
        }
    }

    #[tokio::test]
    async fn invalid_comment_timestamps_fail_the_whole_inventory() {
        for time in [
            "0000-01-01T00:00:00Z",
            "2024-00-01T00:00:00Z",
            "2024-13-01T00:00:00Z",
            "2024-01-00T00:00:00Z",
            "2024-04-31T00:00:00Z",
            "1900-02-29T00:00:00Z",
            "2023-02-29T00:00:00Z",
            "2024-01-01T24:00:00Z",
            "2024-01-01T00:60:00Z",
            "2024-01-01T00:00:60Z",
            "2024-01-01T00:00:00+24:00",
            "2024-01-01T00:00:00-00:60",
        ] {
            let (server, client) = setup("18.0.0", json!({"id":42})).await;
            reviews(
                &server,
                "1",
                ResponseTemplate::new(200)
                    .insert_header("X-Total-Count", "1")
                    .set_body_json(json!([{"id":1, "comments_count":2}])),
            )
            .await;
            review_comments(&server, 1, json!([root(), comment(1, 11, 51, 9, time)])).await;
            let inventory = client
                .unresolved_owned_review_threads("acme", "demo", 7)
                .await;
            assert!(inventory.is_err(), "accepted {time}");
        }
    }

    #[tokio::test]
    #[expect(
        clippy::expect_used,
        reason = "require a verified inventory before asserting roots"
    )]
    async fn inventories_later_reviews_and_only_bot_roots_by_signed_anchor() {
        let (server, client) = setup("18.0.0", json!({"id":42, "login":"actual-bot"})).await;
        // An instance may clamp the requested page size below 50.
        for (page, rows) in [
            (
                "1",
                json!([{"id":1, "comments_count":5, "commit_id":"head"}]),
            ),
            (
                "2",
                json!([{"id":2, "comments_count":2, "commit_id":"head"}]),
            ),
            ("3", json!([])),
        ] {
            reviews(
                &server,
                page,
                ResponseTemplate::new(200).set_body_json(rows),
            )
            .await;
        }
        let mut reply = comment(1, 6, 51, 8, "2026-11-20T02:00:01+02:00");
        reply["body"] = json!("Human reply to bot root");
        let mut anchored = root();
        anchored["commit_id"] = json!("head");
        let mut blamed = comment(1, 13, 42, 12, "2026-11-20T00:00:00Z");
        blamed["commit_id"] = json!("earlier-commit");
        let mut old_side = comment(2, 20, 42, -8, "2026-11-20T00:00:00Z");
        old_side["commit_id"] = json!("head");
        let mut resolved = comment(2, 21, 42, 14, "2026-11-20T00:00:00Z");
        resolved["resolver"] = json!({"id":51});
        review_comments(
            &server,
            1,
            json!([
                reply,
                anchored,
                blamed,
                comment(1, 11, 51, -8, "2026-11-20T00:00:00Z"),
                comment(1, 12, 42, -8, "2026-11-20T00:00:00Z")
            ]),
        )
        .await;
        review_comments(&server, 2, json!([old_side, resolved])).await;
        forbid_writes(&server).await;

        let threads = client
            .unresolved_owned_review_threads("acme", "demo", 7)
            .await
            .expect("strict inventory using the PAT user ID");
        assert_eq!(threads.len(), 3);
        assert!(threads.iter().any(|thread| thread.id == "10"
            && thread.replies == ["Human reply to bot root"]
            && thread.anchor == Some(ReviewThreadAnchor::new_side("head".to_owned(), 8))
            && thread.historical_anchor
                == Some(ReviewThreadAnchor::new_side("head".to_owned(), 8))));
        for id in ["13", "20"] {
            assert!(threads.iter().any(|thread| thread.id == id
                && thread.replies.is_empty()
                && thread.anchor.is_none()
                && thread.historical_anchor.is_none()));
        }
    }

    #[tokio::test]
    #[expect(clippy::expect_used, reason = "require the exact grouped snapshot")]
    async fn inventories_and_resolves_all_blockers_at_one_native_anchor() {
        let (server, client) = setup("18.0.0", json!({"id":42})).await;
        let second =
            "\u{1f534} **Error:** (blocking) Missing input validation\n\nValidate before parsing.";
        let mut blocker = comment(1, 11, 42, 8, "2026-11-20T00:00:00Z");
        blocker["body"] = json!(second);
        let mut human = comment(1, 12, 51, 8, "2026-11-20T00:00:00Z");
        human["body"] = json!("Human discussion");
        let addressed = format!("\u{2705} **Addressed in deadbeef**\n\n{FINDING}");
        let mut edited = root();
        edited["body"] = json!(addressed);
        let mut duplicate = comment(1, 13, 42, 8, "2026-11-20T00:00:00Z");
        duplicate["body"] = json!(addressed);
        reviews(
            &server,
            "1",
            ResponseTemplate::new(200)
                .insert_header("X-Total-Count", "1")
                .set_body_json(json!([{"id":1, "comments_count":4}])),
        )
        .await;
        Mock::given(method("GET"))
            .and(path(format!("{REVIEWS}/1/comments")))
            .respond_with(
                ResponseTemplate::new(200)
                    .set_body_json(json!([blocker, human, duplicate, edited])),
            )
            .expect(3)
            .mount(&server)
            .await;
        let mut resolved = edited;
        resolved["resolver"] = json!({"id":42});
        Mock::given(method("POST"))
            .and(path(RESOLVE))
            .respond_with(ResponseTemplate::new(200).set_body_json(resolved))
            .expect(1)
            .mount(&server)
            .await;

        let threads = client
            .unresolved_owned_review_threads("acme", "demo", 7)
            .await
            .expect("inventory the native conversation");
        let mut expected = OwnedReviewThread::new(
            "10".to_owned(),
            "src/lib.rs".to_owned(),
            addressed.clone(),
            vec!["Human discussion".to_owned()],
        );
        expected.additional_findings.push(second.to_owned());
        assert_eq!(threads.as_slice(), slice::from_ref(&expected));

        let mut stale = expected.clone();
        stale.additional_findings.clear();
        stale.replies.insert(0, second.to_owned());
        stale.replies.push(FINDING.to_owned());
        client
            .resolve_owned_review_thread("acme", "demo", 7, &stale)
            .await
            .expect_err("assessing only the root is not the same snapshot");
        client
            .resolve_owned_review_thread("acme", "demo", 7, &expected)
            .await
            .expect("resolve the real root using the complete snapshot");
    }

    #[tokio::test]
    #[expect(clippy::expect_used, reason = "require the complete grouped inventory")]
    async fn grouped_anchor_requires_a_representable_new_line_and_a_shared_head() {
        for (line, other_commit, anchor) in [
            (
                8,
                "head",
                Some(ReviewThreadAnchor::new_side("head".to_owned(), 8)),
            ),
            (8, "other", None),
            (-8, "head", None),
            (1 << 32, "head", None),
        ] {
            let (server, client) = setup("18.0.0", json!({"id":42})).await;
            reviews(
                &server,
                "1",
                ResponseTemplate::new(200)
                    .insert_header("X-Total-Count", "1")
                    .set_body_json(json!([{"id":1, "comments_count":2, "commit_id":"head"}])),
            )
            .await;
            let mut first = comment(1, 10, 42, line, "2026-11-20T00:00:00Z");
            first["commit_id"] = json!("head");
            let mut second = comment(1, 11, 42, line, "2026-11-20T00:00:01Z");
            second["commit_id"] = json!(other_commit);
            let blocker = format!("{FINDING}\n\nAdditional finding");
            second["body"] = json!(blocker);
            review_comments(&server, 1, json!([first, second])).await;

            let threads = client
                .unresolved_owned_review_threads("acme", "demo", 7)
                .await
                .expect("two blockers at one anchor");
            assert_eq!(threads.len(), 1);
            assert_eq!(threads[0].additional_findings, [blocker]);
            assert_eq!(threads[0].anchor, anchor, "{line} on {other_commit}");
            assert_eq!(
                threads[0].historical_anchor, anchor,
                "{line} on {other_commit}"
            );
        }
    }

    #[tokio::test]
    async fn strict_inventory_rejects_invalid_root_metadata() {
        for (field, value) in [
            ("pull_request_review_id", json!(2)),
            ("id", json!(0)),
            ("user", json!({"id":0})),
            ("path", json!("")),
            ("position", json!(0)),
            ("resolver", json!({"id":0})),
        ] {
            let (server, client) = setup("18.0.0", json!({"id":42})).await;
            reviews(
                &server,
                "1",
                ResponseTemplate::new(200)
                    .insert_header("X-Total-Count", "1")
                    .set_body_json(json!([{"id":1,"comments_count":1}])),
            )
            .await;
            let mut row = root();
            row[field] = value;
            review_comments(&server, 1, json!([row])).await;
            let inventory = client
                .unresolved_owned_review_threads("acme", "demo", 7)
                .await;
            assert!(inventory.is_err(), "accepted invalid {field}");
        }
    }

    #[tokio::test]
    #[expect(
        clippy::expect_used,
        reason = "distinguish invalid pagination from a failed comment fetch"
    )]
    async fn strict_inventory_checks_review_ids_and_reported_totals_before_fetching_comments() {
        for (count, rows) in [
            ("1", json!([{"id":0, "comments_count":0}])),
            ("1", json!([])),
            ("0", json!([{"id":1, "comments_count":0}])),
        ] {
            let (server, client) = setup("18.0.0", json!({"id":42})).await;
            reviews(
                &server,
                "1",
                ResponseTemplate::new(200)
                    .insert_header("X-Total-Count", count)
                    .set_body_json(&rows),
            )
            .await;
            let error = client
                .unresolved_owned_review_threads("acme", "demo", 7)
                .await
                .expect_err("unverified review listing");
            assert_eq!(
                error.message(),
                "incomplete Forgejo review pagination",
                "{count}: {rows}"
            );
        }
    }

    #[tokio::test]
    #[expect(clippy::expect_used, reason = "reject an unverifiable token identity")]
    async fn refuses_missing_or_zero_numeric_identity() {
        for user in [json!({"login":"mentions-only"}), json!({"id":0})] {
            let (server, client) = setup("18.0.0", user).await;
            reviews(
                &server,
                "1",
                ResponseTemplate::new(200).set_body_json(json!([])),
            )
            .await;
            forbid_writes(&server).await;
            client
                .unresolved_owned_review_threads("acme", "demo", 7)
                .await
                .expect_err("the configured login cannot stand in for the numeric ID");
        }
    }

    #[tokio::test]
    #[expect(
        clippy::expect_used,
        reason = "each incomplete snapshot must be rejected"
    )]
    async fn incomplete_review_or_comment_snapshots_are_errors() {
        for page_two in [
            ResponseTemplate::new(403),
            ResponseTemplate::new(200).set_body_json(json!([{"id":1, "comments_count":1}])),
        ] {
            let (server, client) = setup("18.0.0", json!({"id":42})).await;
            reviews(
                &server,
                "1",
                ResponseTemplate::new(200).set_body_json(json!([{"id":1, "comments_count":1}])),
            )
            .await;
            reviews(&server, "2", page_two).await;
            forbid_writes(&server).await;
            client
                .unresolved_owned_review_threads("acme", "demo", 7)
                .await
                .expect_err("failed or repeated pages are not a complete review listing");
        }
        for row in [json!({"id":1, "comments_count":2}), json!({"id":1})] {
            let (server, client) = setup("18.0.0", json!({"id":42})).await;
            reviews(
                &server,
                "1",
                ResponseTemplate::new(200)
                    .insert_header("X-Total-Count", "1")
                    .set_body_json(json!([row])),
            )
            .await;
            Mock::given(method("GET"))
                .and(path(format!("{REVIEWS}/1/comments")))
                .respond_with(ResponseTemplate::new(200).set_body_json(json!([root()])))
                .mount(&server)
                .await;
            client
                .unresolved_owned_review_threads("acme", "demo", 7)
                .await
                .expect_err("truncated or unverifiable per-review comment snapshot");
        }
    }

    #[tokio::test]
    #[expect(
        clippy::expect_used,
        reason = "assert the fixture really omits the resolver field"
    )]
    async fn missing_resolution_evidence_and_old_server_fail_closed() {
        for version in ["18.0.0", "17.0.0"] {
            let (server, client) = setup(version, json!({"id":42})).await;
            reviews(
                &server,
                "1",
                ResponseTemplate::new(200).set_body_json(json!([{"id":1, "comments_count":1}])),
            )
            .await;
            reviews(
                &server,
                "2",
                ResponseTemplate::new(200).set_body_json(json!([])),
            )
            .await;
            if version == "18.0.0" {
                let mut row = root();
                row.as_object_mut()
                    .expect("comment object")
                    .remove("resolver");
                review_comments(&server, 1, json!([row])).await;
            }
            forbid_writes(&server).await;
            client
                .unresolved_owned_review_threads("acme", "demo", 7)
                .await
                .expect_err("no native resolution evidence");
        }
    }

    #[tokio::test]
    async fn resolves_only_when_server_confirms_same_resolved_root() {
        let mut resolved = root();
        resolved["resolver"] = json!({"id":42});
        let mut wrong_root = resolved.clone();
        wrong_root["id"] = json!(11);
        for (response, success) in [
            (ResponseTemplate::new(200).set_body_json(&resolved), true),
            (ResponseTemplate::new(200).set_body_json(&wrong_root), false),
            (ResponseTemplate::new(200).set_body_json(root()), false),
            (ResponseTemplate::new(403), false),
        ] {
            let (server, client) = setup("18.0.0", json!({"id":42})).await;
            reviews(
                &server,
                "1",
                ResponseTemplate::new(200).set_body_json(json!([{"id":1, "comments_count":1}])),
            )
            .await;
            reviews(
                &server,
                "2",
                ResponseTemplate::new(200).set_body_json(json!([])),
            )
            .await;
            review_comments(&server, 1, json!([root()])).await;
            Mock::given(method("POST"))
                .and(path(RESOLVE))
                .and(header("Authorization", "token tok"))
                .respond_with(response)
                .expect(1)
                .mount(&server)
                .await;
            let target = OwnedReviewThread::new(
                "10".to_owned(),
                "src/lib.rs".to_owned(),
                FINDING.to_owned(),
                vec![],
            );
            assert_eq!(
                client
                    .resolve_owned_review_thread("acme", "demo", 7, &target)
                    .await
                    .is_ok(),
                success
            );
        }
    }

    #[tokio::test]
    #[expect(
        clippy::expect_used,
        reason = "confirm the human-root target is rejected"
    )]
    async fn refuses_to_resolve_bot_reply_to_human_thread() {
        let (server, client) = setup("18.0.0", json!({"id":42})).await;
        reviews(
            &server,
            "1",
            ResponseTemplate::new(200).set_body_json(json!([{"id":1, "comments_count":2}])),
        )
        .await;
        reviews(
            &server,
            "2",
            ResponseTemplate::new(200).set_body_json(json!([])),
        )
        .await;
        review_comments(
            &server,
            1,
            json!([root(), comment(1, 9, 99, 8, "2026-11-20T00:00:00Z")]),
        )
        .await;
        forbid_writes(&server).await;
        let target = OwnedReviewThread::new(
            "10".to_owned(),
            "src/lib.rs".to_owned(),
            FINDING.to_owned(),
            vec![],
        );
        client
            .resolve_owned_review_thread("acme", "demo", 7, &target)
            .await
            .expect_err("a bot reply does not confer ownership of a human root");
    }
}
