//! GitHub CI progress across check-run and status pages.

#[cfg(test)]
#[expect(
    clippy::default_numeric_fallback,
    reason = "counts here are untyped JSON wire values"
)]
#[expect(
    clippy::panic_in_result_fn,
    reason = "request errors propagate with ?, assertions report unexpected progress"
)]
mod tests {
    use ar_github::{CheckProgress, Client, Error};
    use serde_json::{json, Value};
    use wiremock::matchers::{header, method, path, query_param};
    use wiremock::{Mock, MockServer, ResponseTemplate};

    async fn page(server: &MockServer, kind: &str, number: &str, data: Value) {
        Mock::given(method("GET"))
            .and(path(format!("/repos/o/r/commits/head/{kind}")))
            .and(header("authorization", "Bearer token"))
            .and(query_param("page", number))
            .and(query_param("per_page", "100"))
            .respond_with(ResponseTemplate::new(200).set_body_json(data))
            .expect(1)
            .mount(server)
            .await;
    }

    #[tokio::test]
    async fn combines_checks_with_newest_status_per_context() -> Result<(), Error> {
        let server = MockServer::start().await;
        page(
            &server,
            "check-runs",
            "1",
            json!({"total_count":4,"check_runs":[
            {"name":"AUTO_review","status":"queued"},
            {"name":"Lint","status":"completed","conclusion":"neutral"}
            ]}),
        )
        .await;
        page(
            &server,
            "check-runs",
            "2",
            json!({"total_count":4,"check_runs":[
            {"name":"Test","status":"completed","conclusion":"timed_out"},
            {"name":"Docs","status":"in_progress"}
            ]}),
        )
        .await;
        let mut newest = vec![json!({"context":"Auto_Review","state":"pending"}); 99];
        newest.push(json!({"context":"Build","state":"success"}));
        page(&server, "statuses", "1", json!(newest)).await;
        page(
            &server,
            "statuses",
            "2",
            json!([
            {"context":"build","state":"failure"},
            {"context":"Audit","state":"error"},
            {"context":"Deploy","state":"pending"}
            ]),
        )
        .await;
        let client = Client::new(&server.uri(), "jwt")?;
        assert_eq!(
            client.check_progress("o", "r", "head", "token").await?,
            [
                ("Build".into(), CheckProgress::Passed),
                ("Audit".into(), CheckProgress::Complete),
                ("Deploy".into(), CheckProgress::Pending),
                ("Lint".into(), CheckProgress::Passed),
                ("Test".into(), CheckProgress::Complete),
                ("Docs".into(), CheckProgress::Pending)
            ]
        );
        Ok(())
    }

    #[tokio::test]
    async fn rejects_inconsistent_check_pages_before_reading_statuses() -> Result<(), Error> {
        let queued = json!({"name":"Test","status":"queued"});
        for (total, runs) in [
            (3, vec![&queued, &queued]),
            (2, vec![]),
            (2, vec![&queued, &queued]),
        ] {
            let server = MockServer::start().await;
            page(
                &server,
                "check-runs",
                "1",
                json!({"total_count":2,"check_runs":[queued]}),
            )
            .await;
            page(
                &server,
                "check-runs",
                "2",
                json!({"total_count":total,"check_runs":runs}),
            )
            .await;
            let client = Client::new(&server.uri(), "jwt")?;
            assert!(matches!(
                client.check_progress("o", "r", "head", "token").await,
                Err(Error::IncompleteChecks)
            ));
        }
        Ok(())
    }
}
