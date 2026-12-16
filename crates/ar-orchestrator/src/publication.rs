//! Pin PR mutations made by the review pipeline to the admitted snapshot.
use ar_forge::{
    ChangedFile, CreateReviewRequest, CreatedReview, HostError, OutcomeDiff, OwnedReviewThread,
    PrReviewComment, PullRequestSummary, PullReviewSummary, ReviewHost,
};
use ar_forgejo::CommitStatus;
use async_trait::async_trait;
use core::sync::atomic::{AtomicBool, Ordering};
use std::sync::OnceLock;

/// Read-before-write guard. The forge can still change the PR between the
/// check and the write; the process-local PR queue only serializes our jobs.
pub struct PublicationHost<'snapshot> {
    /// Forge client that owns the actual reads and writes.
    host: &'snapshot dyn ReviewHost,
    /// Title and body seen by the metadata gate.
    metadata: OnceLock<(String, String)>,
    /// PR state used to compute the verdict.
    snapshot: &'snapshot PullRequestSummary,
    /// Once an edit is observed, no subsequent write may succeed.
    superseded: AtomicBool,
}

impl<'snapshot> PublicationHost<'snapshot> {
    /// Check that the forge still reports the reviewed snapshot.
    pub async fn check(&self, owner: &str, repo: &str, pr_number: u64) -> Result<(), HostError> {
        if self.was_superseded() {
            return Err(HostError::new("pull request changed during review"));
        }
        let live = self.host.get_pull_request(owner, repo, pr_number).await?;
        let expected = self.snapshot;
        let (title, body) = self
            .metadata
            .get()
            .map_or((&expected.title, &expected.body), |text| (&text.0, &text.1));
        if same_admission_state(expected, &live)
            && live
                .author_login
                .eq_ignore_ascii_case(&expected.author_login)
            && live.title == *title
            && live.body == *body
        {
            Ok(())
        } else {
            self.superseded.store(true, Ordering::Relaxed);
            Err(HostError::new("pull request changed during review"))
        }
    }

    /// Start guarding writes against the snapshot admitted by the dispatcher.
    pub fn new(host: &'snapshot dyn ReviewHost, snapshot: &'snapshot PullRequestSummary) -> Self {
        Self {
            host,
            metadata: OnceLock::new(),
            snapshot,
            superseded: AtomicBool::new(false),
        }
    }

    /// Whether an earlier write guard detected an edit.
    pub fn was_superseded(&self) -> bool {
        self.superseded.load(Ordering::Relaxed)
    }
}

#[async_trait]
impl ReviewHost for PublicationHost<'_> {
    async fn bot_login(&self) -> Result<String, HostError> {
        self.host.bot_login().await
    }

    async fn capabilities(&self) -> ar_forge::HostCapabilities {
        self.host.capabilities().await
    }

    async fn create_review(
        &self,
        owner: &str,
        repo: &str,
        pr_number: u64,
        request: &CreateReviewRequest,
    ) -> Result<CreatedReview, HostError> {
        self.check(owner, repo, pr_number).await?;
        self.host
            .create_review(owner, repo, pr_number, request)
            .await
    }

    async fn dismiss_review(
        &self,
        owner: &str,
        repo: &str,
        pr_number: u64,
        review_id: u64,
        message: &str,
    ) -> Result<(), HostError> {
        self.check(owner, repo, pr_number).await?;
        self.host
            .dismiss_review(owner, repo, pr_number, review_id, message)
            .await
    }

    async fn edit_issue_comment(
        &self,
        owner: &str,
        repo: &str,
        comment_id: u64,
        body: &str,
    ) -> Result<(), HostError> {
        self.check(owner, repo, self.snapshot.number).await?;
        self.host
            .edit_issue_comment(owner, repo, comment_id, body)
            .await
    }

    async fn edit_review_comment(
        &self,
        owner: &str,
        repo: &str,
        comment_id: u64,
        body: &str,
    ) -> Result<(), HostError> {
        self.check(owner, repo, self.snapshot.number).await?;
        self.host
            .edit_review_comment(owner, repo, comment_id, body)
            .await
    }

    async fn file_list_may_be_capped(&self, count: usize) -> bool {
        self.host.file_list_may_be_capped(count).await
    }

    async fn get_compare_diff(
        &self,
        owner: &str,
        repo: &str,
        base: &str,
        head: &str,
    ) -> Result<String, HostError> {
        self.host.get_compare_diff(owner, repo, base, head).await
    }

    async fn get_file_content(
        &self,
        owner: &str,
        repo: &str,
        file_path: &str,
        ref_: &str,
    ) -> Result<Option<String>, HostError> {
        self.host
            .get_file_content(owner, repo, file_path, ref_)
            .await
    }

    async fn get_issue(
        &self,
        owner: &str,
        repo: &str,
        issue_number: u64,
    ) -> Result<Option<ar_forge::IssueSummary>, HostError> {
        self.host.get_issue(owner, repo, issue_number).await
    }

    async fn get_metadata_snapshot(
        &self,
        owner: &str,
        repo: &str,
        pr_number: u64,
    ) -> Result<PullRequestSummary, HostError> {
        let live = self
            .host
            .get_pull_request(owner, repo, pr_number)
            .await
            .inspect_err(|_| self.superseded.store(true, Ordering::Relaxed))?;
        self.metadata
            .get_or_init(|| (live.title.clone(), live.body.clone()));
        Ok(live)
    }

    async fn get_outcome_diff(
        &self,
        owner: &str,
        repo: &str,
        base: &str,
        head: &str,
    ) -> Result<OutcomeDiff, HostError> {
        self.host.get_outcome_diff(owner, repo, base, head).await
    }

    async fn get_pr_diff(
        &self,
        owner: &str,
        repo: &str,
        pr_number: u64,
    ) -> Result<String, HostError> {
        self.host.get_pr_diff(owner, repo, pr_number).await
    }

    async fn get_pull_request(
        &self,
        owner: &str,
        repo: &str,
        pr_number: u64,
    ) -> Result<PullRequestSummary, HostError> {
        self.host.get_pull_request(owner, repo, pr_number).await
    }

    async fn get_repository_id(&self, owner: &str, repo: &str) -> Result<u64, HostError> {
        self.host.get_repository_id(owner, repo).await
    }

    #[inline]
    async fn issue_comments_may_be_capped(&self, count: usize) -> bool {
        self.host.issue_comments_may_be_capped(count).await
    }

    async fn list_changed_files(
        &self,
        owner: &str,
        repo: &str,
        pr_number: u64,
    ) -> Result<Vec<ChangedFile>, HostError> {
        self.host.list_changed_files(owner, repo, pr_number).await
    }

    async fn list_comment_reactions(
        &self,
        owner: &str,
        repo: &str,
        comment_id: u64,
    ) -> Result<Vec<ar_forge::Reaction>, HostError> {
        self.host
            .list_comment_reactions(owner, repo, comment_id)
            .await
    }

    async fn list_inline_review_comments(
        &self,
        owner: &str,
        repo: &str,
        pr_number: u64,
    ) -> Result<Vec<ar_forge::InlineReviewComment>, HostError> {
        self.host
            .list_inline_review_comments(owner, repo, pr_number)
            .await
    }

    async fn list_pr_review_comments(
        &self,
        owner: &str,
        repo: &str,
        pr_number: u64,
    ) -> Result<Vec<PrReviewComment>, HostError> {
        self.host
            .list_pr_review_comments(owner, repo, pr_number)
            .await
    }

    async fn list_pull_review_comments(
        &self,
        owner: &str,
        repo: &str,
        pr_number: u64,
        review_id: u64,
    ) -> Result<Vec<PrReviewComment>, HostError> {
        self.host
            .list_pull_review_comments(owner, repo, pr_number, review_id)
            .await
    }

    async fn list_pull_reviews(
        &self,
        owner: &str,
        repo: &str,
        pr_number: u64,
    ) -> Result<Vec<PullReviewSummary>, HostError> {
        self.host.list_pull_reviews(owner, repo, pr_number).await
    }

    async fn list_pull_reviews_for_update(
        &self,
        owner: &str,
        repo: &str,
        pr_number: u64,
    ) -> Result<Vec<PullReviewSummary>, HostError> {
        self.host
            .list_pull_reviews_for_update(owner, repo, pr_number)
            .await
    }

    async fn post_commit_status(
        &self,
        owner: &str,
        repo: &str,
        sha: &str,
        status: &CommitStatus,
    ) -> Result<(), HostError> {
        self.host.post_commit_status(owner, repo, sha, status).await
    }

    async fn post_issue_comment(
        &self,
        owner: &str,
        repo: &str,
        issue_number: u64,
        body: &str,
    ) -> Result<u64, HostError> {
        self.check(owner, repo, issue_number).await?;
        self.host
            .post_issue_comment(owner, repo, issue_number, body)
            .await
    }

    async fn reply_to_review_comment(
        &self,
        owner: &str,
        repo: &str,
        pr_number: u64,
        comment_id: u64,
        body: &str,
    ) -> Result<(), HostError> {
        self.check(owner, repo, pr_number).await?;
        self.host
            .reply_to_review_comment(owner, repo, pr_number, comment_id, body)
            .await
    }

    async fn resolve_owned_review_thread(
        &self,
        owner: &str,
        repo: &str,
        pr_number: u64,
        thread: &OwnedReviewThread,
    ) -> Result<(), HostError> {
        self.check(owner, repo, pr_number).await?;
        self.host
            .resolve_owned_review_thread(owner, repo, pr_number, thread)
            .await
    }

    async fn resolve_review_thread(
        &self,
        owner: &str,
        repo: &str,
        pr_number: u64,
        comment_id: u64,
        review_id: Option<u64>,
    ) -> Result<(), HostError> {
        self.check(owner, repo, pr_number).await?;
        self.host
            .resolve_review_thread(owner, repo, pr_number, comment_id, review_id)
            .await
    }

    async fn unresolved_owned_review_threads(
        &self,
        owner: &str,
        repo: &str,
        pr_number: u64,
    ) -> Result<Vec<OwnedReviewThread>, HostError> {
        self.host
            .unresolved_owned_review_threads(owner, repo, pr_number)
            .await
    }

    async fn update_pull_request(
        &self,
        owner: &str,
        repo: &str,
        pr_number: u64,
        title: Option<&str>,
        body: Option<&str>,
    ) -> Result<(), HostError> {
        self.check(owner, repo, pr_number).await?;
        self.host
            .update_pull_request(owner, repo, pr_number, title, body)
            .await
    }
}

/// PR attributes that must not drift between successful admission and review.
pub fn same_admission_state(expected: &PullRequestSummary, live: &PullRequestSummary) -> bool {
    live.head.sha == expected.head.sha
        && live.head.ref_name == expected.head.ref_name
        && live.base.sha == expected.base.sha
        && live.base.ref_name == expected.base.ref_name
        && live.state == expected.state
        && live.draft == expected.draft
}

#[cfg(test)]
mod tests {
    #![expect(
        clippy::panic_in_result_fn,
        reason = "test setup errors propagate via ?, while contract violations are assertions"
    )]
    use super::PublicationHost;
    use ar_forge::{HostCapabilities, ReviewHost as _};
    use ar_github::{Client, InstallationReviewHost};
    use core::error::Error;
    use serde_json::json;
    use wiremock::matchers::{method, path, query_param};
    use wiremock::{Mock, MockServer, ResponseTemplate};

    type TestResult = Result<(), Box<dyn Error>>;

    /// Return the live PR once for admission, plus any expected write checks.
    async fn github(
        server: &MockServer,
        reads: u64,
    ) -> Result<InstallationReviewHost, Box<dyn Error>> {
        let number: u64 = 7;
        Mock::given(method("GET"))
            .and(path("/repos/o/r/pulls/7"))
            .respond_with(ResponseTemplate::new(200).set_body_json(json!({
                "number": number, "title":"live", "body":"details", "state":"open", "draft":false,
                "head":{"ref":"topic","sha":"head"}, "base":{"ref":"main","sha":"base"}
            })))
            .expect(reads)
            .mount(server)
            .await;
        Ok(InstallationReviewHost::new(
            Client::new(&server.uri(), "app-jwt")?,
            "installation-token",
        ))
    }

    #[tokio::test]
    async fn publication_preserves_features_limits_and_revision_evidence() -> TestResult {
        let server = MockServer::start().await;
        let host = github(&server, 1).await?;
        let snapshot = host.get_pull_request("o", "r", 7).await?;
        let guarded = PublicationHost::new(&host, &snapshot);
        assert_eq!(guarded.capabilities().await, HostCapabilities::all());
        for (count, capped) in [(2999, false), (3000, true)] {
            assert_eq!(guarded.file_list_may_be_capped(count).await, capped);
            assert_eq!(guarded.issue_comments_may_be_capped(count).await, capped);
        }
        Mock::given(method("GET"))
            .and(path("/repos/o/r/compare/base...head"))
            .respond_with(ResponseTemplate::new(200).set_body_string("+new line"))
            .expect(1)
            .mount(&server)
            .await;
        Mock::given(method("GET"))
            .and(path("/repos/o/r/contents/lib.rs"))
            .and(query_param("ref", "head"))
            .respond_with(ResponseTemplate::new(200).set_body_string("fn main() {}"))
            .expect(1)
            .mount(&server)
            .await;
        assert_eq!(
            guarded.get_compare_diff("o", "r", "base", "head").await?,
            "+new line"
        );
        assert_eq!(
            guarded
                .get_file_content("o", "r", "lib.rs", "head")
                .await?
                .as_deref(),
            Some("fn main() {}")
        );
        Ok(())
    }

    #[tokio::test]
    async fn publication_does_not_turn_failed_inventory_reads_into_empty_lists() -> TestResult {
        let server = MockServer::start().await;
        let host = github(&server, 1).await?;
        let snapshot = host.get_pull_request("o", "r", 7).await?;
        let guarded = PublicationHost::new(&host, &snapshot);
        for route in [
            "pulls/7/files",
            "pulls/comments/12/reactions",
            "pulls/7/reviews/9/comments",
            "pulls/7/reviews",
        ] {
            Mock::given(method("GET"))
                .and(path(format!("/repos/o/r/{route}")))
                .respond_with(ResponseTemplate::new(422))
                .expect(1)
                .mount(&server)
                .await;
        }
        guarded
            .list_changed_files("o", "r", 7)
            .await
            .err()
            .ok_or("inventory error was lost")?;
        guarded
            .list_comment_reactions("o", "r", 12)
            .await
            .err()
            .ok_or("inventory error was lost")?;
        guarded
            .list_pull_review_comments("o", "r", 7, 9)
            .await
            .err()
            .ok_or("inventory error was lost")?;
        guarded
            .list_pull_reviews("o", "r", 7)
            .await
            .err()
            .ok_or("inventory error was lost")?;
        assert!(!guarded.was_superseded());
        Ok(())
    }

    #[tokio::test]
    async fn changed_title_stops_comment_and_metadata_writes_after_one_recheck() -> TestResult {
        let server = MockServer::start().await;
        let host = github(&server, 2).await?;
        let mut snapshot = host.get_pull_request("o", "r", 7).await?;
        snapshot.title = "earlier".into();
        let guarded = PublicationHost::new(&host, &snapshot);
        assert!(guarded
            .edit_review_comment("o", "r", 12, "edit")
            .await
            .is_err());
        assert!(guarded.was_superseded());
        assert!(guarded
            .reply_to_review_comment("o", "r", 7, 12, "reply")
            .await
            .is_err());
        assert!(guarded
            .resolve_review_thread("o", "r", 7, 12, Some(9))
            .await
            .is_err());
        assert!(guarded
            .update_pull_request("o", "r", 7, Some("new"), None)
            .await
            .is_err());
        assert_eq!(
            server.received_requests().await.ok_or("request log")?.len(),
            2
        );
        Ok(())
    }
}
