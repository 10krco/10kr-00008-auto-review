//! Reconstruct the latest bot review and clear a superseded change request.
use ar_forge::{HostError, PullRequestSummary, PullReviewSummary, ReviewHost};
use sha2::{Digest as _, Sha256};

/// A policy approval acknowledges an existing recommendation. It does not
/// replace that review or survive its dismissal as independent evidence.
pub const CHAT_APPROVAL_RECEIPT: &str = "Approved on request under the base branch policy.";

/// Suffix generated on the first verdict line, before any review narrative.
#[expect(
    clippy::pub_with_shorthand,
    reason = "rustfmt normalizes restricted visibility"
)]
pub(super) const FAILED_METADATA: &str = " The pre-merge PR metadata check also requires changes.";

/// Positive evidence from the original review, independent of the metadata gate.
#[expect(
    clippy::pub_with_shorthand,
    reason = "rustfmt normalizes restricted visibility"
)]
pub(super) const CODE_READY: &str = " Code review eligible.";

/// The latest decision by the configured bot, or latest comment if no decision exists.
#[derive(Debug)]
#[non_exhaustive]
pub struct BotReviewState {
    /// Advisory count retained for policy re-evaluation.
    pub advisory: usize,
    /// The original review could recommend approval apart from PR metadata.
    pub code_ready: bool,
    /// Inline Error comments for chat's override summary.
    pub error_findings: Vec<String>,
    /// Host-normalized review state.
    pub event: String,
    /// Includes file-level blockers in the review summary.
    pub has_error_findings: bool,
    /// The review reports a failed PR metadata check.
    pub metadata_failed: bool,
    /// Notes within the advisory count.
    pub notes: usize,
    /// Host review identifier.
    pub review_id: u64,
    /// Line count for a previously reviewed increment, if applicable.
    pub reviewed_delta_lines: Option<u64>,
}

/// Whether the host accepted a dismissal.
#[derive(Debug, PartialEq, Eq)]
pub enum Cleared {
    /// The bot's latest change request was dismissed.
    Dismissed,
    /// The assessed change request is no longer the latest blocking decision.
    Unchanged,
}

/// Only an explicitly refused dismissal of a confirmed request permits a clearing approval.
#[expect(
    clippy::pub_with_shorthand,
    reason = "rustfmt normalizes restricted visibility"
)]
pub(super) enum DismissFailure {
    /// The host explicitly denied dismissal.
    Refused(HostError),
    /// Could not confirm a prior request or the outcome of a write.
    Unconfirmed(HostError),
}

/// Recommendation recorded by the latest bot review on one revision.
#[derive(Debug, PartialEq, Eq)]
#[non_exhaustive]
pub enum RecordedRecommendation {
    /// A negative recommendation, including the recorded reasons.
    Declined(String),
    /// ID of the submitted review that recorded Ready.
    Ready(u64),
}

/// Lookup and dismissal errors are separate from review submission.
pub type DismissError = HostError;

/// Dismiss only a superseded change request by the trusted bot login.
/// Pass the review ID assessed for this run. A later bot decision invalidates it.
///
/// # Errors
///
/// Lookup or dismissal can fail independently of review submission. The
/// caller decides how to handle refusal without failing the new review.
#[inline]
pub async fn clear_stale_change_request(
    host: &dyn ReviewHost,
    owner: &str,
    repo: &str,
    pr: u64,
    assessed_review_id: u64,
    head_sha: &str,
) -> Result<Cleared, DismissError> {
    try_dismiss(host, owner, repo, pr, assessed_review_id, head_sha)
        .await
        .map_err(|failure| match failure {
            DismissFailure::Unconfirmed(error) | DismissFailure::Refused(error) => error,
        })
}

/// Distinguish lookup failures from an attempted dismissal.
#[expect(
    clippy::pub_with_shorthand,
    reason = "rustfmt normalizes restricted visibility"
)]
pub(super) async fn try_dismiss(
    host: &dyn ReviewHost,
    owner: &str,
    repo: &str,
    pr: u64,
    assessed_review_id: u64,
    head_sha: &str,
) -> Result<Cleared, DismissFailure> {
    let bot_login = host
        .bot_login()
        .await
        .inspect_err(|_| {
            tracing::warn!(
                owner,
                repo,
                pr,
                "could not identify bot for review dismissal"
            );
        })
        .map_err(DismissFailure::Unconfirmed)?;
    let reviews = host
        .list_pull_reviews_for_update(owner, repo, pr)
        .await
        .inspect_err(|_| {
            tracing::warn!(owner, repo, pr, "could not look up stale change request");
        })
        .map_err(DismissFailure::Unconfirmed)?;
    let Some(review) = latest_bot_review(&reviews, &bot_login) else {
        return Ok(Cleared::Unchanged);
    };
    if review.id != assessed_review_id || !review.state.eq_ignore_ascii_case("REQUEST_CHANGES") {
        return Ok(Cleared::Unchanged);
    }
    let message = format!("Superseded by review of {head_sha}.");
    host.dismiss_review(owner, repo, pr, review.id, &message)
        .await
        .inspect_err(|_| {
            tracing::warn!(
                owner,
                repo,
                pr,
                review_id = review.id,
                "could not dismiss stale change request"
            );
        })
        .map_err(|error| {
            if error.dismissal_refused() {
                DismissFailure::Refused(error)
            } else {
                DismissFailure::Unconfirmed(error)
            }
        })?;
    Ok(Cleared::Dismissed)
}

/// Match before ordering. A later human review does not supersede the bot's.
#[expect(
    clippy::pub_with_shorthand,
    reason = "rustfmt normalizes restricted visibility"
)]
pub(super) fn latest_bot_review(
    reviews: &[PullReviewSummary],
    bot_login: &str,
) -> Option<PullReviewSummary> {
    let mut latest = latest_bot_entry(reviews, bot_login).cloned();
    if let Some(review) = latest.as_mut().filter(|review| review.dismissed) {
        review.state = "DISMISSED".into();
    }
    latest
}

/// Rank decisions before comments, including dismissed decisions.
fn latest_bot_entry<'reviews>(
    reviews: &'reviews [PullReviewSummary],
    bot_login: &str,
) -> Option<&'reviews PullReviewSummary> {
    if bot_login.trim().is_empty() {
        return None;
    }
    reviews
        .iter()
        .filter(|candidate| candidate.user.login.eq_ignore_ascii_case(bot_login))
        // A comment, draft or review request does not withdraw a submitted decision.
        .max_by_key(|candidate| {
            let decision = !candidate.state.eq_ignore_ascii_case("COMMENT")
                && !candidate.state.eq_ignore_ascii_case("PENDING")
                && !candidate.state.eq_ignore_ascii_case("REQUEST_REVIEW");
            (decision, candidate.id)
        })
}

/// Only for publication, a later comment can supersede a dismissed decision.
/// Active change requests still take precedence over every comment.
#[expect(
    clippy::pub_with_shorthand,
    reason = "rustfmt normalizes restricted visibility"
)]
pub(super) fn submission_baseline<'reviews>(
    reviews: &'reviews [PullReviewSummary],
    bot: &str,
) -> Option<&'reviews PullReviewSummary> {
    let latest = latest_bot_entry(reviews, bot)?;
    if !latest.dismissed && !latest.state.eq_ignore_ascii_case("DISMISSED") {
        return Some(latest);
    }
    reviews
        .iter()
        .filter(|review| {
            review.id > latest.id
                && !review.dismissed
                && review.user.login.eq_ignore_ascii_case(bot)
                && review.state.eq_ignore_ascii_case("COMMENT")
        })
        .max_by_key(|review| review.id)
}

/// Bind the generated verdict to the diff and base policy it assessed.
#[expect(
    clippy::big_endian_bytes,
    reason = "the persisted digest needs stable byte order across architectures"
)]
#[expect(
    clippy::pub_with_shorthand,
    reason = "rustfmt normalizes restricted visibility"
)]
pub(super) fn ready_verdict(branch: &str, sha: &str, title: &str, body: &str) -> String {
    // Prefix the title byte length to distinguish edits across the field boundary.
    let mut hash = Sha256::new();
    hash.update(u64::try_from(title.len()).unwrap_or(u64::MAX).to_be_bytes());
    hash.update(title.as_bytes());
    hash.update(body.as_bytes());
    let metadata = hex::encode(hash.finalize());
    // Match review_verdict's HTML escaping. Git refs cannot contain a backslash.
    let rendered = branch.replace("<!--", r"<\!--");
    format!("Ready\nReviewed base: `{rendered}` at `{sha}`\nReviewed metadata: `{metadata}`")
}

/// Select by revision and recency, unlike the outstanding change request
/// lookup where a comment cannot withdraw an earlier decision. Never fall
/// back to an older Ready when the latest review lacks a recommendation.
#[inline]
#[must_use = "only a recorded Ready permits policy approval"]
pub fn latest_bot_recommendation(
    reviews: &[PullReviewSummary],
    bot_login: &str,
    pr: &PullRequestSummary,
) -> Option<RecordedRecommendation> {
    let head = pr.head.sha.as_str();
    if bot_login.trim().is_empty() || head.trim().is_empty() {
        return None;
    }
    let review = recommendation_review(reviews, bot_login, head)?;
    let verdict = recommendation_paragraph(&review.body)?;
    match verdict.lines().next()? {
        "Ready"
            if (review.state.eq_ignore_ascii_case("APPROVED")
                || review.state.eq_ignore_ascii_case("COMMENT"))
                && !pr.base.ref_name.trim().is_empty()
                && !pr.base.sha.trim().is_empty()
                && verdict
                    == ready_verdict(&pr.base.ref_name, &pr.base.sha, &pr.title, &pr.body) =>
        {
            Some(RecordedRecommendation::Ready(review.id))
        }
        value
            if value.starts_with("Changes requested \u{2014} ")
                || value.starts_with("Needs human review \u{2014} ") =>
        {
            Some(RecordedRecommendation::Declined(value.to_owned()))
        }
        _ => None,
    }
}

/// This acknowledgement restates the policy result without replacing
/// the full review's evidence. A dismissal still withdraws consent.
#[expect(
    clippy::pub_with_shorthand,
    reason = "shared with the metadata recheck"
)]
pub(super) fn live_chat_approval(review: &PullReviewSummary, head: &str) -> bool {
    review.body.trim() == CHAT_APPROVAL_RECEIPT
        && review.commit_id.as_deref() == Some(head)
        && !review.dismissed
        && review.state.eq_ignore_ascii_case("APPROVED")
}

/// Chat ignores its own approval receipts, but honors later withdrawals.
fn recommendation_review<'reviews>(
    reviews: &'reviews [PullReviewSummary],
    bot_login: &str,
    head: &str,
) -> Option<&'reviews PullReviewSummary> {
    let review = reviews
        .iter()
        .filter(|review| {
            // A dismissed approval withdraws consent until a new review.
            review.user.login.eq_ignore_ascii_case(bot_login)
                && !live_chat_approval(review, head)
                && review
                    .commit_id
                    .as_deref()
                    .is_none_or(|sha| sha.trim().is_empty() || sha == head)
        })
        .max_by_key(|review| review.id)?;
    if review.dismissed || review.commit_id.as_deref() != Some(head) {
        return None;
    }
    Some(review)
}

/// Only the policy result changes the verdict. The summary carries updated reasons.
fn recommendation_class(paragraph: &str) -> Option<&str> {
    match paragraph.lines().next()?.split_once(" \u{2014} ") {
        Some((class @ ("Changes requested" | "Needs human review"), _)) => Some(class),
        None if paragraph.lines().next() == Some("Ready") => Some("Ready"),
        _ => None,
    }
}

/// An approval covers one head. Two distinct recommendations can both be
/// comments in shadow mode. Ready also binds the base and PR metadata.
#[expect(
    clippy::pub_with_shorthand,
    reason = "rustfmt normalizes restricted visibility"
)]
pub(super) fn effective_bot_review(
    reviews: &[PullReviewSummary],
    bot: &str,
    head: &str,
    verdict: &str,
) -> Option<PullReviewSummary> {
    let ready = recommendation_review(reviews, bot, head)
        .and_then(|review| recommendation_paragraph(&review.body))
        .filter(|value| value.lines().next() == Some("Ready"));
    let next = recommendation_paragraph(verdict);
    if ready.is_some() && ready != next {
        return None;
    }
    let same_ready = ready == next.filter(|value| value.lines().next() == Some("Ready"));
    let latest = submission_baseline(reviews, bot)?.clone();
    if latest.state.eq_ignore_ascii_case("APPROVED") {
        return (latest.commit_id.as_deref() == Some(head) && same_ready).then_some(latest);
    }
    // Compare verdicts across pushes. Only fall back to the forge event
    // when a legacy entry provides neither a revision nor a recommendation.
    let previous = recommendation_paragraph(&latest.body).and_then(recommendation_class);
    let comparable = previous.is_some() || latest.commit_id.is_some();
    if comparable
        && next
            .and_then(recommendation_class)
            .is_some_and(|after| previous != Some(after))
    {
        return None;
    }
    Some(latest)
}

/// Only the generated preamble is authoritative. Later paragraphs can
/// contain quoted text, model output or an override explanation.
#[expect(
    clippy::pub_with_shorthand,
    reason = "rustfmt normalizes restricted visibility"
)]
pub(super) fn recommendation_paragraph(body: &str) -> Option<&str> {
    let mut paragraphs = body.split("\n\n");
    let mut paragraph = paragraphs.next()?;
    if paragraph.starts_with(['\u{1f534}', '\u{1f7e1}', '\u{1f7e2}']) {
        return paragraphs.next()?.strip_prefix("Merge recommendation: ");
    }
    if paragraph.starts_with("**This approval only clears the earlier change request") {
        paragraph = paragraphs.next()?;
    }
    if paragraph.contains("** \u{2014} Blocking findings: ") && paragraph.starts_with("**") {
        paragraph = paragraphs.next()?;
        if paragraph == "Would have approved (shadow mode)"
            || paragraph.starts_with("Would not approve: ")
        {
            paragraph = paragraphs.next()?;
        }
        // A re-review can count still-open findings before the recommendation.
        if paragraph
            .strip_suffix(" previously reported findings still open")
            .is_some_and(|count| {
                !count.is_empty() && count.bytes().all(|byte| byte.is_ascii_digit())
            })
        {
            paragraph = paragraphs.next()?;
        }
    }
    paragraph.strip_prefix("Merge recommendation: ")
}

/// Read the latest bot review and its outstanding errors. If comment lookup
/// fails, keep the block and never infer a metadata-only failure.
///
/// # Errors
///
/// Returns the host error if the reviews could not be listed.
#[inline]
pub async fn latest_bot_review_state(
    host: &dyn ReviewHost,
    owner: &str,
    repo: &str,
    pr: u64,
    bot_login: &str,
) -> Result<Option<BotReviewState>, HostError> {
    let Some(review) =
        latest_bot_review(&host.list_pull_reviews(owner, repo, pr).await?, bot_login)
    else {
        return Ok(None);
    };
    Ok(Some(bot_review_state(host, owner, repo, pr, &review).await))
}

/// The head alone does not identify the diff after a base change.
#[expect(
    clippy::pub_with_shorthand,
    reason = "rustfmt normalizes restricted visibility"
)]
pub(super) fn base_marker(branch: &str, sha: &str) -> String {
    let mut hash = Sha256::new();
    hash.update(branch.as_bytes());
    hash.update([u8::MIN]);
    hash.update(sha.as_bytes());
    format!(" Base: `{}`.", hex::encode(hash.finalize()))
}

/// Standalone reviews keep the receipt just below the visible verdict.
#[expect(
    clippy::pub_with_shorthand,
    reason = "rustfmt normalizes restricted visibility"
)]
pub(super) fn decision_receipt(body: &str) -> (&str, &str) {
    let mut lines = body.lines();
    let mut first = lines.next().unwrap_or_default();
    if first.starts_with("**This approval only clears") {
        first = lines.find(|line| !line.is_empty()).unwrap_or_default();
    }
    let receipt = if first.starts_with(['\u{1f534}', '\u{1f7e1}', '\u{1f7e2}']) {
        lines
            .next()
            .and_then(|line| line.strip_prefix("<!-- ")?.strip_suffix(" -->"))
            .unwrap_or(first)
    } else {
        first
    };
    (first, receipt)
}

/// Interpret one already selected decision, including its inline evidence.
#[expect(
    clippy::pub_with_shorthand,
    reason = "rustfmt normalizes restricted visibility"
)]
pub(super) async fn bot_review_state(
    host: &dyn ReviewHost,
    owner: &str,
    repo: &str,
    pr: u64,
    review: &PullReviewSummary,
) -> BotReviewState {
    let blocking = review.state.eq_ignore_ascii_case("REQUEST_CHANGES");
    let comments = if blocking && review.comments_count != Some(0) {
        host.list_pull_review_comments(owner, repo, pr, review.id)
            .await
    } else {
        Ok(Vec::new())
    };
    let unavailable = comments.is_err();
    let error_findings: Vec<_> = comments
        .unwrap_or_default()
        .into_iter()
        .map(|comment| comment.body)
        .filter(|body| body.contains("Error:"))
        .collect();
    let (first, receipt) = decision_receipt(&review.body);
    let summary = receipt.strip_prefix("**Changes requested** \u{2014} Blocking findings: ");
    let summary_errors = summary
        .and_then(|rest| rest.split_once('.'))
        .is_some_and(|(count, _)| count.parse::<usize>().is_ok_and(|n| n > 0));
    let count = |field: &str| {
        receipt
            .split_once(field)?
            .1
            .split_once('.')?
            .0
            .parse::<usize>()
            .ok()
    };
    // Older standalone reviews expose only the total, so assume warnings.
    let advisory = count("Non-blocking findings: ")
        .or_else(|| {
            first
                .strip_prefix("\u{1f7e1} No blocking findings \u{2014} ")?
                .strip_suffix(" advisory findings")?
                .parse()
                .ok()
        })
        .unwrap_or_default();
    BotReviewState {
        advisory,
        code_ready: receipt.contains(CODE_READY),
        reviewed_delta_lines: receipt
            .split_once(" Increment lines: ")
            .and_then(|(_, value)| value.split_once('.')?.0.parse().ok()),
        notes: count(" Notes: ")
            .filter(|notes| *notes <= advisory)
            .unwrap_or_default(),
        review_id: review.id,
        event: review.state.clone(),
        has_error_findings: blocking
            && (unavailable || summary_errors || !error_findings.is_empty()),
        metadata_failed: blocking && summary.is_some_and(|line| line.ends_with(FAILED_METADATA)),
        error_findings,
    }
}

#[cfg(test)]
#[expect(
    clippy::default_numeric_fallback,
    reason = "mock JSON ids are untyped wire values"
)]
mod tests {
    use super::{clear_stale_change_request, latest_bot_review_state, Cleared};
    use super::{
        effective_bot_review, latest_bot_recommendation, ready_verdict, submission_baseline,
        RecordedRecommendation, CHAT_APPROVAL_RECEIPT,
    };
    use ar_forge::{PullRequestSummary, PullReviewSummary};
    use ar_forgejo::Client;
    use core::slice;
    use serde_json::{json, Value};
    use wiremock::matchers::{body_json, method, path, query_param};
    use wiremock::{Mock, MockServer, ResponseTemplate};

    const REVIEWS: &str = "/api/v1/repos/o/r/pulls/7/reviews";
    const SHA: &str = "abc123";

    #[expect(clippy::expect_used, reason = "valid review fixture")]
    fn decision(id: u64, state: &str, body: &str) -> PullReviewSummary {
        serde_json::from_value(
            json!({"id":id,"user":{"login":"bot"},"commit_id":SHA,"state":state,"body":body}),
        )
        .expect("review")
    }

    #[expect(clippy::expect_used, reason = "valid pull request fixture")]
    fn pull() -> PullRequestSummary {
        serde_json::from_value(json!({"number":7,"title":"fix","head":{"ref":"branch","sha":SHA},"base":{"ref":"main","sha":"base"}})).expect("pull")
    }

    #[test]
    fn ready_requires_matching_metadata_and_identified_reviewers_and_refs() {
        let mut pr = pull();
        let body = format!(
            "Merge recommendation: {}",
            ready_verdict("main", "base", "fix", "")
        );
        let mut entry = decision(1, "COMMENT", &body);
        let check = |review: &PullReviewSummary, login: &str, request: &PullRequestSummary| {
            latest_bot_recommendation(slice::from_ref(review), login, request)
        };
        assert_eq!(
            check(&entry, "bot", &pr),
            Some(RecordedRecommendation::Ready(1))
        );
        entry.user.login.clear();
        assert_eq!(check(&entry, "", &pr), None);
        entry.user.login = "bot".into();
        entry.state = "REQUEST_CHANGES".into();
        assert_eq!(check(&entry, "bot", &pr), None);
        entry.state = "APPROVED".into();
        pr.title = "changed".into();
        assert_eq!(check(&entry, "bot", &pr), None);
        pr.title = "fix".into();
        pr.head.sha.clear();
        entry.commit_id = Some(String::new());
        assert_eq!(check(&entry, "bot", &pr), None);
    }

    #[test]
    fn live_chat_receipt_preserves_a_recommendation_until_dismissed() {
        let verdict = "Changes requested \u{2014} broken build";
        let prior = decision(
            1,
            "REQUEST_CHANGES",
            &format!("Merge recommendation: {verdict}"),
        );
        let receipt = decision(2, "APPROVED", CHAT_APPROVAL_RECEIPT);
        let mut entries = [prior, receipt];
        let check =
            |reviews: &[PullReviewSummary]| latest_bot_recommendation(reviews, "bot", &pull());
        let declined = Some(RecordedRecommendation::Declined(verdict.into()));
        assert_eq!(check(&entries), declined);
        entries[1].dismissed = true;
        entries[1].body = format!("Merge recommendation: {verdict}");
        assert_eq!(check(&entries), None);
        entries[1].dismissed = false;
        entries[1].body = "Merge recommendation: Unknown".into();
        assert_eq!(check(&entries), None);
        entries[1].user.login = "other".into();
        assert_eq!(check(&entries), declined);
        entries[1].user.login = "bot".into();
        entries[1].commit_id = None;
        assert_eq!(check(&entries), None);
    }

    #[test]
    fn only_generated_counts_and_headers_can_precede_a_decline() {
        let header = "**Review** \u{2014} Blocking findings: 1.";
        for (prefix, accepted) in [
            (
                format!("{header}\n\n2 previously reported findings still open"),
                true,
            ),
            (
                format!("{header}\n\n previously reported findings still open"),
                false,
            ),
            (
                format!("{header}\n\nmany previously reported findings still open"),
                false,
            ),
            ("**Comment**".into(), false),
            (format!("quoted {header}"), false),
        ] {
            let review = decision(
                1,
                "COMMENT",
                &format!(
                    "{prefix}\n\nMerge recommendation: Needs human review \u{2014} incomplete"
                ),
            );
            assert_eq!(
                latest_bot_recommendation(&[review], "bot", &pull()).is_some(),
                accepted,
                "{prefix}"
            );
        }
    }

    #[test]
    fn publication_requires_a_newer_comment_and_a_current_approval() {
        let dismissed = decision(1, "DISMISSED", "");
        let same = decision(1, "COMMENT", "");
        assert!(submission_baseline(&[dismissed, same], "bot").is_none());
        let unknown = decision(2, "COMMENT", "Merge recommendation: Unknown");
        assert!(
            effective_bot_review(&[unknown], "bot", SHA, "Merge recommendation: Ready").is_none()
        );
        let approval = decision(3, "APPROVED", "");
        assert!(effective_bot_review(&[approval], "bot", "later", "").is_none());
    }

    #[tokio::test]
    #[expect(clippy::expect_used, reason = "fixture has one bot decision")]
    async fn clearing_approval_reads_notes_only_up_to_the_advisory_count() {
        for (notes, expected) in [(2, 2), (3, 0)] {
            let body=format!("**This approval only clears the earlier change request**\n\nNon-blocking findings: 2. Notes: {notes}.");
            let (_server, client) =
                fixture(json!([{"id":5,"user":{"login":"bot"},"state":"APPROVED","body":body}]))
                    .await;
            let state = latest_bot_review_state(&client, "o", "r", 7, "bot")
                .await
                .expect("read")
                .expect("review");
            assert_eq!((state.advisory, state.notes), (2, expected));
        }
    }

    #[expect(
        clippy::expect_used,
        reason = "fixture URL is a valid local mock server"
    )]
    async fn fixture(reviews: Value) -> (MockServer, Client) {
        let server = MockServer::start().await;
        let client = Client::new(&server.uri(), "test").expect("client");
        let total = reviews.as_array().expect("array").len().to_string();
        Mock::given(method("GET"))
            .and(path(REVIEWS))
            .respond_with(
                ResponseTemplate::new(200)
                    .insert_header("x-total-count", total.as_str())
                    .set_body_json(reviews),
            )
            .mount(&server)
            .await;
        (server, client)
    }

    async fn identity(server: &MockServer, login: &str) {
        Mock::given(method("GET"))
            .and(path("/api/v1/user"))
            .respond_with(ResponseTemplate::new(200).set_body_json(json!({"login":login})))
            .mount(server)
            .await;
    }

    #[tokio::test]
    #[expect(clippy::expect_used, reason = "require a bot review from this fixture")]
    async fn counts_fallback_errors_even_when_metadata_takes_precedence() {
        for count in [0, 1] {
            let body = format!("\u{1f534} Changes requested \u{2014} PR metadata check failed\n<!-- **Changes requested** \u{2014} Blocking findings: {count}. Non-blocking findings: 0.{} -->\n\nMerge recommendation: Changes requested", super::FAILED_METADATA);
            let (_server, client) = fixture(json!([
                {"id":5,"user":{"login":"bot"},"state":"REQUEST_CHANGES","body":body,"comments_count":0}
            ])).await;
            let state = latest_bot_review_state(&client, "o", "r", 7, "bot")
                .await
                .expect("read")
                .expect("review");
            assert!(state.metadata_failed);
            assert_eq!(state.has_error_findings, count > 0);
        }
    }

    #[tokio::test]
    #[expect(clippy::expect_used, reason = "require a bot review from this fixture")]
    async fn identifies_inline_and_metadata_failures() {
        let (server,client)=fixture(json!([
          {"id":6,"user":{"login":"BOT"},"state":"COMMENT"},
          {"id":5,"user":{"login":"BOT"},"state":"REQUEST_CHANGES","body":"**Changes requested** \u{2014} Blocking findings: 1. Non-blocking findings: 1. The pre-merge PR metadata check also requires changes.\n\n## Pre-merge checks\n\n- PR metadata quality: failed\n- Rationale: missing"},
          {"id":8,"user":{"login":"alice"},"state":"APPROVED","body":null}
        ])).await;
        Mock::given(method("GET"))
            .and(path(format!("{REVIEWS}/5/comments")))
            .respond_with(ResponseTemplate::new(200).set_body_json(json!([
               {"id":1,"body":"**Error:** broken"},
               {"id":2,"body":"**Warning:** unused"}
            ])))
            .expect(1)
            .mount(&server)
            .await;
        let state = latest_bot_review_state(&client, "o", "r", 7, "bot")
            .await
            .expect("read")
            .expect("review");
        assert_eq!(state.review_id, 5);
        assert_eq!(state.event, "REQUEST_CHANGES");
        assert!(state.has_error_findings);
        assert!(state.metadata_failed);
        assert_eq!(state.error_findings, ["**Error:** broken"]);
    }

    #[tokio::test]
    #[expect(clippy::expect_used, reason = "require a bot review from this fixture")]
    async fn counts_file_level_errors_without_inline_comments() {
        let (_server,client)=fixture(json!([
          {"id":5,"user":{"login":"bot"},"state":"REQUEST_CHANGES","body":"**Changes requested** \u{2014} Blocking findings: 1. Non-blocking findings: 0.\n\nExample:\n```\n## Pre-merge checks\n\n- PR metadata quality: failed\n```","comments_count":0}
        ])).await;
        let state = latest_bot_review_state(&client, "o", "r", 7, "bot")
            .await
            .expect("read")
            .expect("review");
        assert!(state.has_error_findings);
        assert!(!state.metadata_failed);
    }

    #[tokio::test]
    #[expect(
        clippy::expect_used,
        reason = "assert the host's success and refusal at the helper boundary"
    )]
    async fn dismisses_only_latest_bot_request_and_returns_refusal() {
        for status in [200, 403] {
            let (server, client) = fixture(json!([
              {"id":55,"user":{"login":"Bot"},"state":"COMMENT"},
              {"id":56,"user":{"login":"Bot"},"state":"REQUEST_REVIEW"},
              {"id":99,"user":{"login":"alice"},"state":"REQUEST_CHANGES"},
              {"id":42,"user":{"login":"Bot"},"state":"REQUEST_CHANGES"},
              {"id":21,"user":{"login":"bot"},"state":"REQUEST_CHANGES"}
            ]))
            .await;
            identity(&server, "bot").await;
            Mock::given(method("POST"))
                .and(path(format!("{REVIEWS}/42/dismissals")))
                .and(body_json(
                    json!({"message":"Superseded by review of abc123."}),
                ))
                .respond_with(ResponseTemplate::new(status))
                .expect(1)
                .mount(&server)
                .await;
            let result = clear_stale_change_request(&client, "o", "r", 7, 42, SHA).await;
            if status == 403 {
                assert!(result.expect_err("refused").message().contains("403"));
            } else {
                assert_eq!(result, Ok(Cleared::Dismissed));
            }
        }
    }

    #[tokio::test]
    async fn newer_request_survives_a_stale_run() {
        let (server, client) = fixture(json!([
            {"id":1,"user":{"login":"bot"},"state":"REQUEST_CHANGES"},
            {"id":2,"user":{"login":"bot"},"state":"REQUEST_CHANGES"}
        ]))
        .await;
        identity(&server, "bot").await;
        Mock::given(method("POST"))
            .respond_with(ResponseTemplate::new(200))
            .expect(0)
            .mount(&server)
            .await;
        assert_eq!(
            clear_stale_change_request(&client, "o", "r", 7, 1, SHA).await,
            Ok(Cleared::Unchanged)
        );
    }

    #[tokio::test]
    async fn skips_nonblocking_dismissed_and_unidentified_reviews() {
        for (event, dismissed, login) in [
            ("APPROVED", false, "bot"),
            ("DISMISSED", false, "bot"),
            ("REQUEST_CHANGES", true, "bot"),
            ("REQUEST_CHANGES", false, ""),
        ] {
            let (server, client) = fixture(json!([
              {"id":1,"user":{"login":"bot"},"state":"REQUEST_CHANGES"},
              {"id":2,"user":{"login":login},"state":event,"dismissed":dismissed}
            ]))
            .await;
            identity(&server, login).await;
            Mock::given(method("POST"))
                .respond_with(ResponseTemplate::new(200))
                .expect(0)
                .mount(&server)
                .await;
            assert_eq!(
                clear_stale_change_request(&client, "o", "r", 7, 1, SHA).await,
                Ok(Cleared::Unchanged)
            );
        }
    }

    #[tokio::test]
    #[expect(clippy::expect_used, reason = "fixture URL is local")]
    async fn short_first_page_cannot_hide_a_newer_approval() {
        let server = MockServer::start().await;
        let client = Client::new(&server.uri(), "test").expect("client");
        for (page, event) in [(1, "REQUEST_CHANGES"), (2, "APPROVED")] {
            let links = if page == 1 {
                r#"<https://example.org/reviews?page=2>; rel="next", <https://example.org/reviews?page=2>; rel="last""#
            } else {
                r#"<https://example.org/reviews?page=2>; rel="last""#
            };
            Mock::given(method("GET"))
                .and(path(REVIEWS))
                .and(query_param("page", page.to_string()))
                .respond_with(
                    ResponseTemplate::new(200)
                        .insert_header("x-total-count", "2")
                        .insert_header("Link", links)
                        .set_body_json(json!([{"id":page,"user":{"login":"bot"},"state":event}])),
                )
                .mount(&server)
                .await;
        }
        Mock::given(method("GET"))
            .and(path("/api/v1/user"))
            .respond_with(ResponseTemplate::new(200).set_body_json(json!({"login":"bot"})))
            .mount(&server)
            .await;
        Mock::given(method("POST"))
            .respond_with(ResponseTemplate::new(200))
            .expect(0)
            .mount(&server)
            .await;
        assert_eq!(
            clear_stale_change_request(&client, "o", "r", 7, 1, SHA).await,
            Ok(Cleared::Unchanged)
        );
    }

    #[tokio::test]
    async fn unknown_identity_prevents_dismissal() {
        let (server, client) =
            fixture(json!([{"id":5,"user":{"login":"alice"},"state":"REQUEST_CHANGES"}])).await;
        Mock::given(method("POST"))
            .respond_with(ResponseTemplate::new(200))
            .expect(0)
            .mount(&server)
            .await;
        assert!(
            matches!(clear_stale_change_request(&client,"o","r",7,5,SHA).await,Err(error) if error.message().contains("404"))
        );
    }
}
