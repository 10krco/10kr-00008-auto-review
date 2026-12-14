//! Closing references in the pull request title and description.
use crate::pipeline::ReviewArgs;
use ar_prompts::LinkedIssues;
use regex::Regex;
use std::collections::HashSet;
use std::sync::LazyLock;
use tokio::time::{timeout_at, Duration, Instant};

/// Match a single host-local reference per closing keyword.
fn references(text: &str) -> impl Iterator<Item = (&str, &str, u64)> {
    static CLOSING: LazyLock<Regex> = LazyLock::new(|| {
        #[expect(clippy::expect_used, reason = "constant expression exercised by parser tests")]
        Regex::new(r"(?i)\b(?:close[sd]?|fix(?:e[sd])?|resolve[sd]?)\s*:?\s+(?:([\w.-]+)/([\w.-]+))?#([0-9]+)\b")
            .expect("closing reference regex")
    });
    CLOSING.captures_iter(text).filter_map(|captures| {
        let owner = captures.get(1).map_or("", |part| part.as_str());
        let repo = captures.get(2).map_or("", |part| part.as_str());
        let number = captures.get(3)?.as_str().parse().ok()?;
        (number != 0 && !matches!(owner, "." | "..") && !matches!(repo, "." | ".."))
            .then_some((owner, repo, number))
    })
}

/// Use only the review's configured host, never a URL from the PR.
pub async fn load(args: &ReviewArgs<'_>, nonce: &str) -> LinkedIssues {
    let policy = args.review.linked_issues();
    let mut issues = LinkedIssues::default();
    if !policy.enabled || policy.max_issues == 0 {
        return issues;
    }
    let mut seen = HashSet::new();
    let Some(deadline) = Instant::now().checked_add(Duration::from_secs(5)) else {
        return issues;
    };
    for (target_owner, target_repo, number) in
        references(args.pr_title).chain(references(args.pr_body))
    {
        let local = target_owner.is_empty()
            || (target_owner.eq_ignore_ascii_case(args.owner)
                && target_repo.eq_ignore_ascii_case(args.repo));
        let (owner, repo) = if local {
            (args.owner, args.repo)
        } else if policy.allow_cross_repo {
            (target_owner, target_repo)
        } else {
            continue;
        };
        // Forgejo teams can have different Issues and Pull Requests permissions.
        let approved = (local && args.provider == "github")
            || args.review.allows_issue_sharing(&format!(
                "{}:{owner}/{repo}>{}/{}",
                args.provider, args.owner, args.repo
            ));
        if !approved {
            continue;
        }
        if !seen.insert((
            owner.to_ascii_lowercase(),
            repo.to_ascii_lowercase(),
            number,
        )) {
            continue;
        }
        let Ok(result) = timeout_at(deadline, args.host.get_issue(owner, repo, number)).await
        else {
            tracing::warn!(number, "linked issue lookup budget exhausted");
            break;
        };
        match result {
            Ok(Some(issue)) if !issue.is_pull_request => {
                let text = format!("{owner}/{repo}#{number}: {}\n{}", issue.title, issue.body);
                if !issues.push(&text, nonce) {
                    break;
                }
            }
            Ok(_) => {}
            Err(_) => tracing::warn!(number, "linked issue lookup failed, skipping"),
        }
        if seen.len() >= policy.max_issues {
            break;
        }
    }
    issues
}

#[cfg(test)]
mod tests {
    use super::references;

    #[test]
    fn closing_keywords_require_an_issue_reference() {
        for keyword in [
            "close", "closes", "closed", "fix", "fixes", "fixed", "resolve", "resolves", "resolved",
        ] {
            let text = format!("{}: #12", keyword.to_uppercase());
            assert_eq!(references(&text).collect::<Vec<_>>(), [("", "", 12)]);
        }
        assert_eq!(
            references("Fixes a-b/r.s#7").next(),
            Some(("a-b", "r.s", 7))
        );
        assert_eq!(
            references(
                "#12 prefix #3 fixes #0 close #12abc resolves https://host/o/r#5 fix ../r#2"
            )
            .count(),
            0
        );
    }
}
