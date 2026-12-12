//! Import the Martian offline benchmark without redistributing third-party diffs.

use crate::bench::Fixture;
use anyhow::{ensure, Context as _, Result};
use ar_review::ignored::diff_changed_paths;
use core::fmt;
use core::time::Duration;
use reqwest::{redirect::Policy, Client, RequestBuilder, Response, StatusCode};
use serde::{Deserialize, Serialize};
use sha2::{Digest as _, Sha256};
use std::env;
use std::fs;
use std::io::Write as _;
use std::path::{Path, PathBuf};
use tempfile::NamedTempFile;

/// Immutable revision of withmartian/code-review-benchmark.
const COMMIT: &str = "e616e849755441da38f18bf3adba2c9583b03803";
/// SHA-256 of each raw golden file at the selected revision.
const PINS: &[(&str, &str)] = &[
    (
        "cal_dot_com.json",
        "f8d88e88392b4349c418ea844fce5d19b29b48c5ebc34a1501d849f126478750",
    ),
    (
        "discourse.json",
        "d5d8d02f32823d7196333f463d6a154b3ac55da93ef3bb067464dff88918c854",
    ),
    (
        "grafana.json",
        "beeb065e0127232b663a68d174be5223ef0cf6068541306cd30e4bac72bab04b",
    ),
    (
        "keycloak.json",
        "aa89db36f36fe61bf86d367e8b07dfc9aec291a08cdbf3ef4c4d5bf5305b413d",
    ),
    (
        "sentry.json",
        "02342962b0d11a9ba190401e066a2c4e5d58c5ca561ca10d812194069b4a7d01",
    ),
];

/// HTTP configuration kept private so the CLI cannot redirect a token to another host.
struct Dataset<'config> {
    /// GitHub REST origin.
    api: &'config str,
    /// Shared connection pool.
    client: Client,
    /// Raw dataset repository.
    raw: &'config str,
    /// Only used for PR requests.
    token: Option<&'config str>,
}

/// The golden file supplies the labels and the original PR link.
#[derive(Deserialize)]
struct Golden {
    /// Semantic issues.
    comments: Vec<Issue>,
    /// Public GitHub PR.
    url: String,
}

/// One Martian golden issue.
#[derive(Deserialize, Serialize, PartialEq, Eq, Debug)]
pub struct Issue {
    /// Dataset issue class.
    pub category: String,
    /// Expected finding.
    pub comment: String,
    /// Dataset severity.
    pub severity: String,
}

/// Current PR metadata, fetched separately from the diff.
#[derive(Deserialize)]
struct Pull {
    /// GitHub permits an absent description.
    body: Option<String>,
    /// PR title.
    title: String,
}

/// Identify quota exhaustion separately from errors local to a single PR.
#[derive(Debug)]
struct RateLimit;

/// Identify the dataset and PR used to construct a fixture.
#[derive(Deserialize, Serialize, PartialEq, Eq, Debug)]
pub struct Source {
    /// Dataset identifier.
    dataset: String,
    /// Golden revision.
    dataset_commit: String,
    /// Public GitHub PR.
    url: String,
}

impl<'config> Dataset<'config> {
    /// Check the exact response bytes on every read, including warm caches.
    async fn golden(&self, dir: &Path, file: &str, digest: &str) -> Result<Vec<Golden>> {
        let path = dir.join(format!("{file}.raw"));
        let cached = path.try_exists()?;
        let bytes = if cached {
            fs::read(&path)?
        } else {
            let url = format!("{}/{COMMIT}/offline/golden_comments/{file}", self.raw);
            self.client
                .get(url)
                .send()
                .await?
                .error_for_status()?
                .bytes()
                .await?
                .to_vec()
        };
        ensure!(
            hex::encode(Sha256::digest(&bytes)) == digest,
            "SHA-256 mismatch for {}",
            path.display()
        );
        let rows = serde_json::from_slice(&bytes)?;
        if !cached {
            save(&path, &bytes)?;
        }
        Ok(rows)
    }

    /// Verify every file before PR access. Return the number of PRs still missing.
    #[expect(
        clippy::print_stderr,
        reason = "report skipped PRs directly to the operator"
    )]
    async fn import(&self, dir: &Path, pins: &[(&str, &str)]) -> Result<usize> {
        let golden = dir.join("golden");
        fs::create_dir_all(&golden)?;
        let mut rows = Vec::new();
        for &(file, digest) in pins {
            rows.extend(self.golden(&golden, file, digest).await?);
        }
        let mut failures: usize = 0;
        let mut limited = false;
        for row in rows {
            let mut fixture = row.fixture()?;
            let path = dir.join(format!("{}.json", fixture.name));
            if path.try_exists()? {
                let cached: Fixture = serde_json::from_slice(&fs::read(&path)?)
                    .with_context(|| format!("read {}", path.display()))?;
                ensure!(
                    cached.name == fixture.name
                        && cached.pr_number == fixture.pr_number
                        && cached.repo_full_name == fixture.repo_full_name
                        && cached.diff.starts_with("diff --git ")
                        && cached.source == fixture.source
                        && cached.expected_issues == fixture.expected_issues,
                    "Unexpected benchmark data in {}",
                    path.display()
                );
                continue;
            }
            if limited {
                eprintln!("Skipping {}: {RateLimit}", fixture.name);
                failures = failures.saturating_add(1);
                continue;
            }
            if let Err(error) = self.populate(&mut fixture).await {
                limited = error.is::<RateLimit>();
                eprintln!("Skipping {}: {error:#}", fixture.name);
                failures = failures.saturating_add(1);
                continue;
            }
            save(&path, &serde_json::to_vec_pretty(&fixture)?)?;
        }
        Ok(failures)
    }

    /// Disable redirects so each request stays on its designated origin.
    fn new(raw: &'config str, api: &'config str, token: Option<&'config str>) -> Result<Self> {
        let client = Client::builder()
            .user_agent("auto-review-bench")
            .redirect(Policy::none())
            .timeout(Duration::from_secs(60))
            .build()?;
        Ok(Self {
            api,
            client,
            raw,
            token,
        })
    }

    /// A failed response never publishes a partial fixture.
    async fn populate(&self, fixture: &mut Fixture) -> Result<()> {
        let url = format!(
            "{}/repos/{}/pulls/{}",
            self.api, fixture.repo_full_name, fixture.pr_number
        );
        let pull: Pull = send(self.request(&url)).await?.json().await?;
        let response = send(
            self.request(&url)
                .header("Accept", "application/vnd.github.diff"),
        )
        .await?;
        let diff = response.text().await?;
        ensure!(diff.starts_with("diff --git "), "missing unified diff");
        fixture.pr_body = pull.body.unwrap_or_default();
        fixture.pr_title = pull.title;
        fixture.changed_files = diff_changed_paths(&diff);
        fixture.diff = diff;
        Ok(())
    }

    /// Authenticate GitHub REST calls only.
    fn request(&self, url: &str) -> RequestBuilder {
        let request = self.client.get(url);
        if let Some(token) = self.token {
            request.bearer_auth(token)
        } else {
            request
        }
    }
}

impl Golden {
    /// Only verified golden files supply repository names and PR numbers.
    fn fixture(self) -> Result<Fixture> {
        let link = self
            .url
            .strip_prefix("https://github.com/")
            .context("expected a GitHub URL")?;
        let (repo, number) = link.split_once("/pull/").context("expected a PR link")?;
        let pr_number = number.parse()?;
        Ok(Fixture {
            expected_issues: self.comments,
            name: format!("{}-{pr_number}", repo.replace('/', "-")),
            pr_number,
            repo_full_name: repo.to_owned(),
            source: Some(Source {
                dataset: "martian-offline".to_owned(),
                dataset_commit: COMMIT.to_owned(),
                url: self.url,
            }),
            ..Fixture::default()
        })
    }
}

impl fmt::Display for RateLimit {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str("GitHub rate limit reached, rerun after the quota resets")
    }
}

/// Default to the user's revision-specific cache.
fn cache_dir() -> Result<PathBuf> {
    let root = env::var_os("XDG_CACHE_HOME")
        .filter(|value| !value.is_empty())
        .map(PathBuf::from)
        .or_else(|| env::home_dir().map(|home| home.join(".cache")))
        .context("specify --cache-dir when no home directory is available")?;
    Ok(root.join("auto_review/bench/martian").join(COMMIT))
}

/// Import on demand, outside the repository by default.
#[expect(
    clippy::print_stdout,
    reason = "report the fixture directory to the operator"
)]
pub async fn run(destination: Option<PathBuf>, token_env: &str) -> Result<()> {
    let dir = destination.map_or_else(cache_dir, Ok)?;
    let token = env::var(token_env).ok().filter(|value| !value.is_empty());
    let dataset = Dataset::new(
        "https://raw.githubusercontent.com/withmartian/code-review-benchmark",
        "https://api.github.com",
        token.as_deref(),
    )?;
    let skipped = dataset.import(&dir, PINS).await?;
    println!("Martian fixtures in {} ({skipped} skipped)", dir.display());
    Ok(())
}

/// Publish complete files without overwriting user data.
fn save(path: &Path, bytes: &[u8]) -> Result<()> {
    let mut temp = NamedTempFile::new_in(path.parent().context("missing cache directory")?)?;
    temp.write_all(bytes)?;
    temp.persist_noclobber(path)?;
    Ok(())
}

/// Keep the status and quota headers together until we know the scope of a failure.
async fn send(request: RequestBuilder) -> Result<Response> {
    let response = request.send().await?;
    let status = response.status();
    if status == StatusCode::TOO_MANY_REQUESTS
        || (status == StatusCode::FORBIDDEN
            && (response.headers().contains_key("retry-after")
                || response
                    .headers()
                    .get("x-ratelimit-remaining")
                    .is_some_and(|value| value == "0")))
    {
        return response.error_for_status().context(RateLimit);
    }
    ensure!(status.is_success(), "unexpected GitHub status {status}");
    Ok(response)
}

#[cfg(test)]
mod tests {
    //! Only synthetic labels and PR responses cross the test HTTP boundary.

    use super::{Dataset, COMMIT};
    use core::error::Error;
    use serde_json::{json, Value};
    use sha2::{Digest as _, Sha256};
    use std::fs;
    use tempfile::tempdir;
    use wiremock::matchers::{header, header_exists, method, path};
    use wiremock::{Mock, MockServer, ResponseTemplate};

    /// A partial fetch resumes just the failed PR, then the complete cache stays offline.
    #[tokio::test]
    #[expect(
        clippy::panic_in_result_fn,
        clippy::indexing_slicing,
        reason = "direct JSON assertions on synthetic responses"
    )]
    async fn imports_and_resumes() -> Result<(), Box<dyn Error>> {
        let root = tempdir()?;
        let server = MockServer::start().await;
        let issue = json!({"category":"logic","comment":"wrong return","severity":"high"});
        let labels = json!([
            {"url":"https://github.com/o/r/pull/1","comments":[]},
            {"url":"https://github.com/o/r/pull/2","comments":[issue]}
        ])
        .to_string();
        let digest = hex::encode(Sha256::digest(labels.as_bytes()));
        let base = server.uri();
        let dataset = Dataset::new(&base, &base, Some("sample"))?;
        let pins = [("test.json", digest.as_str())];
        Mock::given(method("GET"))
            .and(path(format!("/{COMMIT}/offline/golden_comments/test.json")))
            .and(|request: &wiremock::Request| !request.headers.contains_key("authorization"))
            .respond_with(ResponseTemplate::new(200).set_body_string(labels))
            .expect(1)
            .mount(&server)
            .await;
        Mock::given(path("/repos/o/r/pulls/1"))
            .respond_with(ResponseTemplate::new(503))
            .expect(1)
            .up_to_n_times(1)
            .mount(&server)
            .await;
        for n in ["1", "2"] {
            let pull = format!("/repos/o/r/pulls/{n}");
            let body = (n == "2").then_some("Details");
            Mock::given(method("GET"))
                .and(path(&pull))
                .and(header("authorization", "Bearer sample"))
                .and(header("accept", "application/vnd.github.diff"))
                .respond_with(ResponseTemplate::new(200).set_body_string(
                    "diff --git a/main.rs b/main.rs\n--- a/main.rs\n+++ b/main.rs\n",
                ))
                .expect(1)
                .mount(&server)
                .await;
            Mock::given(method("GET"))
                .and(path(&pull))
                .and(header_exists("authorization"))
                .respond_with(
                    ResponseTemplate::new(200).set_body_json(json!({"title":"Update","body":body})),
                )
                .expect(1)
                .mount(&server)
                .await;
        }
        assert_eq!(dataset.import(root.path(), &pins).await?, 1);
        let fixture: Value = serde_json::from_slice(&fs::read(root.path().join("o-r-2.json"))?)?;
        assert_eq!(
            fixture["source"],
            json!({"url":"https://github.com/o/r/pull/2","dataset":"martian-offline","dataset_commit":COMMIT})
        );
        assert_eq!(fixture["expected_issues"], json!([issue]));
        assert_eq!(fixture["pr_title"], "Update");
        assert_eq!(fixture["pr_body"], "Details");
        assert_eq!(
            fixture["diff"],
            "diff --git a/main.rs b/main.rs\n--- a/main.rs\n+++ b/main.rs\n"
        );
        assert_eq!(fixture["changed_files"], json!(["main.rs"]));
        assert_eq!(dataset.import(root.path(), &pins).await?, 0);
        assert!(
            !root.path().join("golden/test.json").exists(),
            "bench run recursively discovers golden JSON as fixtures"
        );
        server.verify().await;
        server.reset().await;
        assert_eq!(dataset.import(root.path(), &pins).await?, 0);
        for (field, invalid) in [
            ("diff", json!("")),
            ("name", json!("other")),
            ("pr_number", json!(u64::MIN)),
            ("repo_full_name", json!("o/other")),
        ] {
            let mut altered = fixture.clone();
            altered[field] = invalid;
            fs::write(
                root.path().join("o-r-2.json"),
                serde_json::to_vec(&altered)?,
            )?;
            let error = dataset
                .import(root.path(), &pins)
                .await
                .err()
                .ok_or("accepted invalid fixture")?;
            assert!(error.to_string().contains("o-r-2.json"), "{error}");
        }
        assert!(server
            .received_requests()
            .await
            .ok_or("recording disabled")?
            .is_empty());
        Ok(())
    }

    /// An explicit quota failure applies across PRs, unlike an isolated 503.
    #[tokio::test]
    #[expect(
        clippy::panic_in_result_fn,
        reason = "assert skipped count and request volume"
    )]
    async fn stops_at_quota() -> Result<(), Box<dyn Error>> {
        for status in [429, 403] {
            let root = tempdir()?;
            let server = MockServer::start().await;
            let labels = json!([
                {"url":"https://github.com/o/r/pull/1","comments":[]},
                {"url":"https://github.com/o/r/pull/2","comments":[]}
            ])
            .to_string();
            let digest = hex::encode(Sha256::digest(labels.as_bytes()));
            let base = server.uri();
            let dataset = Dataset::new(&base, &base, None)?;
            Mock::given(path(format!("/{COMMIT}/offline/golden_comments/test.json")))
                .respond_with(ResponseTemplate::new(200).set_body_string(labels))
                .mount(&server)
                .await;
            let mut limit = ResponseTemplate::new(status);
            if status == 403 {
                limit = limit.insert_header("X-RateLimit-Remaining", "0");
            }
            Mock::given(path("/repos/o/r/pulls/1"))
                .respond_with(limit)
                .mount(&server)
                .await;
            let pins = [("test.json", digest.as_str())];
            assert_eq!(dataset.import(root.path(), &pins).await?, 2);
            assert_eq!(
                server
                    .received_requests()
                    .await
                    .ok_or("recording disabled")?
                    .len(),
                2
            );
        }
        Ok(())
    }

    /// An altered golden download must never become a cache hit.
    #[tokio::test]
    #[expect(
        clippy::panic_in_result_fn,
        reason = "assert failure reason and absence of cached bytes"
    )]
    async fn rejects_download() -> Result<(), Box<dyn Error>> {
        let root = tempdir()?;
        let server = MockServer::start().await;
        Mock::given(method("GET"))
            .respond_with(ResponseTemplate::new(200).set_body_string("[]"))
            .expect(1)
            .mount(&server)
            .await;
        let base = server.uri();
        let dataset = Dataset::new(&base, &base, None)?;
        let error = dataset
            .import(root.path(), &[("test.json", "wrong")])
            .await
            .err()
            .ok_or("accepted incorrect hash")?;
        assert!(error.to_string().contains("SHA-256 mismatch"));
        assert!(!root.path().join("golden/test.json.raw").exists());
        Ok(())
    }
}
