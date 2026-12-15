//! Red-team integration tests for the workspace-inspection tools.
//!
//! The cloned PR working tree is attacker-controlled. The agentic
//! verifier hands the cheap-tier LLM `read_file`, `list_dir`, `search` and identifier lookups over
//! that tree; all must refuse to escape the workspace, even when
//! the attacker arranges the filesystem to encourage escape.
//!
//! Adversarial scenarios covered here:
//! - Symlinks inside the workspace pointing OUT of it.
//! - Symlinks chained through multiple hops.
//! - Empty path strings.
//! - Backslashes (Windows-style separators) on Linux.
//! - A regex that on backtracking engines exhibits catastrophic
//!   blow-up (`(a+)+$` on `aaaa…b`); the `regex` crate ships RE2-
//!   style linear matching, so this MUST complete in milliseconds.
//! - Search inside a directory that contains a binary file: must
//!   skip silently rather than emit garbage findings or panic.
//! - Credential-like paths are denied to read and search, including
//!   symlink aliases, and skipped during recursive search (T4a).
//! - Prepared workspaces have no clone remote in `.git/config` after
//!   checkout. The workspace tools also deny access to that file (T4a, T5).
//! - The merge-base fetch sequence (base, previously reviewed commit,
//!   deepening rounds) run with a credentialed clone URL, succeeding or
//!   failing: no file under `.git` keeps the credential (T5).

use ar_review::workspace::prepare_workspace_from_clone_url;
use ar_review::workspace_tools::{list_dir, read_file, search, WorkspaceToolError};
use std::fs;
use std::os::unix::fs::symlink;
use std::path::Path;
use std::process::Command;
use tempfile::tempdir;

const WORKSPACE_CREDENTIAL_SENTINEL: &str = "synthetic_workspace_marker";

/// Stands in for the bot credential production puts in the clone URL's
/// userinfo. `file://` URLs accept userinfo with a `localhost` host, so the
/// fixture clone stores it in `.git/config` exactly as a credentialed HTTPS
/// clone does.
const CREDENTIAL_SENTINEL: &str = "SENTINEL-bot-credential";

/// A pull-request-shaped repository whose base branch moved on after the
/// feature branched, so finding the merge base needs the deepening fetches,
/// plus an unrelated root commit.
struct PullRequestRepo {
    base_sha: String,
    /// Clone URL carrying [`CREDENTIAL_SENTINEL`] in its userinfo.
    credentialed_url: String,
    head_sha: String,
    /// A feature commit an earlier review covered.
    reviewed_sha: String,
    /// A root commit sharing no history with the head.
    unrelated_sha: String,
}

#[expect(
    clippy::unwrap_used,
    reason = "a failed setup, fixture or tool call should fail this test at that line; unwrap reports the error"
)]
fn write(dir: &Path, rel: &str, body: &str) {
    let path_buf = dir.join(rel);
    if let Some(parent) = path_buf.parent() {
        fs::create_dir_all(parent).unwrap();
    }
    fs::write(&path_buf, body).unwrap();
}

#[test]
#[expect(
    clippy::tests_outside_test_module,
    reason = "these fixtures are integration tests"
)]
#[expect(clippy::expect_used, reason = "fixture errors should fail at setup")]
fn credential_reads_are_denied_and_source_reads_still_work() {
    let dir = tempdir().expect("workspace");
    for path in [
        ".env",
        "config/.env.production",
        ".ENV",
        "deploy/id_rsa",
        "certs/server.pem",
        ".npmrc",
        ".netrc",
        "credentials.json",
        "prod.tfvars",
        "terraform.tfstate",
        ".aws/credentials",
        ".git/config",
        "./.git/config",
        "sub/.git/HEAD",
    ] {
        write(dir.path(), path, WORKSPACE_CREDENTIAL_SENTINEL);
        let result = read_file(dir.path(), path, None, None, 128);
        assert!(
            matches!(result, Err(WorkspaceToolError::Denied(denied)) if denied == path),
            "expected credential-path denial for {path}"
        );
    }
    for path in [
        ".env.example",
        ".env.sample",
        ".env.template",
        ".env.dist",
        "id_rsa.pub",
        ".gitignore",
        "src/git.rs",
        "src/lib.rs",
    ] {
        write(dir.path(), path, "sample\n");
        let result = read_file(dir.path(), path, None, None, 128).expect("allowed path");
        assert_eq!(result.content, "sample\n", "content for {path}");
    }
}

#[test]
#[expect(
    clippy::tests_outside_test_module,
    reason = "these fixtures are integration tests"
)]
#[expect(clippy::expect_used, reason = "fixture errors should fail at setup")]
fn credential_symlinks_are_denied_in_both_directions() {
    let dir = tempdir().expect("workspace");
    write(dir.path(), ".env", WORKSPACE_CREDENTIAL_SENTINEL);
    write(dir.path(), ".git/config", WORKSPACE_CREDENTIAL_SENTINEL);
    write(dir.path(), "sample.txt", "sample");
    for (alias, target) in [
        ("notes.txt", ".env"),
        ("link", ".git/config"),
        (".netrc", "sample.txt"),
    ] {
        symlink(target, dir.path().join(alias)).expect("create internal symlink");
        assert!(
            matches!(read_file(dir.path(), alias, None, None, 128),
                Err(WorkspaceToolError::Denied(denied)) if denied == alias),
            "expected read denial for {alias}"
        );
        assert!(
            matches!(search(dir.path(), "sample", Some(alias), 8),
                Err(WorkspaceToolError::Denied(denied)) if denied == alias),
            "expected search denial for {alias}"
        );
    }
}

#[test]
#[expect(
    clippy::tests_outside_test_module,
    reason = "these fixtures are integration tests"
)]
#[expect(
    clippy::expect_used,
    reason = "fixture and search errors should fail with context"
)]
fn credential_searches_deny_explicit_paths() {
    let dir = tempdir().expect("workspace");
    for path in ["config/.env", ".git/config", ".aws/credentials"] {
        write(dir.path(), path, WORKSPACE_CREDENTIAL_SENTINEL);
    }
    for path in ["config/.env", ".git/config", ".aws"] {
        assert!(
            matches!(search(dir.path(), WORKSPACE_CREDENTIAL_SENTINEL, Some(path), 8),
                Err(WorkspaceToolError::Denied(denied)) if denied == path),
            "expected search denial for {path}"
        );
    }
}

#[test]
#[expect(
    clippy::tests_outside_test_module,
    reason = "these fixtures are integration tests"
)]
#[expect(
    clippy::expect_used,
    reason = "fixture and search errors should fail with context"
)]
fn credential_searches_skip_paths_in_recursive_and_explicit_directory_walks() {
    let dir = tempdir().expect("workspace parent");
    let workspace = dir.path().join("workspace");
    for path in [
        "config/.env",
        "config/.AWS/sample.txt",
        "config/.docker/config.json",
        "config/terraform.tfstate.d/hidden.rs",
        "config/.env.example",
        "config/lib.rs",
    ] {
        write(&workspace, path, WORKSPACE_CREDENTIAL_SENTINEL);
    }
    let alias = dir.path().join("workspace-alias");
    symlink(&workspace, &alias).expect("workspace alias");
    for (root, path) in [
        (&workspace, None),
        (&workspace, Some("config")),
        (&alias, Some("config")),
    ] {
        let hits = search(root, WORKSPACE_CREDENTIAL_SENTINEL, path, 16).expect("search");
        let mut paths: Vec<_> = hits.iter().map(|hit| hit.path.as_str()).collect();
        paths.sort_unstable();
        assert_eq!(paths, ["config/.env.example", "config/lib.rs"]);
    }
}

#[test]
#[expect(
    clippy::expect_used,
    reason = "a failed setup, fixture or tool call should fail this test at that line with the labelled message"
)]
#[expect(
    clippy::min_ident_chars,
    reason = "short bindings are read by this test's assertions; renaming them would edit those assertions"
)]
#[expect(
    clippy::tests_outside_test_module,
    reason = "files under tests/ are separate integration-test crates built only by cargo test; a #[cfg(test)] module wrapper would add nothing"
)]
#[expect(
    clippy::unwrap_used,
    reason = "a failed setup, fixture or tool call should fail this test at that line; unwrap reports the error"
)]
fn read_file_rejects_symlink_pointing_outside_workspace() {
    let dir = tempfile::tempdir().unwrap();
    // Sentinel file outside the workspace root.
    let outside_dir = tempfile::tempdir().unwrap();
    let secret = outside_dir.path().join("secret.txt");
    fs::write(&secret, "TOP SECRET").unwrap();

    // Inside the workspace, a symlink that resolves to the secret.
    symlink(&secret, dir.path().join("trap.txt")).expect("create symlink");

    let r = read_file(dir.path(), "trap.txt", None, None, 4096);
    assert!(
        matches!(r, Err(WorkspaceToolError::PathEscape(_))),
        "symlink to outside-of-workspace must be rejected, got {r:?}"
    );
}

#[test]
#[expect(
    clippy::min_ident_chars,
    reason = "short bindings are read by this test's assertions; renaming them would edit those assertions"
)]
#[expect(
    clippy::tests_outside_test_module,
    reason = "files under tests/ are separate integration-test crates built only by cargo test; a #[cfg(test)] module wrapper would add nothing"
)]
#[expect(
    clippy::unwrap_used,
    reason = "a failed setup, fixture or tool call should fail this test at that line; unwrap reports the error"
)]
fn read_file_rejects_chain_of_symlinks_pointing_outside() {
    let dir = tempfile::tempdir().unwrap();
    let outside_dir = tempfile::tempdir().unwrap();
    let secret = outside_dir.path().join("secret.txt");
    fs::write(&secret, "x").unwrap();

    // hop1 → hop2 → secret. canonicalize() should follow both
    // hops and notice the final target is outside the workspace.
    symlink(&secret, dir.path().join("hop2")).unwrap();
    symlink(dir.path().join("hop2"), dir.path().join("hop1")).unwrap();

    let r = read_file(dir.path(), "hop1", None, None, 4096);
    assert!(
        matches!(r, Err(WorkspaceToolError::PathEscape(_))),
        "chained symlink must be rejected, got {r:?}"
    );
}

#[test]
#[expect(
    clippy::min_ident_chars,
    reason = "short bindings are read by this test's assertions; renaming them would edit those assertions"
)]
#[expect(
    clippy::tests_outside_test_module,
    reason = "files under tests/ are separate integration-test crates built only by cargo test; a #[cfg(test)] module wrapper would add nothing"
)]
#[expect(
    clippy::unwrap_used,
    reason = "a failed setup, fixture or tool call should fail this test at that line; unwrap reports the error"
)]
fn read_file_with_empty_relative_path_does_not_panic() {
    let dir = tempfile::tempdir().unwrap();
    // An empty path resolves to the workspace root itself, which
    // is a directory — read_to_string returns an Os error. Either
    // PathEscape, NotFound, or Io is acceptable; what we must NOT
    // do is panic.
    let r = read_file(dir.path(), "", None, None, 4096);
    assert!(r.is_err(), "empty path should error, got {r:?}");
}

#[test]
#[expect(
    clippy::absolute_paths,
    reason = "fully qualified paths appear in this test's assertions, which stay as written"
)]
#[expect(
    clippy::std_instead_of_core,
    reason = "the assertion names std paths and stays as written"
)]
#[expect(
    clippy::tests_outside_test_module,
    reason = "files under tests/ are separate integration-test crates built only by cargo test; a #[cfg(test)] module wrapper would add nothing"
)]
#[expect(
    clippy::unwrap_used,
    reason = "a failed setup, fixture or tool call should fail this test at that line; unwrap reports the error"
)]
fn search_with_pathological_regex_completes_in_bounded_time() {
    // Catastrophic-backtracking pattern on a backtracking engine:
    // `(a+)+$` on input "aaaaaaaaaaaaaaaaaab". On Perl/PCRE this
    // can run for seconds-to-minutes. The `regex` crate guarantees
    // linear time, so this must complete quickly. We assert on
    // wall-clock to lock in the property.
    let dir = tempfile::tempdir().unwrap();
    let payload = format!("{}b", "a".repeat(40));
    write(dir.path(), "evil.txt", &payload);

    let started = std::time::Instant::now();
    let result = search(dir.path(), "(a+)+$", Some("evil.txt"), 100);
    let elapsed = started.elapsed();
    assert!(result.is_ok(), "search must not error: {result:?}");
    assert!(
        elapsed < std::time::Duration::from_secs(2),
        "linear-time guarantee violated: {elapsed:?}"
    );
}

#[test]
#[expect(
    clippy::expect_used,
    reason = "a failed setup, fixture or tool call should fail this test at that line with the labelled message"
)]
#[expect(
    clippy::indexing_slicing,
    reason = "indexes results whose length this test sets up or asserts; an out-of-range index fails the test, as it should"
)]
#[expect(
    clippy::tests_outside_test_module,
    reason = "files under tests/ are separate integration-test crates built only by cargo test; a #[cfg(test)] module wrapper would add nothing"
)]
#[expect(
    clippy::unused_result_ok,
    reason = "the trap fixture writes are best-effort as written; this lint-only change keeps the test's setup unchanged"
)]
#[expect(
    clippy::unwrap_used,
    reason = "a failed setup, fixture or tool call should fail this test at that line; unwrap reports the error"
)]
fn search_walks_safely_past_binary_files_in_workspace() {
    let dir = tempfile::tempdir().unwrap();
    write(dir.path(), "src/x.rs", "needle here\n");
    // A file with non-UTF-8 bytes (a small fragment of an ELF
    // header). search opens via read_to_string which fails on
    // non-UTF-8; the implementation skips silently.
    fs::write(
        dir.path().join("bin/blob.so"),
        [0x7f, b'E', b'L', b'F', 0, 0, 0, 0, 0, 0, 0, 0],
    )
    .ok();
    fs::create_dir_all(dir.path().join("bin")).ok();
    fs::write(
        dir.path().join("bin/blob.so"),
        [0x7f, b'E', b'L', b'F', 0, 0, 0, 0, 0, 0, 0, 0],
    )
    .unwrap();

    let hits = search(dir.path(), "needle", None, 100).expect("ok");
    assert_eq!(hits.len(), 1, "must find the text file");
    assert_eq!(hits[0].path, "src/x.rs");
}

#[test]
#[expect(
    clippy::min_ident_chars,
    reason = "short bindings are read by this test's assertions; renaming them would edit those assertions"
)]
#[expect(
    clippy::tests_outside_test_module,
    reason = "files under tests/ are separate integration-test crates built only by cargo test; a #[cfg(test)] module wrapper would add nothing"
)]
#[expect(
    clippy::unwrap_used,
    reason = "a failed setup, fixture or tool call should fail this test at that line; unwrap reports the error"
)]
fn read_file_against_workspace_root_is_rejected_or_errors() {
    // Some attackers try to read the directory itself. Either
    // NotFound (since it's not a regular file), Io, or PathEscape
    // are acceptable — what we must NOT do is succeed and return
    // arbitrary bytes.
    let dir = tempfile::tempdir().unwrap();
    let r = read_file(dir.path(), ".", None, None, 4096);
    assert!(
        r.is_err(),
        "reading the workspace root must error, got {r:?}"
    );
}

#[test]
#[expect(
    clippy::min_ident_chars,
    reason = "short bindings are read by this test's assertions; renaming them would edit those assertions"
)]
#[expect(
    clippy::tests_outside_test_module,
    reason = "files under tests/ are separate integration-test crates built only by cargo test; a #[cfg(test)] module wrapper would add nothing"
)]
#[expect(
    clippy::unwrap_used,
    reason = "a failed setup, fixture or tool call should fail this test at that line; unwrap reports the error"
)]
fn search_with_relative_dot_dot_in_path_is_rejected() {
    let dir = tempfile::tempdir().unwrap();
    write(dir.path(), "src/x.rs", "x\n");
    // Even with workspace-relative wrapping, a `..` component in
    // the input path triggers the explicit ParentDir guard before
    // canonicalize() runs.
    let r = search(dir.path(), "x", Some("src/../../etc"), 100);
    assert!(
        matches!(r, Err(WorkspaceToolError::PathEscape(_))),
        "dot-dot path must be rejected, got {r:?}"
    );
}

/// Run git for fixture setup only, isolated from the host git config so the
/// fixture does not depend on (or run) anything the developer configured.
#[expect(
    clippy::unwrap_used,
    reason = "a failed setup, fixture or tool call should fail this test at that line; unwrap reports the error"
)]
fn fixture_git(dir: &Path, args: &[&str]) -> String {
    let output = Command::new("git")
        .env("GIT_CONFIG_NOSYSTEM", "true")
        .env("GIT_CONFIG_GLOBAL", "/dev/null")
        .env("GIT_TERMINAL_PROMPT", "0")
        .env("HOME", "/dev/null")
        .env("XDG_CONFIG_HOME", "/dev/null")
        .env_remove("GIT_DIR")
        .env_remove("GIT_WORK_TREE")
        .env_remove("GIT_INDEX_FILE")
        .env_remove("GIT_COMMON_DIR")
        .env_remove("GIT_OBJECT_DIRECTORY")
        .env_remove("GIT_ALTERNATE_OBJECT_DIRECTORIES")
        .env_remove("GIT_PREFIX")
        .arg("-C")
        .arg(dir)
        .args(args)
        .output()
        .unwrap();
    assert!(
        output.status.success(),
        "fixture git {args:?} failed: {}",
        String::from_utf8_lossy(&output.stderr)
    );
    String::from_utf8(output.stdout).unwrap()
}

#[tokio::test]
#[expect(
    clippy::tests_outside_test_module,
    reason = "files under tests/ are separate integration-test crates built only by cargo test; a #[cfg(test)] module wrapper would add nothing"
)]
#[expect(
    clippy::unwrap_used,
    reason = "a failed setup, fixture or tool call should fail this test at that line; unwrap reports the error"
)]
async fn prepared_workspace_removes_clone_url_and_denies_git_config_reads() {
    let fixture = tempfile::tempdir().unwrap();
    let src = fixture.path().join("src");
    let bare = fixture.path().join("bare.git");
    fs::create_dir_all(&src).unwrap();
    fixture_git(&src, &["init", "--quiet"]);
    write(&src, "lib.rs", "pub fn f() {}\n");
    fixture_git(&src, &["add", "lib.rs"]);
    fixture_git(
        &src,
        &[
            "-c",
            "user.name=fixture",
            "-c",
            "user.email=fixture@example.invalid",
            "-c",
            "commit.gpgsign=false",
            "commit",
            "--quiet",
            "-m",
            "fixture",
        ],
    );
    let head_sha = fixture_git(&src, &["rev-parse", "HEAD"]).trim().to_owned();
    fixture_git(
        fixture.path(),
        &[
            "clone",
            "--quiet",
            "--bare",
            src.to_str().unwrap(),
            bare.to_str().unwrap(),
        ],
    );

    let workspace = prepare_workspace_from_clone_url(
        &format!("file://{}", bare.display()),
        &head_sha,
        None,
        None,
    )
    .await
    .unwrap();

    let seen = fs::read_to_string(workspace.path().join(".git/config")).unwrap();
    let userinfo_url = regex::Regex::new(r"://[^/@\s]+@").unwrap();
    assert!(
        !seen.contains("[remote \"origin\"]"),
        "origin remote leaked into .git/config:\n{seen}"
    );
    assert!(
        !seen.contains("url ="),
        "a remote URL leaked into .git/config:\n{seen}"
    );
    assert!(
        !userinfo_url.is_match(&seen),
        "a URL with userinfo leaked into .git/config:\n{seen}"
    );
    assert!(matches!(
        read_file(workspace.path(), ".git/config", None, None, 128),
        Err(WorkspaceToolError::Denied(path)) if path == ".git/config"
    ));
}

/// Commit everything in `dir` with a fixed fixture identity; return the SHA.
fn fixture_commit(dir: &Path, message: &str) -> String {
    fixture_git(dir, &["add", "-A"]);
    fixture_git(
        dir,
        &[
            "-c",
            "user.name=fixture",
            "-c",
            "user.email=fixture@example.invalid",
            "-c",
            "commit.gpgsign=false",
            "commit",
            "--quiet",
            "-m",
            message,
        ],
    );
    fixture_git(dir, &["rev-parse", "HEAD"]).trim().to_owned()
}

#[expect(
    clippy::default_numeric_fallback,
    reason = "test code: untyped literals in assertions and JSON fixtures; a suffix would trip separated_literal_suffix or unseparated_literal_suffix instead"
)]
#[expect(
    clippy::unwrap_used,
    reason = "a failed setup, fixture or tool call should fail this test at that line; unwrap reports the error"
)]
fn pull_request_repo(root: &Path) -> PullRequestRepo {
    let src = root.join("src");
    let bare = root.join("bare.git");
    fs::create_dir_all(&src).unwrap();
    fixture_git(&src, &["init", "--quiet", "--initial-branch=main"]);
    write(&src, "lib.rs", "pub fn f() {}\n");
    fixture_commit(&src, "fork point");
    fixture_git(&src, &["checkout", "--quiet", "-b", "feature"]);
    write(&src, "lib.rs", "pub fn f() {}\npub fn g() {}\n");
    let reviewed_sha = fixture_commit(&src, "f1");
    write(
        &src,
        "lib.rs",
        "pub fn f() {}\npub fn g() {}\npub fn h() {}\n",
    );
    let head_sha = fixture_commit(&src, "f2");
    fixture_git(&src, &["checkout", "--quiet", "main"]);
    for n in 1..=3 {
        write(&src, "base.txt", &format!("base v{n}\n"));
        fixture_commit(&src, &format!("b{n}"));
    }
    let base_sha = fixture_git(&src, &["rev-parse", "HEAD"]).trim().to_owned();
    fixture_git(&src, &["checkout", "--quiet", "--orphan", "unrelated"]);
    write(&src, "lib.rs", "unrelated\n");
    let unrelated_sha = fixture_commit(&src, "unrelated root");
    fixture_git(&src, &["checkout", "--quiet", "main"]);
    fixture_git(
        root,
        &[
            "clone",
            "--quiet",
            "--bare",
            src.to_str().unwrap(),
            bare.to_str().unwrap(),
        ],
    );
    PullRequestRepo {
        credentialed_url: format!(
            "file://oauth2:{CREDENTIAL_SENTINEL}@localhost{}",
            bare.display()
        ),
        head_sha,
        base_sha,
        reviewed_sha,
        unrelated_sha,
    }
}

/// Every regular file under `dir`, recursively.
#[expect(
    clippy::absolute_paths,
    reason = "the test spells out crate paths (std, tempfile, ar_prompts and similar) inline where it uses them, as written; importing each into the shared test module for one use would widen every test's namespace"
)]
#[expect(
    clippy::else_if_without_else,
    reason = "lines or entries matching neither branch are skipped on purpose"
)]
#[expect(
    clippy::filetype_is_file,
    reason = "the fixture walk reads only regular files; symlinks and other entry types are skipped on purpose"
)]
#[expect(
    clippy::unwrap_used,
    reason = "a failed setup, fixture or tool call should fail this test at that line; unwrap reports the error"
)]
fn files_under(dir: &Path) -> Vec<std::path::PathBuf> {
    let mut files = Vec::new();
    let mut pending = vec![dir.to_path_buf()];
    while let Some(next) = pending.pop() {
        for entry_result in fs::read_dir(&next).unwrap() {
            let entry = entry_result.unwrap();
            let file_type = entry.file_type().unwrap();
            if file_type.is_dir() {
                pending.push(entry.path());
            } else if file_type.is_file() {
                files.push(entry.path());
            }
        }
    }
    files
}

/// No file under the workspace's `.git` (config, `FETCH_HEAD`, reflogs,
/// `shallow`, packed refs, leftover locks) holds the clone credential, and
/// the on-disk config has no remote URL.
#[expect(
    clippy::unwrap_used,
    reason = "a failed setup, fixture or tool call should fail this test at that line; unwrap reports the error"
)]
fn assert_no_clone_credential_in_git_dir(workspace: &Path) {
    for file in files_under(&workspace.join(".git")) {
        let bytes = fs::read(&file).unwrap();
        let leaked = bytes
            .windows(CREDENTIAL_SENTINEL.len())
            .any(|window| window == CREDENTIAL_SENTINEL.as_bytes());
        assert!(
            !leaked,
            "clone credential left in {}:\n{}",
            file.display(),
            String::from_utf8_lossy(&bytes)
        );
    }
    let seen = fs::read_to_string(workspace.join(".git/config")).unwrap();
    assert!(
        !seen.contains("[remote \"origin\"]") && !seen.contains("url ="),
        "a remote leaked into .git/config:\n{seen}"
    );
}

/// The full production fetch sequence (head, base, previously reviewed
/// commit, deepening rounds) runs with the credentialed URL before the
/// remote is removed; none of those fetches may leave the credential where
/// the LLM `read_file` tool can reach it (T5).
#[tokio::test]
#[expect(
    clippy::tests_outside_test_module,
    reason = "files under tests/ are separate integration-test crates built only by cargo test; a #[cfg(test)] module wrapper would add nothing"
)]
#[expect(
    clippy::unwrap_used,
    reason = "a failed setup, fixture or tool call should fail this test at that line; unwrap reports the error"
)]
async fn merge_base_fetches_leave_no_clone_credential_in_the_git_dir() {
    let fixture = tempfile::tempdir().unwrap();
    let repo = pull_request_repo(fixture.path());

    let workspace = prepare_workspace_from_clone_url(
        &repo.credentialed_url,
        &repo.head_sha,
        Some(&repo.base_sha),
        Some(&repo.reviewed_sha),
    )
    .await
    .unwrap();

    // Both merge bases were found, so every fetch in the sequence ran.
    workspace.pr_diff().await.unwrap();
    workspace.incremental_diff().await.unwrap();
    assert_no_clone_credential_in_git_dir(workspace.path());
}

/// A failed merge-base lookup (unrelated histories after the deepening
/// rounds, or a previously reviewed commit the host no longer has) still
/// removes the credentialed remote.
#[tokio::test]
#[expect(
    clippy::assertions_on_result_states,
    reason = "the assertion stays as written; it checks only whether the call failed or succeeded"
)]
#[expect(
    clippy::tests_outside_test_module,
    reason = "files under tests/ are separate integration-test crates built only by cargo test; a #[cfg(test)] module wrapper would add nothing"
)]
#[expect(
    clippy::unwrap_used,
    reason = "a failed setup, fixture or tool call should fail this test at that line; unwrap reports the error"
)]
async fn failed_merge_base_lookups_leave_no_clone_credential_in_the_git_dir() {
    let fixture = tempfile::tempdir().unwrap();
    let repo = pull_request_repo(fixture.path());

    let unrelated = prepare_workspace_from_clone_url(
        &repo.credentialed_url,
        &repo.head_sha,
        Some(&repo.unrelated_sha),
        None,
    )
    .await
    .unwrap();
    assert!(unrelated.pr_diff().await.is_err());
    assert_no_clone_credential_in_git_dir(unrelated.path());

    let force_pushed_away = "0123456789abcdef0123456789abcdef01234567";
    let missing_previous = prepare_workspace_from_clone_url(
        &repo.credentialed_url,
        &repo.head_sha,
        Some(&repo.base_sha),
        Some(force_pushed_away),
    )
    .await
    .unwrap();
    assert!(missing_previous.incremental_diff().await.is_err());
    assert_no_clone_credential_in_git_dir(missing_previous.path());
}

#[cfg(unix)]
#[test]
#[expect(
    clippy::tests_outside_test_module,
    clippy::expect_used,
    reason = "synthetic checkout and public mapper"
)]
fn finding_evidence_checks_the_checkout_even_for_diff_paths() {
    use ar_prompts::validate_review_output;
    use ar_review::output_to_review_request;

    const THIRD: i32 = 3;
    const SECOND: i32 = 2;
    const LINE: u32 = 1;
    let parent = tempdir().expect("checkout parent");
    let root = parent.path().join("repo");
    fs::create_dir_all(&root).expect("checkout");
    let outside = parent.path().join("outside");
    fs::write(&outside, "outside").expect("outside");
    fs::write(root.join("caller.rs"), "first\n\n").expect("caller");
    fs::write(root.join(".env"), "private").expect("sensitive fixture");
    fs::write(root.join("empty"), "").expect("empty");
    symlink("caller.rs", root.join("inside")).expect("internal alias");
    symlink(".", root.join("sub")).expect("directory alias");
    symlink(&outside, root.join("escape")).expect("escape");
    symlink(".env", root.join("alias")).expect("alias");
    fixture_git(&root, &["init"]);
    let head = fixture_commit(&root, "reviewed");
    fs::write(root.join("later.rs"), "later").expect("later");
    fixture_commit(&root, "advance checkout");
    fs::write(root.join("scratch.rs"), "untracked").expect("untracked");
    fs::write(root.join("caller.rs"), "first\n\nthird\n").expect("worktree edit");
    let diff = "diff --git a/a.rs b/a.rs\nnew file mode 100644\n@@ -0,0 +1 @@\n+first\ndiff --git a/escape b/escape\nnew file mode 100644\n@@ -0,0 +1 @@\n+outside\n";
    let mut posting = ar_review::Posting::new("forgejo", "org/repo", 7, &head, diff);
    posting.workspace = Some(&root);
    for path in [
        "scratch.rs",
        "later.rs",
        "inside",
        "sub/caller.rs",
        "escape",
        "alias",
        ".env",
        "empty",
        "../outside",
        "../../etc/passwd",
        &outside.to_string_lossy(),
        "missing",
    ] {
        let raw = serde_json::json!({"summary":"","findings":[
            {"path":"a.rs","line_start":LINE,"severity":"error","message":"Fix this","evidence":[
                {"path":path,"line":LINE,"note":"invalid citation"},
                {"path":"caller.rs","line":SECOND,"note":"Valid</details>\n```suggestion"},
                {"path":"caller.rs","line":THIRD,"note":"past end"}
            ]}
        ]});
        let output = validate_review_output(&raw.to_string()).expect("keep finding");
        if path == "escape" {
            let patch_only = ar_review::Posting::new("forgejo", "org/repo", 7, "head", diff);
            let request = output_to_review_request(&output, &patch_only);
            let body = &request.comments.first().expect("inline finding").body;
            assert!(body.contains("invalid citation"));
        }
        let request = output_to_review_request(&output, &posting);
        let body = &request.comments.first().expect("inline finding").body;
        assert!(body.contains("`caller.rs:2` \u{2014} Valid&lt;/details&gt;"));
        assert_eq!(body.matches("</details>").count(), 2);
        assert!(!body.contains("```suggestion"));
        assert!(!body.contains("invalid citation"), "{path}");
        assert!(!body.contains("past end"));
    }
}

/// T3b: invalid branch names never select guidance.
#[tokio::test]
#[expect(
    clippy::absolute_paths,
    clippy::tests_outside_test_module,
    clippy::expect_used,
    reason = "public integration fixture"
)]
async fn invalid_guideline_branch_preserves_workspace() {
    let root = tempfile::tempdir().expect("tempdir");
    let repo = pull_request_repo(root.path());
    let workspace = ar_review::workspace::prepare_with_guidelines(
        &repo.credentialed_url,
        &repo.head_sha,
        None,
        None,
        "main..other",
        &ar_review::config::GuidelineFiles::default(),
    )
    .await
    .expect("workspace");
    assert!(workspace.path().join("lib.rs").exists());
    assert!(!workspace.path().join(".git/refs/ar/base").exists());
}

#[cfg(test)]
mod directory_listing {
    use super::*;
    #[test]
    #[expect(
        clippy::expect_used,
        reason = "workspace creation and listing must succeed"
    )]
    fn list_dir_rejects_external_paths_and_skips_links() {
        let workspace = tempdir().expect("workspace");
        let root = workspace.path();
        let outside = tempdir().expect("outside");
        symlink(outside.path(), root.join("linked")).expect("directory link");
        for path in ["linked", "..", outside.path().to_str().expect("UTF-8 path")] {
            assert!(matches!(
                list_dir(root, path, 2, 200),
                Err(WorkspaceToolError::PathEscape(_))
            ));
        }
        assert_eq!(list_dir(root, ".", 2, 200).expect("root").len(), 0);
    }

    #[test]
    #[expect(
        clippy::expect_used,
        reason = "workspace creation and listing must succeed"
    )]
    fn list_dir_returns_only_the_first_two_hundred_entries() {
        let workspace = tempdir().expect("workspace");
        for number in (u32::MIN..10_000).rev() {
            write(workspace.path(), &format!("{number:04}"), "");
        }
        let entries = list_dir(workspace.path(), ".", 2, 200).expect("listing");
        assert_eq!(
            entries,
            (u32::MIN..200)
                .map(|number| format!("{number:04}"))
                .collect::<Vec<_>>()
        );
    }
}

#[cfg(test)]
mod identifier_lookups {
    use super::*;
    use ar_review::agent_loop::Toolbox;
    #[test]
    #[expect(clippy::expect_used, reason = "fixture setup must succeed")]
    fn module_suffixes_use_typescript_lookups() {
        for path in ["module.mts", "module.cts"] {
            let dir = tempdir().expect("workspace");
            fs::write(
                dir.path().join(path),
                "export function target() {}\ntarget()",
            )
            .expect("source");
            let toolbox = Toolbox::new(dir.path());
            assert_eq!(toolbox.find_references("target"), format!("{path}:2"));
            assert_eq!(
                toolbox.find_callers("target"),
                format!("{path}:2 in <module>")
            );
        }
    }

    #[test]
    #[expect(clippy::expect_used, reason = "fixture setup must succeed")]
    fn transparent_typescript_callees() {
        let dir = tempdir().expect("workspace");
        fs::write(dir.path().join("a.ts"), "function run() {\ntarget!();\n(obj.target as Fn)();\n(target satisfies Fn)();\n(<Fn>target)();\n}").expect("source");
        let toolbox = Toolbox::new(dir.path());
        assert_eq!(
            toolbox.find_callers("target"),
            "a.ts:2 in run\na.ts:3 in run\na.ts:4 in run\na.ts:5 in run"
        );
    }

    #[test]
    #[expect(clippy::expect_used, reason = "fixture setup must succeed")]
    fn references_keep_script_dollar_signs_in_names() {
        let dir = tempdir().expect("workspace");
        fs::write(
            dir.path().join("ui.tsx"),
            "$target()\ntarget$more()\ntarget()",
        )
        .expect("source");
        fs::write(dir.path().join("lib.js"), "$target()\ntarget$more()").expect("source");
        let toolbox = Toolbox::new(dir.path());
        assert_eq!(toolbox.find_references("target"), "ui.tsx:3");
        for (name, row) in [("$target", "1"), ("target$more", "2")] {
            let references = toolbox.find_references(name);
            let mut hits = references.lines().collect::<Vec<_>>();
            hits.sort_unstable();
            assert_eq!(hits, [format!("lib.js:{row}"), format!("ui.tsx:{row}")]);
        }
    }

    #[test]
    #[expect(clippy::expect_used, reason = "fixture setup must succeed")]
    fn references_preserve_mixed_go_assignments() {
        let dir = tempdir().expect("workspace");
        fs::write(dir.path().join("main.go"), "package main\nfunc f() {\nvar err error\nvalue, err := load()\nerr, next := again()\n}").expect("source");
        assert_eq!(
            Toolbox::new(dir.path()).find_references("err"),
            "main.go:4\nmain.go:5"
        );
    }

    #[test]
    #[expect(clippy::expect_used, reason = "fixture setup must succeed")]
    fn references_preserve_writes_after_python_targets() {
        for header in [
            "for target in items:",
            "for key, target in items:",
            "for (target, value) in items:",
            "with resource() as target:",
            "if target := read():",
            "target, other = pair\nif ready:",
            "try:\n    run()\nexcept Error as target:",
        ] {
            let dir = tempdir().expect("workspace");
            let source = format!("{header}\n    target = normalize(target)");
            fs::write(dir.path().join("app.py"), &source).expect("source");
            assert_eq!(
                Toolbox::new(dir.path()).find_references("target"),
                format!("app.py:{}", source.lines().count()),
                "{header}"
            );
        }
    }

    #[test]
    #[expect(clippy::expect_used, reason = "fixture setup must succeed")]
    fn python_defaults_bind_in_enclosing_scope() {
        let dir = tempdir().expect("workspace");
        let source = "def f(x=(target := 1)): pass\ntarget = normalize(target)";
        fs::write(dir.path().join("app.py"), source).expect("source");
        assert_eq!(
            Toolbox::new(dir.path()).find_references("target"),
            "app.py:2"
        );
    }

    #[test]
    #[expect(clippy::expect_used, reason = "fixture setup must succeed")]
    fn python_lambda_body_does_not_bind_in_enclosing_scope() {
        let dir = tempdir().expect("workspace");
        let source = "f = lambda: (target := 1)\ntarget = 2\nprint(target)";
        fs::write(dir.path().join("app.py"), source).expect("source");
        assert_eq!(
            Toolbox::new(dir.path()).find_references("target"),
            "app.py:3"
        );
    }

    #[test]
    #[expect(clippy::expect_used, reason = "fixture setup must succeed")]
    fn python_lambda_parameters_precede_writes() {
        let dir = tempdir().expect("workspace");
        for parameter in ["target", "target=None", "*target", "**target"] {
            let source = format!("f = lambda {parameter}: (\n    target := normalize(target)\n)");
            fs::write(dir.path().join("app.py"), source).expect("source");
            assert_eq!(
                Toolbox::new(dir.path()).find_references("target"),
                "app.py:2",
                "{parameter}"
            );
        }
    }

    #[test]
    #[expect(clippy::expect_used, reason = "fixture setup must succeed")]
    fn python_typed_variadic_parameters_precede_writes() {
        let dir = tempdir().expect("workspace");
        for parameter in ["*target: int", "**target: int"] {
            let source = format!("def f({parameter}):\n    target = normalize(target)");
            fs::write(dir.path().join("app.py"), source).expect("source");
            assert_eq!(
                Toolbox::new(dir.path()).find_references("target"),
                "app.py:2",
                "{parameter}"
            );
        }
    }

    #[test]
    #[expect(clippy::expect_used, reason = "fixture setup must succeed")]
    fn script_private_names_are_distinct() {
        let dir = tempdir().expect("workspace");
        let source = "class C {\n  #target() {}\n  target() {}\n  run() {\n    this.target();\n    this.#target();\n  }\n}";
        fs::write(dir.path().join("app.js"), source).expect("source");
        let tools = Toolbox::new(dir.path());
        assert_eq!(tools.find_references("target"), "app.js:5");
        assert_eq!(tools.find_references("#target"), "app.js:6");
    }

    #[test]
    #[expect(clippy::expect_used, reason = "fixture setup must succeed")]
    fn script_named_constructors_have_callers() {
        for path in ["app.js", "app.ts", "app.tsx"] {
            let dir = tempdir().expect("workspace");
            let source =
                "function build() {\n  new Target();\n  new ns.Target();\n  new Target;\n}";
            fs::write(dir.path().join(path), source).expect("source");
            assert_eq!(
                Toolbox::new(dir.path()).find_callers("Target"),
                format!("{path}:2 in build\n{path}:3 in build\n{path}:4 in build")
            );
        }
    }

    #[test]
    #[expect(clippy::expect_used, reason = "fixture setup must succeed")]
    fn generic_instantiation_preserves_callers() {
        for path in ["app.ts", "app.tsx"] {
            let dir = tempdir().expect("workspace");
            let source = "function build() {\n target<number>();\n (target<number>)();\n (obj.target<number>)();\n}";
            fs::write(dir.path().join(path), source).expect("source");
            assert_eq!(
                Toolbox::new(dir.path()).find_callers("target"),
                format!("{path}:2 in build\n{path}:3 in build\n{path}:4 in build")
            );
        }
    }

    #[test]
    #[expect(clippy::expect_used, reason = "fixture setup must succeed")]
    fn jsx_text_is_not_a_call() {
        for path in ["app.jsx", "app.js", "app.mjs", "app.cjs"] {
            let dir = tempdir().expect("workspace");
            let source = "const text = <p>target()</p>;\nconst view = <p>{target()}</p>;";
            fs::write(dir.path().join(path), source).expect("source");
            assert_eq!(
                Toolbox::new(dir.path()).find_callers("target"),
                format!("{path}:2 in <module>")
            );
        }
    }

    #[test]
    #[expect(clippy::expect_used, reason = "fixture setup must succeed")]
    fn script_comparisons_are_not_calls_in_javascript() {
        for path in [
            "app.js", "app.jsx", "app.mjs", "app.cjs", "app.ts", "app.tsx",
        ] {
            let dir = tempdir().expect("workspace");
            let source = "const result = lower < middle > (upper);\nlower(upper);\nlower < middle > (upper)();";
            fs::write(dir.path().join(path), source).expect("source");
            let expected = if matches!(path, "app.ts" | "app.tsx") {
                format!("{path}:1 in <module>\n{path}:2 in <module>\n{path}:3 in <module>")
            } else {
                format!("{path}:2 in <module>")
            };
            if path.contains(".js") || path.ends_with("mjs") || path.ends_with("cjs") {
                assert_eq!(
                    Toolbox::new(dir.path()).find_callers("upper"),
                    format!("{path}:3 in <module>")
                );
            }
            assert_eq!(Toolbox::new(dir.path()).find_callers("lower"), expected);
        }
    }

    #[test]
    #[expect(clippy::expect_used, reason = "fixture setup must succeed")]
    fn raw_rust_callers_share_a_name_with_ordinary_calls() {
        let dir = tempdir().expect("workspace");
        fs::write(dir.path().join("a.rs"), "fn r#target() {}\nfn run() {\nr#target();\ntarget();\nobj.r#target();\nr#target!();\n}").expect("source");
        let toolbox = Toolbox::new(dir.path());
        let expected = "a.rs:3 in run\na.rs:4 in run\na.rs:5 in run\na.rs:6 in run";
        assert_eq!(toolbox.find_callers("target"), expected);
        assert_eq!(toolbox.find_callers("r#target"), expected);
        assert_eq!(
            toolbox.find_references("target"),
            "a.rs:3\na.rs:4\na.rs:5\na.rs:6"
        );
        assert_eq!(
            toolbox.find_references("r#target"),
            "a.rs:3\na.rs:5\na.rs:6"
        );
    }

    #[test]
    #[expect(clippy::expect_used, reason = "fixture setup must succeed")]
    fn go_clause_bindings_exclude_declarations_and_retain_writes() {
        for (header, expected) in [
            ("for target := range items {", "a.go:4"),
            ("for _, target := range items {", "a.go:4"),
            ("for target = range items {", "a.go:3\na.go:4"),
            ("select { case target := <-ch:", "a.go:4"),
            ("select { case target = <-ch:", "a.go:3\na.go:4"),
            ("switch target := v.(type) { case int:", "a.go:4"),
        ] {
            let dir = tempdir().expect("workspace");
            fs::write(
                dir.path().join("a.go"),
                format!("package p\nfunc run() {{\n{header}\n report(target)\n}}\n}}"),
            )
            .expect("source");
            assert_eq!(
                Toolbox::new(dir.path()).find_references("target"),
                expected,
                "{header}"
            );
        }
    }

    #[test]
    #[expect(clippy::expect_used, reason = "fixture setup must succeed")]
    fn script_local_bindings_are_distinct_from_uses() {
        for path in ["app.js", "app.ts", "app.tsx"] {
            for source in [
                "try {} catch (target) {\n report(target);\n}",
                "for (const target of items) {\n report(target);\n}",
                "for (let target in items) {\n report(target);\n}",
                "function run(...target) {\n report(target);\n}",
                "let target;\nfor (target of items) {}",
            ] {
                let dir = tempdir().expect("workspace");
                fs::write(dir.path().join(path), source).expect("source");
                assert_eq!(
                    Toolbox::new(dir.path()).find_references("target"),
                    format!("{path}:2"),
                    "{source}"
                );
            }
        }
        let dir = tempdir().expect("workspace");
        fs::write(
            dir.path().join("types.ts"),
            "function run<T>(\n values: T[]) {}",
        )
        .expect("source");
        assert_eq!(Toolbox::new(dir.path()).find_references("T"), "types.ts:2");
    }

    #[test]
    #[expect(clippy::expect_used, reason = "fixture setup must succeed")]
    fn imported_local_names_are_definitions() {
        for (path, source) in [
            ("a.ts", "import { original as target } from './dep';"),
            ("a.js", "import { original as target } from './dep';"),
            ("a.tsx", "import * as target from './original';"),
            ("a.jsx", "import target from './original';"),
            ("b.js", "import { target } from './original';"),
            ("b.ts", "import target = require('./original');"),
            ("a.py", "from dep import original as target"),
            ("a.rs", "use dep::original as target;"),
            ("a.go", "import target \"original\""),
        ] {
            let dir = tempdir().expect("workspace");
            fs::write(dir.path().join(path), format!("{source}\ntarget();")).expect("source");
            let toolbox = Toolbox::new(dir.path());
            assert_eq!(toolbox.find_references("target"), format!("{path}:2"));
            assert_eq!(toolbox.find_references("original"), format!("{path}:1"));
        }
    }

    #[test]
    #[expect(clippy::expect_used, reason = "fixture setup must succeed")]
    fn script_function_expressions_prefer_the_innermost_name() {
        for path in ["app.js", "app.ts", "app.tsx"] {
            let dir = tempdir().expect("workspace");
            let source = "const wrapper = function inner() { target(); };\n(function once(){ target(); })();\nconst fallback = function(){ target(); };\nconst it = function* gen(){ target(); };\nfunction* stream(){ target(); }\nconst outer = class Nested { value = target(); };";
            fs::write(dir.path().join(path), source).expect("source");
            assert_eq!(Toolbox::new(dir.path()).find_callers("target"),
                format!("{path}:1 in inner\n{path}:2 in once\n{path}:3 in fallback\n{path}:4 in gen\n{path}:5 in stream\n{path}:6 in Nested"));
        }
    }

    #[test]
    #[expect(clippy::expect_used, reason = "fixture setup must succeed")]
    fn rust_impl_headers_refer_to_existing_types() {
        let dir = tempdir().expect("workspace");
        let source = "struct Target;\nimpl Target {}\nimpl Trait for Target {}";
        fs::write(dir.path().join("lib.rs"), source).expect("source");
        assert_eq!(
            Toolbox::new(dir.path()).find_references("Target"),
            "lib.rs:2\nlib.rs:3"
        );
    }

    #[test]
    #[expect(clippy::expect_used, reason = "fixture setup must succeed")]
    fn references_preserve_python_writes() {
        let dir = tempdir().expect("workspace");
        let source = "target = 1
target = 2
def outer():
    target = 3
    target = 4
    def inner():
        nonlocal target
        target = 5
def update():
    global target
    target = 6
def reset(target: int):
    target = 7
";
        fs::write(dir.path().join("app.py"), source).expect("source");
        assert_eq!(
            Toolbox::new(dir.path()).find_references("target"),
            "app.py:2\napp.py:5\napp.py:7\napp.py:8\napp.py:10\napp.py:11\napp.py:13"
        );
    }

    #[test]
    #[expect(clippy::expect_used, reason = "fixture setup must succeed")]
    fn references_skip_simple_bindings() {
        let dir = tempdir().expect("workspace");
        for (path, source) in [
            ("value.ts", "export const target = 1;\nconsole.log(target);"),
            ("view.tsx", "const target = (() => 1);\ntarget();"),
            ("value.rs", "fn f() { let target = 1;\nuse_it(target); }"),
            (
                "value.go",
                "package main\nfunc f() { target := 1\nprintln(target) }",
            ),
            ("value.py", "target = 1\nprint(target)"),
        ] {
            fs::write(dir.path().join(path), source).expect("source");
        }
        let references = Toolbox::new(dir.path()).find_references("target");
        let mut hits = references.lines().collect::<Vec<_>>();
        hits.sort_unstable();
        assert_eq!(
            hits,
            [
                "value.go:3",
                "value.py:2",
                "value.rs:2",
                "value.ts:2",
                "view.tsx:2"
            ]
        );
    }

    #[test]
    #[expect(clippy::expect_used, reason = "fixture setup must succeed")]
    fn callers_distinguish_grouped_initializers() {
        let dir = tempdir().expect("workspace");
        fs::write(
            dir.path().join("value.go"),
            "package main\nvar (\nfirst = load()\nsecond = load()\n)\nconst (\nA = len(\"a\")\nB = len(\"bb\")\n)",
        ).expect("source");
        let toolbox = Toolbox::new(dir.path());
        assert_eq!(
            toolbox.find_callers("load"),
            "value.go:3 in first\nvalue.go:4 in second"
        );
        assert_eq!(
            toolbox.find_callers("len"),
            "value.go:7 in A\nvalue.go:8 in B"
        );
    }

    #[test]
    #[expect(clippy::expect_used, reason = "fixture setup must succeed")]
    fn callers_pair_go_initializers_by_position() {
        let dir = tempdir().expect("workspace");
        let source = "package main\nvar (\nfirst, second = loadFirst(), /* next */ loadSecond()\n)\nvar a, b = pair()\nconst A, B = len(\"a\"), len(\"bb\")\nvar c, d = loadFirst(), loadSecond()\nvar _, handler = register(), load()\nfunc init() { var _ = register() }";
        fs::write(dir.path().join("value.go"), source).expect("source");
        let toolbox = Toolbox::new(dir.path());
        assert_eq!(
            toolbox.find_callers("loadFirst"),
            "value.go:3 in first\nvalue.go:7 in c"
        );
        assert_eq!(
            toolbox.find_callers("loadSecond"),
            "value.go:3 in second\nvalue.go:7 in d"
        );
        assert_eq!(
            toolbox.find_callers("register"),
            "value.go:8 in <module>\nvalue.go:9 in init"
        );
        assert_eq!(toolbox.find_callers("load"), "value.go:8 in handler");
        assert_eq!(toolbox.find_callers("pair"), "value.go:5 in <module>");
        assert_eq!(
            toolbox.find_callers("len"),
            "value.go:6 in A\nvalue.go:6 in B"
        );
    }

    #[test]
    #[expect(clippy::expect_used, reason = "fixture setup must succeed")]
    fn references_exclude_named_declarations() {
        for (path, source) in [
            (
                "app.go",
                "package main\ntype Target = Original\nvar value Target",
            ),
            (
                "app.go",
                "package main\nfunc f(Target int) {\n use(Target)\n}",
            ),
            (
                "app.go",
                "package main\nfunc f(Target ...int) {\n use(Target)\n}",
            ),
            (
                "app.go",
                "package main\ntype S struct { Target int }\nvar value = s.Target",
            ),
            (
                "app.go",
                "package main\nfunc f[Target any]() {\n var value Target\n}",
            ),
            (
                "app.rs",
                "// source\nfn f(Target: i32) {\n use_value(Target);\n}",
            ),
            (
                "app.ts",
                "// source\nfunction f(Target: number) {\n use(Target);\n}",
            ),
            (
                "app.ts",
                "// source\nfunction f(Target?: number) {\n use(Target);\n}",
            ),
            (
                "app.ts",
                "// source\nclass C { Target = 42; }\nuse(c.Target);",
            ),
            ("app.ts", "// source\nconst f = Target =>\n use(Target);"),
        ] {
            let dir = tempdir().expect("workspace");
            fs::write(dir.path().join(path), source).expect("source");
            assert_eq!(
                Toolbox::new(dir.path()).find_references("Target"),
                format!("{path}:3"),
                "{source}"
            );
        }
    }

    #[test]
    #[expect(clippy::expect_used, reason = "fixture setup must succeed")]
    fn type_member_declarations_are_not_references() {
        for (path, source) in [
            ("app.go", "package main\ntype Reader interface { Read() error }\nfunc f(r Reader) { r.Read() }"),
            ("app.rs", "// source\ntrait Reader { type Read; }\nfn f<T: Reader>(r: T::Read) {}"),
            ("app.rs", "// source\nenum Mode { Read }\nfn f() { let _ = Mode::Read; }"),
            ("app.rs", "// source\nstruct Mode { Read: bool }\nfn f(m: Mode) { let _ = m.Read; }"),
            ("app.ts", "// source\ninterface Reader { Read: () => void }\nr.Read();"),
            ("app.ts", "// source\nabstract class Reader { abstract Read(): void }\nr.Read();"),
            ("app.ts", "// source\nenum Mode { Read }\nuse(Mode.Read);"),
            ("app.ts", "// source\nenum Mode { Read = 1 }\nuse(Mode.Read);"),
        ] {
            let dir = tempdir().expect("workspace");
            fs::write(dir.path().join(path), source).expect("source");
            assert_eq!(
                Toolbox::new(dir.path()).find_references("Read"),
                format!("{path}:3"),
                "{source}"
            );
        }
    }

    #[test]
    #[expect(clippy::expect_used, reason = "fixture setup must succeed")]
    fn lookups_distinguish_same_line_functions_and_skip_arrow_definitions() {
        let dir = tempdir().expect("workspace");
        fs::write(
            dir.path().join("lib.rs"),
            "fn first() {} fn second() { target(); }",
        )
        .expect("source");
        fs::write(
            dir.path().join("ui.ts"),
            "const target = () => 1;\nconst wrap = () => target();",
        )
        .expect("typescript");
        let toolbox = Toolbox::new(dir.path());
        assert_eq!(
            toolbox.find_callers("target"),
            "lib.rs:1 in second\nui.ts:2 in wrap"
        );
        let references = toolbox.find_references("target");
        let mut hits = references.lines().collect::<Vec<_>>();
        hits.sort_unstable();
        assert_eq!(hits, ["lib.rs:1", "ui.ts:2"]);
    }

    #[test]
    #[expect(clippy::expect_used, reason = "fixture setup must succeed")]
    fn lookups_bound_hits_and_reuse_calls_across_clones() {
        let dir = tempdir().expect("workspace");
        let toolbox = Toolbox::new(dir.path());
        let path = dir.path().join("a.rs");
        fs::write(
            &path,
            format!(
                "impl Example {{\nfn nested() {{\n{} }} }}",
                "target();\n".repeat(70)
            ),
        )
        .expect("calls");
        let callers = toolbox.find_callers("target");
        assert_eq!(callers.lines().count(), 40);
        assert!(callers.starts_with("a.rs:3 in nested\n"));
        assert_eq!(toolbox.find_references("target").lines().count(), 64);
        fs::remove_file(path).expect("remove fixture");
        assert_eq!(toolbox.clone().find_callers("target"), callers);
    }

    #[test]
    #[expect(clippy::expect_used, reason = "fixture setup must succeed")]
    fn lookups_treat_names_literally_and_skip_sensitive_or_large_files() {
        let dir = tempdir().expect("workspace");
        let toolbox = Toolbox::new(dir.path());
        fs::write(
            dir.path().join("a.py"),
            "def target(): pass\ntarget_more()\ntarget()\n# ../target and t.*t",
        )
        .expect("source");
        fs::write(dir.path().join("id_rsa.py"), "target()").expect("credential");
        fs::write(
            dir.path().join("big.py"),
            format!("target()\n{}", " ".repeat(1024 * 1024)),
        )
        .expect("large");
        symlink(dir.path().join("id_rsa.py"), dir.path().join("alias.py")).expect("link");
        assert_eq!(toolbox.find_callers("target"), "a.py:3 in <module>");
        assert_eq!(toolbox.find_references("target"), "a.py:3\na.py:4");
        for name in ["../target", "t.*t"] {
            assert_eq!(toolbox.find_callers(name), "");
            assert_eq!(toolbox.find_references(name), "a.py:4");
        }
    }

    #[test]
    #[expect(clippy::expect_used, reason = "fixture setup must succeed")]
    fn references_skip_only_the_line_naming_the_definition() {
        let dir = tempdir().expect("workspace");
        fs::write(dir.path().join("lib.rs"), "fn\n target() {\n target();\n}").expect("source");
        let toolbox = Toolbox::new(dir.path());
        assert_eq!(toolbox.find_references("target"), "lib.rs:3");
    }
}
