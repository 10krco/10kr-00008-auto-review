//! Read-only inspection tools the agentic verifier exposes to the LLM.
//!
//! Operations:
//! - [`list_dir`]: list a directory up to two levels deep.
//! - [`read_file`]: read a workspace-relative file, optionally
//!   restricted to a 1-indexed inclusive line range.
//! - [`search`]: regex-search a single file or the whole workspace.
//!
//! These functions enforce that the resolved target stays inside the
//! workspace root (no `..` traversal, no symlinks pointing outside)
//! and skip credential-like paths.
//! The cloned PR contents are attacker-controlled, but reading them
//! into the LLM prompt is no different from including the diff —
//! prompt-injection risk is identical and already accepted upstream.
//! What we *don't* do is execute anything in the workspace; the LLM
//! gets bytes-in-bytes-out.
//!
//! Each function caps its output (file bytes / search match count) to
//! keep tool results from blowing past the cheap-tier model's context
//! window. The caps are conservative defaults; the agentic verifier
//! takes them as parameters so future callers can tune.

use crate::diff::char_boundary_prefix;
use crate::workspace::evidence_text;
use alloc::collections::BTreeSet;
use ar_index::sensitive::is_credential_path;
use globset::GlobSet;
use regex::Regex;
use std::fs;
use std::io;
use std::path::{Component, Path, PathBuf};

/// Cap on directory-tree recursion depth. A malicious PR could
/// commit `a/b/c/.../z/` nested thousands of levels deep (most
/// filesystems allow it even though POSIX `PATH_MAX` = 4096
/// usually prevents the path string from being usable). Each
/// `walk_dir` frame uses a few hundred bytes of stack, so an
/// unbounded recursion eventually overflows the default 8 MiB
/// stack. 64 covers any reasonable repo and matches what
/// `find -maxdepth` operators typically use.
const WALK_MAX_DEPTH: usize = 64;

/// Hard cap on the bytes `scan_file` will pull into memory per
/// file. Files committed to a PR are attacker-controllable;
/// without this, a malicious 1+ GiB committed text file would
/// OOM the gateway during the agentic verifier's search pass.
/// 1 MiB matches the indexer's per-file limit and easily covers
/// any source file the verifier would meaningfully grep.
const SCAN_FILE_MAX_BYTES: u64 = 1024 * 1024;

/// Why a workspace tool call failed.
#[derive(Debug, thiserror::Error)]
pub enum WorkspaceToolError {
    /// The search pattern is not a valid regex.
    #[error("invalid regex: {0}")]
    BadRegex(String),
    /// The requested or resolved workspace-relative path is credential-like.
    #[error("access denied: credential-like path")]
    Denied(String),
    /// Reading the workspace failed for a reason other than "not found".
    #[error("io: {0}")]
    Io(#[from] io::Error),
    /// The target does not exist, is not a regular file, or is over the
    /// read cap.
    #[error("path not found: {0}")]
    NotFound(String),
    /// The target resolves outside the workspace root.
    #[error("path escapes workspace root: {0}")]
    PathEscape(String),
}

/// Result of a [`read_file`] call. `truncated` is set when we
/// surrendered a tail because the requested range exceeded
/// `max_bytes`.
#[derive(Debug, Clone)]
#[non_exhaustive]
pub struct ReadResult {
    pub content: String,
    pub end_line: u32,
    pub path: String,
    pub start_line: u32,
    pub truncated: bool,
}

/// Single match record from [`search`].
#[derive(Debug, Clone)]
#[non_exhaustive]
pub struct SearchHit {
    pub line: u32,
    pub line_text: String,
    pub path: String,
}

/// Read a workspace-relative file. When `start_line` and `end_line`
/// are both `Some`, only that 1-indexed inclusive range is returned;
/// when both are `None`, the whole file (subject to `max_bytes`).
///
/// # Errors
///
/// - [`WorkspaceToolError::PathEscape`] if `rel_path` resolves outside
///   `workspace_root` (covers `..` traversal and absolute paths).
/// - [`WorkspaceToolError::Denied`] if the requested or resolved path is
///   credential-like.
/// - [`WorkspaceToolError::NotFound`] if the resolved path doesn't
///   exist or isn't a regular file.
#[inline]
pub fn read_file(
    workspace_root: &Path,
    rel_path: &str,
    start_line: Option<u32>,
    end_line: Option<u32>,
    max_bytes: usize,
) -> Result<ReadResult, WorkspaceToolError> {
    read_file_filtered(
        &GlobSet::empty(),
        workspace_root,
        rel_path,
        start_line,
        end_line,
        max_bytes,
    )
}

/// Apply the configured review exclusions before producing tool results.
#[expect(
    clippy::pub_with_shorthand,
    reason = "rustfmt normalizes restricted visibility"
)]
pub(super) fn read_file_filtered(
    ignored: &GlobSet,
    workspace_root: &Path,
    rel_path: &str,
    start_line: Option<u32>,
    end_line: Option<u32>,
    max_bytes: usize,
) -> Result<ReadResult, WorkspaceToolError> {
    let (_, resolved) = resolve_inside(workspace_root, rel_path, ignored)?;
    // Refuse to pull a 1 GiB file into RAM just to truncate it
    // afterwards. The same 1 MiB cap as scan_file: matches the
    // indexer's per-file ceiling and covers any source file the
    // verifier would meaningfully read.
    if let Ok(meta) = fs::metadata(&resolved) {
        if meta.len() > SCAN_FILE_MAX_BYTES {
            return Err(WorkspaceToolError::NotFound(format!(
                "{rel_path} (exceeds {SCAN_FILE_MAX_BYTES} byte read cap)"
            )));
        }
    }
    let raw = fs::read_to_string(&resolved).map_err(|err| {
        if err.kind() == io::ErrorKind::NotFound {
            WorkspaceToolError::NotFound(rel_path.into())
        } else {
            WorkspaceToolError::Io(err)
        }
    })?;
    let total_lines = line_number(raw.lines().count());
    let (start, end) = match (start_line, end_line) {
        (Some(first), Some(last)) if first >= 1 && last >= first => {
            (first, last.min(total_lines.max(1)))
        }
        _ => (1, total_lines.max(1)),
    };
    let mut content = String::new();
    for (idx, line) in raw.lines().enumerate() {
        let line_no = line_number(idx).saturating_add(1);
        if line_no < start {
            continue;
        }
        if line_no > end {
            break;
        }
        content.push_str(line);
        content.push('\n');
    }
    let truncated = if content.len() > max_bytes {
        let keep = char_boundary_prefix(&content, max_bytes).len();
        content.truncate(keep);
        true
    } else {
        false
    };
    Ok(ReadResult {
        path: rel_path.into(),
        start_line: start,
        end_line: end,
        content,
        truncated,
    })
}

/// A citation must name the file itself, including each parent directory.
/// A symlink's target has different line coordinates in the reviewed tree.
#[expect(
    clippy::pub_with_shorthand,
    reason = "rustfmt normalizes restricted visibility"
)]
pub(super) fn has_evidence_line(root: &Path, head: &str, path: &str, line: u32) -> bool {
    let Ok((canonical_root, resolved)) = resolve_inside(root, path, &GlobSet::empty()) else {
        return false;
    };
    canonical_root.join(path).as_os_str() == resolved.as_os_str()
        && resolved.is_file()
        && evidence_text(&canonical_root, head, path, SCAN_FILE_MAX_BYTES)
            .is_some_and(|text| line > 0 && line <= line_number(text.lines().count()))
}

/// Search the workspace for lines matching `pattern`. When
/// `rel_path` is `Some`, only that file or directory is searched.
/// The recursive walk skips credential-like paths and heavy directories (`.git`, `target`,
/// `node_modules`, `vendor`, `__pycache__`, `.venv`, `dist`, `build`,
/// `.next`, `.cache`).
///
/// Output is capped at `max_hits` (excess matches are silently
/// discarded — the caller can fall back to a more specific search).
///
/// # Errors
///
/// - [`WorkspaceToolError::BadRegex`] if `pattern` does not compile.
/// - [`WorkspaceToolError::PathEscape`] if `rel_path` resolves outside
///   `workspace_root`.
/// - [`WorkspaceToolError::Denied`] if the requested or resolved path is
///   credential-like.
/// - [`WorkspaceToolError::NotFound`] if `rel_path` names nothing, or
///   something that is neither a file nor a directory.
#[inline]
pub fn search(
    workspace_root: &Path,
    pattern: &str,
    rel_path: Option<&str>,
    max_hits: usize,
) -> Result<Vec<SearchHit>, WorkspaceToolError> {
    search_filtered(
        &GlobSet::empty(),
        workspace_root,
        pattern,
        rel_path,
        max_hits,
    )
}

/// Apply the configured review exclusions before producing tool results.
#[expect(
    clippy::pub_with_shorthand,
    reason = "rustfmt normalizes restricted visibility"
)]
pub(super) fn search_filtered(
    ignored: &GlobSet,
    workspace_root: &Path,
    pattern: &str,
    rel_path: Option<&str>,
    max_hits: usize,
) -> Result<Vec<SearchHit>, WorkspaceToolError> {
    let regex = Regex::new(pattern)
        .map_err(|err| WorkspaceToolError::BadRegex(format!("/{pattern}/: {err}")))?;

    let target = match rel_path {
        Some(rel) => Some(resolve_inside(workspace_root, rel, ignored)?),
        None => None,
    };

    let mut hits: Vec<SearchHit> = Vec::new();

    if let Some((canonical_root, path)) = target {
        if path.is_file() {
            scan_file(&canonical_root, &path, &regex, &mut hits, max_hits);
        } else if path.is_dir() {
            walk_dir(ignored, &canonical_root, &path, &regex, &mut hits, max_hits);
        } else {
            return Err(WorkspaceToolError::NotFound(
                rel_path.unwrap_or("").to_owned(),
            ));
        }
    } else {
        walk_dir(
            ignored,
            workspace_root,
            workspace_root,
            &regex,
            &mut hits,
            max_hits,
        );
    }
    Ok(hits)
}

/// 1-based line numbers are `u32` in tool results; a count that does not
/// fit saturates (files are capped at [`SCAN_FILE_MAX_BYTES`], far below).
fn line_number(count: usize) -> u32 {
    u32::try_from(count).unwrap_or(u32::MAX)
}

/// Search every file under `dir`, starting at depth zero.
fn walk_dir(
    ignored: &GlobSet,
    workspace_root: &Path,
    dir: &Path,
    regex: &Regex,
    hits: &mut Vec<SearchHit>,
    max_hits: usize,
) {
    walk_dir_at_depth(ignored, workspace_root, dir, regex, hits, max_hits, 0);
}

/// Recursive step of [`walk_dir`]: skips credential-like paths, heavy
/// directories and symlinks, and stops at [`WALK_MAX_DEPTH`] or `max_hits`.
fn walk_dir_at_depth(
    ignored: &GlobSet,
    workspace_root: &Path,
    dir: &Path,
    regex: &Regex,
    hits: &mut Vec<SearchHit>,
    max_hits: usize,
    depth: usize,
) {
    if hits.len() >= max_hits || depth >= WALK_MAX_DEPTH {
        return;
    }
    let Ok(entries) = fs::read_dir(dir) else {
        return; // Skip unreadable directories silently.
    };
    for entry in entries.flatten() {
        if hits.len() >= max_hits {
            return;
        }
        let path = entry.path();
        let name = path
            .file_name()
            .and_then(|os_name| os_name.to_str())
            .unwrap_or_default();
        let Ok(relative) = path.strip_prefix(workspace_root) else {
            continue;
        };
        if ignored.is_match(relative)
            || is_skipped_dirname(name)
            || is_credential_path(&relative.to_string_lossy())
        {
            continue;
        }
        // Skip symlinks. A malicious PR could commit a directory
        // symlink that points back into the workspace (or itself);
        // following it would either spin indefinitely or escape
        // workspace_root via the canonicalize path. The agentic
        // verifier reads source code, not symlinked content, so
        // dropping them is safe.
        let Ok(file_type) = entry.file_type() else {
            continue;
        };
        if file_type.is_symlink() {
            continue;
        }
        if file_type.is_dir() {
            walk_dir_at_depth(
                ignored,
                workspace_root,
                &path,
                regex,
                hits,
                max_hits,
                depth.saturating_add(1),
            );
            continue;
        }
        #[expect(
            clippy::filetype_is_file,
            reason = "only regular files are scanned; opening a fifo, socket or device node \
                      committed to the PR could block or misbehave"
        )]
        let is_regular_file = file_type.is_file();
        if is_regular_file {
            scan_file(workspace_root, &path, regex, hits, max_hits);
        }
    }
}

/// Append the lines of `path` that match `regex` to `hits`, up to
/// `max_hits`. Oversized, binary, non-UTF-8 and unreadable files are
/// skipped.
fn scan_file(
    workspace_root: &Path,
    path: &Path,
    regex: &Regex,
    hits: &mut Vec<SearchHit>,
    max_hits: usize,
) {
    if hits.len() >= max_hits {
        return;
    }
    // Stat first; refuse to read pathologically large files. A PR
    // committing a 1 GiB text file would otherwise slurp it into
    // RAM here.
    if let Ok(meta) = fs::metadata(path) {
        if meta.len() > SCAN_FILE_MAX_BYTES {
            return;
        }
    }
    let Ok(content) = fs::read_to_string(path) else {
        return; // Binary / non-utf8 / unreadable files skipped.
    };
    let rel = path
        .strip_prefix(workspace_root)
        .unwrap_or(path)
        .display()
        .to_string();
    for (idx, line) in content.lines().enumerate() {
        if hits.len() >= max_hits {
            break;
        }
        if regex.is_match(line) {
            hits.push(SearchHit {
                path: rel.clone(),
                line: line_number(idx).saturating_add(1),
                line_text: line.to_owned(),
            });
        }
    }
}

/// Directory names the workspace walk never descends into.
fn is_skipped_dirname(name: &str) -> bool {
    matches!(
        name,
        ".git"
            | "target"
            | "node_modules"
            | "vendor"
            | "third_party"
            | "__pycache__"
            | ".venv"
            | "dist"
            | "build"
            | ".next"
            | ".cache"
    )
}

/// List the first workspace-relative entries in lexical order. A trailing
/// slash marks a directory. Depth one lists only immediate children.
///
/// # Errors
///
/// Returns an error for paths outside the workspace, excluded directories,
/// symlink components or an unreadable starting directory.
#[inline]
pub fn list_dir(
    workspace: &Path,
    rel: &str,
    depth: usize,
    max_entries: usize,
) -> Result<Vec<String>, WorkspaceToolError> {
    list_dir_filtered(&GlobSet::empty(), workspace, rel, depth, max_entries)
}

/// Apply the configured review exclusions before producing tool results.
#[expect(
    clippy::pub_with_shorthand,
    reason = "rustfmt normalizes restricted visibility"
)]
pub(super) fn list_dir_filtered(
    ignored: &GlobSet,
    workspace: &Path,
    rel: &str,
    depth: usize,
    max_entries: usize,
) -> Result<Vec<String>, WorkspaceToolError> {
    let (root, start) = resolve_inside(workspace, rel, ignored)?;
    let mut requested = root.clone();
    for component in Path::new(rel).components() {
        requested.push(component);
        if is_skipped_dirname(&component.as_os_str().to_string_lossy())
            || requested.symlink_metadata()?.is_symlink()
        {
            return Err(WorkspaceToolError::Denied(rel.into()));
        }
    }
    let limit = max_entries.min(200);
    let mut names = BTreeSet::new();
    if depth > 0 && limit > 0 {
        collect_entries(ignored, &root, &start, limit, &mut names)?;
    }
    if depth >= 2 {
        // A child sorts after its directory, so directories outside the
        // first page cannot contribute entries to that page.
        let dirs: Vec<_> = names
            .iter()
            .filter(|name| name.ends_with('/'))
            .cloned()
            .collect();
        for dir in dirs {
            if names.contains(&dir) {
                collect_entries(ignored, &root, &root.join(dir), limit, &mut names)?;
            }
        }
    }
    Ok(names.into_iter().collect())
}

/// Keep only the lexically first entries across all visited directories.
fn collect_entries(
    ignored: &GlobSet,
    root: &Path,
    dir: &Path,
    limit: usize,
    names: &mut BTreeSet<String>,
) -> Result<(), WorkspaceToolError> {
    for candidate in fs::read_dir(dir)? {
        let entry = candidate?;
        let kind = entry.file_type()?;
        if kind.is_symlink()
            || (kind.is_dir() && is_skipped_dirname(&entry.file_name().to_string_lossy()))
        {
            continue;
        }
        let path = entry.path();
        let Some(rel) = path.strip_prefix(root).ok().and_then(Path::to_str) else {
            continue;
        };
        if ignored.is_match(rel) || is_credential_path(rel) {
            continue;
        }
        names.insert(if kind.is_dir() {
            format!("{rel}/")
        } else {
            rel.to_owned()
        });
        if names.len() > limit {
            names.pop_last();
        }
    }
    Ok(())
}

/// Shared lexical checks also apply when only the PR patch is available.
#[expect(
    clippy::pub_with_shorthand,
    reason = "rustfmt normalizes restricted visibility"
)]
pub(super) fn check_relative_path(rel_path: &str) -> Result<(), WorkspaceToolError> {
    let candidate = Path::new(rel_path);
    if candidate.is_absolute() {
        return Err(WorkspaceToolError::PathEscape(rel_path.into()));
    }
    // Walk components manually to reject `..` traversal even before
    // canonicalize() (which would error if the parent doesn't exist
    // for a symbolic-link-relative path).
    for comp in candidate.components() {
        if matches!(comp, Component::ParentDir) {
            return Err(WorkspaceToolError::PathEscape(rel_path.into()));
        }
    }
    if is_credential_path(rel_path) {
        return Err(WorkspaceToolError::Denied(rel_path.into()));
    }
    Ok(())
}

/// Return the canonical root and target after checking confinement and
/// denying credential-like paths in both the requested and resolved forms.
fn resolve_inside(
    workspace_root: &Path,
    rel_path: &str,
    ignored: &GlobSet,
) -> Result<(PathBuf, PathBuf), WorkspaceToolError> {
    check_relative_path(rel_path)?;
    let joined = workspace_root.join(rel_path);
    let canonical_root = workspace_root
        .canonicalize()
        .map_err(WorkspaceToolError::Io)?;
    let canonical = joined.canonicalize().map_err(|err| {
        if err.kind() == io::ErrorKind::NotFound {
            WorkspaceToolError::NotFound(rel_path.into())
        } else {
            WorkspaceToolError::Io(err)
        }
    })?;
    let Ok(relative) = canonical.strip_prefix(&canonical_root) else {
        return Err(WorkspaceToolError::PathEscape(rel_path.into()));
    };
    if ignored.is_match(relative)
        || ignored.is_match(rel_path)
        || is_credential_path(&relative.to_string_lossy())
    {
        return Err(WorkspaceToolError::Denied(rel_path.into()));
    }
    Ok((canonical_root, canonical))
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::Write as _;

    #[expect(
        clippy::absolute_paths,
        reason = "the test spells out crate paths (std, tempfile, ar_prompts and similar) inline where it uses them, as written; importing each into the shared test module for one use would widen every test's namespace"
    )]
    #[expect(
        clippy::unwrap_used,
        reason = "a failed setup, fixture or tool call should fail this test at that line; unwrap reports the error"
    )]
    fn write(dir: &Path, rel: &str, body: &str) {
        let path_buf = dir.join(rel);
        if let Some(parent) = path_buf.parent() {
            std::fs::create_dir_all(parent).unwrap();
        }
        let mut file = std::fs::File::create(&path_buf).unwrap();
        file.write_all(body.as_bytes()).unwrap();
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
        clippy::unwrap_used,
        reason = "a failed setup, fixture or tool call should fail this test at that line; unwrap reports the error"
    )]
    fn read_file_returns_full_content_when_no_range_given() {
        let dir = tempfile::tempdir().unwrap();
        write(dir.path(), "src/lib.rs", "line1\nline2\nline3\n");
        let r = read_file(dir.path(), "src/lib.rs", None, None, 4096).expect("ok");
        assert_eq!(r.start_line, 1);
        assert_eq!(r.end_line, 3);
        assert_eq!(r.content, "line1\nline2\nline3\n");
        assert!(!r.truncated);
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
        clippy::unwrap_used,
        reason = "a failed setup, fixture or tool call should fail this test at that line; unwrap reports the error"
    )]
    fn read_file_respects_line_range() {
        let dir = tempfile::tempdir().unwrap();
        write(dir.path(), "x.txt", "a\nb\nc\nd\ne\n");
        let r = read_file(dir.path(), "x.txt", Some(2), Some(4), 4096).expect("ok");
        assert_eq!(r.start_line, 2);
        assert_eq!(r.end_line, 4);
        assert_eq!(r.content, "b\nc\nd\n");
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
        clippy::unwrap_used,
        reason = "a failed setup, fixture or tool call should fail this test at that line; unwrap reports the error"
    )]
    fn read_file_clamps_end_to_total_lines() {
        let dir = tempfile::tempdir().unwrap();
        write(dir.path(), "x.txt", "a\nb\n");
        let r = read_file(dir.path(), "x.txt", Some(1), Some(99), 4096).expect("ok");
        assert_eq!(r.end_line, 2);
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
        clippy::unwrap_used,
        reason = "a failed setup, fixture or tool call should fail this test at that line; unwrap reports the error"
    )]
    fn read_file_marks_truncated_when_content_exceeds_max_bytes() {
        let dir = tempfile::tempdir().unwrap();
        write(dir.path(), "big.txt", &"x".repeat(2_000));
        let r = read_file(dir.path(), "big.txt", None, None, 100).expect("ok");
        assert!(r.truncated);
        assert!(r.content.len() <= 100);
    }

    #[test]
    #[expect(
        clippy::min_ident_chars,
        reason = "short bindings are read by this test's assertions; renaming them would edit those assertions"
    )]
    #[expect(
        clippy::unwrap_used,
        reason = "a failed setup, fixture or tool call should fail this test at that line; unwrap reports the error"
    )]
    fn read_file_rejects_parent_dir_traversal() {
        let dir = tempfile::tempdir().unwrap();
        let r = read_file(dir.path(), "../etc/passwd", None, None, 4096);
        assert!(matches!(r, Err(WorkspaceToolError::PathEscape(_))));
    }

    #[test]
    #[expect(
        clippy::min_ident_chars,
        reason = "short bindings are read by this test's assertions; renaming them would edit those assertions"
    )]
    #[expect(
        clippy::unwrap_used,
        reason = "a failed setup, fixture or tool call should fail this test at that line; unwrap reports the error"
    )]
    fn read_file_rejects_absolute_path() {
        let dir = tempfile::tempdir().unwrap();
        let r = read_file(dir.path(), "/etc/passwd", None, None, 4096);
        assert!(matches!(r, Err(WorkspaceToolError::PathEscape(_))));
    }

    #[test]
    #[expect(
        clippy::min_ident_chars,
        reason = "short bindings are read by this test's assertions; renaming them would edit those assertions"
    )]
    #[expect(
        clippy::unwrap_used,
        reason = "a failed setup, fixture or tool call should fail this test at that line; unwrap reports the error"
    )]
    fn read_file_returns_not_found_for_missing_file() {
        let dir = tempfile::tempdir().unwrap();
        let r = read_file(dir.path(), "nope.txt", None, None, 4096);
        assert!(matches!(r, Err(WorkspaceToolError::NotFound(_))));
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
        clippy::unwrap_used,
        reason = "a failed setup, fixture or tool call should fail this test at that line; unwrap reports the error"
    )]
    fn search_finds_matches_in_single_file() {
        let dir = tempfile::tempdir().unwrap();
        write(
            dir.path(),
            "src/auth.rs",
            "fn validate() {\n    panic!(\"oops\");\n}\n",
        );
        let hits = search(dir.path(), "panic!", Some("src/auth.rs"), 100).expect("ok");
        assert_eq!(hits.len(), 1);
        assert_eq!(hits[0].line, 2);
        assert!(hits[0].line_text.contains("panic!"));
    }

    #[test]
    #[expect(
        clippy::expect_used,
        reason = "a failed setup, fixture or tool call should fail this test at that line with the labelled message"
    )]
    #[expect(
        clippy::unwrap_used,
        reason = "a failed setup, fixture or tool call should fail this test at that line; unwrap reports the error"
    )]
    fn search_walks_workspace_when_no_path_given() {
        let dir = tempfile::tempdir().unwrap();
        write(dir.path(), "a.rs", "todo: refactor\n");
        write(dir.path(), "src/b.rs", "todo: rewrite\n");
        write(dir.path(), "src/c.rs", "no match here\n");
        let hits = search(dir.path(), "todo:", None, 100).expect("ok");
        assert_eq!(hits.len(), 2);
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
        clippy::unwrap_used,
        reason = "a failed setup, fixture or tool call should fail this test at that line; unwrap reports the error"
    )]
    fn search_skips_node_modules_and_target_directories() {
        let dir = tempfile::tempdir().unwrap();
        write(dir.path(), "src/x.rs", "needle\n");
        write(dir.path(), "node_modules/junk.js", "needle\n");
        write(dir.path(), "target/debug/y.rs", "needle\n");
        let hits = search(dir.path(), "needle", None, 100).expect("ok");
        assert_eq!(hits.len(), 1);
        assert_eq!(hits[0].path, "src/x.rs");
    }

    #[test]
    #[expect(
        clippy::expect_used,
        reason = "a failed setup, fixture or tool call should fail this test at that line with the labelled message"
    )]
    #[expect(
        clippy::unwrap_used,
        reason = "a failed setup, fixture or tool call should fail this test at that line; unwrap reports the error"
    )]
    fn search_caps_results_at_max_hits() {
        let dir = tempfile::tempdir().unwrap();
        write(dir.path(), "x.rs", "TODO\nTODO\nTODO\nTODO\nTODO\n");
        let hits = search(dir.path(), "TODO", Some("x.rs"), 3).expect("ok");
        assert_eq!(hits.len(), 3);
    }

    #[test]
    #[expect(
        clippy::min_ident_chars,
        reason = "short bindings are read by this test's assertions; renaming them would edit those assertions"
    )]
    #[expect(
        clippy::unwrap_used,
        reason = "a failed setup, fixture or tool call should fail this test at that line; unwrap reports the error"
    )]
    fn search_invalid_regex_is_an_error() {
        let dir = tempfile::tempdir().unwrap();
        let r = search(dir.path(), "(unclosed", None, 100);
        assert!(matches!(r, Err(WorkspaceToolError::BadRegex(_))));
    }

    #[test]
    #[expect(
        clippy::min_ident_chars,
        reason = "short bindings are read by this test's assertions; renaming them would edit those assertions"
    )]
    #[expect(
        clippy::unwrap_used,
        reason = "a failed setup, fixture or tool call should fail this test at that line; unwrap reports the error"
    )]
    fn search_rejects_path_escape() {
        let dir = tempfile::tempdir().unwrap();
        let r = search(dir.path(), "x", Some("../etc"), 100);
        assert!(matches!(r, Err(WorkspaceToolError::PathEscape(_))));
    }

    #[test]
    #[expect(
        clippy::absolute_paths,
        reason = "the test spells out crate paths (std, tempfile, ar_prompts and similar) inline where it uses them, as written; importing each into the shared test module for one use would widen every test's namespace"
    )]
    #[expect(
        clippy::create_dir,
        reason = "the test creates exactly one directory level under a fresh tempdir; create_dir_all would hide an unexpected missing parent"
    )]
    #[expect(
        clippy::default_numeric_fallback,
        reason = "test code: untyped literals in assertions and JSON fixtures; a suffix would trip separated_literal_suffix or unseparated_literal_suffix instead"
    )]
    #[expect(
        clippy::expect_used,
        reason = "a failed setup, fixture or tool call should fail this test at that line with the labelled message"
    )]
    #[expect(
        clippy::unwrap_used,
        reason = "a failed setup, fixture or tool call should fail this test at that line; unwrap reports the error"
    )]
    fn walk_dir_caps_recursion_depth() {
        // A malicious PR could commit a path nested thousands of
        // levels deep. Without the depth cap, walk_dir would
        // recurse until the stack overflows. With the cap (64),
        // the search returns silently with no hits past the cap.
        let dir = tempfile::tempdir().unwrap();
        // Build a 70-level deep tree; place a "needle" file at
        // each level so we can count how many levels were scanned.
        let mut path = dir.path().to_path_buf();
        for i in 0..70 {
            path = path.join(format!("d{i}"));
            std::fs::create_dir(&path).unwrap();
            std::fs::write(path.join("file.txt"), "needle\n").unwrap();
        }
        let hits = search(dir.path(), "needle", None, 1000).expect("ok");
        // Depth 0 is the root; depth 64 means we processed 64
        // levels of subdirectories. Each level has one file. So
        // we expect <= 64 hits (depending on whether the cap
        // counts inclusive or exclusive), never 70.
        assert!(
            hits.len() <= WALK_MAX_DEPTH,
            "expected ≤ {WALK_MAX_DEPTH} hits, got {}",
            hits.len()
        );
        assert!(
            hits.len() >= 30,
            "expected at least some hits to verify the walk worked, got {}",
            hits.len()
        );
    }

    #[test]
    #[expect(
        clippy::absolute_paths,
        reason = "the test spells out crate paths (std, tempfile, ar_prompts and similar) inline where it uses them, as written; importing each into the shared test module for one use would widen every test's namespace"
    )]
    #[expect(
        clippy::expect_used,
        reason = "a failed setup, fixture or tool call should fail this test at that line with the labelled message"
    )]
    #[expect(
        clippy::unwrap_used,
        reason = "a failed setup, fixture or tool call should fail this test at that line; unwrap reports the error"
    )]
    fn scan_file_skips_oversized_files() {
        // A PR can commit anything; without the size cap, a
        // committed 100 MiB text file would slurp into RAM. The
        // cap (1 MiB) skips the file silently — no error, no
        // hits.
        let dir = tempfile::tempdir().unwrap();
        let big_path = dir.path().join("huge.txt");
        // Write just over 1 MiB of content that matches.
        let payload = "needle\n".repeat(160_000); // ~1.1 MiB
        std::fs::write(&big_path, &payload).unwrap();
        // Also write a small file with the same content so we can
        // verify search is still working.
        write(dir.path(), "small.txt", "needle\n");

        let hits = search(dir.path(), "needle", None, 100).expect("ok");
        // Only the small file should be scanned.
        let small_hits: Vec<&SearchHit> =
            hits.iter().filter(|hit| hit.path == "small.txt").collect();
        let big_hits: Vec<&SearchHit> = hits.iter().filter(|hit| hit.path == "huge.txt").collect();
        assert_eq!(small_hits.len(), 1);
        assert!(
            big_hits.is_empty(),
            "oversized file must be skipped, got: {big_hits:?}"
        );
    }

    #[test]
    #[expect(
        clippy::absolute_paths,
        reason = "the test spells out crate paths (std, tempfile, ar_prompts and similar) inline where it uses them, as written; importing each into the shared test module for one use would widen every test's namespace"
    )]
    #[expect(
        clippy::expect_used,
        reason = "a failed setup, fixture or tool call should fail this test at that line with the labelled message"
    )]
    #[expect(
        clippy::panic,
        reason = "test code: panicking is how this test reports an unexpected variant or outcome"
    )]
    #[expect(
        clippy::unwrap_used,
        reason = "a failed setup, fixture or tool call should fail this test at that line; unwrap reports the error"
    )]
    #[expect(
        clippy::wildcard_enum_match_arm,
        reason = "test code: any other variant fails the test through the wildcard arm"
    )]
    fn read_file_rejects_oversized_files() {
        let dir = tempfile::tempdir().unwrap();
        let big_path = dir.path().join("huge.txt");
        // Just over 1 MiB.
        let payload = "x".repeat(1024 * 1024 + 100);
        std::fs::write(&big_path, &payload).unwrap();
        let err = read_file(dir.path(), "huge.txt", None, None, 4096)
            .expect_err("must reject oversized file");
        match err {
            WorkspaceToolError::NotFound(msg) => {
                assert!(msg.contains("read cap"), "expected cap message; got {msg}");
            }
            other => panic!("unexpected error class: {other:?}"),
        }
    }

    #[cfg(unix)]
    #[test]
    #[expect(
        clippy::absolute_paths,
        reason = "the test spells out crate paths (std, tempfile, ar_prompts and similar) inline where it uses them, as written; importing each into the shared test module for one use would widen every test's namespace"
    )]
    #[expect(
        clippy::expect_used,
        reason = "a failed setup, fixture or tool call should fail this test at that line with the labelled message"
    )]
    #[expect(
        clippy::indexing_slicing,
        reason = "indexes results whose length this test sets up or asserts; an out-of-range index fails the test, as it should"
    )]
    #[expect(
        clippy::unwrap_used,
        reason = "a failed setup, fixture or tool call should fail this test at that line; unwrap reports the error"
    )]
    fn walk_dir_skips_symlink_loop_without_spinning() {
        // A malicious PR could commit a directory symlink that
        // points back into the workspace (or itself). Without
        // skipping symlinks, walk_dir would either recurse forever
        // or canonicalize through the symlink and escape the
        // workspace root. The fix: skip every symlink entry.
        let dir = tempfile::tempdir().unwrap();
        write(dir.path(), "real.rs", "needle\n");

        // Create a self-referential symlink: dir/loop -> dir/
        std::os::unix::fs::symlink(dir.path(), dir.path().join("loop")).unwrap();
        // And a file symlink to a real file.
        std::os::unix::fs::symlink(dir.path().join("real.rs"), dir.path().join("alias.rs"))
            .unwrap();

        // Search would loop / multi-count without symlink skipping.
        // With the fix it returns once for the real file.
        let hits = search(dir.path(), "needle", None, 100).expect("ok");
        assert_eq!(hits.len(), 1, "expected one hit; got: {hits:?}");
        assert_eq!(hits[0].path, "real.rs");
    }
    #[test]
    #[expect(clippy::expect_used, reason = "fixture and listing must succeed")]
    fn list_dir_limits_depth_and_omits_excluded_paths() {
        let dir = tempfile::tempdir().expect("workspace");
        let root = dir.path();
        for path in [
            "z",
            "a/b/c",
            "a/file",
            "a/.env",
            "target/out",
            "a/vendor/file",
        ] {
            write(root, path, "");
        }
        assert_eq!(list_dir(root, ".", 1, 200).expect("shallow"), ["a/", "z"]);
        assert_eq!(
            list_dir(root, ".", 10, 200).expect("deep"),
            ["a/", "a/b/", "a/file", "z"]
        );
        assert_eq!(list_dir(root, "a", 1, 1).expect("limited"), ["a/b/"]);
        list_dir(root, "target", 1, 200).expect_err("excluded directory");
    }

    #[test]
    #[expect(clippy::expect_used, reason = "local read and search fixtures")]
    fn exact_caps_and_invalid_ranges_keep_the_full_selection() {
        let dir = tempfile::tempdir().expect("workspace");
        let root = dir.path();
        let body = format!("needle\n{}\n", "x".repeat(1024 * 1024 - 8));
        write(root, "limit", &body);
        assert_eq!(
            search(root, "needle", Some("limit"), 1)
                .expect("scan")
                .len(),
            1
        );
        let result = read_file(root, "limit", Some(1), Some(1), 7).expect("read");
        assert_eq!(result.content, "needle\n");
        assert!(!result.truncated);
        write(root, "short", "a\nb\n");
        for (first, last) in [(0, 1), (2, 1)] {
            let selection = read_file(root, "short", Some(first), Some(last), 4).expect("fallback");
            assert_eq!((selection.start_line, selection.end_line), (1, 2));
            assert_eq!(selection.content, "a\nb\n");
        }
        assert!(matches!(
            read_file(root, ".", None, None, 5),
            Err(WorkspaceToolError::Io(_))
        ));
        for (depth, limit) in [(0, 1), (1, 0)] {
            assert_eq!(
                list_dir(root, "short", depth, limit).expect("no enumeration"),
                Vec::<String>::new()
            );
        }
    }
}
