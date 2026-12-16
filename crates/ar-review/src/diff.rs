//! Bound the size of unified-diff content fed to the LLM.
//!
//! Without a cap, a 10-megabyte PR diff is just shoved at the model and
//! context windows are exceeded (or token cost spirals). The cap-strategy
//! here is intentionally simple: split the diff at file boundaries
//! (`diff --git ` markers) and accept files in order until the byte
//! budget is exhausted. Whatever is left is replaced with a summary
//! note so the model knows files were elided.
//!
//! A more sophisticated strategy (importance-rank hunks, summarize
//! remainder) is a Milestone 2 follow-up; this is the pragmatic floor.

use crate::ignored::{extract_diff_path, split_diff_sections};
use crate::scope::file_edits;
use alloc::borrow::Cow;
use ar_forge::ChangedFile;
use core::iter;
use core::ops::RangeInclusive;
use std::collections::HashMap;
use std::path::Path;

/// Default cap. Roughly ~25k tokens in worst-case English; well below
/// even a small reasoning model's context window.
pub const DEFAULT_MAX_DIFF_BYTES: usize = 100_000;

/// Shared cap for cheap-tier prompts (triage, verifier, agentic
/// verifier). Cheap-tier models often have
/// 32K-token windows; 40 KiB stays comfortably inside.
pub const CHEAP_TIER_DIFF_CAP: usize = 40 * 1024;

/// Inclusive postimage ranges kept separate even for adjacent hunks.
#[expect(
    clippy::pub_with_shorthand,
    reason = "rustfmt normalizes restricted visibility"
)]
pub(super) struct RightSideRanges<'diff>(HashMap<Cow<'diff, str>, RightFile<'diff>>);

/// Git may present a symlink target or submodule object ID as a line.
struct RightFile<'diff> {
    /// A mode-less patch cannot distinguish a regular file from a symlink.
    allows_evidence: bool,
    /// Keep the original ranges available for comment placement.
    hunks: Vec<RightHunk<'diff>>,
}

/// Actual postimage lines, preserving context and indentation.
struct RightHunk<'diff> {
    /// Lines numbered by the hunk header.
    lines: Vec<RightLine<'diff>>,
    /// Inclusive file coordinates.
    range: RangeInclusive<u32>,
}

/// Keep surrounding context for comparison without making it an edit.
struct RightLine<'diff> {
    /// Whether the patch introduces this line.
    added: bool,
    /// Postimage content without the patch marker.
    text: &'diff str,
}

impl RightSideRanges<'_> {
    /// Both endpoints must fit in the same hunk of this file.
    pub(super) fn contains(&self, finding: &ar_prompts::ReviewFinding) -> bool {
        self.hunk(finding).is_some()
    }

    /// Find the hunk that would receive a replacement.
    fn hunk(&self, finding: &ar_prompts::ReviewFinding) -> Option<&RightHunk<'_>> {
        self.0
            .get(finding.path.as_str())?
            .hunks
            .iter()
            .find(|hunk| {
                hunk.range.contains(&finding.line_start)
                    && hunk
                        .range
                        .contains(&finding.line_end.unwrap_or(finding.line_start))
            })
    }

    /// A visible postimage line proves that all earlier lines exist as well.
    pub(super) fn proves_line(&self, path: &str, line: u32) -> bool {
        self.0.get(path).is_some_and(|file| {
            file.allows_evidence && file.hunks.iter().any(|hunk| line <= *hunk.range.end())
        })
    }

    /// Validate against the exact reviewed patch, never a moving checkout.
    pub(super) fn suggestion_is_postable(&self, finding: &ar_prompts::ReviewFinding) -> bool {
        let Some(code) = finding.suggestion.as_deref() else {
            return false;
        };
        let start = finding.line_start;
        let end = finding.line_end.unwrap_or(start);
        // Keep model code from introducing hidden review metadata.
        if finding.side != ar_prompts::FindingSide::New
            || start == 0
            || end < start
            || end.saturating_sub(start) >= 50
            || code.len() > 4096
            || code.lines().count() > 50
            // A final bare CR becomes CRLF when the fence adds its newline.
            || code.lines().any(|line| line.contains('\r'))
            || code.contains("<!--")
        {
            return false;
        }
        self.hunk(finding).is_some_and(|hunk| {
            let offset = |line: u32| {
                usize::try_from(line.saturating_sub(*hunk.range.start())).unwrap_or(usize::MAX)
            };
            hunk.lines
                .get(offset(start)..=offset(end))
                .is_some_and(|current| {
                    let bytes = current
                        .iter()
                        .fold(current.len().saturating_sub(1), |size, line| {
                            size.saturating_add(line.text.len())
                        });
                    bytes <= 4096
                        && current.iter().any(|line| line.added)
                        && !current.iter().map(|line| line.text).eq(code.lines())
                })
        })
    }
}

/// Reconstruct the compare inventory, even for files absent from the PR.
/// A type change can be represented by a deletion and addition at one path.
#[expect(clippy::pub_with_shorthand, reason = "used by the review pipeline")]
pub(super) fn delta_files(diff: &str, truncated: bool) -> Vec<ChangedFile> {
    let mut files = HashMap::new();
    // Drop any incomplete header line before decoding filenames.
    let complete_lines = if truncated {
        diff.rsplit_once('\n').map_or("", |(complete, _)| complete)
    } else {
        diff
    };
    let mut sections = split_diff_sections(complete_lines).into_iter();
    while let Some(section) = sections.next() {
        let Some(path) = extract_diff_path(section) else {
            continue;
        };
        let file = files.entry(path).or_insert_with_key(|name| ChangedFile {
            filename: name.to_string(),
            status: String::new(),
            additions: Some(0),
            deletions: Some(0),
            changes: 0,
            patch: None,
            previous_filename: None,
        });
        let incomplete = truncated && sections.len() == 0;
        let status = section
            .lines()
            .take_while(|line| !line.starts_with("@@ "))
            .find_map(|line| {
                if line.starts_with("new file mode ") || line == "--- /dev/null" {
                    Some("added")
                } else if line.starts_with("deleted file mode ") || line == "+++ /dev/null" {
                    Some("removed")
                } else if line.starts_with("rename to ") {
                    Some("renamed")
                } else if line.starts_with("copy to ") {
                    Some("copied")
                } else {
                    None
                }
            })
            .unwrap_or_else(|| {
                if incomplete && !section.lines().any(|line| line.starts_with("@@ ")) {
                    "unknown"
                } else {
                    "modified"
                }
            });
        if file.status.is_empty() {
            status
        } else {
            "modified"
        }
        .clone_into(&mut file.status);
        if incomplete
            || section
                .lines()
                .take_while(|line| !line.starts_with("@@ "))
                .any(|line| {
                    line == "GIT binary patch"
                        || (line.starts_with("Binary files ") && line.ends_with(" differ"))
                })
        {
            file.additions = None;
            file.deletions = None;
            continue;
        }
        let (added, deleted) = file_edits(section, |_, _, _| {}).line_counts();
        let add = u32::try_from(added).unwrap_or(u32::MAX);
        let del = u32::try_from(deleted).unwrap_or(u32::MAX);
        file.additions = file.additions.map(|n| n.saturating_add(add));
        file.deletions = file.deletions.map(|n| n.saturating_add(del));
        file.changes = file.changes.saturating_add(add).saturating_add(del);
    }
    files.into_values().collect()
}

/// Index the right side of a unified diff without expanding declared line counts.
#[expect(
    clippy::pub_with_shorthand,
    reason = "rustfmt normalizes restricted visibility"
)]
pub(super) fn right_side_ranges(diff: &str) -> RightSideRanges<'_> {
    let mut files = HashMap::new();
    for section in split_diff_sections(diff) {
        if let Some(path) = extract_diff_path(section) {
            // Preserve the newline of a suppressed blank context line before the next hunk.
            let hunks = section
                .split_inclusive("\n@@ ")
                .skip(1)
                .filter_map(right_hunk)
                .collect();
            let allows_evidence = section
                .lines()
                .take_while(|line| !line.starts_with("@@ "))
                .any(|line| {
                    let mode = line
                        .strip_prefix("new file mode ")
                        .or_else(|| line.strip_prefix("new mode "))
                        .or_else(|| {
                            line.strip_prefix("index ")?
                                .split_once(' ')
                                .map(|(_, mode)| mode)
                        });
                    matches!(mode, Some("100644" | "100755"))
                });
            files.insert(
                path,
                RightFile {
                    allows_evidence,
                    hunks,
                },
            );
        }
    }
    RightSideRanges(files)
}

/// A truncated patch can contain fewer lines than the hunk header advertises.
fn right_hunk(hunk: &str) -> Option<RightHunk<'_>> {
    let (header, body) = hunk.split_once('\n')?;
    let (_, coordinates) = header.split_once(" +")?;
    let (range, _) = coordinates.split_once(" @@")?;
    let (start_text, count_text) = range.split_once(',').unwrap_or((range, "1"));
    let start = start_text.parse::<u32>().ok()?;
    let declared = count_text.parse::<u32>().ok()?;
    let lines: Vec<_> = body
        .lines()
        .take_while(|line| line.is_empty() || line.starts_with(['+', '-', ' ', '\\']))
        .filter_map(|line| {
            if line.is_empty() {
                Some(RightLine {
                    text: line,
                    added: false,
                })
            } else {
                line.strip_prefix(['+', ' ']).map(|text| RightLine {
                    text,
                    added: line.starts_with('+'),
                })
            }
        })
        .take(usize::try_from(declared).ok()?)
        .collect();
    let count = u32::try_from(lines.len()).ok()?;
    Some(RightHunk {
        lines,
        range: start..=start.checked_add(count.checked_sub(1)?)?,
    })
}

/// Collect at most three consecutive lines on the posted side, including context.
/// A patch may end mid-range. Only the new side can use the head checkout.
#[expect(
    clippy::pub_with_shorthand,
    reason = "rustfmt normalizes restricted visibility"
)]
pub(super) fn anchor_text(
    diff: &str,
    workspace: Option<&Path>,
    finding: &ar_prompts::ReviewFinding,
) -> String {
    let start = finding.line_start;
    let end = finding
        .line_end
        .unwrap_or(start)
        .clamp(start, start.saturating_add(2));
    let mut lines = Vec::new();
    if let Some(section) = split_diff_sections(diff)
        .into_iter()
        .find(|section| extract_diff_path(section).as_deref() == Some(finding.path.as_str()))
    {
        file_edits(section, |side, number, text| {
            if side == finding.side && (start..=end).contains(&number) {
                lines.push(text);
            }
        });
    }
    if finding.side == ar_prompts::FindingSide::New && lines.len() != (start..=end).count() {
        if let Some(file) = workspace.and_then(|root| {
            crate::read_file(root, &finding.path, Some(start), Some(end), usize::MAX).ok()
        }) {
            return file.content.trim().to_owned();
        }
    }
    lines.join("\n").trim().to_owned()
}

/// Cap `body` at `max_bytes` for inclusion in an LLM prompt.
///
/// When the body fits, returns it unchanged. When it exceeds the
/// cap, returns the prefix walked back to a UTF-8 character
/// boundary, plus a single trailing line containing `marker` (so
/// the model can see the body was abridged). Used by every
/// cheap-tier prompt builder that embeds the PR's unified diff.
#[inline]
#[must_use = "capping has no side effects; the capped body is the only result"]
pub fn cap_for_prompt(body: &str, max_bytes: usize, marker: &str) -> String {
    if body.len() <= max_bytes {
        return body.to_owned();
    }
    let prefix = char_boundary_prefix(body, max_bytes);
    let mut out =
        String::with_capacity(prefix.len().saturating_add(marker.len()).saturating_add(2));
    out.push_str(prefix);
    if !out.ends_with('\n') {
        out.push('\n');
    }
    out.push_str(marker);
    out.push('\n');
    out
}

/// Cap `body` at `max_bytes` for inclusion in an embedding request.
///
/// Unlike [`cap_for_prompt`], this returns the exact prefix (walked
/// back to a UTF-8 character boundary) with no trailing marker —
/// embeddings represent semantic content rather than literal text,
/// and a "[truncated]" suffix would only inflate token usage.
/// Hard upper bound: the returned string is `<= max_bytes`.
#[inline]
#[must_use = "capping has no side effects; the capped body is the only result"]
pub fn cap_for_embed(body: &str, max_bytes: usize) -> String {
    if body.len() <= max_bytes {
        return body.to_owned();
    }
    char_boundary_prefix(body, max_bytes).to_owned()
}

/// Cap a unified diff at `max_bytes`, splitting at `diff --git ` file
/// boundaries. Returns the original diff unchanged when it already fits.
#[inline]
#[must_use = "capping has no side effects; the capped diff is the only result"]
#[expect(
    clippy::module_name_repetitions,
    reason = "ar-cli (commands) and the red-team tests import this as ar_review::cap_diff; \
              renaming it breaks those callers"
)]
pub fn cap_diff(diff: &str, max_bytes: usize) -> String {
    if diff.len() <= max_bytes {
        return diff.to_owned();
    }

    let files = split_files(diff);
    if files.is_empty() {
        // No file markers found at all — fall back to a flat truncation.
        return truncate_flat(diff, max_bytes);
    }

    let mut out = String::with_capacity(max_bytes);
    let mut included: usize = 0;
    let mut omitted: usize = 0;
    for file in files {
        if out.len().saturating_add(file.len()) <= max_bytes {
            out.push_str(file);
            included = included.saturating_add(1);
        } else {
            omitted = omitted.saturating_add(1);
        }
    }

    if omitted > 0 {
        #[expect(
            clippy::format_push_string,
            reason = "a single trailing note per capped diff; write! into a String returns an \
                      infallible fmt::Result that would have to be discarded"
        )]
        #[expect(
            clippy::integer_division,
            clippy::integer_division_remainder_used,
            reason = "the note reports the cap in whole KiB, so rounding down is the intended \
                      display; 1024 is a non-zero constant"
        )]
        out.push_str(&format!(
            "\n\n[auto_review: omitted {omitted} file(s) to fit a {} KiB diff cap; included {included} file(s)]\n",
            max_bytes / 1024
        ));
    }

    out
}

/// Longest prefix of `text` that is at most `max_bytes` long and ends on a
/// UTF-8 character boundary.
#[expect(
    clippy::pub_with_shorthand,
    reason = "pub(crate) is the spelling rustfmt and the Rust reference use; the restriction \
              group also enables the opposite pub_without_shorthand, so one spelling must carry \
              an expectation"
)]
pub(crate) fn char_boundary_prefix(text: &str, max_bytes: usize) -> &str {
    text.get(..text.floor_char_boundary(max_bytes))
        .unwrap_or_default()
}

/// Split `diff` into per-file chunks, each starting at a `diff --git `
/// marker at the start of a line. Returns no chunks when no marker exists.
fn split_files(diff: &str) -> Vec<&str> {
    /// Header that opens each file section of a unified git diff.
    const MARKER: &str = "diff --git ";
    let starts: Vec<usize> = diff
        .match_indices(MARKER)
        .map(|(abs, _)| abs)
        .filter(|abs| {
            abs.checked_sub(1)
                .and_then(|prev| diff.as_bytes().get(prev))
                .is_none_or(|byte| *byte == b'\n')
        })
        .collect();
    let ends = starts.iter().skip(1).copied().chain(iter::once(diff.len()));
    starts
        .iter()
        .copied()
        .zip(ends)
        .filter_map(|(begin, end)| diff.get(begin..end))
        .collect()
}

/// Truncate `diff` to at most `max_bytes` on a character boundary and
/// append a note that the diff was cut.
fn truncate_flat(diff: &str, max_bytes: usize) -> String {
    let mut out = char_boundary_prefix(diff, max_bytes).to_owned();
    out.push_str("\n\n[auto_review: diff truncated to fit byte cap]\n");
    out
}

#[cfg(test)]
mod tests {
    #[test]
    fn suggestion_is_postable_only_for_changed_new_side_lines_in_one_hunk() {
        let patch =
            "diff --git a/x b/x\n@@ -1,2 +1,2 @@\n-old\n+new\n context\n@@ -4 +3 @@\n+later\n";
        let ranges = super::right_side_ranges(patch);
        let mut finding = ar_prompts::ReviewFinding {
            agent: None,
            original_message: None,
            evidence: Vec::new(),
            suggestion: Some("new\ncontext\n".into()),
            path: "x".into(),
            line_start: 1,
            line_end: Some(2),
            side: ar_prompts::FindingSide::New,
            severity: ar_prompts::ReviewSeverity::Error,
            message: "fix".into(),
            title: String::new(),
            category: ar_prompts::FindingCategory::Correctness,
        };
        assert!(!ranges.suggestion_is_postable(&finding));
        finding.suggestion = Some("ok\n".repeat(50));
        assert!(ranges.suggestion_is_postable(&finding));
        finding.line_start = 0;
        let malformed = super::right_side_ranges("diff --git a/x b/x\n@@ -0,0 +0,1 @@\n+bad\n");
        finding.line_end = None;
        assert!(!malformed.suggestion_is_postable(&finding));
        finding.line_start = 1;
        finding.line_end = Some(2);
        finding.suggestion = Some("new\r\ncontext\r\n".into());
        assert!(!ranges.suggestion_is_postable(&finding));
        finding.suggestion = Some("new\r\nchanged\r\n".into());
        assert!(ranges.suggestion_is_postable(&finding));
        finding.suggestion = Some("new\rchanged".into());
        assert!(!ranges.suggestion_is_postable(&finding));
        finding.suggestion = Some("new\n context".into());
        assert!(ranges.suggestion_is_postable(&finding));
        finding.line_end = Some(3);
        assert!(!ranges.suggestion_is_postable(&finding));
        finding.line_start = 2;
        finding.line_end = Some(1);
        assert!(!ranges.suggestion_is_postable(&finding));
        finding.line_end = None;
        assert!(!ranges.suggestion_is_postable(&finding));
        finding.line_start = 1;
        assert!(ranges.suggestion_is_postable(&finding));
        finding.side = ar_prompts::FindingSide::Old;
        assert!(!ranges.suggestion_is_postable(&finding));
        finding.side = ar_prompts::FindingSide::New;
        finding.line_start = 1;
        let large = format!(
            "diff --git a/x b/x\n@@ -0,0 +1,51 @@\n{}",
            "+x\n".repeat(51)
        );
        let spans = super::right_side_ranges(&large);
        finding.line_end = Some(51);
        assert!(!spans.suggestion_is_postable(&finding));
        finding.line_end = Some(50);
        finding.suggestion = Some("\u{e9}".repeat(2048));
        assert!(spans.suggestion_is_postable(&finding));
        finding.suggestion = Some("\u{e9}".repeat(2049));
        assert!(!spans.suggestion_is_postable(&finding));
        finding.suggestion = Some("x\n".repeat(51));
        assert!(!spans.suggestion_is_postable(&finding));
        finding.suggestion = Some("<!-- auto-review:finding -->".into());
        assert!(!spans.suggestion_is_postable(&finding));
        let wide = format!("diff --git a/x b/x\n@@ -0,0 +1 @@\n+{}\n", "x".repeat(4097));
        finding.line_end = None;
        finding.suggestion = Some("short".into());
        assert!(!super::right_side_ranges(&wide).suggestion_is_postable(&finding));
        finding.suggestion = None;
        assert!(!spans.suggestion_is_postable(&finding));
    }

    #[test]
    fn right_side_ranges_keep_context_but_exclude_deletions_and_missing_lines() {
        let patch = "diff --git a/x b/x\n@@ -1,2 +1,2 @@ foo\n-old\n+new\n context\n@@ -4 +3,0 @@\n-gone\n@@ -9 +8 @@\n+added\n@@ -10 +10,3 @@\n+partial\n";
        let ranges = super::right_side_ranges(patch);
        assert_eq!(
            ranges
                .0
                .get("x")
                .into_iter()
                .flat_map(|file| &file.hunks)
                .map(|hunk| hunk.range.clone())
                .collect::<Vec<_>>(),
            vec![1..=2, 8..=8, 10..=10]
        );
    }

    use super::*;

    #[test]
    #[expect(
        clippy::min_ident_chars,
        reason = "short bindings are read by this test's assertions; renaming them would edit those assertions"
    )]
    fn diff_within_cap_is_unchanged() {
        let d = "diff --git a/x b/x\n@@ -1 +1 @@\n-a\n+b\n";
        assert_eq!(cap_diff(d, 1024), d);
    }

    #[test]
    fn oversized_diff_keeps_whole_files_under_cap() {
        let f1 = "diff --git a/a b/a\n@@ -1 +1 @@\n+aaa\n"; // ~36 bytes
        let f2 = "diff --git a/b b/b\n@@ -1 +1 @@\n+bbbbbbbbbbbb\n";
        let f3 = "diff --git a/c b/c\n@@ -1 +1 @@\n+ccc\n";
        let combined = format!("{f1}{f2}{f3}");
        // Cap big enough for f1+f2 but not f3.
        let cap = f1.len() + f2.len() + 10;
        let capped = cap_diff(&combined, cap);
        assert!(capped.starts_with(f1));
        assert!(capped.contains(f2));
        assert!(!capped.contains("+ccc"));
        assert!(capped.contains("omitted 1"));
    }

    #[test]
    fn omits_count_reports_each_dropped_file() {
        let f1 = format!("diff --git a/a b/a\n{}\n", "+".repeat(200));
        let f2 = format!("diff --git a/b b/b\n{}\n", "+".repeat(200));
        let f3 = format!("diff --git a/c b/c\n{}\n", "+".repeat(200));
        let combined = format!("{f1}{f2}{f3}");
        // Cap fits only f1.
        let cap = f1.len() + 10;
        let capped = cap_diff(&combined, cap);
        assert!(capped.contains("omitted 2"));
    }

    #[test]
    #[expect(
        clippy::min_ident_chars,
        reason = "short bindings are read by this test's assertions; renaming them would edit those assertions"
    )]
    fn diff_with_no_file_markers_falls_back_to_flat_truncation() {
        let d = "x".repeat(1000);
        let capped = cap_diff(&d, 100);
        assert!(capped.len() < 200);
        assert!(capped.contains("truncated"));
    }

    #[test]
    #[expect(
        clippy::absolute_paths,
        reason = "fully qualified paths appear in this test's assertions, which stay as written"
    )]
    #[expect(
        clippy::min_ident_chars,
        reason = "short bindings are read by this test's assertions; renaming them would edit those assertions"
    )]
    #[expect(
        clippy::std_instead_of_core,
        reason = "the assertion names std paths and stays as written"
    )]
    fn flat_truncation_does_not_split_utf8_codepoint() {
        // 'é' is two bytes in UTF-8 (0xC3 0xA9).
        let d = format!("héllo {}", "x".repeat(1000));
        let capped = cap_diff(&d, 7); // one byte into 'é' if naïve.
                                      // Whatever we emit must remain valid UTF-8 (and prefix-only of d).
        assert!(capped.is_ascii() || std::str::from_utf8(capped.as_bytes()).is_ok());
    }

    #[test]
    #[expect(
        clippy::min_ident_chars,
        reason = "short bindings are read by this test's assertions; renaming them would edit those assertions"
    )]
    fn split_files_recognizes_file_markers_only_at_line_starts() {
        // The string "diff --git" appearing inside a hunk content line
        // (after a +/-, or with surrounding text) must not be treated as
        // a new file marker.
        let d = "\
diff --git a/a b/a
@@ -1 +1 @@
-old
+new diff --git inside content
diff --git a/b b/b
@@ -1 +1 @@
+x
";
        let files = split_files(d);
        assert_eq!(files.len(), 2);
    }

    #[test]
    fn empty_diff_passes_through_unchanged() {
        assert_eq!(cap_diff("", 100), "");
    }

    #[test]
    fn cap_for_prompt_passes_short_input_through() {
        assert_eq!(cap_for_prompt("brief", 100, "[trunc]"), "brief");
    }

    #[test]
    fn cap_for_prompt_appends_marker_on_overflow() {
        let big = "x".repeat(200);
        let out = cap_for_prompt(&big, 100, "[trunc]");
        assert!(out.contains("[trunc]"));
        // 100 byte prefix + newline + marker + newline ≈ 110 bytes.
        assert!(out.len() < 120, "got {} bytes", out.len());
    }

    #[test]
    #[expect(
        clippy::absolute_paths,
        reason = "fully qualified paths appear in this test's assertions, which stay as written"
    )]
    #[expect(
        clippy::assertions_on_result_states,
        reason = "the assertion stays as written; it checks only whether the call failed or succeeded"
    )]
    #[expect(
        clippy::min_ident_chars,
        reason = "short bindings are read by this test's assertions; renaming them would edit those assertions"
    )]
    #[expect(
        clippy::non_ascii_literal,
        reason = "the fixture and expected text hold the exact non-ASCII characters (em dash, ellipsis, emoji, multi-byte letters) the code under test renders or must cut on a character boundary; escapes would edit what the test checks"
    )]
    #[expect(
        clippy::std_instead_of_core,
        reason = "the assertion names std paths and stays as written"
    )]
    fn cap_for_prompt_walks_back_to_utf8_boundary() {
        // 4-byte emoji at the cut boundary must not be split.
        let mut s = "x".repeat(98);
        s.push_str("🦀tail");
        let out = cap_for_prompt(&s, 100, "[m]");
        // Result must be valid UTF-8.
        assert!(std::str::from_utf8(out.as_bytes()).is_ok());
        assert!(out.contains("[m]"));
    }

    #[test]
    fn cap_for_embed_passes_short_input_through() {
        assert_eq!(cap_for_embed("brief", 100), "brief");
    }

    #[test]
    fn cap_for_embed_strictly_bounds_output_to_max_bytes() {
        let big = "x".repeat(200);
        let out = cap_for_embed(&big, 100);
        // No marker, no trailing newlines: strict <= max_bytes.
        assert_eq!(out.len(), 100);
    }

    #[test]
    #[expect(
        clippy::absolute_paths,
        reason = "fully qualified paths appear in this test's assertions, which stay as written"
    )]
    #[expect(
        clippy::assertions_on_result_states,
        reason = "the assertion stays as written; it checks only whether the call failed or succeeded"
    )]
    #[expect(
        clippy::min_ident_chars,
        reason = "short bindings are read by this test's assertions; renaming them would edit those assertions"
    )]
    #[expect(
        clippy::non_ascii_literal,
        reason = "the fixture and expected text hold the exact non-ASCII characters (em dash, ellipsis, emoji, multi-byte letters) the code under test renders or must cut on a character boundary; escapes would edit what the test checks"
    )]
    #[expect(
        clippy::std_instead_of_core,
        reason = "the assertion names std paths and stays as written"
    )]
    fn cap_for_embed_walks_back_to_utf8_boundary() {
        let mut s = "x".repeat(98);
        s.push_str("🦀tail");
        let out = cap_for_embed(&s, 100);
        assert!(std::str::from_utf8(out.as_bytes()).is_ok());
        // Cut must land on a char boundary at or before byte 100.
        assert!(out.len() <= 100);
    }

    #[test]
    fn byte_caps_preserve_complete_files_and_line_breaks() {
        assert_eq!(super::CHEAP_TIER_DIFF_CAP, 40_960);
        assert_eq!(super::cap_for_prompt("a\nb", 2, "..."), "a\n...\n");
        assert_eq!(super::cap_for_embed("ab\u{e9}", 3), "ab");
        let patch = "diff --git a/x b/x\n+added\n";
        assert_eq!(
            super::cap_diff(&format!("preamble\n{patch}"), patch.len()),
            patch
        );
        let inventory = super::delta_files(
            "diff --git a/x b/x\n--- a/x differ\n+++ b/x differ\n@@ -1 +1 @@\n-old\n+new\n",
            false,
        );
        assert_eq!(inventory.first().and_then(|file| file.additions), Some(1));
    }

    #[test]
    #[expect(
        clippy::expect_used,
        reason = "temporary checkout for excerpt selection"
    )]
    fn old_ranges_use_the_matching_patch_and_new_context_reads_only_when_missing() {
        use crate::scope::posted_range;
        use std::fs;
        let dir = tempfile::tempdir().expect("checkout");
        fs::write(dir.path().join("x"), "checkout\nsecond\n").expect("write");
        let patch = "diff --git a/y b/y\n@@ -1 +1 @@\n-other\n+unrelated\ndiff --git a/x b/x\n@@ -1 +1,2 @@\n-old\n\\ No newline at end of file\n+new\n+next\n";
        let mut finding = ar_prompts::ReviewFinding {
            agent: None,
            original_message: None,
            evidence: Vec::new(),
            suggestion: Some("new\ncontext\n".into()),
            path: "x".into(),
            line_start: 1,
            line_end: Some(2),
            side: ar_prompts::FindingSide::New,
            severity: ar_prompts::ReviewSeverity::Error,
            message: "fix".into(),
            title: String::new(),
            category: ar_prompts::FindingCategory::Correctness,
        };

        assert_eq!(
            super::anchor_text(patch, Some(dir.path()), &finding),
            "new\nnext"
        );
        finding.side = ar_prompts::FindingSide::Old;
        assert_eq!(super::anchor_text(patch, Some(dir.path()), &finding), "old");
        finding.line_start = 2;
        assert_eq!(posted_range(patch, &finding), (3, Some(3)));
        finding.side = ar_prompts::FindingSide::New;
        let scope = crate::scope::PrScope::from_diff(patch);
        assert!(scope.contains_edit(&finding));
        finding.line_start = 3;
        finding.line_end = None;
        assert!(!scope.contains_finding(&finding));
        finding.severity = ar_prompts::ReviewSeverity::Warning;
        assert!(scope.contains_finding(&finding));
    }
}
