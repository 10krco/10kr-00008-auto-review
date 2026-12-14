//! Deterministic selection over metadata, before reading any blob contents.

use crate::config::{GuidelineFiles, Source};
use alloc::collections::BTreeSet;
use globset::GlobBuilder;
use serde::Deserialize;

/// Only these two fields affect review selection.
#[derive(Deserialize)]
#[serde(rename_all = "camelCase")]
struct FrontMatter {
    /// Comma-separated repository-relative globs.
    apply_to: Option<String>,
    /// Copilot agent that should skip this file.
    exclude_agent: Option<String>,
}

/// Metadata for one regular file at a pinned revision.
#[derive(Debug)]
pub struct GuidelineSource {
    /// Object ID from ls-tree.
    pub oid: String,
    /// Repository-relative path.
    pub path: String,
    /// Uncompressed blob bytes.
    pub size: usize,
}

/// Lookup is confined to one base tree.
pub trait BaseTree {
    /// A regular file if present.
    fn lookup(&self, path: &str) -> Option<&GuidelineSource>;
}

/// Keep every review section distinct, retaining the original Markdown
/// and line endings in both the sections and the remaining file.
pub fn split_agents(text: &str) -> (Vec<String>, String) {
    let mut fence = None;
    let mut rules = Vec::new();
    let mut general = String::new();
    let mut target = &mut general;
    let mut lines = text.split_inclusive('\n').peekable();
    while let Some(line) = lines.next() {
        if let Some(title) = heading(line, lines.peek().copied(), &mut fence) {
            target = if title.eq_ignore_ascii_case("Code Review Rules")
                || title.eq_ignore_ascii_case("Review guidelines")
            {
                rules.push(String::new());
                rules.last_mut().unwrap_or(&mut general)
            } else {
                &mut general
            };
        }
        target.push_str(line);
    }
    (rules, general)
}

/// Strip complete delimiter lines, leaving Markdown unchanged.
fn split_header(text: &str) -> Option<(&str, &str)> {
    let (first, rest) = text.split_once('\n')?;
    if first.trim_end_matches('\r') != "---" {
        return None;
    }
    let mut header_len: usize = 0;
    for line in rest.split_inclusive('\n') {
        if line.trim_end_matches(['\n', '\r']) == "---" {
            return Some((
                rest.get(..header_len)?,
                rest.get(header_len.saturating_add(line.len())..)?,
            ));
        }
        header_len = header_len.saturating_add(line.len());
    }
    None
}

/// Separate applyTo patterns without splitting globset alternations,
/// character classes or escaped commas. `GlobBuilder` validates each pattern.
fn split_globs(patterns: &str) -> impl Iterator<Item = &str> {
    #[derive(Clone, Copy)]
    enum State {
        ClassStart,
        Escaped,
        Member,
        Negated,
        Pattern,
    }
    let mut braces: usize = 0;
    let mut state = State::Pattern;
    patterns.split(move |ch| {
        state = match (state, ch) {
            (State::Pattern, ',') => return braces == 0,
            (State::Pattern, '\\') => State::Escaped,
            (State::Pattern, '[') => State::ClassStart,
            (State::Pattern, '{') => {
                braces = braces.saturating_add(1);
                State::Pattern
            }
            (State::Pattern, '}') => {
                braces = braces.saturating_sub(1);
                State::Pattern
            }
            (State::ClassStart, '!' | '^') => State::Negated,
            // A leading ']' after the optional negation is a class member.
            (State::Member, ']') | (State::Pattern | State::Escaped, _) => State::Pattern,
            (State::ClassStart | State::Negated | State::Member, _) => State::Member,
        };
        false
    })
}

/// A level-two heading outside fenced code. Fence lengths matter:
/// three backticks inside a four-backtick example do not close it.
fn heading<'line>(
    line: &'line str,
    next: Option<&str>,
    fence: &mut Option<(char, usize)>,
) -> Option<&'line str> {
    let unindented = line.trim_start_matches(' ');
    if line.len().saturating_sub(unindented.len()) > 3 {
        return None;
    }
    let content = unindented.trim_end_matches([' ', '\t', '\n', '\r']);
    if let Some((marker, len)) = *fence {
        if content.len() >= len && content.trim_start_matches(marker).is_empty() {
            *fence = None;
        }
        return None;
    }
    let marker = content.chars().next()?;
    if matches!(marker, '`' | '~') {
        let info = content.trim_start_matches(marker);
        let len = content.len().saturating_sub(info.len());
        if len >= 3 && (marker == '~' || !info.contains('`')) {
            *fence = Some((marker, len));
        }
        return None;
    }
    // A plain title with a Setext underline also closes the current
    // section. A separator after a blank line or list item does not.
    if !content.starts_with(['#', '>', '\t'])
        && !is_list_item(content)
        && next.is_some_and(|underline| {
            let trimmed = underline.trim_end().trim_start_matches(' ');
            !underline.starts_with("    ")
                && !trimmed.is_empty()
                && trimmed.trim_matches('-').is_empty()
        })
    {
        return Some(content);
    }
    let title = content.strip_prefix("##")?;
    if !title.is_empty() && !title.starts_with([' ', '\t']) {
        return None;
    }
    let without_hashes = title.trim_end_matches('#');
    Some(if without_hashes.ends_with([' ', '\t']) {
        without_hashes.trim()
    } else {
        title.trim()
    })
}

/// A thematic break below a list does not underline its final item.
fn is_list_item(content: &str) -> bool {
    let marker = content.split([' ', '\t']).next().unwrap_or_default();
    matches!(marker, "-" | "*" | "+")
        || marker.strip_suffix(['.', ')']).is_some_and(|number| {
            (1..=9).contains(&number.len()) && number.bytes().all(|byte| byte.is_ascii_digit())
        })
}

/// Return just the instruction body, or the recorded skip reason.
pub fn scoped_instructions<'file>(
    text: &'file str,
    changed: &[String],
) -> Result<&'file str, &'static str> {
    let (header, body) = split_header(text).ok_or("missing or unterminated front matter")?;
    let mapping: serde_yaml::Mapping =
        serde_yaml::from_str(header).map_err(|_error| "malformed front matter")?;
    let fields: FrontMatter = serde_yaml::from_value(serde_yaml::Value::Mapping(mapping))
        .map_err(|_error| "malformed front matter")?;
    if fields.exclude_agent.as_deref() == Some("code-review") {
        return Err("excludeAgent");
    }
    let patterns = fields.apply_to.ok_or("missing applyTo")?;
    let mut matched = false;
    for pattern in split_globs(&patterns).map(str::trim) {
        if pattern.is_empty() {
            return Err("invalid applyTo");
        }
        let glob = GlobBuilder::new(pattern)
            .literal_separator(true)
            .backslash_escape(true)
            .build()
            .map_err(|_error| "invalid applyTo")?
            .compile_matcher();
        matched |= changed.iter().any(|path| glob.is_match(path));
    }
    if matched {
        Ok(body)
    } else {
        Err("no matching path")
    }
}

/// REVIEW.md alone omits test, example and vendored subtrees.
fn excluded_review(path: &str) -> bool {
    const EXCLUDED: &[&str] = &[
        "test",
        "tests",
        "__tests__",
        "testdata",
        "fixtures",
        "__fixtures__",
        "golden",
        "corpus",
        "snapshots",
        "__snapshots__",
        "example",
        "examples",
        "sample",
        "samples",
        "demo",
        "demos",
        "generated",
        "vendor",
        "third_party",
        "third-party",
        "thirdparty",
        "node_modules",
        "bower_components",
        "external",
        "extern",
        "deps",
        "godeps",
        "pods",
        "carthage",
        "site-packages",
        "contrib",
    ];
    path.strip_suffix("/REVIEW.md").is_some_and(|dirs| {
        dirs.split('/')
            .any(|part| EXCLUDED.iter().any(|name| part.eq_ignore_ascii_case(name)))
    })
}

/// Review-only files first, then depth, directory and family order within each group.
pub fn select_guidelines<'tree>(
    tree: &'tree dyn BaseTree,
    changed: &[String],
    cfg: &GuidelineFiles,
) -> Vec<&'tree GuidelineSource> {
    candidates(changed, cfg)
        .into_iter()
        .filter_map(|path| tree.lookup(&path))
        .filter(|entry| {
            if excluded_review(&entry.path) {
                tracing::debug!(path = ?entry.path, status = "excluded dir", "repository guideline");
                return false;
            }
            true
        })
        .collect()
}

/// Literal metadata queries in the same order as selection.
pub fn candidates(changed: &[String], cfg: &GuidelineFiles) -> Vec<String> {
    if !cfg.enabled {
        return Vec::new();
    }
    let mut dirs = BTreeSet::from([(usize::default(), "")]);
    for path in changed {
        for (depth, (index, _)) in path.match_indices('/').enumerate() {
            if let Some(prefix) = path.get(..=index) {
                dirs.insert((depth.saturating_add(1), prefix));
            }
        }
    }
    let mut files = Vec::new();
    for &(_, prefix) in &dirs {
        if cfg.sources.contains(&Source::ReviewMd) {
            files.push(format!("{prefix}REVIEW.md"));
        }
        if cfg.sources.contains(&Source::Bugbot) {
            files.push(format!("{prefix}.cursor/BUGBOT.md"));
        }
    }
    if cfg.sources.contains(&Source::Copilot) {
        files.push(".github/copilot-instructions.md".to_owned());
    }
    if changed.is_empty() {
        return files;
    }
    for (_, prefix) in dirs {
        if cfg.sources.contains(&Source::AgentsMd) {
            files.push(format!("{prefix}AGENTS.md"));
        }
        // The root already contributes .claude/CLAUDE.md.
        if prefix != ".claude/" && cfg.sources.contains(&Source::ClaudeMd) {
            files.push(format!("{prefix}CLAUDE.md"));
            if prefix.is_empty() {
                files.push(".claude/CLAUDE.md".to_owned());
            }
        }
    }
    files
}

#[cfg(test)]
mod tests {
    use super::*;

    impl BaseTree for Vec<GuidelineSource> {
        fn lookup(&self, path: &str) -> Option<&GuidelineSource> {
            self.iter().find(|entry| entry.path == path)
        }
    }

    #[test]
    fn guideline_fences_and_h2_boundaries_preserve_markdown() {
        let preamble =
            "    ## Review guidelines\r\n````md\r\n```\r\n## Code Review Rules\r\n````\r\n";
        let rule = "  ##\tReview guidelines ###\r\nrule\r\n##no-space\r\n";
        let rest = "##\r\nother\r\n~~~\r\n## Review guidelines\r\n";
        assert_eq!(
            split_agents(&format!("{preamble}{rule}{rest}")),
            (vec![rule.to_owned()], format!("{preamble}{rest}"))
        );
    }

    #[test]
    fn copilot_guidelines_match_each_glob_at_path_boundaries() {
        let text = "---\r\napplyTo: '**/*.ts, **/*.tsx, src/*.py'\r\nother: ok\r\nexcludeAgent: cloud-agent\r\n---\r\nrule";
        for path in ["app.ts", "web/app.tsx", "src/a.py"] {
            assert_eq!(scoped_instructions(text, &[path.into()]), Ok("rule"));
        }
        assert_eq!(
            scoped_instructions(text, &["src/sub/a.py".into()]),
            Err("no matching path")
        );
        assert_eq!(scoped_instructions(text, &[]), Err("no matching path"));
    }

    #[test]
    fn copilot_guidelines_keep_commas_within_globs() {
        let text =
            "---\napplyTo: 'src/**/*.{ts,tsx}, docs/*.md, a[,]b, c\\,d, e[],]f, g[!,]h'\n---\nrule";
        for path in [
            "src/app.ts",
            "src/web/app.tsx",
            "docs/index.md",
            "a,b",
            "c,d",
            "e,f",
            "gxh",
        ] {
            assert_eq!(scoped_instructions(text, &[path.into()]), Ok("rule"));
        }
        assert_eq!(
            scoped_instructions(text, &["src/web/app.js".into()]),
            Err("no matching path")
        );
    }

    #[test]
    fn copilot_guidelines_record_skip_reasons() {
        for (text, reason) in [
            ("no delimiters", "missing or unterminated front matter"),
            (
                "---\napplyTo: '**'\n---extra",
                "missing or unterminated front matter",
            ),
            ("---\napplyTo: [\n---", "malformed front matter"),
            ("---\nother: ok\n---", "missing applyTo"),
            ("---\napplyTo: '['\n---", "invalid applyTo"),
            ("---\nexcludeAgent: code-review\n---", "excludeAgent"),
        ] {
            assert_eq!(scoped_instructions(text, &["file.ts".into()]), Err(reason));
        }
    }

    #[test]
    fn review_sources_follow_the_allowlist_even_without_changed_paths() {
        for (source, path) in [
            (Source::ReviewMd, "REVIEW.md"),
            (Source::Bugbot, ".cursor/BUGBOT.md"),
        ] {
            let cfg = GuidelineFiles {
                sources: vec![source],
                ..GuidelineFiles::default()
            };
            assert_eq!(candidates(&[], &cfg), [path]);
            assert_eq!(
                candidates(&["src/lib.rs".into()], &cfg),
                [path.to_owned(), format!("src/{path}")]
            );
        }
    }

    #[test]
    fn selects_configured_families_once_in_depth_order() {
        let tree: Vec<_> = [
            "a/b/CLAUDE.md",
            "a/AGENTS.md",
            "z/CLAUDE.md",
            "CLAUDE.md",
            "other/CLAUDE.md",
        ]
        .into_iter()
        .map(|path| GuidelineSource {
            path: path.into(),
            size: 1,
            oid: String::new(),
        })
        .collect();
        let paths = ["z/x".into(), "a/b/x".into(), "a/b/y".into()];
        let mut cfg = GuidelineFiles {
            sources: vec![Source::ClaudeMd],
            ..GuidelineFiles::default()
        };
        assert_eq!(
            select_guidelines(&tree, &paths, &cfg)
                .iter()
                .map(|entry| entry.path.as_str())
                .collect::<Vec<_>>(),
            ["CLAUDE.md", "z/CLAUDE.md", "a/b/CLAUDE.md"]
        );
        cfg.enabled = false;
        assert!(select_guidelines(&tree, &paths, &cfg).is_empty());
    }
}
