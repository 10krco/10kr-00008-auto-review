//! Deterministic selection over metadata, before reading any blob contents.

use crate::config::{GuidelineFiles, Source};
use alloc::collections::BTreeSet;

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

/// Stable depth, directory and then file-family order.
pub fn select_guidelines<'tree>(
    tree: &'tree dyn BaseTree,
    changed: &[String],
    cfg: &GuidelineFiles,
) -> Vec<&'tree GuidelineSource> {
    candidates(changed, cfg)
        .into_iter()
        .filter_map(|path| tree.lookup(&path))
        .collect()
}

/// Literal metadata queries in the same order as selection.
pub fn candidates(changed: &[String], cfg: &GuidelineFiles) -> Vec<String> {
    if !cfg.enabled || changed.is_empty() {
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
