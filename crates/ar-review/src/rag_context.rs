//! Format retrieved context (similar code and learnings) as
//! markdown for the LLM prompt's `repo_context` slot.
//!
//! Pure function — the caller does the actual retrieval (querying
//! ar-index's stores) and hands the results in. Keeps this layer
//! easily unit-testable without dragging the embedder + vector
//! store into every test.

use ar_index::{ScoredLearning, ScoredSymbol};
use ar_prompts::{fence::normalized_body, prompt::REPO_CONTEXT_MAX_BYTES};

/// Repository context with provenance for the deterministic review summary.
#[derive(Debug, Default)]
#[non_exhaustive]
pub struct ReviewContext {
    /// Store IDs whose text reaches the prompt.
    pub learning_ids: Vec<u64>,
    /// Retrieved snippets and conventions.
    pub markdown: String,
}

/// Render a `repo_context` markdown block from retrieved snippets.
/// Sections are emitted only when their input is non-empty, so the
/// resulting string is safe to drop into the prompt — no empty
/// headers when there's nothing to show.
#[inline]
#[must_use = "formatting has no side effects; the rendered block is the only result"]
pub fn format_repo_context(
    similar_symbols: &[ScoredSymbol],
    relevant_learnings: &[ScoredLearning],
) -> ReviewContext {
    let mut learning_ids = Vec::new();
    let mut out = String::new();

    if !similar_symbols.is_empty() {
        out.push_str("### Similar code in this repo\n");
        for scored in similar_symbols {
            #[expect(
                clippy::format_push_string,
                reason = "one short header per retrieved snippet; write! into a String returns an \
                          infallible fmt::Result that would have to be discarded"
            )]
            out.push_str(&format!(
                "- **{}** ({:?}) at `{}`:{}-{}\n",
                scored.symbol.indexed.symbol.name,
                scored.symbol.indexed.symbol.kind,
                scored.symbol.indexed.path,
                scored.symbol.indexed.symbol.line_start,
                scored.symbol.indexed.symbol.line_end,
            ));
            // Indent the snippet by 4 spaces so it renders as a code
            // block continuation under the bullet.
            for line in scored.symbol.content.lines() {
                out.push_str("    ");
                out.push_str(line);
                out.push('\n');
            }
        }
        out.push('\n');
    }

    if !relevant_learnings.is_empty() {
        out.push_str("### Project conventions and past feedback\n");
        let mut used = normalized_body(&out).len();
        for scored in relevant_learnings {
            let label = format!("- ({:?}) ", scored.learning.source);
            used = used.saturating_add(label.len());
            let text = normalized_body(&scored.learning.text);
            if text.chars().next().is_some_and(|first| {
                used.saturating_add(first.len_utf8()) <= REPO_CONTEXT_MAX_BYTES
            }) {
                learning_ids.push(scored.learning.id);
            }
            used = used.saturating_add(text.len());
            if !scored.learning.text.ends_with('\r') {
                used = used.saturating_add(1);
            }
            out.push_str(&label);
            out.push_str(&scored.learning.text);
            out.push('\n');
        }
        out.push('\n');
    }

    ReviewContext {
        markdown: out,
        learning_ids,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use ar_index::{
        EmbeddedSymbol, IndexedSymbol, LearningRecord, LearningSource, Symbol, SymbolKind,
    };

    fn sym(path: &str, name: &str, content: &str) -> ScoredSymbol {
        ScoredSymbol {
            symbol: EmbeddedSymbol {
                indexed: IndexedSymbol {
                    path: path.into(),
                    symbol: Symbol {
                        kind: SymbolKind::Function,
                        name: name.into(),
                        line_start: 1,
                        line_end: 3,
                    },
                },
                content: content.into(),
                embedding: vec![],
            },
            score: 0.9,
        }
    }

    fn learning(text: &str, source: LearningSource) -> ScoredLearning {
        ScoredLearning {
            learning: LearningRecord {
                id: 1,
                text: text.into(),
                source,
                embedding: vec![],
                created_at: 0,
                repo: None,
                origin_pr: None,
            },
            score: 0.9,
        }
    }

    #[test]
    #[expect(
        clippy::assert_is_empty,
        reason = "the emptiness assertion stays as written; this lint-only change leaves assertions unedited"
    )]
    fn empty_inputs_produce_empty_output() {
        let out = format_repo_context(&[], &[]);
        assert!(out.markdown.is_empty());
    }

    #[test]
    fn similar_symbols_render_with_path_lines_and_snippet() {
        let symbols = vec![sym(
            "src/lib.rs",
            "process",
            "fn process() {\n    todo!()\n}",
        )];
        let out = format_repo_context(&symbols, &[]);
        assert!(out.markdown.contains("Similar code in this repo"));
        assert!(out.markdown.contains("**process**"));
        assert!(out.markdown.contains("`src/lib.rs`:1-3"));
        assert!(out.markdown.contains("    fn process() {"));
        assert!(out.markdown.contains("    }"));
    }

    #[test]
    fn learnings_render_under_their_section_with_source_label() {
        let learnings = vec![
            learning("Forbid unwrap() outside tests.", LearningSource::Guideline),
            learning("We use Result::Err for I/O failures.", LearningSource::Chat),
        ];
        let out = format_repo_context(&[], &learnings);
        assert!(out
            .markdown
            .contains("Project conventions and past feedback"));
        assert!(out.markdown.contains("(Guideline) Forbid unwrap"));
        assert!(out.markdown.contains("(Chat) We use Result"));
    }

    #[test]
    fn learning_ids_count_the_separator_before_the_last_visible_byte() {
        let overhead = "### Project conventions and past feedback\n- (Chat) \n- (Chat) x".len();
        let mut first = "a".repeat(REPO_CONTEXT_MAX_BYTES - overhead);
        let mut second = learning("x", LearningSource::Chat);
        second.learning.id = 2;
        let exact = format_repo_context(
            &[],
            &[learning(&first, LearningSource::Chat), second.clone()],
        );
        assert_eq!(exact.learning_ids, [1, 2]);
        first.push('a');
        let over = format_repo_context(&[], &[learning(&first, LearningSource::Chat), second]);
        assert_eq!(over.learning_ids, [1]);
    }

    #[test]
    fn learning_ids_follow_normalized_prompt_budget() {
        let mut second = learning("not injected", LearningSource::Chat);
        second.learning.id = 2;
        let first = learning(&"<".repeat(12_000), LearningSource::Chat);
        let context = format_repo_context(&[], &[first, second]);
        assert_eq!(context.learning_ids, [1]);
        let symbols = [sym("file", "name", &"a".repeat(REPO_CONTEXT_MAX_BYTES))];
        let hidden = learning("beyond cap", LearningSource::Chat);
        assert_eq!(
            format_repo_context(&symbols, &[hidden]).learning_ids,
            Vec::<u64>::new()
        );
    }

    #[test]
    fn omits_section_headers_for_empty_inputs() {
        let symbols = vec![sym("a.rs", "x", "fn x() {}")];
        let out = format_repo_context(&symbols, &[]);
        assert!(out.markdown.contains("Similar code"));
        assert!(!out.markdown.contains("Project conventions"));
    }
}
