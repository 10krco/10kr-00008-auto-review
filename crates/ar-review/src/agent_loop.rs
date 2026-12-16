//! Bounded JSON-action tool loop shared by agentic callers.
//!
//! Each turn sends the full message history to the configured tier
//! under a strict JSON-schema response format, parses the reply into a
//! closed [`AgentAction`], and either ends the loop (the caller's
//! `on_terminal` recognises the action as final) or runs the named
//! tool from the [`Toolbox`] and appends its result as the next user
//! message.
//!
//! The loop never panics. Every abnormal end is reported as a value so
//! the caller decides its own fail-open policy:
//! - [`LoopEnd::BudgetExhausted`] when the turn or tool output limit
//!   stops the loop without a terminal action;
//! - [`LoopEnd::Failed`] on an LLM error, a reply that does not parse
//!   as an action, or an unknown tool name.
//!
//! Tool errors (missing arguments, path escapes, bad regexes) are not
//! loop failures: they are reported to the model as the tool result and
//! the loop continues.

use crate::diff::char_boundary_prefix;
use crate::workspace_tools::{
    list_dir_filtered, read_file_filtered, search_filtered, ReadResult, SearchHit,
    WorkspaceToolError,
};
use alloc::collections::BTreeMap;
use alloc::sync::Arc;
use ar_index::{
    extract_call_sites_for_path,
    symbols::definition_lines,
    walker::{index_workspace_filtered, visit_workspace_filtered},
    IndexedSymbol,
};
use ar_llm::{CompleteRequest, Message, ModelTier, ResponseFormat, Router};
use ar_prompts::{fence_nonce, fence_untrusted, process_nonce_salt};
use core::convert::identity;
use core::fmt::Write as _;
use globset::GlobSet;
use regex::Regex;
use serde::Deserialize;
use std::path::{Path, PathBuf};
use std::sync::OnceLock;
use tokio::runtime::Handle;

/// Cap on the bytes returned to the model from a single `read_file`
/// call. Tunes how aggressively long files get truncated.
const READ_FILE_MAX_BYTES: usize = 4_096;

/// Cap on the number of `search` matches returned to the model.
const SEARCH_MAX_HITS: usize = 64;

/// Cap on the length of a [`LoopEnd::Failed`] message. Error text can
/// carry provider bodies or model-chosen strings; keep log lines small.
const FAILED_MESSAGE_CAP: usize = 1024;

/// Request a verdict without additional exploration at the soft spending limit.
const SOFT_REQUEST: &str =
    "Review budget running low. Give your verdict now using the evidence gathered so far. Do not call any more tools.";

/// Ask for a terminal answer when no more tool output fits.
const TERMINAL_REQUEST: &str =
    "Tool result budget exhausted. Give your terminal answer now without calling more tools.";

/// One model action, parsed with serde from the model's JSON reply.
///
/// Closed struct: only these fields are read. Extra fields the schema
/// allows (for example a verdict's `reason`) are ignored by serde.
#[derive(Debug, Clone, Deserialize)]
#[non_exhaustive]
pub struct AgentAction {
    #[serde(default)]
    pub depth: Option<usize>,
    #[serde(default)]
    pub end_line: Option<u32>,
    #[serde(default)]
    pub keep: Option<bool>,
    #[serde(default)]
    pub kind: Option<String>,
    #[serde(default)]
    pub name: Option<String>,
    #[serde(default)]
    pub path: Option<String>,
    #[serde(default)]
    pub pattern: Option<String>,
    #[serde(default)]
    pub start_line: Option<u32>,
    pub tool: String,
}

/// Limits for one investigation, including the final answer.
#[derive(Debug, Clone, Copy)]
#[non_exhaustive]
pub struct LoopBudget {
    /// Cumulative bytes of framed results across all tools.
    pub max_tool_result_bytes: usize,
    /// Maximum model calls.
    pub max_turns: usize,
}

impl From<usize> for LoopBudget {
    #[inline]
    fn from(max_turns: usize) -> Self {
        Self {
            max_tool_result_bytes: 32 * 1024,
            max_turns,
        }
    }
}

/// How a loop run ended.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum LoopEnd<T> {
    /// The turn or tool output limit stopped the loop without a terminal action.
    BudgetExhausted,
    /// The LLM call failed, the reply was not a valid action, or the
    /// action named an unknown tool. The message is length-capped.
    Failed(String),
    /// `on_terminal` accepted an action and produced this value.
    Terminal(T),
}

/// Counters for one loop run.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
#[non_exhaustive]
pub struct LoopStats {
    /// Tools executed.
    pub tool_calls: usize,
    /// LLM calls made.
    pub turns: usize,
}

/// Result of [`run_agent_loop`]: how it ended, the final message
/// history and the run's counters.
#[derive(Debug, Clone)]
#[non_exhaustive]
pub struct LoopOutcome<T> {
    pub end: LoopEnd<T>,
    pub messages: Vec<Message>,
    pub stats: LoopStats,
}

/// Read-only tools the loop can run, bounded to one workspace root.
#[derive(Debug, Clone)]
pub struct Toolbox {
    /// Shared lazily across all findings in the review.
    calls: Arc<OnceLock<Option<CallIndex>>>,
    /// Repository exclusions shared across all tool calls.
    ignored: Arc<GlobSet>,
    /// One unpredictable marker per review.
    nonce: String,
    /// Maximum file content per read.
    read_limit: usize,
    /// Workspace shared by all tools.
    root: PathBuf,
    /// Cache failed walks as well as successful indexes.
    symbols: Arc<OnceLock<Option<Vec<IndexedSymbol>>>>,
}

impl Toolbox {
    /// Return up to 40 syntactic callers, using the narrowest enclosing symbol.
    #[inline]
    #[must_use = "the formatted locations are the only output"]
    pub fn find_callers(&self, name: &str) -> String {
        self.try_find_callers(name).unwrap_or_else(identity)
    }

    /// Return up to 64 lexical matches, excluding lines defining this name.
    #[inline]
    #[must_use = "the formatted locations are the only output"]
    pub fn find_references(&self, name: &str) -> String {
        self.try_find_references(name).unwrap_or_else(identity)
    }

    /// Return up to 30 definition locations, exact names before prefixes.
    /// Build the workspace index only on first use, including failed walks.
    #[inline]
    #[must_use = "the formatted locations are the only output"]
    pub fn find_symbol(&self, name: &str, kind: Option<&str>) -> String {
        self.try_find_symbol(name, kind).unwrap_or_else(identity)
    }

    /// Allow larger reads while investigating the entire diff.
    pub(super) fn for_generation(root: &Path, nonce: String, ignored: GlobSet) -> Self {
        Self {
            ignored: Arc::new(ignored),
            read_limit: 8192,
            ..Self::with_nonce(root, nonce)
        }
    }

    /// Tools bounded to the workspace at `root`.
    #[inline]
    pub fn new(root: impl Into<PathBuf>) -> Self {
        Self::with_nonce(root, fence_nonce("agentic", process_nonce_salt()))
    }

    /// Workspace root every tool call is confined to.
    #[inline]
    #[must_use = "reading the root has no side effects"]
    pub fn root(&self) -> &Path {
        &self.root
    }

    /// Run the tool `action.tool` names and format its result for the
    /// model. `None` means the tool is unknown.
    async fn run(&self, action: &AgentAction) -> Option<Result<String, String>> {
        // Directory scans, searches and indexing can visit a whole checkout.
        let Ok(runtime) = Handle::try_current() else {
            return self.run_blocking(action);
        };
        let toolbox = self.clone();
        let call = action.clone();
        runtime
            .spawn_blocking(move || toolbox.run_blocking(&call))
            .await
            .unwrap_or_else(|_| Some(Err("Tool error: workspace operation failed.".into())))
    }

    /// Execute a single synchronous workspace operation.
    fn run_blocking(&self, action: &AgentAction) -> Option<Result<String, String>> {
        match action.tool.as_str() {
            "find_callers" => {
                Some(self.try_find_callers(action.name.as_deref().unwrap_or_default()))
            }
            "find_references" => {
                Some(self.try_find_references(action.name.as_deref().unwrap_or_default()))
            }
            "find_symbol" => Some(self.try_find_symbol(
                action.name.as_deref().unwrap_or_default(),
                action.kind.as_deref(),
            )),
            "list_dir" => Some(
                list_dir_filtered(
                    &self.ignored,
                    &self.root,
                    action.path.as_deref().unwrap_or("."),
                    action.depth.unwrap_or(1),
                    200,
                )
                .map(|entries| entries.join("\n"))
                .map_err(|error| format!("Tool error: {error}")),
            ),
            "read_file" => {
                let result = action.path.as_deref().map(|rel_path| {
                    read_file_filtered(
                        &self.ignored,
                        &self.root,
                        rel_path,
                        action.start_line,
                        action.end_line,
                        self.read_limit,
                    )
                });
                Some(format_read_result(action.path.as_deref(), result))
            }
            "search" => {
                let result = action.pattern.as_deref().map(|pattern| {
                    search_filtered(
                        &self.ignored,
                        &self.root,
                        pattern,
                        action.path.as_deref(),
                        SEARCH_MAX_HITS,
                    )
                });
                Some(format_search_result(
                    action.pattern.as_deref(),
                    action.path.as_deref(),
                    result,
                ))
            }
            _ => None,
        }
    }

    /// Fence untrusted workspace output before adding it to the conversation.
    pub(super) async fn run_framed(
        &self,
        action: &AgentAction,
        remaining: usize,
    ) -> Option<Result<String, String>> {
        let result = self.run(action).await?;
        let frame =
            |text: String| fence_untrusted(&action.tool, &[], &text, remaining, &self.nonce);
        Some(result.map(frame).map_err(frame))
    }

    /// Preserve operation failure for callers that stop investigation on error.
    fn try_find_callers(&self, name: &str) -> Result<String, String> {
        if name.is_empty() {
            return Err("Tool error: find_callers requires a name.".into());
        }
        let Some(index) = self
            .calls
            .get_or_init(|| index_calls(&self.root, &self.ignored))
            .as_ref()
        else {
            return Err("Tool error: workspace indexing failed.".into());
        };
        // Lookups use bare names across all languages, including Rust's
        // alternative spelling for identifiers that coincide with keywords.
        Ok(index
            .get(name.strip_prefix("r#").unwrap_or(name))
            .into_iter()
            .flatten()
            .map(|location| {
                let enclosing = location.enclosing.as_deref().unwrap_or("<module>");
                format!("{}:{} in {enclosing}", location.path, location.line)
            })
            .collect::<Vec<_>>()
            .join("\n"))
    }

    /// Preserve operation failure for callers that stop investigation on error.
    fn try_find_references(&self, name: &str) -> Result<String, String> {
        if name.is_empty() {
            return Err("Tool error: find_references requires a name.".into());
        }
        // Half boundaries also work for literal names starting or ending in punctuation.
        let Ok(ordinary) = Regex::new(&format!(
            r"\b{{start-half}}{}\b{{end-half}}",
            regex::escape(name)
        )) else {
            return Err("Tool error: invalid reference name.".into());
        };
        // ECMAScript allows dollar signs and join controls in identifiers.
        // A leading hash belongs to a private name, never to a public spelling.
        let leading = r"[^#\p{ID_Continue}$\u200C\u200D]";
        let separator = r"[^\p{ID_Continue}$\u200C\u200D]";
        let Ok(script) = Regex::new(&format!(
            "(?:^|{leading}){}(?:$|{separator})",
            regex::escape(name)
        )) else {
            return Err("Tool error: invalid reference name.".into());
        };
        let mut hits = Vec::new();
        let result = visit_workspace_filtered(
            &self.root,
            |path| !self.ignored.is_match(path),
            |path, source| {
                let pattern = match path.rsplit_once('.') {
                    Some((_, ext))
                        if matches!(
                            ext.to_ascii_lowercase().as_str(),
                            "ts" | "tsx" | "js" | "jsx" | "mjs" | "cjs" | "mts" | "cts"
                        ) =>
                    {
                        &script
                    }
                    _ => &ordinary,
                };
                if !pattern.is_match(source) {
                    return true;
                }
                let Ok(definitions) = definition_lines(path, source, name) else {
                    return true;
                };
                for (row, line) in source.lines().enumerate() {
                    let number = row.saturating_add(1);
                    if !definitions.contains(&number) && pattern.is_match(line) {
                        hits.push(format!("{path}:{number}"));
                        if hits.len() == SEARCH_MAX_HITS {
                            return false;
                        }
                    }
                }
                true
            },
        );
        if result.is_err() {
            return Err("Tool error: workspace search failed.".into());
        }
        Ok(hits.join("\n"))
    }

    /// Preserve operation failure for callers that stop investigation on error.
    fn try_find_symbol(&self, name: &str, kind: Option<&str>) -> Result<String, String> {
        if name.is_empty() {
            return Err("Tool error: find_symbol requires a name.".into());
        }
        let Some(symbols) = self
            .symbols
            .get_or_init(|| {
                let mut symbols =
                    index_workspace_filtered(&self.root, |path| !self.ignored.is_match(path))
                        .ok()?;
                symbols.sort_unstable_by(|left, right| {
                    left.path
                        .cmp(&right.path)
                        .then(left.symbol.line_start.cmp(&right.symbol.line_start))
                });
                Some(symbols)
            })
            .as_ref()
        else {
            return Err("Tool error: workspace indexing failed.".into());
        };
        let exact = symbols.iter().filter(|item| item.symbol.name == name);
        let prefixes = symbols
            .iter()
            .filter(|item| item.symbol.name != name && item.symbol.name.starts_with(name));
        Ok(exact
            .chain(prefixes)
            .filter_map(|item| {
                let symbol = &item.symbol;
                let value = serde_json::to_value(symbol.kind).ok()?;
                let label = value.as_str()?;
                if kind.is_some_and(|filter| !filter.eq_ignore_ascii_case(label)) {
                    return None;
                }
                Some(format!(
                    "{}:{}-{} {label} {}",
                    item.path, symbol.line_start, symbol.line_end, symbol.name
                ))
            })
            .take(30)
            .collect::<Vec<_>>()
            .join("\n"))
    }

    /// Use the same marker as the review prompt for all tool results.
    pub(super) fn with_nonce(root: impl Into<PathBuf>, nonce: String) -> Self {
        Self {
            calls: Arc::new(OnceLock::new()),
            ignored: Arc::new(GlobSet::empty()),
            nonce,
            read_limit: READ_FILE_MAX_BYTES,
            root: root.into(),
            symbols: Arc::new(OnceLock::new()),
        }
    }
}

/// One location in a source-ordered list of calls.
#[derive(Debug)]
struct Location {
    /// Name from the narrowest enclosing symbol.
    enclosing: Option<Arc<str>>,
    /// One-based identifier line.
    line: u32,
    /// Workspace-relative source path shared across locations.
    path: Arc<str>,
}

/// Keep only locations that a lookup can return.
type CallIndex = BTreeMap<String, Vec<Location>>;

/// Walk once per review, including files with only module-level calls.
fn index_calls(root: &Path, ignored: &GlobSet) -> Option<CallIndex> {
    let mut index = CallIndex::new();
    visit_workspace_filtered(
        root,
        |path| !ignored.is_match(path),
        |path, source| {
            if let Ok(calls) = extract_call_sites_for_path(path, source) {
                let file = Arc::<str>::from(path);
                for call in calls {
                    let hits = index.entry(call.callee).or_default();
                    // Calls from the same file already arrive in source order.
                    let position = hits.partition_point(|hit| hit.path <= file);
                    if (0..40).contains(&position) {
                        hits.insert(
                            position,
                            Location {
                                enclosing: call.enclosing,
                                line: call.line,
                                path: Arc::clone(&file),
                            },
                        );
                        hits.truncate(40);
                    }
                }
            }
            true
        },
    )
    .ok()?;
    Some(index)
}

/// Run a bounded JSON-action tool loop.
///
/// Every turn sends one `router.complete(tier, ..)` with `system`, the
/// full history, `action_schema` as a strict JSON-schema response
/// format named `schema_name`, and temperature 0. The reply is parsed
/// into an [`AgentAction`] and appended to the history as an assistant
/// message. `on_terminal` then decides: `Some(t)` ends the loop with
/// [`LoopEnd::Terminal`]; `None` runs the action's tool and appends the
/// result as a user message.
///
/// `budget` caps model calls and cumulative framed tool output. Passing
/// a turn count alone uses the 32 KiB result limit.
#[expect(
    clippy::too_many_arguments,
    reason = "the parameter list is the shared contract every agentic caller passes through; \
              bundling it into a struct would only move the same fields one level down"
)]
#[expect(
    clippy::module_name_repetitions,
    reason = "agentic_verify calls this by name as run_agent_loop; a bare `run` would not say \
              which loop runs at that call site"
)]
#[inline]
pub async fn run_agent_loop<T, F>(
    router: &Router,
    tier: ModelTier,
    system: &str,
    mut messages: Vec<Message>,
    schema_name: &str,
    action_schema: serde_json::Value,
    toolbox: &Toolbox,
    budget: impl Into<LoopBudget>,
    mut on_terminal: F,
) -> LoopOutcome<T>
where
    F: FnMut(&AgentAction) -> Option<T>,
{
    let mut stats = LoopStats::default();

    let limits = budget.into();
    let mut remaining = limits.max_tool_result_bytes;
    if remaining == 0 {
        messages.push(Message::user(TERMINAL_REQUEST));
    }
    if remaining != 0 && router.soft_exhausted() {
        remaining = 0;
        messages.push(Message::user(SOFT_REQUEST));
    }
    while stats.turns < limits.max_turns {
        stats.turns = stats.turns.saturating_add(1);
        let req = CompleteRequest {
            system: Some(system.to_owned()),
            messages: messages.clone(),
            response_format: Some(ResponseFormat::JsonSchema {
                name: schema_name.to_owned(),
                schema: action_schema.clone(),
            }),
            // Determinism: repeated runs over the same input should
            // not randomly take different paths.
            temperature: Some(0.0),
            ..Default::default()
        };
        let resp = match router.complete(tier, req).await {
            Ok(response) => response,
            Err(err) => return failed(&format!("LLM call failed: {err}"), messages, stats),
        };
        let action: AgentAction = match serde_json::from_str(&resp.content) {
            Ok(parsed) => parsed,
            Err(err) => return failed(&format!("malformed action JSON: {err}"), messages, stats),
        };
        messages.push(Message::assistant(resp.content));

        if let Some(value) = on_terminal(&action) {
            return LoopOutcome {
                end: LoopEnd::Terminal(value),
                messages,
                stats,
            };
        }
        if remaining == 0 {
            break;
        }
        if router.soft_exhausted() {
            remaining = 0;
            messages.push(Message::user(SOFT_REQUEST));
            continue;
        }
        let Some(result) = toolbox.run_framed(&action, remaining).await else {
            return failed(&format!("unknown tool: {}", action.tool), messages, stats);
        };
        let framed = result.unwrap_or_else(identity);
        stats.tool_calls = stats.tool_calls.saturating_add(1);
        // Never split a fence. Omit an oversized result entirely and
        // request the verdict outside any repository-controlled text.
        let fits = framed.len() <= remaining;
        remaining = remaining.saturating_sub(framed.len());
        let mut message = if fits { framed } else { String::new() };
        if remaining == 0 {
            message.push_str(TERMINAL_REQUEST);
        }
        messages.push(Message::user(message));
    }

    LoopOutcome {
        end: LoopEnd::BudgetExhausted,
        messages,
        stats,
    }
}

/// End the loop as [`LoopEnd::Failed`] with a length-capped `msg`.
fn failed<T>(msg: &str, messages: Vec<Message>, stats: LoopStats) -> LoopOutcome<T> {
    LoopOutcome {
        end: LoopEnd::Failed(cap_message(msg)),
        messages,
        stats,
    }
}

/// Same cap as `ar_llm`'s provider-error cap: keep the first
/// [`FAILED_MESSAGE_CAP`] bytes on a UTF-8 boundary and note the rest.
fn cap_message(text: &str) -> String {
    if text.len() <= FAILED_MESSAGE_CAP {
        return text.to_owned();
    }
    let prefix = char_boundary_prefix(text, FAILED_MESSAGE_CAP);
    format!(
        "{prefix}… [+{} bytes]",
        text.len().saturating_sub(prefix.len())
    )
}

/// Format a `read_file` tool result (or its argument error) for the model.
fn format_read_result(
    path: Option<&str>,
    result: Option<Result<ReadResult, WorkspaceToolError>>,
) -> Result<String, String> {
    match (path, result) {
        (None, _) => Err("Tool error: read_file requires a 'path' argument.".into()),
        (Some(rel_path), Some(Ok(read))) => {
            let mut text = format!(
                "read_file({rel_path}) [lines {}-{}{}]:\n```\n",
                read.start_line,
                read.end_line,
                if read.truncated { ", truncated" } else { "" }
            );
            text.push_str(&read.content);
            if !text.ends_with('\n') {
                text.push('\n');
            }
            text.push_str("```");
            Ok(text)
        }
        (Some(rel_path), Some(Err(err))) => Err(format!("read_file({rel_path}) error: {err}")),
        (Some(rel_path), None) => Err(format!(
            "read_file({rel_path}): unreachable (no path resolution)"
        )),
    }
}

/// Format a `search` tool result (or its argument error) for the model.
fn format_search_result(
    pattern: Option<&str>,
    path: Option<&str>,
    result: Option<Result<Vec<SearchHit>, WorkspaceToolError>>,
) -> Result<String, String> {
    let Some(pattern_text) = pattern else {
        return Err("Tool error: search requires a 'pattern' argument.".into());
    };
    let path_label = path.unwrap_or("<workspace>");
    match result {
        Some(Ok(hits)) if hits.is_empty() => Ok(format!(
            "search(/{pattern_text}/, {path_label}): no matches."
        )),
        Some(Ok(hits)) => {
            let mut text = format!(
                "search(/{pattern_text}/, {path_label}): {} match(es).\n",
                hits.len()
            );
            for hit in hits {
                #[expect(
                    clippy::let_underscore_must_use,
                    reason = "fmt::Write for String never returns Err, so there is no error to \
                              handle"
                )]
                let _ = writeln!(text, "  {}:{}: {}", hit.path, hit.line, hit.line_text);
            }
            Ok(text)
        }
        Some(Err(err)) => Err(format!(
            "search(/{pattern_text}/, {path_label}) error: {err}"
        )),
        None => Err("search: pattern resolution failed".into()),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use ar_llm::testing::ScriptedProvider;
    use ar_llm::Role;
    use serde_json::json;

    const SYSTEM: &str = "system prompt";

    fn schema() -> serde_json::Value {
        json!({"type": "object", "properties": {"tool": {"type": "string"}}})
    }

    fn router(provider: &Arc<ScriptedProvider>) -> Router {
        Router::new().with(ModelTier::Cheap, Arc::<ScriptedProvider>::clone(provider))
    }

    /// `verdict` is terminal; everything else goes to the toolbox.
    fn verdict(action: &AgentAction) -> Option<bool> {
        (action.tool == "verdict").then(|| action.keep.unwrap_or(true))
    }

    async fn run(
        provider: &Arc<ScriptedProvider>,
        toolbox: &Toolbox,
        budget: usize,
    ) -> LoopOutcome<bool> {
        run_agent_loop(
            &router(provider),
            ModelTier::Cheap,
            SYSTEM,
            vec![Message::user("start")],
            "Action",
            schema(),
            toolbox,
            budget,
            verdict,
        )
        .await
    }

    #[expect(
        clippy::min_ident_chars,
        reason = "short bindings are read by this test's assertions; renaming them would edit those assertions"
    )]
    fn assert_role(m: &Message, role: Role) {
        assert_eq!(m.role, role);
    }

    #[tokio::test]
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
        clippy::min_ident_chars,
        reason = "short bindings are read by this test's assertions; renaming them would edit those assertions"
    )]
    #[expect(
        clippy::panic,
        reason = "test code: panicking is how this test reports an unexpected variant or outcome"
    )]
    #[expect(
        clippy::pattern_type_mismatch,
        reason = "the test matches borrowed fixtures and recorded values with default binding modes; explicit & patterns would edit the matched shapes the assertions read"
    )]
    async fn each_turn_sends_full_history_under_strict_schema() {
        let dir = tempfile::tempdir().expect("tempdir");
        std::fs::write(dir.path().join("a.txt"), "hello\n").expect("write");
        let turn1 = r#"{"tool":"read_file","path":"a.txt"}"#;
        let provider = Arc::new(ScriptedProvider::new(vec![
            turn1,
            r#"{"tool":"verdict","keep":true}"#,
        ]));
        let out = run(&provider, &Toolbox::new(dir.path()), 5).await;
        assert_eq!(out.end, LoopEnd::Terminal(true));

        let reqs = provider.requests();
        assert_eq!(reqs.len(), 2);
        for req in &reqs {
            assert_eq!(req.system.as_deref(), Some(SYSTEM));
            assert_eq!(req.temperature, Some(0.0));
            assert_eq!(req.max_tokens, None);
            match &req.response_format {
                Some(ResponseFormat::JsonSchema { name, schema: s }) => {
                    assert_eq!(name, "Action");
                    assert_eq!(s, &schema());
                }
                other => panic!("unexpected response format: {other:?}"),
            }
        }
        assert_eq!(reqs[0].messages.len(), 1);
        let second = &reqs[1].messages;
        assert_eq!(second.len(), 3);
        assert_role(&second[0], Role::User);
        assert_eq!(second[0].content, "start");
        assert_role(&second[1], Role::Assistant);
        assert_eq!(second[1].content, turn1);
        assert_role(&second[2], Role::User);
        assert!(second[2].content.contains("read_file(a.txt) [lines 1-1]"));
    }

    #[tokio::test]
    #[expect(
        clippy::expect_used,
        reason = "a failed setup, fixture or tool call should fail this test at that line with the labelled message"
    )]
    async fn terminal_first_response_ends_without_running_a_tool() {
        let dir = tempfile::tempdir().expect("tempdir");
        let provider = Arc::new(ScriptedProvider::new(vec![
            r#"{"tool":"verdict","keep":false}"#,
        ]));
        let out = run(&provider, &Toolbox::new(dir.path()), 5).await;
        assert_eq!(out.end, LoopEnd::Terminal(false));
        assert_eq!(
            out.stats,
            LoopStats {
                turns: 1,
                tool_calls: 0
            }
        );
    }

    #[tokio::test]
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
    async fn read_file_tool_result_is_sent_back_as_user_message() {
        let dir = tempfile::tempdir().expect("tempdir");
        std::fs::write(dir.path().join("f.rs"), "line1\nline2\n").expect("write");
        let provider = Arc::new(ScriptedProvider::new(vec![
            r#"{"tool":"read_file","path":"f.rs","start_line":2,"end_line":2}"#,
            r#"{"tool":"verdict","keep":true}"#,
        ]));
        let out = run(&provider, &Toolbox::new(dir.path()), 5).await;
        assert_eq!(out.stats.tool_calls, 1);
        let tool_msg = &out.messages[2];
        assert_role(tool_msg, Role::User);
        assert!(tool_msg
            .content
            .starts_with("<<<UNTRUSTED_DATA label=\"read_file\""));
        assert!(tool_msg
            .content
            .contains("read_file(f.rs) [lines 2-2]:\n```\nline2\n```"));
    }

    #[tokio::test]
    #[expect(
        clippy::expect_used,
        reason = "a failed setup, fixture or tool call should fail this test at that line with the labelled message"
    )]
    #[expect(
        clippy::indexing_slicing,
        reason = "indexes results whose length this test sets up or asserts; an out-of-range index fails the test, as it should"
    )]
    async fn tool_error_is_reported_and_loop_continues() {
        let dir = tempfile::tempdir().expect("tempdir");
        let provider = Arc::new(ScriptedProvider::new(vec![
            r#"{"tool":"read_file"}"#,
            r#"{"tool":"verdict","keep":true}"#,
        ]));
        let out = run(&provider, &Toolbox::new(dir.path()), 5).await;
        assert_eq!(out.end, LoopEnd::Terminal(true));
        assert!(out.messages[2]
            .content
            .contains("Tool error: read_file requires a 'path' argument."));
        assert!(out.messages[2].content.contains("<<<END_UNTRUSTED_DATA"));
    }

    #[tokio::test]
    #[expect(
        clippy::absolute_paths,
        reason = "the test spells out crate paths (std, tempfile, ar_prompts and similar) inline where it uses them, as written; importing each into the shared test module for one use would widen every test's namespace"
    )]
    #[expect(
        clippy::expect_used,
        reason = "a failed setup, fixture or tool call should fail this test at that line with the labelled message"
    )]
    async fn budget_caps_llm_calls() {
        let dir = tempfile::tempdir().expect("tempdir");
        std::fs::write(dir.path().join("x.rs"), "x\n").expect("write");
        let read = r#"{"tool":"read_file","path":"x.rs"}"#;
        // A fourth response is scripted so an extra call would succeed
        // rather than fail; the loop must not make it.
        let provider = Arc::new(ScriptedProvider::new(vec![read, read, read, read]));
        let out = run(&provider, &Toolbox::new(dir.path()), 3).await;
        assert_eq!(out.end, LoopEnd::BudgetExhausted);
        assert_eq!(out.stats.turns, 3);
        assert_eq!(provider.call_count(), 3);
    }

    #[tokio::test]
    #[expect(
        clippy::expect_used,
        reason = "a failed setup, fixture or tool call should fail this test at that line with the labelled message"
    )]
    #[expect(
        clippy::panic,
        reason = "test code: panicking is how this test reports an unexpected variant or outcome"
    )]
    #[expect(
        clippy::wildcard_enum_match_arm,
        reason = "test code: any other variant fails the test through the wildcard arm"
    )]
    async fn llm_error_fails_without_further_calls() {
        let dir = tempfile::tempdir().expect("tempdir");
        let provider = Arc::new(ScriptedProvider::new(vec![]));
        let out = run(&provider, &Toolbox::new(dir.path()), 5).await;
        match out.end {
            LoopEnd::Failed(msg) => assert!(msg.contains("no scripted responses left")),
            other => panic!("unexpected end: {other:?}"),
        }
        assert_eq!(provider.call_count(), 1);
    }

    #[tokio::test]
    #[expect(
        clippy::expect_used,
        reason = "a failed setup, fixture or tool call should fail this test at that line with the labelled message"
    )]
    async fn malformed_json_fails_without_further_calls() {
        let dir = tempfile::tempdir().expect("tempdir");
        let provider = Arc::new(ScriptedProvider::new(vec![
            "not json",
            r#"{"tool":"verdict","keep":true}"#,
        ]));
        let out = run(&provider, &Toolbox::new(dir.path()), 5).await;
        assert!(matches!(out.end, LoopEnd::Failed(_)));
        assert_eq!(provider.call_count(), 1);
    }

    #[tokio::test]
    #[expect(
        clippy::expect_used,
        reason = "a failed setup, fixture or tool call should fail this test at that line with the labelled message"
    )]
    #[expect(
        clippy::panic,
        reason = "test code: panicking is how this test reports an unexpected variant or outcome"
    )]
    #[expect(
        clippy::wildcard_enum_match_arm,
        reason = "test code: any other variant fails the test through the wildcard arm"
    )]
    async fn unknown_tool_fails_without_further_calls() {
        let dir = tempfile::tempdir().expect("tempdir");
        let provider = Arc::new(ScriptedProvider::new(vec![
            r#"{"tool":"hack","path":"/etc/passwd"}"#,
            r#"{"tool":"verdict","keep":true}"#,
        ]));
        let out = run(&provider, &Toolbox::new(dir.path()), 5).await;
        match out.end {
            LoopEnd::Failed(msg) => assert!(msg.contains("unknown tool: hack")),
            other => panic!("unexpected end: {other:?}"),
        }
        assert_eq!(out.stats.tool_calls, 0);
        assert_eq!(provider.call_count(), 1);
    }

    #[test]
    #[expect(
        clippy::non_ascii_literal,
        reason = "the fixture and expected text hold the exact non-ASCII characters (em dash, ellipsis, emoji, multi-byte letters) the code under test renders or must cut on a character boundary; escapes would edit what the test checks"
    )]
    fn cap_message_truncates_long_text_on_char_boundary() {
        let long = "é".repeat(FAILED_MESSAGE_CAP);
        let capped = cap_message(&long);
        assert!(capped.len() < long.len());
        assert!(capped.contains("… [+"));
    }
    #[test]
    #[expect(clippy::expect_used, reason = "fixture setup must succeed")]
    fn find_symbol_ranks_filters_and_reuses_the_index() {
        use std::fs;

        let dir = tempfile::tempdir().expect("workspace");
        let toolbox = Toolbox::new(dir.path());
        let mut rust = String::new();
        for number in u32::MIN..32 {
            writeln!(rust, "fn example{number}() {{}}").expect("write fixture");
        }
        fs::write(dir.path().join("a.rs"), rust).expect("rust");
        let python = dir.path().join("z.py");
        fs::write(&python, "def example():\n    pass\n").expect("python");
        let hits = toolbox.find_symbol("example", Some("function"));
        assert_eq!(hits.lines().count(), 30);
        assert!(hits.starts_with("z.py:1-2 function example\na.rs:1-1 function example0\n"));
        assert_eq!(toolbox.find_symbol("example", Some("struct")), "");
        fs::remove_file(python).expect("remove fixture");
        assert_eq!(hits, toolbox.find_symbol("example", None));
    }

    #[tokio::test]
    #[expect(clippy::expect_used, reason = "fixture and transcript must be present")]
    async fn soft_limit_requests_a_verdict_instead_of_running_the_tool() {
        use ar_llm::CompleteResponse;
        let dir = tempfile::tempdir().expect("workspace");
        let provider = Arc::new(ScriptedProvider::with_responses([
            CompleteResponse {
                content: r#"{"tool":"read_file"}"#.into(),
                input_tokens: 5,
                output_tokens: 1,
            },
            CompleteResponse {
                content: r#"{"tool":"verdict","keep":true}"#.into(),
                input_tokens: 1,
                output_tokens: 1,
            },
        ]));
        let out = run_agent_loop(
            &router(&provider).for_review(None, Some(10)),
            ModelTier::Cheap,
            SYSTEM,
            vec![Message::user("start")],
            "Action",
            schema(),
            &Toolbox::new(dir.path()),
            LoopBudget {
                max_turns: 4,
                max_tool_result_bytes: 200,
            },
            verdict,
        )
        .await;
        assert_eq!(out.stats.tool_calls, 0);
        assert_eq!(out.end, LoopEnd::Terminal(true));
        let requests = provider.requests();
        let prompt = requests
            .last()
            .expect("final turn")
            .messages
            .last()
            .expect("instruction");
        assert!(prompt.content.contains("verdict"));
    }

    #[tokio::test]
    #[expect(clippy::expect_used, reason = "fixture and transcript must be present")]
    async fn cumulative_result_budget_requests_a_terminal_answer_and_stops_tools() {
        let dir = tempfile::tempdir().expect("workspace");
        let read = r#"{"tool":"read_file"}"#;
        let toolbox = Toolbox::new(dir.path());
        for terminal in [read, r#"{"tool":"verdict","keep":true}"#] {
            let provider = Arc::new(ScriptedProvider::new(vec![read, read, terminal]));
            let out = run_agent_loop(
                &router(&provider),
                ModelTier::Cheap,
                SYSTEM,
                vec![Message::user("start")],
                "Action",
                schema(),
                &toolbox,
                LoopBudget {
                    max_turns: 5,
                    max_tool_result_bytes: 200,
                },
                verdict,
            )
            .await;
            assert_eq!(out.stats.tool_calls, 2);
            assert_eq!(out.stats.turns, 3);
            assert_eq!(
                out.end,
                if terminal == read {
                    LoopEnd::BudgetExhausted
                } else {
                    LoopEnd::Terminal(true)
                }
            );
            let requests = provider.requests();
            let prompt = requests
                .last()
                .expect("final turn")
                .messages
                .last()
                .expect("instruction");
            assert!(prompt.content.contains("Give your terminal answer"));
        }
    }

    #[test]
    #[expect(
        clippy::expect_used,
        reason = "runtime and workspace are required fixtures"
    )]
    fn directory_listing_uses_a_blocking_worker() {
        use core::sync::atomic::{AtomicBool, Ordering};
        use tokio::runtime::Builder;
        let started = Arc::new(AtomicBool::new(false));
        let seen = Arc::clone(&started);
        let runtime = Builder::new_current_thread()
            .on_thread_start(move || seen.store(true, Ordering::Release))
            .build()
            .expect("runtime");
        let dir = tempfile::tempdir().expect("workspace");
        let provider = Arc::new(ScriptedProvider::new(vec![
            r#"{"tool":"list_dir","path":"."}"#,
            r#"{"tool":"verdict","keep":true}"#,
        ]));
        let out = runtime.block_on(run(&provider, &Toolbox::new(dir.path()), 2));
        assert_eq!(out.end, LoopEnd::Terminal(true));
        assert!(
            started.load(Ordering::Acquire),
            "listing occupied the only async worker"
        );
    }

    #[test]
    #[expect(clippy::expect_used, reason = "create tool workspace")]
    fn tool_boundaries_preserve_caller_order_and_exclude_unrelated_symbols() {
        use core::fmt::Write as _;
        const LIMIT: usize = 40;
        use std::fs;
        let dir = tempfile::tempdir().expect("workspace");
        let mut source = String::new();
        for i in 1..=LIMIT + 1 {
            writeln!(source, "fn site{i}() {{ target(); }}").expect("source");
        }
        fs::write(dir.path().join("a.rs"), source).expect("source");
        let toolbox = Toolbox::new(dir.path());
        let expected = (1..=LIMIT)
            .map(|i| format!("a.rs:{i} in site{i}"))
            .collect::<Vec<_>>()
            .join("\n");
        assert_eq!(toolbox.find_callers("target"), expected);
        assert_eq!(
            toolbox.find_symbol("site41", None),
            "a.rs:41-41 function site41"
        );
        assert_eq!(
            format_search_result(Some("missing"), None, Some(Ok(vec![]))),
            Ok("search(/missing/, <workspace>): no matches.".to_owned())
        );
        assert_eq!(LoopBudget::from(3).max_tool_result_bytes, 32 * 1024);
    }

    #[tokio::test]
    #[expect(clippy::expect_used, reason = "inspect scripted model request")]
    async fn prior_spend_requests_a_verdict_on_the_first_turn() {
        let dir = tempfile::tempdir().expect("workspace");
        let provider = Arc::new(ScriptedProvider::with_responses(vec![
            ar_llm::CompleteResponse {
                content: String::new(),
                input_tokens: 5,
                output_tokens: 1,
            },
            ar_llm::CompleteResponse {
                content: r#"{"tool":"verdict","keep":true}"#.into(),
                input_tokens: 1,
                output_tokens: 1,
            },
        ]));
        let scoped = router(&provider).for_review(None, Some(10));
        scoped
            .complete(ModelTier::Cheap, CompleteRequest::default())
            .await
            .expect("prior request");
        let result = run_agent_loop(
            &scoped,
            ModelTier::Cheap,
            SYSTEM,
            vec![Message::user("start")],
            "Action",
            schema(),
            &Toolbox::new(dir.path()),
            3,
            verdict,
        )
        .await;
        assert_eq!(result.end, LoopEnd::Terminal(true));
        let requests = provider.requests();
        assert_eq!(
            requests
                .last()
                .expect("request")
                .messages
                .last()
                .expect("prompt")
                .content,
            SOFT_REQUEST
        );
    }
}
