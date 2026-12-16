//! Fixture-replay benchmark harness.
//!
//! Loads PR fixtures from disk, renders the same review prompt the
//! orchestrator would, and calls the LLM directly via the same
//! self-heal + verifier path the gateway uses. Skips Forgejo entirely
//! — fixtures carry their own diff and changed-files list.
//!
//! Useful for: picking a reasoning model, tuning prompt content,
//! tracking review-quality regressions over time, comparing local
//! Ollama models to cloud providers on a fixed corpus.

use crate::bench_judge as judge;

use crate::bench_martian::{Issue, Source};
use crate::cli::{BenchArgs, BenchVerifier};
use alloc::collections::BTreeMap;
use alloc::sync::Arc;
use anyhow::{Context as _, Result};
use ar_llm::pricing::default_openai_price_table;
use ar_llm::{LlmProvider as _, ModelTier, OpenAiProvider, Router as LlmRouter};
use ar_prompts::{
    fence_nonce, process_nonce_salt, GuidelineBlocks, LinkedIssues, ReviewFinding, ReviewOutput,
    ReviewSeverity,
};
use ar_review::config::ReviewSettings;
use ar_review::ignored::withhold_credential_hunks;
use ar_review::review_core::{benchmark_review, FindingInput, ReviewUsageEntry};
use ar_review::{ReviewCoreArgs, VerifyMode};
use serde::{Deserialize, Serialize};
use sha2::{Digest as _, Sha256};
use std::fs;
use std::path::{Path, PathBuf};
use std::time::Instant;

/// Fixture names are unique within a recording.
type Recordings = BTreeMap<String, Recording>;

/// State shared by fixtures in a single benchmark run.
enum Findings<'path> {
    /// Ordinary benchmark.
    Generate,
    /// New recording path and pending results.
    Record(&'path Path, Recordings),
    /// Remaining recorded findings.
    Replay(Recordings),
}

/// Run-level summary of a bench run; also the `--json` output and the
/// `--baseline` input format.
#[derive(Debug, Serialize, Deserialize)]
#[expect(
    clippy::arbitrary_source_item_ordering,
    reason = "field order is the key order of the `bench run --json` aggregate that operators save as baselines and diff"
)]
struct Aggregate {
    /// Number of fixtures the run loaded.
    fixtures: usize,
    /// Fixtures that completed without an error.
    successes: usize,
    /// Fixtures that ended in an error.
    failures: usize,
    /// Findings the review step produced, summed over fixtures.
    total_findings_initial: usize,
    /// Findings left after the verifier, summed over fixtures.
    total_findings_after_verify: usize,
    /// Mean latency of successful fixtures, in milliseconds.
    mean_latency_ms: u128,
    /// Median latency of successful fixtures, in milliseconds.
    median_latency_ms: u128,
    /// 99th-percentile latency of successful fixtures, in milliseconds.
    p99_latency_ms: u128,
    /// Total across all fixtures when every call has a price.
    #[serde(default)]
    estimated_cost_usd: Option<f64>,
    /// Aggregate precision/recall over fixtures that carry
    /// `expected` or `also_valid` labels. `None` when no fixture is labelled.
    #[serde(skip_serializing_if = "Option::is_none")]
    label_score: Option<LabelScore>,
    /// Semantic metrics for issue-labelled fixtures only.
    #[serde(skip_serializing_if = "Option::is_none")]
    issue_score: Option<judge::Score>,
}

/// Per-metric delta between a baseline and the current run.
/// `None` is used where one side has data and the other doesn't
/// (e.g. baseline had no labelled fixtures so no precision to
/// compare against).
#[derive(Debug, Clone, Serialize)]
#[expect(
    clippy::struct_field_names,
    reason = "every field is a baseline-to-current delta of the same-named Aggregate metric; the suffix keeps them distinct from the absolute values"
)]
#[expect(
    clippy::arbitrary_source_item_ordering,
    reason = "fields follow the order print_comparison reports them in, which keeps the struct and its rendered table aligned"
)]
struct Comparison {
    /// Change in the fraction of fixtures that succeeded.
    success_rate_delta: Option<f64>,
    /// Change in labelled precision.
    precision_delta: Option<f64>,
    /// Change in labelled recall.
    recall_delta: Option<f64>,
    /// Change in mean latency, in milliseconds.
    mean_latency_ms_delta: i128,
    /// Change in p99 latency, in milliseconds.
    p99_latency_ms_delta: i128,
    /// Change in estimated cost when both runs have complete pricing.
    estimated_cost_usd_delta: Option<f64>,
    /// Change in the number of findings left after verification.
    total_findings_delta: i64,
}

/// One ground-truth finding for a labelled fixture. We match by
/// (path, line) — the LLM's exact wording will vary across runs and
/// models, so message-equality isn't useful for scoring. `note` is
/// for human readers (the JSON file) only; it doesn't influence
/// scoring and isn't read at runtime.
#[derive(Debug, Clone, Deserialize, Serialize, Default)]
pub struct ExpectedFinding {
    /// Line the finding should anchor to.
    pub line: u32,
    /// Human-readable explanation of the expected finding.
    #[serde(default)]
    pub note: String,
    /// Repository-relative path the finding should anchor to.
    pub path: String,
}

/// A recorded PR the bench replays: diff, metadata and optional
/// ground-truth labels.
#[derive(Debug, Deserialize, Serialize, Default)]
pub struct Fixture {
    /// Valid locations that count toward neither precision nor recall.
    #[serde(default)]
    pub also_valid: Vec<ExpectedFinding>,
    /// Changed file paths, as the orchestrator would list them.
    #[serde(default)]
    pub changed_files: Vec<String>,
    /// Unified diff of the PR.
    pub diff: String,
    /// Optional ground-truth findings the reviewer is expected to
    /// surface. When present, the bench harness computes
    /// precision/recall against them by matching on (path, line).
    #[serde(default)]
    pub expected: Vec<ExpectedFinding>,
    /// Semantic golden comments, separate from path and line labels.
    #[serde(default)]
    pub expected_issues: Vec<Issue>,
    /// Repository review guidelines rendered into the prompt.
    #[serde(default)]
    pub guidelines: String,
    /// Fixture name shown in reports; also seeds the prompt fence nonce.
    pub name: String,
    /// PR description.
    #[serde(default)]
    pub pr_body: String,
    /// PR number rendered into the prompt.
    #[serde(default)]
    pub pr_number: u64,
    /// PR title.
    pub pr_title: String,
    /// Retrieved repository context rendered into the prompt.
    #[serde(default)]
    pub repo_context: String,
    /// `owner/repo` the PR belongs to.
    #[serde(default)]
    pub repo_full_name: String,
    /// Provenance of imported fixtures.
    #[serde(default)]
    pub source: Option<Source>,
    /// Directory containing a post-change snapshot relative to this fixture.
    #[serde(default)]
    pub workspace: Option<PathBuf>,
}

/// Outcome of replaying one fixture.
#[derive(Debug, Serialize, Default)]
#[expect(
    clippy::arbitrary_source_item_ordering,
    reason = "fields keep the order of the per-fixture report row: name, finding counts, latency, then error and label outcome"
)]
struct FixtureResult {
    /// Fixture name, or its path when the fixture could not be loaded.
    name: String,
    /// Findings the review step produced.
    findings_initial: usize,
    /// Findings left after the verifier.
    findings_after_verify: usize,
    /// Wall-clock time of the LLM calls, in milliseconds.
    latency_ms: u128,
    /// Effective verifier after resolving snapshot availability.
    verify_mode_used: Option<BenchVerifier>,
    /// Sum across all priced calls, absent for incomplete estimates.
    estimated_cost_usd: Option<f64>,
    /// Why the fixture failed, when it did.
    error: Option<String>,
    /// Per-fixture precision/recall stats. `None` when the fixture
    /// has neither expected nor neutral locations.
    #[serde(skip_serializing_if = "Option::is_none")]
    label_match: Option<LabelMatch>,
}

/// Confusion-matrix-style match against a fixture's labelled
/// `expected` findings. `matched` and `missed` partition the expected
/// set; `spurious` is the count of model findings that weren't in
/// the expected or neutral sets.
#[derive(Debug, Clone, Serialize)]
struct LabelMatch {
    /// Size of the labelled expected set.
    expected: usize,
    /// Expected findings the model reported.
    matched: usize,
    /// Expected findings the model did not report.
    missed: usize,
    /// Model findings with no expected counterpart.
    spurious: usize,
}

/// Aggregate precision and recall across fixtures with expected or neutral locations.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[expect(
    clippy::arbitrary_source_item_ordering,
    reason = "field order is the key order of label_score in the `bench run --json` aggregate that operators save as baselines and diff"
)]
struct LabelScore {
    /// Fixtures that carry labels.
    labelled_fixtures: usize,
    /// Expected findings summed over labelled fixtures.
    expected_total: usize,
    /// Matched findings summed over labelled fixtures.
    matched_total: usize,
    /// Missed findings summed over labelled fixtures.
    missed_total: usize,
    /// Spurious findings summed over labelled fixtures.
    spurious_total: usize,
    /// matched / (matched + spurious) — fraction of model findings
    /// that lined up with a labelled-expected one.
    precision: f64,
    /// matched / (matched + missed) — fraction of labelled-expected
    /// findings the model actually surfaced.
    recall: f64,
}

/// Verifier input for a particular revision of a fixture.
#[derive(Deserialize, Serialize)]
struct Recording {
    /// Reject stale inputs after a diff changes.
    diff_sha256: String,
    /// Ordered findings before the verifier sees them.
    findings: Vec<ReviewFinding>,
}

/// Keep aggregate keys at the top level so reports remain usable as baselines.
#[derive(Serialize)]
struct Report<'run> {
    /// Summary used for baseline comparisons.
    #[serde(flatten)]
    aggregate: &'run Aggregate,
    /// Changes from the requested baseline.
    #[serde(skip_serializing_if = "Option::is_none")]
    comparison: Option<&'run Comparison>,
    /// One entry per fixture, including errors.
    results: &'run [FixtureResult],
}

impl<'path> Findings<'path> {
    /// Save only a complete run, preserving any existing file.
    fn finish(self, results: &[FixtureResult]) -> Result<()> {
        if let Self::Record(path, records) = self {
            if let Some(error) = results.iter().find_map(|row| row.error.as_ref()) {
                anyhow::bail!("cannot save an incomplete recording: {error}");
            }
            let file = fs::File::create_new(path).context("create findings recording")?;
            serde_json::to_writer_pretty(file, &records).context("write findings recording")?;
        }
        Ok(())
    }

    /// Bind one fixture to exactly one recording entry.
    fn input(&mut self, fixture: &Fixture) -> Result<FindingInput<'_>> {
        let name = &fixture.name;
        let digest = || hex::encode(Sha256::digest(fixture.diff.as_bytes()));
        match *self {
            Self::Generate => Ok(FindingInput::Generate),
            Self::Record(_, ref mut records) => {
                anyhow::ensure!(
                    !records.contains_key(name),
                    "duplicate fixture name: {name}"
                );
                let record = records.entry(name.clone()).or_insert_with(|| Recording {
                    diff_sha256: digest(),
                    findings: Vec::new(),
                });
                Ok(FindingInput::Record(&mut record.findings))
            }
            Self::Replay(ref mut records) => {
                let record = records
                    .remove(name)
                    .with_context(|| format!("no unused recording for {name}"))?;
                anyhow::ensure!(
                    record.diff_sha256 == digest(),
                    "fixture diff changed: {name}"
                );
                Ok(FindingInput::Replay(record.findings))
            }
        }
    }

    /// Read the archive once and exclude it from fixture discovery.
    fn open(args: &'path BenchArgs, paths: &mut Vec<PathBuf>) -> Result<Self> {
        if let Some(path) = args.replay_findings.as_deref() {
            anyhow::ensure!(
                args.llm_cheap_model
                    .as_deref()
                    .is_some_and(|model| !model.trim().is_empty()),
                "set --llm-cheap-model (LLM_CHEAP_MODEL) for replay"
            );
            let file = path.canonicalize().context("locate findings recording")?;
            paths.retain(|fixture| fixture.canonicalize().ok().as_ref() != Some(&file));
            let bytes = fs::read(file).context("read findings recording")?;
            return Ok(Self::Replay(
                serde_json::from_slice(&bytes).context("parse findings recording")?,
            ));
        }
        if let Some(path) = args.record_findings.as_deref() {
            anyhow::ensure!(
                !path.try_exists()?,
                "recording already exists: {}",
                path.display()
            );
            return Ok(Self::Record(path, Recordings::new()));
        }
        Ok(Self::Generate)
    }
}

impl Comparison {
    /// Regression heuristic: `precision/recall/success_rate` drop by
    /// more than 5 percentage points (delta < -0.05), or p99 latency
    /// increases beyond the configured budget.
    fn is_regression(&self, latency_budget_ms: u64) -> bool {
        /// A drop of more than 5 percentage points.
        const MAX_DROP: f64 = -0.05;
        // Success-rate drop is the bluntest regression signal: a
        // model change that breaks JSON-schema output frequently
        // would tank this even when precision/recall stayed flat
        // for the surviving runs. Catch it explicitly rather than
        // hoping precision/recall would surface it.
        let dropped = |delta: Option<f64>| delta.is_some_and(|value| value < MAX_DROP);
        dropped(self.success_rate_delta)
            || dropped(self.precision_delta)
            || dropped(self.recall_delta)
            || self.p99_latency_ms_delta > i128::from(latency_budget_ms)
    }
}

/// `bench run`: replay every fixture, print per-fixture rows and the
/// aggregate (or the JSON aggregate), and compare against a baseline.
pub async fn run(args: BenchArgs) -> Result<()> {
    let mut fixture_paths = expand_fixture_paths(&args.fixtures)?;
    if let Some(path) = args.adjudications.as_deref() {
        let overlay = path.canonicalize().context("locate adjudications")?;
        fixture_paths.retain(|fixture| fixture.canonicalize().ok().as_ref() != Some(&overlay));
    }
    let mut findings = Findings::open(&args, &mut fixture_paths)?;
    if fixture_paths.is_empty() {
        anyhow::bail!("no fixtures matched the supplied paths");
    }
    // clap's `env = ...` accepts empty assignments, overriding the
    // default_value silently. Without this check, `LLM_REASONING_MODEL=`
    // would build an OpenAiProvider with an empty model name and 400
    // every fixture; operators would chase the cryptic provider error
    // through dozens of failed runs before noticing the env. Bail
    // up-front with a fix-pointing message.
    if args.llm_base_url.trim().is_empty() {
        anyhow::bail!(
            "--llm-base-url (LLM_BASE_URL) is empty; set it to the API root \
             (e.g. https://api.openai.com or http://localhost:11434)"
        );
    }
    if args.llm_model.trim().is_empty() {
        anyhow::bail!(
            "--llm-model (LLM_REASONING_MODEL) is empty; set a real model \
             name or unset to use the default (qwen2.5-coder:32b)"
        );
    }

    let baseline = if let Some(path) = args.baseline.as_deref() {
        let body = fs::read_to_string(path)
            .with_context(|| format!("read baseline {}", path.display()))?;
        let baseline: Aggregate = serde_json::from_str(&body)
            .with_context(|| format!("parse baseline {}", path.display()))?;
        Some(baseline)
    } else {
        None
    };

    let judge = issue_judge(&fixture_paths, &args)?;
    let gate = if args.martian_gate {
        anyhow::ensure!(
            judge.is_some(),
            "--martian-gate requires issue-labelled fixtures"
        );
        Some(
            baseline
                .as_ref()
                .and_then(|prior| prior.issue_score.as_ref())
                .context("--martian-gate requires a baseline with issue_score")?,
        )
    } else {
        None
    };
    let mut evaluation = judge::Evaluation::open(&args)?;
    let llm = build_router(&args)?;
    let verifier_enabled = llm.provider(ModelTier::Cheap).is_ok();

    let mut results: Vec<FixtureResult> = Vec::with_capacity(fixture_paths.len());
    for path in &fixture_paths {
        let result = run_one(
            path,
            judge.as_ref().map(|provider| (provider, &mut evaluation)),
            &llm,
            verifier_enabled.then_some(args.verify_mode),
            &mut findings,
        )
        .await?;
        if !args.json {
            print_row(&result);
        }
        results.push(result);
    }

    findings.finish(&results)?;
    evaluation.dump(args.dump_unmatched.as_deref())?;
    let mut aggregate = aggregate(&results);
    aggregate.issue_score =
        judge.map(|provider| evaluation.score(provider.completion_model_name()));
    let comparison = baseline.as_ref().map(|prior| compare(prior, &aggregate));

    if args.json {
        print_json_report(&Report {
            aggregate: &aggregate,
            results: &results,
            comparison: comparison.as_ref(),
        })?;
    } else {
        print_aggregate(&aggregate, verifier_enabled);
    }
    if let Some(prior) = gate {
        aggregate
            .issue_score
            .as_ref()
            .context("missing issue score")?
            .check(prior)?;
    }
    if let (Some(path), Some(delta)) = (args.baseline.as_deref(), comparison) {
        if !args.json {
            print_comparison(&delta, path, args.latency_budget_ms);
        }
        if args.fail_on_regression && delta.is_regression(args.latency_budget_ms) {
            anyhow::bail!(
                "regression vs baseline {}: see comparison above",
                path.display()
            );
        }
    }
    Ok(())
}

/// Print exactly one JSON line even during baseline comparisons.
#[expect(
    clippy::print_stdout,
    reason = "The benchmark JSON report is CLI output"
)]
fn print_json_report(report: &Report<'_>) -> Result<()> {
    println!("{}", serde_json::to_string(report)?);
    Ok(())
}

/// Per-metric differences `current - baseline`.
#[expect(
    clippy::float_arithmetic,
    reason = "success-rate, precision and recall deltas are differences of f64 ratios"
)]
fn compare(baseline: &Aggregate, current: &Aggregate) -> Comparison {
    let success_rate_delta = match (success_rate(baseline), success_rate(current)) {
        (Some(baseline_rate), Some(current_rate)) => Some(current_rate - baseline_rate),
        _ => None,
    };
    let precision_delta = match (baseline.label_score.as_ref(), current.label_score.as_ref()) {
        (Some(baseline_score), Some(current_score)) => {
            Some(current_score.precision - baseline_score.precision)
        }
        _ => None,
    };
    let recall_delta = match (baseline.label_score.as_ref(), current.label_score.as_ref()) {
        (Some(baseline_score), Some(current_score)) => {
            Some(current_score.recall - baseline_score.recall)
        }
        _ => None,
    };
    Comparison {
        success_rate_delta,
        precision_delta,
        recall_delta,
        mean_latency_ms_delta: latency_delta(baseline.mean_latency_ms, current.mean_latency_ms),
        p99_latency_ms_delta: latency_delta(baseline.p99_latency_ms, current.p99_latency_ms),
        estimated_cost_usd_delta: current
            .estimated_cost_usd
            .zip(baseline.estimated_cost_usd)
            .map(|(now, previous)| now - previous),
        total_findings_delta: count_delta(
            baseline.total_findings_after_verify,
            current.total_findings_after_verify,
        ),
    }
}

/// Fraction of fixtures that completed without error; `None` for an
/// empty run.
fn success_rate(agg: &Aggregate) -> Option<f64> {
    (agg.fixtures > 0).then(|| ratio(agg.successes, agg.fixtures))
}

/// `numerator / denominator` as an f64, or zero when the denominator is
/// zero.
#[expect(
    clippy::float_arithmetic,
    reason = "bench rates (success rate, precision, recall) are real-valued ratios of counts"
)]
#[expect(
    clippy::cast_precision_loss,
    reason = "the counts are fixture and finding tallies, far below the 2^52 limit where f64 stops representing integers exactly"
)]
#[expect(
    clippy::as_conversions,
    reason = "usize has no lossless conversion to f64; the cast is exact for these small tallies"
)]
pub fn ratio(numerator: usize, denominator: usize) -> f64 {
    if denominator == 0 {
        0.0
    } else {
        numerator as f64 / denominator as f64
    }
}

/// `current - baseline` for two latencies, saturating at the `i128`
/// range.
fn latency_delta(baseline: u128, current: u128) -> i128 {
    let signed = |millis: u128| i128::try_from(millis).unwrap_or(i128::MAX);
    signed(current).saturating_sub(signed(baseline))
}

/// `current - baseline` for two counts, saturating at the `i64` range.
fn count_delta(baseline: usize, current: usize) -> i64 {
    let signed = |count: usize| i64::try_from(count).unwrap_or(i64::MAX);
    signed(current).saturating_sub(signed(baseline))
}

/// Print the baseline comparison table.
#[expect(
    clippy::print_stdout,
    reason = "`bench run --baseline` reports the comparison table on stdout"
)]
fn print_comparison(comparison: &Comparison, baseline_path: &Path, latency_budget_ms: u64) {
    println!();
    println!("Comparison vs baseline ({})", baseline_path.display());
    println!("{}", "-".repeat(68));
    if let Some(delta) = comparison.success_rate_delta {
        println!("  success rate     {}", fmt_pct_delta(delta));
    }
    if let Some(delta) = comparison.precision_delta {
        println!("  precision        {}", fmt_pct_delta(delta));
    } else {
        println!("  precision        \u{2014} (one side unlabelled)");
    }
    if let Some(delta) = comparison.recall_delta {
        println!("  recall           {}", fmt_pct_delta(delta));
    } else {
        println!("  recall           \u{2014} (one side unlabelled)");
    }
    println!(
        "  mean latency     {}",
        fmt_ms_delta(comparison.mean_latency_ms_delta)
    );
    println!(
        "  p99 latency      {}",
        fmt_ms_delta(comparison.p99_latency_ms_delta)
    );
    println!(
        "  total findings   {}",
        fmt_int_delta(comparison.total_findings_delta)
    );
    match comparison.estimated_cost_usd_delta {
        Some(delta) => println!("  estimated USD    {delta:+.6}"),
        None => println!("  estimated USD    unavailable"),
    }
    if comparison.is_regression(latency_budget_ms) {
        println!();
        println!("  REGRESSION: a quality or success rate dropped > 5pp, or p99 latency rose by more than {latency_budget_ms}ms.");
    }
}

/// Render a fractional delta as signed percentage points.
#[expect(
    clippy::float_arithmetic,
    reason = "scaling a fractional delta to percentage points is float math"
)]
#[expect(
    clippy::default_numeric_fallback,
    reason = "the zero literal is compared against an f64 delta; a type suffix would trip separated_literal_suffix or unseparated_literal_suffix instead"
)]
fn fmt_pct_delta(delta: f64) -> String {
    let sign = if delta >= 0.0 { "+" } else { "" };
    format!("{sign}{:.2}pp", delta * 100.0)
}

/// Render a millisecond delta with an explicit sign.
fn fmt_ms_delta(delta: i128) -> String {
    let sign = if delta >= 0 { "+" } else { "" };
    format!("{sign}{delta}ms")
}

/// Render a count delta with an explicit sign.
fn fmt_int_delta(delta: i64) -> String {
    let sign = if delta >= 0 { "+" } else { "" };
    format!("{sign}{delta}")
}

/// Pull every `*.json` file out of any directory entries in `paths`
/// (recursively, so users can organise fixtures into subdirectories
/// like `fixtures/sqli/`, `fixtures/xss/`), keep file entries as-is,
/// and return the deduplicated sorted list.
fn expand_fixture_paths(paths: &[PathBuf]) -> Result<Vec<PathBuf>> {
    let mut out: Vec<PathBuf> = Vec::new();
    for path in paths {
        let meta = fs::metadata(path).with_context(|| format!("stat {}", path.display()))?;
        if meta.is_dir() {
            collect_json_recursive(path, &mut out)?;
        } else {
            out.push(path.clone());
        }
    }
    out.sort();
    out.dedup();
    Ok(out)
}

/// Collect fixture JSON, excluding snapshots and the bundled adjudication overlay.
fn collect_json_recursive(dir: &Path, out: &mut Vec<PathBuf>) -> Result<()> {
    let mut snapshots = Vec::new();
    collect_directory(dir, out, &mut snapshots)
}

/// Read fixture declarations before descending into child directories, so even
/// nested snapshots containing their own JSON files stay out of the corpus.
fn collect_directory(
    dir: &Path,
    out: &mut Vec<PathBuf>,
    snapshots: &mut Vec<PathBuf>,
) -> Result<()> {
    let mut children = Vec::new();
    for dir_entry in fs::read_dir(dir).with_context(|| format!("readdir {}", dir.display()))? {
        let entry = dir_entry?;
        let path = entry.path();
        let file_type = entry
            .file_type()
            .with_context(|| format!("file_type {}", path.display()))?;
        if file_type.is_dir() {
            children.push(path);
        } else if is_regular_json_file(file_type, &path)
            && path.file_name() != Some("martian-adjudications.json".as_ref())
        {
            if let Ok((_, Some(snapshot))) = load_fixture(&path) {
                snapshots.push(snapshot);
            }
            out.push(path);
        } else {
            // Skip symlinks and other types — fixture trees shouldn't
            // need them, and traversing symlinks risks infinite loops.
        }
    }
    for child in children {
        if !snapshots.contains(&child.canonicalize()?) {
            collect_directory(&child, out, snapshots)?;
        }
    }
    Ok(())
}

/// Whether a directory entry is a regular file with a `.json` extension.
#[expect(
    clippy::filetype_is_file,
    reason = "only regular files are fixtures; symlinks and special files are skipped on purpose, so is_file's narrow meaning is the point"
)]
fn is_regular_json_file(file_type: fs::FileType, path: &Path) -> bool {
    file_type.is_file() && path.extension().and_then(|ext| ext.to_str()) == Some("json")
}

/// Router with the reasoning tier and, when configured, the cheap
/// verifier tier.
fn build_router(args: &BenchArgs) -> Result<LlmRouter> {
    let reasoning = Arc::new(
        OpenAiProvider::new(
            &args.llm_base_url,
            args.llm_api_key.as_deref(),
            &args.llm_model,
        )
        .context("build reasoning provider")?
        .with_omit_temperature(args.llm_omit_temperature),
    );
    let mut router = LlmRouter::new().with(ModelTier::Reasoning, reasoning);
    if let Some(cheap_model) = args.llm_cheap_model.as_deref() {
        let cheap = Arc::new(
            OpenAiProvider::new(&args.llm_base_url, args.llm_api_key.as_deref(), cheap_model)
                .context("build cheap provider")?
                .with_omit_temperature(args.llm_omit_temperature),
        );
        router = router.with(ModelTier::Cheap, cheap);
    }
    Ok(router)
}

/// Resolve a fixture-relative snapshot without exposing files outside its directory.
fn workspace_dir(path: &Path, relative: &Path) -> Result<PathBuf> {
    anyhow::ensure!(relative.is_relative(), "workspace must be relative");
    let base = path
        .canonicalize()?
        .parent()
        .context("missing fixture directory")?
        .to_owned();
    let dir = base
        .join(relative)
        .canonicalize()
        .context("resolve workspace")?;
    anyhow::ensure!(
        dir.is_dir() && dir != base && dir.starts_with(&base),
        "workspace must be a directory beneath the fixture directory"
    );
    Ok(dir)
}

/// Preflight one fixture at a time so large diffs can be released before review.
fn issue_judge(paths: &[PathBuf], args: &BenchArgs) -> Result<Option<OpenAiProvider>> {
    paths
        .iter()
        .any(|path| {
            load_fixture(path).is_ok_and(|(fixture, _)| !fixture.expected_issues.is_empty())
        })
        .then(|| judge::provider(args))
        .transpose()
}

/// Load the fixture and optional snapshot before starting the latency timer.
fn load_fixture(path: &Path) -> Result<(Fixture, Option<PathBuf>)> {
    let raw = fs::read_to_string(path).context("read fixture")?;
    let fixture: Fixture = serde_json::from_str(&raw).context("parse fixture")?;
    let workspace = fixture
        .workspace
        .as_deref()
        .map(|dir| workspace_dir(path, dir))
        .transpose()?;
    Ok((fixture, workspace))
}

/// Estimate the full fixture cost, including judge calls. Missing prices propagate.
fn estimate_cost(usage: Vec<ReviewUsageEntry>) -> Option<f64> {
    let prices = default_openai_price_table();
    usage
        .into_iter()
        .map(|(_, base, model, input, output)| {
            // The provider defaults each missing count to zero.
            if input == 0 || output == 0 {
                return None;
            }
            prices.estimate_usage_usd(&base, &model, input, output, 0)
        })
        .sum()
}

/// Keep normal fixture failures in the report. Recording mismatches abort comparisons.
async fn run_one(
    path: &Path,
    judge: Option<(&OpenAiProvider, &mut judge::Evaluation)>,
    llm: &LlmRouter,
    requested: Option<BenchVerifier>,
    findings: &mut Findings<'_>,
) -> Result<FixtureResult> {
    let (fixture, workspace) = match load_fixture(path) {
        Ok(parsed) => parsed,
        Err(err) => {
            return Ok(FixtureResult {
                name: path.display().to_string(),
                error: Some(format!("{err:#}")),
                ..FixtureResult::default()
            })
        }
    };
    anyhow::ensure!(
        judge.is_some() || fixture.expected_issues.is_empty(),
        "issue labels appeared after judge preflight for {}",
        path.display()
    );
    let verifier_input = findings.input(&fixture)?;
    let mode = match (requested, workspace.as_deref()) {
        (Some(BenchVerifier::Agentic), Some(_)) => VerifyMode::Agentic,
        _ => VerifyMode::Simple,
    };
    let nonce = fence_nonce(&fixture.name, process_nonce_salt());
    let (safe_diff, _) = withhold_credential_hunks(&fixture.diff);
    let started = Instant::now();
    let review = benchmark_review(
        ReviewCoreArgs {
            review: ReviewSettings::default(),
            llm,
            min_severity: ReviewSeverity::Note,
            verify_mode: mode,
            ignored_paths: &ar_review::GlobSet::empty(),
            agentic_generation_turns: 0,
            workspace_path: workspace.as_deref(),
            repo_full_name: &fixture.repo_full_name,
            pr_number: fixture.pr_number,
            pr_title: &fixture.pr_title,
            pr_body: &fixture.pr_body,
            diff: &safe_diff,
            changed_files: &fixture.changed_files,
            previous_review_sha: None,
            guidelines: GuidelineBlocks::new(&fixture.guidelines, &nonce).0,
            repo_context: &fixture.repo_context,
            linked_issues: LinkedIssues::default(),
            prior_discussion: "",
            fence_nonce: &nonce,
        },
        verifier_input,
    )
    .await;
    let mut result = FixtureResult {
        name: fixture.name.clone(),
        latency_ms: started.elapsed().as_millis(),
        verify_mode_used: requested.map(|_| match mode {
            VerifyMode::Agentic => BenchVerifier::Agentic,
            VerifyMode::Simple => BenchVerifier::Simple,
        }),
        ..FixtureResult::default()
    };
    let semantic = judge.filter(|_| !fixture.expected_issues.is_empty());
    match review {
        Err(err) => {
            if let Some((provider, evaluation)) = semantic {
                evaluation
                    .add(provider, &fixture, None, &[], &mut Vec::new())
                    .await?;
            }
            result.error = Some(format!("review LLM call failed: {err}"));
        }
        Ok(mut draft) => {
            if matches!(findings, Findings::Replay(_)) && !draft.verification_complete {
                anyhow::bail!("incomplete verifier verdicts for {}", result.name);
            }
            if let Some((provider, evaluation)) = semantic {
                evaluation
                    .add(
                        provider,
                        &fixture,
                        workspace.as_deref(),
                        &draft.output.findings,
                        &mut draft.usage,
                    )
                    .await?;
            }
            result.findings_initial = draft.pre_verify_count;
            result.findings_after_verify = draft.post_verify_count;
            result.estimated_cost_usd = estimate_cost(draft.usage);
            if !fixture.expected.is_empty() || !fixture.also_valid.is_empty() {
                result.label_match = Some(score_against_labels(
                    &draft.output,
                    &fixture.expected,
                    &fixture.also_valid,
                ));
            }
        }
    }
    Ok(result)
}

/// Match the model's findings against the labelled `expected` set
/// by (path, line) coordinates. A model finding is "matched" if it
/// shares a (path, line) with some expected entry that hasn't been
/// claimed yet. Other findings are spurious unless listed in `also_valid`. Expected entries that
/// nothing claimed are "missed".
fn score_against_labels(
    output: &ReviewOutput,
    expected: &[ExpectedFinding],
    also_valid: &[ExpectedFinding],
) -> LabelMatch {
    let mut claimed: Vec<bool> = vec![false; expected.len()];
    let mut matched: usize = 0;
    let mut spurious: usize = 0;

    for finding in &output.findings {
        let hit = expected
            .iter()
            .zip(claimed.iter_mut())
            .find(|&(label, &mut taken)| {
                !taken && label.path == finding.path && label.line == finding.line_start
            });
        if let Some((_, taken)) = hit {
            *taken = true;
            matched = matched.saturating_add(1);
            continue;
        }
        if !also_valid
            .iter()
            .any(|label| label.path == finding.path && label.line == finding.line_start)
        {
            spurious = spurious.saturating_add(1);
        }
    }

    let missed = claimed.iter().filter(|taken| !**taken).count();
    LabelMatch {
        expected: expected.len(),
        matched,
        missed,
        spurious,
    }
}

/// Summarise per-fixture results into the run aggregate.
fn aggregate(results: &[FixtureResult]) -> Aggregate {
    let successes = results
        .iter()
        .filter(|result| result.error.is_none())
        .count();
    let failures = results.len().saturating_sub(successes);
    let total_initial: usize = results.iter().map(|result| result.findings_initial).sum();
    let total_verified: usize = results
        .iter()
        .map(|result| result.findings_after_verify)
        .sum();

    let mut latencies: Vec<u128> = results
        .iter()
        .filter(|result| result.error.is_none())
        .map(|result| result.latency_ms)
        .collect();
    latencies.sort_unstable();
    let mean = u128::try_from(latencies.len())
        .ok()
        .and_then(|count| latencies.iter().sum::<u128>().checked_div(count))
        .unwrap_or(0);
    let median = percentile(&latencies, 50.0);
    let p99 = percentile(&latencies, 99.0);

    let label_score = compute_label_score(results);

    Aggregate {
        fixtures: results.len(),
        successes,
        failures,
        total_findings_initial: total_initial,
        total_findings_after_verify: total_verified,
        mean_latency_ms: mean,
        median_latency_ms: median,
        p99_latency_ms: p99,
        estimated_cost_usd: results.iter().map(|result| result.estimated_cost_usd).sum(),
        label_score,
        issue_score: None,
    }
}

/// Precision and recall over every labelled fixture; `None` when no
/// fixture is labelled.
fn compute_label_score(results: &[FixtureResult]) -> Option<LabelScore> {
    let labelled: Vec<&LabelMatch> = results
        .iter()
        .filter_map(|result| result.label_match.as_ref())
        .collect();
    if labelled.is_empty() {
        return None;
    }
    let expected_total: usize = labelled.iter().map(|label| label.expected).sum();
    let matched_total: usize = labelled.iter().map(|label| label.matched).sum();
    let missed_total: usize = labelled.iter().map(|label| label.missed).sum();
    let spurious_total: usize = labelled.iter().map(|label| label.spurious).sum();
    // Precision = TP / (TP + FP). FP = spurious.
    let precision = ratio(matched_total, matched_total.saturating_add(spurious_total));
    // Recall = TP / (TP + FN). FN = missed.
    let recall = ratio(matched_total, matched_total.saturating_add(missed_total));
    Some(LabelScore {
        labelled_fixtures: labelled.len(),
        expected_total,
        matched_total,
        missed_total,
        spurious_total,
        precision,
        recall,
    })
}

/// Nearest-rank percentile. `pct` is in `[0, 100]`. Returns 0 on
/// empty input.
#[expect(
    clippy::float_arithmetic,
    reason = "nearest-rank percentile is defined as ceil(pct / 100 * n), which is float math"
)]
#[expect(
    clippy::cast_precision_loss,
    reason = "n is a fixture count, far below the 2^52 limit where f64 stops representing integers exactly"
)]
#[expect(
    clippy::cast_possible_truncation,
    reason = "the rank is ceil of a value clamped to [0, n], so it fits usize, and is clamped to the last index anyway"
)]
#[expect(
    clippy::cast_sign_loss,
    reason = "pct is clamped to [0, 100] and n is non-negative, so the rank is never negative"
)]
#[expect(
    clippy::as_conversions,
    reason = "there is no lossless conversion between usize and f64; the bounds above make both casts exact"
)]
fn percentile(sorted: &[u128], pct: f64) -> u128 {
    let Some(last_index) = sorted.len().checked_sub(1) else {
        return 0;
    };
    let clamped_pct = pct.clamp(0.0, 100.0);
    let count = sorted.len() as f64;
    let rank = (clamped_pct / 100.0 * count).ceil() as usize;
    let idx = rank.saturating_sub(1).min(last_index);
    sorted.get(idx).copied().unwrap_or(0)
}

/// Print one fixture's report row.
#[expect(
    clippy::print_stdout,
    reason = "`bench run` reports one row per fixture on stdout"
)]
fn print_row(result: &FixtureResult) {
    if let Some(err) = result.error.as_ref() {
        println!("{:>40}  ERROR  {err}", result.name);
        return;
    }
    let base = format!(
        "{:>40}  {:>3} findings  → {:>3} after verify  {:>6} ms",
        result.name, result.findings_initial, result.findings_after_verify, result.latency_ms,
    );
    if let Some(label) = result.label_match.as_ref() {
        println!(
            "{base}   labels: {}/{} matched, {} missed, {} spurious",
            label.matched, label.expected, label.missed, label.spurious
        );
    } else {
        println!("{base}");
    }
}

/// Print the human-readable run aggregate.
#[expect(
    clippy::print_stdout,
    reason = "`bench run` reports the aggregate table on stdout"
)]
fn print_aggregate(agg: &Aggregate, verifier_enabled: bool) {
    println!();
    println!("\u{2500}\u{2500}\u{2500} Aggregate \u{2500}\u{2500}\u{2500}");
    println!("  fixtures:                    {}", agg.fixtures);
    println!("  successes:                   {}", agg.successes);
    println!("  failures:                    {}", agg.failures);
    println!(
        "  total findings (initial):    {}",
        agg.total_findings_initial
    );
    if verifier_enabled {
        println!(
            "  total findings (verified):   {}",
            agg.total_findings_after_verify
        );
        let dropped = agg
            .total_findings_initial
            .saturating_sub(agg.total_findings_after_verify);
        println!("  dropped by verifier:         {dropped}");
    }
    println!("  mean latency:                {} ms", agg.mean_latency_ms);
    println!(
        "  median latency:              {} ms",
        agg.median_latency_ms
    );
    println!("  p99 latency:                 {} ms", agg.p99_latency_ms);
    if let Some(score) = agg.label_score.as_ref() {
        println!();
        println!(
            "─── Label scoring ({} labelled fixture(s)) ───",
            score.labelled_fixtures
        );
        println!("  expected total:              {}", score.expected_total);
        println!("  matched:                     {}", score.matched_total);
        println!("  missed:                      {}", score.missed_total);
        println!("  spurious:                    {}", score.spurious_total);
        println!("  precision:                   {:.3}", score.precision);
        println!("  recall:                      {:.3}", score.recall);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use alloc::sync::Arc;
    use ar_llm::{CompleteRequest, CompleteResponse, Error as LlmError, LlmProvider};
    use ar_prompts::FindingSide;
    use async_trait::async_trait;
    use std::env;
    use std::io::Write as _;

    /// The verifier can confirm the finding only after reading the helper.
    struct CannedProvider {
        model: &'static str,
    }

    #[async_trait]
    impl LlmProvider for CannedProvider {
        async fn complete(&self, req: CompleteRequest) -> Result<CompleteResponse, LlmError> {
            let content = if self.model == "gpt-4o" {
                r#"{"summary":"review","findings":[{"path":"caller.rs","line_start":4,"severity":"warning","message":"Missing profile can be None"}]}"#
            } else if req
                .messages
                .iter()
                .any(|message| message.content.contains("return None"))
            {
                r#"{"tool":"verdict","keep":true,"reason":"The helper can return None"}"#
            } else if req.messages.len() == 1 {
                r#"{"tool":"read_file","path":"profiles.rs","start_line":1,"end_line":6}"#
            } else {
                r#"{"tool":"verdict","keep":false,"reason":"No evidence"}"#
            };
            Ok(CompleteResponse {
                content: content.to_owned(),
                input_tokens: 100,
                output_tokens: 10,
            })
        }

        fn completion_model_name(&self) -> String {
            self.model.to_owned()
        }
    }

    #[tokio::test]
    #[expect(
        clippy::panic_in_result_fn,
        reason = "Test setup propagates errors before asserting the score."
    )]
    async fn bench_loader_excludes_also_valid_from_precision() -> Result<()> {
        let root = tempfile::tempdir()?;
        let path = root.path().join("labels.json");
        fs::write(
            &path,
            r#"{"name":"labels","pr_title":"test","diff":"+after","changed_files":["caller.rs"],"expected":[{"path":"caller.rs","line":5}],"also_valid":[{"path":"caller.rs","line":4}]}"#,
        )?;
        let llm = LlmRouter::new().with(
            ModelTier::Reasoning,
            Arc::new(CannedProvider { model: "gpt-4o" }),
        );
        let labels = run_one(&path, None, &llm, None, &mut Findings::Generate)
            .await?
            .label_match
            .context("labels")?;
        assert_eq!((labels.matched, labels.missed, labels.spurious), (0, 1, 0));
        Ok(())
    }

    #[test]
    #[expect(
        clippy::panic_in_result_fn,
        reason = "Fixture reads propagate errors before asserting the schema."
    )]
    fn bench_ships_labelled_workspaces() -> Result<()> {
        let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../bench/fixtures");
        for case in [
            "caller-contract",
            "module-invariant",
            "trait-implementation",
            "config-consumer",
            "lock-order",
        ] {
            let (fixture, workspace) = load_fixture(&root.join(case).join("fixture.json"))?;
            assert!(workspace.is_some());
            assert_eq!(fixture.expected.len(), 1);
            for label in fixture.expected {
                assert!(fixture.changed_files.contains(&label.path));
            }
        }
        Ok(())
    }

    #[tokio::test]
    #[expect(
        clippy::expect_used,
        reason = "Generation without a recording cannot encounter a recording mismatch."
    )]
    async fn bench_cross_file_null_return() {
        const BASELINE: f64 = 0.000_671;
        const CHEAP_CALL: f64 = 0.000_021;
        const TOLERANCE: f64 = 1e-10;
        let path = Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../../bench/fixtures/cross-file-null-return/fixture.json");
        let llm = LlmRouter::new()
            .with(
                ModelTier::Reasoning,
                Arc::new(CannedProvider { model: "gpt-4o" }),
            )
            .with(
                ModelTier::Cheap,
                Arc::new(CannedProvider {
                    model: "gpt-4o-mini",
                }),
            );
        let result = run_one(
            &path,
            None,
            &llm,
            Some(BenchVerifier::Agentic),
            &mut Findings::Generate,
        )
        .await
        .expect("generate");
        assert!(result.error.is_none(), "{:?}", result.error);
        assert_eq!(
            result.label_match.as_ref().map(|labels| labels.matched),
            Some(1)
        );
        let current = aggregate(&[result]);
        let mut previous = agg(1, 1, 1, 1, 1, None);
        previous.estimated_cost_usd = Some(BASELINE);
        let delta = compare(&previous, &current).estimated_cost_usd_delta;
        // The extra cheap call after read_file costs $0.000021.
        assert!(
            delta.is_some_and(|cost| (cost - CHEAP_CALL).abs() < TOLERANCE),
            "{delta:?}"
        );
    }

    fn agg(
        fixtures: usize,
        successes: usize,
        mean_ms: u128,
        p99_ms: u128,
        findings: usize,
        label: Option<LabelScore>,
    ) -> Aggregate {
        Aggregate {
            fixtures,
            successes,
            failures: fixtures.saturating_sub(successes),
            total_findings_initial: findings,
            total_findings_after_verify: findings,
            mean_latency_ms: mean_ms,
            median_latency_ms: mean_ms,
            p99_latency_ms: p99_ms,
            label_score: label,
            issue_score: None,
            estimated_cost_usd: None,
        }
    }

    #[expect(
        clippy::cast_possible_truncation,
        reason = "test helper: derives a small whole fixture count from a precision in [0, 1]; truncation is the intended rounding"
    )]
    #[expect(
        clippy::cast_sign_loss,
        reason = "test helper: every precision the tests pass is in [0, 1], so the product is never negative"
    )]
    #[expect(
        clippy::as_conversions,
        reason = "test helper: f64 has no lossless conversion to usize; the cast rounds a small non-negative fixture count"
    )]
    #[expect(
        clippy::float_arithmetic,
        reason = "test helper: scales a precision ratio to a matched count over five fixtures"
    )]
    fn label(precision: f64, recall: f64) -> LabelScore {
        LabelScore {
            labelled_fixtures: 5,
            expected_total: 5,
            matched_total: (precision * 5.0) as usize,
            missed_total: 0,
            spurious_total: 0,
            precision,
            recall,
        }
    }

    #[test]
    fn compare_allows_exact_quality_and_latency_limits() {
        let baseline = agg(1, 1, 0, 0, 1, Some(label(0.05, 0.05)));
        let current = agg(1, 1, 50, 50, 2, Some(label(0.0, 0.0)));
        let comparison = compare(&baseline, &current);
        assert!(!comparison.is_regression(50));
        assert!(comparison.is_regression(49));
        assert_eq!(fmt_int_delta(comparison.total_findings_delta), "+1");
        assert_eq!(fmt_int_delta(0), "+0");
        assert_eq!(compare(&aggregate(&[]), &current).success_rate_delta, None);
    }

    #[expect(
        clippy::default_numeric_fallback,
        reason = "test code: untyped literals in assertions and JSON fixtures; a suffix would trip separated_literal_suffix or unseparated_literal_suffix instead"
    )]
    #[test]
    fn compare_no_change_returns_zero_deltas() {
        let baseline = agg(5, 5, 1000, 5000, 10, Some(label(0.8, 0.7)));
        let current = agg(5, 5, 1000, 5000, 10, Some(label(0.8, 0.7)));
        let comparison = compare(&baseline, &current);
        assert_eq!(comparison.success_rate_delta, Some(0.0));
        assert_eq!(comparison.precision_delta, Some(0.0));
        assert_eq!(comparison.recall_delta, Some(0.0));
        assert_eq!(comparison.mean_latency_ms_delta, 0);
        assert_eq!(comparison.p99_latency_ms_delta, 0);
        assert_eq!(comparison.total_findings_delta, 0);
        assert!(!comparison.is_regression(5000));
    }

    #[expect(
        clippy::default_numeric_fallback,
        reason = "test code: untyped literals in assertions and JSON fixtures; a suffix would trip separated_literal_suffix or unseparated_literal_suffix instead"
    )]
    #[expect(
        clippy::unwrap_used,
        reason = "test code: a failed setup step must fail this test at the line that broke"
    )]
    #[test]
    fn compare_precision_improvement_is_positive_delta() {
        let baseline = agg(5, 5, 1000, 5000, 10, Some(label(0.8, 0.7)));
        let current = agg(5, 5, 1000, 5000, 10, Some(label(0.9, 0.7)));
        let comparison = compare(&baseline, &current);
        assert!((comparison.precision_delta.unwrap() - 0.1).abs() < 1e-9);
        assert!(!comparison.is_regression(5000));
    }

    #[test]
    fn compare_precision_drop_above_5pp_is_a_regression() {
        let baseline = agg(5, 5, 1000, 5000, 10, Some(label(0.9, 0.7)));
        // precision drops by 10pp.
        let current = agg(5, 5, 1000, 5000, 10, Some(label(0.8, 0.7)));
        let comparison = compare(&baseline, &current);
        assert!(comparison.is_regression(5000));
    }

    #[test]
    fn compare_precision_drop_below_5pp_is_not_a_regression() {
        let baseline = agg(5, 5, 1000, 5000, 10, Some(label(0.8, 0.7)));
        // precision drops 4pp — under the 5pp threshold.
        let current = agg(5, 5, 1000, 5000, 10, Some(label(0.76, 0.7)));
        let comparison = compare(&baseline, &current);
        assert!(
            !comparison.is_regression(5000),
            "4pp drop should not be a regression"
        );
    }

    #[test]
    fn compare_recall_drop_above_5pp_is_a_regression() {
        let baseline = agg(5, 5, 1000, 5000, 10, Some(label(0.8, 0.9)));
        let current = agg(5, 5, 1000, 5000, 10, Some(label(0.8, 0.8)));
        let comparison = compare(&baseline, &current);
        assert!(comparison.is_regression(5000));
    }

    #[test]
    fn compare_success_rate_drop_above_5pp_is_a_regression() {
        // Catches the failure mode where a model change broke
        // JSON-schema output frequently — the surviving runs may
        // still have decent precision/recall, but the bot is
        // posting fewer reviews overall. Previously the comparison
        // computed `success_rate_delta` but `is_regression()`
        // didn't consult it, so this kind of regression slipped
        // through `--fail-on-regression`.
        let baseline = agg(10, 10, 1000, 5000, 10, None);
        // 5 successes / 10 fixtures = 0.5 success rate (down from
        // 1.0 = 50pp drop, well above the 5pp threshold).
        let current = agg(10, 5, 1000, 5000, 10, None);
        let comparison = compare(&baseline, &current);
        assert!(
            comparison.is_regression(5000),
            "50pp success-rate drop must trigger regression"
        );
    }

    #[test]
    fn compare_success_rate_drop_below_5pp_is_not_a_regression() {
        // 100 fixtures, 99 vs 96 successes → 3pp drop, under threshold.
        let baseline = agg(100, 99, 1000, 5000, 10, None);
        let current = agg(100, 96, 1000, 5000, 10, None);
        let comparison = compare(&baseline, &current);
        assert!(
            !comparison.is_regression(5000),
            "3pp drop should not be a regression"
        );
    }

    #[test]
    fn compare_p99_jump_above_5s_is_a_regression() {
        let baseline = agg(5, 5, 1000, 2000, 10, None);
        let current = agg(5, 5, 1000, 8000, 10, None); // +6s
        let comparison = compare(&baseline, &current);
        assert!(comparison.is_regression(5000));
    }

    #[test]
    fn compare_handles_unlabelled_baseline() {
        let baseline = agg(5, 5, 1000, 5000, 10, None);
        let current = agg(5, 5, 1000, 5000, 10, Some(label(0.8, 0.7)));
        let comparison = compare(&baseline, &current);
        assert!(comparison.precision_delta.is_none());
        assert!(comparison.recall_delta.is_none());
        // Latency comparable; not a regression.
        assert!(!comparison.is_regression(5000));
    }

    #[test]
    fn fmt_pct_delta_renders_signed_percentage_points() {
        assert_eq!(fmt_pct_delta(0.05), "+5.00pp");
        assert_eq!(fmt_pct_delta(-0.075), "-7.50pp");
    }

    #[test]
    fn fmt_ms_delta_renders_signed_ms() {
        assert_eq!(fmt_ms_delta(123), "+123ms");
        assert_eq!(fmt_ms_delta(-50), "-50ms");
    }

    #[expect(
        clippy::case_sensitive_file_extension_comparisons,
        reason = "test code: shipped fixture and scratch file names are lowercase, and the check matches them exactly as written"
    )]
    #[expect(
        clippy::panic,
        reason = "test code: panicking is how this test reports an unexpected variant or outcome"
    )]
    #[expect(
        clippy::unwrap_used,
        reason = "test code: a failed setup step must fail this test at the line that broke"
    )]
    /// Contract test: every shipped `bench/fixtures/labelled-*.json`
    /// parses cleanly into a `Fixture` AND has a non-empty `expected`
    /// array (otherwise it's not a labelled fixture and the
    /// filename is misleading). Catches schema drift when someone
    /// renames a field on `Fixture` without updating the fixtures.
    #[test]
    fn shipped_labelled_fixtures_parse_with_expected_findings() {
        let dir = Path::new(env!("CARGO_MANIFEST_DIR"))
            .parent()
            .unwrap()
            .parent()
            .unwrap()
            .join("bench/fixtures");
        let entries: Vec<_> = fs::read_dir(&dir)
            .unwrap_or_else(|err| panic!("read {}: {err}", dir.display()))
            .filter_map(Result::ok)
            .filter(|entry| {
                entry
                    .file_name()
                    .to_str()
                    .is_some_and(|name| name.starts_with("labelled-") && name.ends_with(".json"))
            })
            .collect();
        assert!(
            entries.len() >= 5,
            "expected ≥5 labelled fixtures, found {}",
            entries.len()
        );
        for entry in entries {
            let path = entry.path();
            let body = fs::read_to_string(&path)
                .unwrap_or_else(|err| panic!("read {}: {err}", path.display()));
            let fix: Fixture = serde_json::from_str(&body)
                .unwrap_or_else(|err| panic!("parse {}: {err}", path.display()));
            assert!(
                !fix.expected.is_empty(),
                "{}: labelled fixture has empty `expected` array",
                path.display()
            );
            assert!(!fix.diff.is_empty(), "{}: empty diff", path.display());
            // Every expected entry must reference a path that's in
            // the changed_files list (otherwise the model can never
            // possibly hit it through normal review).
            for exp in &fix.expected {
                assert!(
                    fix.changed_files.iter().any(|changed| changed == &exp.path),
                    "{}: expected path {} not in changed_files",
                    path.display(),
                    exp.path
                );
            }
        }
    }

    #[test]
    fn percentile_handles_empty_input() {
        assert_eq!(percentile(&[], 50.0), 0);
        assert_eq!(percentile(&[], 99.0), 0);
    }

    #[test]
    fn percentile_returns_max_at_one_hundred() {
        assert_eq!(percentile(&[1, 2, 3, 4, 5], 100.0), 5);
    }

    #[test]
    fn percentile_returns_min_at_zero() {
        // pct=0 ⇒ rank=0 ⇒ idx=0 (clamped via saturating_sub)
        assert_eq!(percentile(&[7, 9, 11], 0.0), 7);
    }

    #[test]
    fn percentile_p50_is_median() {
        assert_eq!(percentile(&[1, 2, 3, 4, 5], 50.0), 3);
    }

    #[test]
    fn aggregate_counts_successes_and_failures() {
        let results = vec![
            FixtureResult {
                estimated_cost_usd: None,
                verify_mode_used: None,
                name: "a".into(),
                findings_initial: 3,
                findings_after_verify: 2,
                latency_ms: 100,
                error: None,
                label_match: None,
            },
            FixtureResult {
                estimated_cost_usd: None,
                verify_mode_used: None,
                name: "b".into(),
                findings_initial: 1,
                findings_after_verify: 1,
                latency_ms: 200,
                error: None,
                label_match: None,
            },
            FixtureResult {
                estimated_cost_usd: None,
                verify_mode_used: None,
                name: "c".into(),
                findings_initial: 0,
                findings_after_verify: 0,
                latency_ms: 0,
                error: Some("boom".into()),
                label_match: None,
            },
        ];
        let agg = aggregate(&results);
        assert_eq!(agg.fixtures, 3);
        assert_eq!(agg.successes, 2);
        assert_eq!(agg.failures, 1);
        assert_eq!(agg.total_findings_initial, 4);
        assert_eq!(agg.total_findings_after_verify, 3);
        assert_eq!(agg.mean_latency_ms, 150);
        assert_eq!(agg.median_latency_ms, 100);
        assert!(
            agg.label_score.is_none(),
            "no labelled fixtures = no label score"
        );
    }

    #[test]
    fn label_match_partitions_findings_correctly() {
        use ar_prompts::{ReviewFinding, ReviewSeverity};
        let output = ReviewOutput {
            summary: String::new(),
            walkthrough: String::new(),
            mermaid: String::new(),
            review_effort: None,
            review_effort_reason: None,
            findings: vec![
                ReviewFinding {
                    agent: None,
                    original_message: None,
                    evidence: Vec::new(),
                    suggestion: None,
                    path: "src/auth.rs".into(),
                    line_start: 42,
                    side: FindingSide::New,
                    line_end: None,
                    severity: ReviewSeverity::Warning,
                    message: "x".into(),
                    title: String::new(),
                    category: ar_prompts::FindingCategory::Correctness,
                },
                ReviewFinding {
                    agent: None,
                    original_message: None,
                    evidence: Vec::new(),
                    suggestion: None,
                    path: "src/util.rs".into(),
                    line_start: 7,
                    side: FindingSide::New,
                    line_end: None,
                    severity: ReviewSeverity::Note,
                    message: "y".into(),
                    title: String::new(),
                    category: ar_prompts::FindingCategory::Correctness,
                },
            ],
        };
        let expected = vec![
            ExpectedFinding {
                path: "src/auth.rs".into(),
                line: 42,
                note: "should be flagged".into(),
            },
            ExpectedFinding {
                path: "src/missed.rs".into(),
                line: 1,
                note: "model didn't see this".into(),
            },
        ];
        let label_match = score_against_labels(&output, &expected, &[]);
        // First model finding matches first expected. Second model
        // finding is spurious. Second expected is missed.
        assert_eq!(label_match.expected, 2);
        assert_eq!(label_match.matched, 1);
        assert_eq!(label_match.missed, 1);
        assert_eq!(label_match.spurious, 1);
    }

    #[test]
    fn label_match_each_expected_consumed_at_most_once() {
        use ar_prompts::{ReviewFinding, ReviewSeverity};
        // Two model findings at the same (path, line); only one
        // expected to share that coordinate. The second model
        // finding can't claim the already-consumed expected.
        let output = ReviewOutput {
            summary: String::new(),
            walkthrough: String::new(),
            mermaid: String::new(),
            review_effort: None,
            review_effort_reason: None,
            findings: vec![
                ReviewFinding {
                    agent: None,
                    original_message: None,
                    evidence: Vec::new(),
                    suggestion: None,
                    path: "x.rs".into(),
                    line_start: 1,
                    side: FindingSide::New,
                    line_end: None,
                    severity: ReviewSeverity::Warning,
                    message: "a".into(),
                    title: String::new(),
                    category: ar_prompts::FindingCategory::Correctness,
                },
                ReviewFinding {
                    agent: None,
                    original_message: None,
                    evidence: Vec::new(),
                    suggestion: None,
                    path: "x.rs".into(),
                    line_start: 1,
                    side: FindingSide::New,
                    line_end: None,
                    severity: ReviewSeverity::Warning,
                    message: "b".into(),
                    title: String::new(),
                    category: ar_prompts::FindingCategory::Correctness,
                },
            ],
        };
        let expected = vec![ExpectedFinding {
            path: "x.rs".into(),
            line: 1,
            note: String::new(),
        }];
        let label_match = score_against_labels(&output, &expected, &[]);
        assert_eq!(label_match.matched, 1);
        assert_eq!(label_match.spurious, 1);
        assert_eq!(label_match.missed, 0);
    }

    #[expect(
        clippy::default_numeric_fallback,
        reason = "test code: untyped literals in assertions and JSON fixtures; a suffix would trip separated_literal_suffix or unseparated_literal_suffix instead"
    )]
    #[expect(
        clippy::expect_used,
        reason = "test code: a failed setup, parse or call step must fail this test at once with the expect message"
    )]
    #[test]
    fn label_score_aggregates_precision_and_recall() {
        let results = vec![
            FixtureResult {
                estimated_cost_usd: None,
                verify_mode_used: None,
                name: "a".into(),
                findings_initial: 3,
                findings_after_verify: 3,
                latency_ms: 10,
                error: None,
                label_match: Some(LabelMatch {
                    expected: 3,
                    matched: 2,
                    missed: 1,
                    spurious: 1,
                }),
            },
            FixtureResult {
                estimated_cost_usd: None,
                verify_mode_used: None,
                name: "b".into(),
                findings_initial: 2,
                findings_after_verify: 2,
                latency_ms: 20,
                error: None,
                label_match: Some(LabelMatch {
                    expected: 2,
                    matched: 2,
                    missed: 0,
                    spurious: 0,
                }),
            },
        ];
        let agg = aggregate(&results);
        let score = agg.label_score.expect("score present");
        assert_eq!(score.labelled_fixtures, 2);
        assert_eq!(score.matched_total, 4);
        assert_eq!(score.missed_total, 1);
        assert_eq!(score.spurious_total, 1);
        // precision = 4 / (4 + 1) = 0.8
        assert!((score.precision - 0.8).abs() < 1e-9);
        // recall    = 4 / (4 + 1) = 0.8
        assert!((score.recall - 0.8).abs() < 1e-9);
    }

    #[expect(
        clippy::unwrap_used,
        reason = "test code: a failed setup step must fail this test at the line that broke"
    )]
    #[test]
    fn expand_fixture_paths_handles_files_and_directories() {
        let dir = tempfile::tempdir().unwrap();
        let f1 = dir.path().join("a.json");
        let f2 = dir.path().join("b.json");
        let other = dir.path().join("c.txt");
        for file_path in [&f1, &f2, &other] {
            let mut fh = fs::File::create(file_path).unwrap();
            fh.write_all(b"{}").unwrap();
        }
        let extra = dir.path().join("explicit.json");
        fs::File::create(&extra).unwrap().write_all(b"{}").unwrap();

        let resolved = expand_fixture_paths(&[dir.path().into(), extra.clone()]).unwrap();

        // dedup: explicit.json was added twice (via dir + explicit) but
        // shouldn't appear twice in the result. The .txt file is dropped.
        let names: Vec<&str> = resolved
            .iter()
            .map(|resolved_path| resolved_path.file_name().unwrap().to_str().unwrap())
            .collect();
        assert!(names.contains(&"a.json"));
        assert!(names.contains(&"b.json"));
        assert!(names.contains(&"explicit.json"));
        assert!(!names.contains(&"c.txt"));
        assert_eq!(
            names
                .iter()
                .filter(|name| **name == "explicit.json")
                .count(),
            1,
            "explicit.json appeared twice"
        );
    }

    #[expect(
        clippy::case_sensitive_file_extension_comparisons,
        reason = "test code: shipped fixture and scratch file names are lowercase, and the check matches them exactly as written"
    )]
    #[expect(
        clippy::unwrap_used,
        reason = "test code: a failed setup step must fail this test at the line that broke"
    )]
    #[test]
    fn expand_fixture_paths_recurses_into_subdirectories() {
        // Operators commonly group fixtures by category
        // (`fixtures/sqli/case1.json`, `fixtures/xss/case1.json`).
        // A non-recursive walk would silently return zero
        // matches when handed `fixtures/`.
        let dir = tempfile::tempdir().unwrap();
        let sqli = dir.path().join("sqli");
        let xss = dir.path().join("xss");
        let nested = sqli.join("more");
        fs::create_dir_all(&nested).unwrap();
        fs::create_dir_all(&xss).unwrap();
        for fixture in [
            sqli.join("case1.json"),
            xss.join("case1.json"),
            nested.join("case2.json"),
        ] {
            fs::File::create(&fixture)
                .unwrap()
                .write_all(b"{}")
                .unwrap();
        }
        // Drop a non-JSON file in there too — should be ignored.
        fs::File::create(sqli.join("README.md"))
            .unwrap()
            .write_all(b"docs")
            .unwrap();

        let resolved = expand_fixture_paths(&[dir.path().into()]).unwrap();
        let names: Vec<String> = resolved
            .iter()
            .map(|resolved_path| {
                resolved_path
                    .strip_prefix(dir.path())
                    .unwrap()
                    .display()
                    .to_string()
                    .replace('\\', "/")
            })
            .collect();
        assert!(names.iter().any(|name| name == "sqli/case1.json"));
        assert!(names.iter().any(|name| name == "xss/case1.json"));
        assert!(names.iter().any(|name| name == "sqli/more/case2.json"));
        assert!(!names.iter().any(|name| name.ends_with(".md")));
        assert_eq!(resolved.len(), 3);
    }

    #[expect(
        clippy::assertions_on_result_states,
        reason = "test code: the assertion only checks that the call fails and stays as written; the error value is not part of the contract under test"
    )]
    #[test]
    fn expand_fixture_paths_errors_on_nonexistent_path() {
        let result = expand_fixture_paths(&[PathBuf::from("/no/such/path/xyz")]);
        assert!(result.is_err());
    }

    #[expect(
        clippy::unwrap_used,
        reason = "test code: a failed setup step must fail this test at the line that broke"
    )]
    fn args_with(llm_base_url: &str, llm_model: &str) -> BenchArgs {
        // Build a minimal BenchArgs we can hand to `run` to test
        // its validation gates. The fixture path needs to exist so
        // expand_fixture_paths doesn't bail before our checks fire.
        let dir = tempfile::tempdir().unwrap();
        let fixture_path = dir.path().join("fixture.json");
        fs::File::create(&fixture_path)
            .unwrap()
            .write_all(b"{}")
            .unwrap();
        // Leak the tempdir so the file outlives the test scope.
        let _kept_dir = dir.keep();
        BenchArgs {
            adjudications: None,
            dump_unmatched: None,
            fixtures: vec![fixture_path],
            llm_base_url: llm_base_url.into(),
            llm_api_key: None,
            llm_model: llm_model.into(),
            llm_omit_temperature: false,
            llm_cheap_model: None,
            judge_model: None,
            judge_base_url: None,
            record_findings: None,
            replay_findings: None,
            verify_mode: BenchVerifier::Simple,
            latency_budget_ms: 5000,
            json: true,
            baseline: None,
            fail_on_regression: false,
            martian_gate: false,
        }
    }

    #[expect(
        clippy::expect_used,
        reason = "test code: a failed setup, parse or call step must fail this test at once with the expect message"
    )]
    #[tokio::test]
    async fn build_router_omits_temperature_on_reasoning_and_cheap_tiers() {
        use wiremock::matchers::{method, path};
        use wiremock::{Mock, MockServer, ResponseTemplate};

        let server = MockServer::start().await;
        Mock::given(method("POST"))
            .and(path("/v1/chat/completions"))
            .respond_with(ResponseTemplate::new(200).set_body_json(serde_json::json!({
                "choices": [{"message": {"content": "ok"}}]
            })))
            .mount(&server)
            .await;
        let mut args = args_with(&server.uri(), "gpt-5.1");
        args.llm_cheap_model = Some("gpt-5.1-mini".into());
        args.llm_omit_temperature = true;
        let router = build_router(&args).expect("router");
        for tier in [ModelTier::Reasoning, ModelTier::Cheap] {
            router
                .complete(
                    tier,
                    ar_llm::CompleteRequest {
                        messages: vec![ar_llm::Message::user("x")],
                        temperature: Some(0.0),
                        ..Default::default()
                    },
                )
                .await
                .expect("completion");
        }
        let requests = server.received_requests().await.expect("recording");
        assert_eq!(requests.len(), 2);
        for request in requests {
            let body: serde_json::Value = serde_json::from_slice(&request.body).expect("json");
            assert!(body.get("temperature").is_none(), "{body}");
        }
    }

    #[expect(
        clippy::expect_used,
        reason = "test code: a failed setup, parse or call step must fail this test at once with the expect message"
    )]
    #[tokio::test]
    async fn run_bails_on_empty_llm_base_url() {
        // clap's `env = "LLM_BASE_URL"` accepts `LLM_BASE_URL=`
        // and overrides any default with an empty string. Without
        // the explicit empty check in `run`, OpenAiProvider would
        // be built with empty base URL and 400 every fixture.
        let args = args_with("", "qwen2.5-coder:32b");
        let err = run(args).await.expect_err("must reject empty base URL");
        assert!(
            err.to_string().contains("--llm-base-url"),
            "expected llm-base-url message, got: {err}"
        );
    }

    #[expect(
        clippy::expect_used,
        reason = "test code: a failed setup, parse or call step must fail this test at once with the expect message"
    )]
    #[tokio::test]
    async fn run_bails_on_empty_llm_model() {
        let args = args_with("https://api.example", "");
        let err = run(args).await.expect_err("must reject empty model");
        assert!(
            err.to_string().contains("--llm-model"),
            "expected llm-model message, got: {err}"
        );
    }

    #[expect(
        clippy::expect_used,
        reason = "test code: a failed setup, parse or call step must fail this test at once with the expect message"
    )]
    #[expect(
        clippy::panic,
        reason = "test code: panicking is how this test reports an unexpected variant or outcome"
    )]
    #[expect(
        clippy::unwrap_used,
        reason = "test code: a failed setup step must fail this test at the line that broke"
    )]
    /// The shipped `bench/fixtures/*.json` files double as documentation
    /// of the fixture format. If the `Fixture` struct shape changes in a
    /// way that breaks them, the bench harness silently rejects every
    /// fixture in the wild as "parse fixture" errors. This test catches
    /// that at PR time instead of at-deploy time.
    #[test]
    fn shipped_fixtures_all_parse() {
        let workspace_root = env::var("CARGO_MANIFEST_DIR")
            .map(PathBuf::from)
            .ok()
            .and_then(|manifest_dir| {
                // CARGO_MANIFEST_DIR is .../crates/ar-cli; the bench
                // directory lives at the workspace root.
                manifest_dir.parent()?.parent().map(Path::to_path_buf)
            });
        let Some(root) = workspace_root else {
            // Should never happen in cargo's test runner, but skip
            // gracefully if the env var is missing rather than failing
            // mysteriously.
            return;
        };
        let fixtures_dir = root.join("bench/fixtures");
        if !fixtures_dir.is_dir() {
            return; // No fixtures shipped — nothing to verify.
        }

        let entries = fs::read_dir(&fixtures_dir).expect("read bench/fixtures/");
        let mut count: usize = 0;
        for entry in entries {
            let path = entry.unwrap().path();
            if path.extension().and_then(|ext| ext.to_str()) != Some("json") {
                continue;
            }
            let raw = fs::read_to_string(&path)
                .unwrap_or_else(|err| panic!("read {}: {err}", path.display()));
            let _: Fixture = serde_json::from_str(&raw)
                .unwrap_or_else(|err| panic!("parse {}: {err}", path.display()));
            count += 1;
        }
        assert!(count > 0, "no fixtures matched bench/fixtures/*.json");
    }
}
