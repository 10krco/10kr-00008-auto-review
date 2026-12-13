//! Semantic scoring for Martian fixtures, independent of location matching.

use crate::{
    bench::{ratio, Fixture},
    cli::BenchArgs,
};
use alloc::collections::{BTreeMap, BTreeSet};
use anyhow::{ensure, Context as _, Result};
use ar_llm::{CompleteRequest, LlmProvider, Message, ModelTier, OpenAiProvider, ResponseFormat};
use ar_prompts::{ReviewFinding, ReviewSeverity};
use ar_review::mapping::finding_fingerprints;
use ar_review::review_core::ReviewUsageEntry;
use serde::{Deserialize, Serialize};
use serde_json::json;
use std::{fs, path::Path};

/// Raw counts across PRs, before computing micro averages.
#[derive(Default)]
struct Counts {
    /// Golden issues found.
    matched: usize,
    /// Golden issues not found.
    missed: usize,
    /// Winning (fixture, post) pairs, deduplicated across included issues.
    winners: BTreeSet<(usize, usize)>,
}

/// Maintainer verdict for a post outside the golden set.
#[derive(Deserialize)]
#[serde(rename_all = "snake_case")]
enum Decision {
    /// Remains a false positive.
    Invalid,
    /// Excluded from the denominator.
    ValidUnlisted,
}

/// One post for manual inspection, independent of the current overlay.
#[derive(Serialize)]
struct Unmatched {
    /// Fixture name.
    fixture: String,
    /// Code identity.
    fp_anchor: String,
    /// Adjudication key.
    fp_text: String,
    /// Start line.
    line: u32,
    /// Review body.
    message: String,
    /// Repository path.
    path: String,
    /// Reported severity.
    severity: ReviewSeverity,
}

/// Golden categories are nested. Every profile ignores winners outside it.
#[derive(Default)]
pub struct Evaluation {
    /// Unmatched posts excluded by the overlay.
    adjudicated_valid: usize,
    /// All categories.
    all: Counts,
    /// Strict plus performance, tests and documentation.
    core: Counts,
    /// Decisions by text fingerprint.
    decisions: BTreeMap<String, Decision>,
    /// Posted findings including neutral ones.
    findings: usize,
    /// Number of issue-labelled PRs.
    prs: usize,
    /// Defects affecting behavior.
    strict: Counts,
    /// Keep the messages only on request.
    unmatched: Option<Vec<Unmatched>>,
}

/// Micro-averaged profile metrics.
#[derive(Debug, Serialize, Deserialize)]
pub struct Profile {
    /// Valid posts outside the golden set.
    #[serde(default)]
    adjudicated_valid: usize,
    /// Harmonic mean.
    f1: f64,
    /// Recall weighted four times as strongly as precision.
    f2: f64,
    /// Unmatched posts.
    false_positive: usize,
    /// Golden issues found.
    matched: usize,
    /// Golden issues missed.
    missed: usize,
    /// Addressed proxy.
    precision: f64,
    /// Precision counting every unmatched post as a false positive.
    #[serde(default)]
    precision_without_adjudications: f64,
    /// Fraction of golden issues found.
    recall: f64,
}

/// Semantic benchmark summary.
#[derive(Debug, Serialize, Deserialize)]
pub struct Score {
    /// All golden categories.
    all: Profile,
    /// Default comparison profile.
    core: Profile,
    /// Volume alongside the addressed proxy.
    findings_per_pr: f64,
    /// Model that produced the verdicts.
    judge_model: String,
    /// Behavior defects only.
    strict: Profile,
}

/// A malformed answer must not silently lower the score.
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Verdict {
    /// Used to select a winner per golden.
    confidence: f64,
    /// Same underlying issue.
    r#match: bool,
    /// Required by Martian, never echoed into the report.
    reasoning: String,
}

impl Counts {
    /// Record one golden issue.
    fn add(&mut self, winner: Option<(usize, usize)>) {
        if let Some(post) = winner {
            self.winners.insert(post);
            self.matched = self.matched.saturating_add(1);
        } else {
            self.missed = self.missed.saturating_add(1);
        }
    }

    /// Precision counts posts, while recall counts golden issues.
    #[expect(
        clippy::float_arithmetic,
        reason = "Compute weighted harmonic means of unit rates with a zero guard."
    )]
    fn profile(self, unmatched: usize, adjudicated_valid: usize) -> Profile {
        let Self {
            matched,
            missed,
            winners,
        } = self;
        let false_positive = unmatched.saturating_sub(adjudicated_valid);
        let precision_without_adjudications =
            ratio(winners.len(), winners.len().saturating_add(unmatched));
        let precision = ratio(winners.len(), winners.len().saturating_add(false_positive));
        let recall = ratio(matched, matched.saturating_add(missed));
        let f_score = |weight: f64, scale: f64| {
            if matched == 0 {
                return 0.0;
            }
            scale * precision * recall / (weight * precision + recall)
        };
        Profile {
            adjudicated_valid,
            precision_without_adjudications,
            matched,
            missed,
            false_positive,
            precision,
            recall,
            f1: f_score(1.0, 2.0),
            f2: f_score(4.0, 5.0),
        }
    }
}

impl Evaluation {
    /// Keep each golden's best match, counting a shared winner only once for FP removal.
    pub async fn add(
        &mut self,
        provider: &dyn LlmProvider,
        fixture: &Fixture,
        workspace: Option<&Path>,
        findings: &[ReviewFinding],
        usage: &mut Vec<ReviewUsageEntry>,
    ) -> Result<()> {
        for issue in &fixture.expected_issues {
            let mut best = None;
            for (index, finding) in findings.iter().enumerate() {
                let answer = provider
                    .complete(request(&issue.comment, &finding.message))
                    .await
                    .context("judge call")?;
                usage.push((
                    ModelTier::Cheap,
                    provider.provider_base_url(),
                    provider.completion_model_name(),
                    answer.input_tokens,
                    answer.output_tokens,
                ));
                let min: f64 = 0.0;
                let max: f64 = 1.0;
                let verdict: Verdict =
                    serde_json::from_str(&answer.content).context("parse judge verdict")?;
                ensure!(
                    (min..=max).contains(&verdict.confidence)
                        && !verdict.reasoning.trim().is_empty(),
                    "invalid judge confidence or reasoning"
                );
                if verdict.r#match
                    && best.is_none_or(|(_, confidence)| verdict.confidence > confidence)
                {
                    best = Some((index, verdict.confidence));
                }
            }
            let winner = best.map(|(index, _)| (self.prs, index));
            let strict = matches!(
                issue.category.as_str(),
                "bug" | "security" | "concurrency" | "data" | "api"
            );
            if strict {
                self.strict.add(winner);
            }
            if strict || matches!(issue.category.as_str(), "perf" | "test_gap" | "doc_defect") {
                self.core.add(winner);
            }
            self.all.add(winner);
        }
        self.collect_unmatched(fixture, workspace, findings);
        self.prs = self.prs.saturating_add(1);
        self.findings = self.findings.saturating_add(findings.len());
        Ok(())
    }

    /// A post may win several issues or win only outside the core profile.
    fn collect_unmatched(
        &mut self,
        fixture: &Fixture,
        workspace: Option<&Path>,
        findings: &[ReviewFinding],
    ) {
        if self.unmatched.is_none() && self.decisions.is_empty() {
            return;
        }
        for (index, finding) in findings.iter().enumerate() {
            if self.all.winners.contains(&(self.prs, index)) {
                continue;
            }
            let (fp_anchor, fp_text) = finding_fingerprints(&fixture.diff, workspace, finding);
            if matches!(self.decisions.get(&fp_text), Some(Decision::ValidUnlisted)) {
                self.adjudicated_valid = self.adjudicated_valid.saturating_add(1);
            }
            if let Some(rows) = self.unmatched.as_mut() {
                rows.push(Unmatched {
                    fixture: fixture.name.clone(),
                    fp_anchor,
                    fp_text,
                    line: finding.line_start,
                    message: finding.message.clone(),
                    path: finding.path.clone(),
                    severity: finding.severity,
                });
            }
        }
    }

    /// Write the complete audit set even when the overlay is active.
    pub fn dump(&self, destination: Option<&Path>) -> Result<()> {
        if let (Some(path), Some(rows)) = (destination, self.unmatched.as_ref()) {
            let file = fs::File::create_new(path)
                .with_context(|| format!("create unmatched findings {}", path.display()))?;
            serde_json::to_writer_pretty(file, rows)
                .with_context(|| format!("write unmatched findings {}", path.display()))?;
        }
        Ok(())
    }

    /// Load the overlay before issuing any model requests.
    pub fn open(args: &BenchArgs) -> Result<Self> {
        let decisions = if let Some(path) = args.adjudications.as_deref() {
            let bytes =
                fs::read(path).with_context(|| format!("read adjudications {}", path.display()))?;
            serde_json::from_slice(&bytes)
                .with_context(|| format!("parse adjudications {}", path.display()))?
        } else {
            BTreeMap::new()
        };
        Ok(Self {
            decisions,
            unmatched: args.dump_unmatched.as_ref().map(|_| Vec::new()),
            ..Self::default()
        })
    }

    /// Emit one report for the labelled subset.
    pub fn score(self, judge_model: String) -> Score {
        let unmatched = self.findings.saturating_sub(self.all.winners.len());
        Score {
            all: self.all.profile(unmatched, self.adjudicated_valid),
            core: self.core.profile(unmatched, self.adjudicated_valid),
            strict: self.strict.profile(unmatched, self.adjudicated_valid),
            findings_per_pr: ratio(self.findings, self.prs),
            judge_model,
        }
    }
}

impl Score {
    /// Allow for rounding when two serialized scores differ by exactly five points.
    #[expect(
        clippy::float_arithmetic,
        reason = "Compare two unit-interval rates with a rounding tolerance."
    )]
    pub fn check(&self, prior: &Self) -> Result<()> {
        // Both F1 scores round at division, multiplication, and JSON round-trip.
        let tolerance: f64 = 0.05;
        let rounding: f64 = 8.0;
        ensure!(
            prior.core.f1 - self.core.f1 <= tolerance + rounding * f64::EPSILON,
            "Martian core F1 dropped from {:.4} to {:.4}",
            prior.core.f1,
            self.core.f1
        );
        Ok(())
    }
}

/// Always send temperature zero, even if omitted for the reasoning model.
pub fn provider(args: &BenchArgs) -> Result<OpenAiProvider> {
    let model = args
        .judge_model
        .as_ref()
        .or(args.llm_cheap_model.as_ref())
        .filter(|model| !model.trim().is_empty())
        .context("expected_issues requires --judge-model or --llm-cheap-model")?;
    let base = args.judge_base_url.as_ref().unwrap_or(&args.llm_base_url);
    let key = if base == &args.llm_base_url {
        args.llm_api_key.as_deref()
    } else {
        None
    };
    OpenAiProvider::new(base, key, model).context("build judge provider")
}

/// Pinned `JUDGE_PROMPT`, copyright (c) 2025 Martian (withmartian.com).
/// See docs/BENCHMARKS.md for provenance.
fn request(golden_comment: &str, candidate: &str) -> CompleteRequest {
    /*
    MIT License

    Copyright (c) 2025 Martian (withmartian.com)

    Permission is hereby granted, free of charge, to any person obtaining a copy
    of this software and associated documentation files (the "Software"), to deal
    in the Software without restriction, including without limitation the rights
    to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
    copies of the Software, and to permit persons to whom the Software is
    furnished to do so, subject to the following conditions:

    The above copyright notice and this permission notice shall be included in all
    copies or substantial portions of the Software.

    THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
    IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
    FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
    AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
    LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
    OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
    SOFTWARE.
    */
    let prompt = format!(
        r#"You are evaluating AI code review tools.
Determine if the candidate issue matches the golden (expected) comment.

Golden Comment (the issue we're looking for):
{golden_comment}

Candidate Issue (from the tool's review):
{candidate}

Instructions:
- Determine if the candidate identifies the SAME underlying issue as the golden comment
- Accept semantic matches - different wording is fine if it's the same problem
- Focus on whether they point to the same bug, concern, or code issue

Respond with ONLY a JSON object:
{{"reasoning": "brief explanation", "match": true/false, "confidence": 0.0-1.0}}"#
    );
    CompleteRequest {
        messages: vec![Message::user(prompt)],
        temperature: Some(0.0),
        response_format: Some(ResponseFormat::JsonSchema {
            name: "match_result".into(),
            schema: json!({
                "type":"object",
                "properties":{"reasoning":{"type":"string"},"match":{"type":"boolean"},"confidence":{"type":"number"}},
                "required":["reasoning","match","confidence"],
                "additionalProperties":false
            }),
        }),
        ..CompleteRequest::default()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use ar_llm::testing::ScriptedProvider;

    /// The stronger second match is shared by two goldens, leaving the first post unmatched.
    #[tokio::test]
    #[expect(
        clippy::panic_in_result_fn,
        clippy::default_numeric_fallback,
        reason = "Direct assertions on the scored response and judge requests."
    )]
    async fn best_match_per_golden() -> Result<()> {
        let weak = r#"{"reasoning":"possible","match":true,"confidence":0.1}"#;
        let strong = r#"{"reasoning":"same issue","match":true,"confidence":0.9}"#;
        let different = r#"{"reasoning":"other","match":false,"confidence":1.0}"#;
        let provider = ScriptedProvider::new(vec![weak, strong, different, strong]);
        let issues = serde_json::from_value(json!([
            {"category":"data","severity":"high","comment":"lost update"},
            {"category":"style","severity":"low","comment":"name"}
        ]))?;
        let (first, second): (u32, u32) = (1, 2);
        let findings: Vec<ReviewFinding> = serde_json::from_value(json!([
            {"path":"x","line_start":first,"severity":"warning","message":"first"},
            {"path":"x","line_start":second,"severity":"warning","message":"second"}
        ]))?;
        let fixture = Fixture {
            expected_issues: issues,
            ..Fixture::default()
        };
        let mut evaluation = Evaluation::default();
        let mut usage = Vec::new();
        evaluation
            .add(&provider, &fixture, None, &findings, &mut usage)
            .await?;
        let score = evaluation.score("test".into());
        assert_eq!(score.strict.matched, 1);
        assert_eq!(score.all.matched, 2);
        assert_eq!(score.all.false_positive, 1);
        let metrics = serde_json::to_value(&score.all)?;
        assert_eq!(metrics.get("precision"), Some(&json!(0.5)));
        assert_eq!(metrics.get("recall"), Some(&json!(1.0)));
        assert_eq!(usage.len(), 4);
        assert_eq!(provider.call_count(), 4);
        for req in provider.requests() {
            assert_eq!(req.temperature, Some(0.0));
            let prompt = &req.messages.first().context("judge prompt")?.content;
            assert!(prompt.contains("SAME underlying issue"));
            assert!(prompt.contains("first") || prompt.contains("second"));
        }
        for invalid in [
            r#"{"match":true,"reasoning":"bad","confidence":1.1}"#,
            "{}",
            "bad",
        ] {
            let judge = ScriptedProvider::new(vec![invalid]);
            assert!(Evaluation::default()
                .add(&judge, &fixture, None, &findings, &mut usage)
                .await
                .is_err());
            assert_eq!(judge.call_count(), 1);
        }
        Ok(())
    }
}
