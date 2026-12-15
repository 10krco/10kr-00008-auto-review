//! Category policy shared by prompt generation and deterministic filtering.

use crate::config::{Profile, ReviewSettings};
use alloc::collections::BTreeMap;
use ar_prompts::{FindingCategory, ReviewFinding, ReviewOutput, ReviewSeverity};

/// Trusted scope shared by generation, verification and outstanding thread review.
#[expect(
    clippy::pub_with_shorthand,
    reason = "rustfmt normalizes restricted visibility"
)]
pub(crate) const PROTOTYPE: &str = "Prototype scope. Only report errors with concrete evidence of serious security, confidentiality or safety harm, or a build, launch or primary demonstration that cannot work at all. Omit edge cases, partial defects, polish, optional hardening and missing tests. Name the failed step and why it is impossible. Prefix each qualifying message with 'Demo blocked:' or 'Safety risk:' as appropriate. Reject candidates that do not demonstrate that impact.";

/// Effective thresholds and label for one review.
#[expect(
    clippy::pub_with_shorthand,
    reason = "rustfmt normalizes restricted visibility"
)]
pub(crate) struct NoisePolicy {
    /// Minimum severity to verify and post.
    pub floor: ReviewSeverity,
    /// Maximum new inline conversations.
    pub max_inline_comments: usize,
    /// Label for the review body.
    pub profile: &'static str,
}

/// Counts of candidates actually removed, independent of severity and verification.
#[derive(Debug, Clone, Default)]
pub struct Suppressed {
    /// Positive counts indexed by the category label.
    counts: BTreeMap<&'static str, usize>,
}

impl Suppressed {
    /// Report the most frequent categories first, breaking ties by name.
    pub(crate) fn append_summary(&self, body: &mut String) {
        if self.counts.is_empty() {
            return;
        }
        let mut counts: Vec<_> = self.counts.iter().collect();
        counts.sort_by(|left, right| right.1.cmp(left.1));
        let breakdown = counts
            .into_iter()
            .map(|(name, count)| format!("{name} {count}"))
            .collect::<Vec<_>>()
            .join(", ");
        let total = self.total();
        let noun = if total == 1 { "finding" } else { "findings" };
        let summary = format!("\n\n{total} {noun} suppressed by category ({breakdown}).");
        body.push_str(&summary);
    }

    /// Counts for the gateway in the same order as posted findings.
    pub(crate) fn by_category(&self) -> [usize; FindingCategory::ALL.len()] {
        FindingCategory::ALL.map(|category| {
            self.counts
                .get(category.as_str())
                .copied()
                .unwrap_or_default()
        })
    }

    /// Number of candidates removed across both passes.
    #[inline]
    #[must_use = "returns the count without side effects"]
    pub fn total(&self) -> usize {
        self.counts.values().sum()
    }
}

/// Explicit repository values override profile defaults. Only standard
/// inherits the operator's severity floor.
#[expect(
    clippy::pub_with_shorthand,
    reason = "rustfmt normalizes restricted visibility"
)]
pub(crate) fn effective_policy(
    settings: &ReviewSettings,
    env_floor: ReviewSeverity,
) -> NoisePolicy {
    let (profile, floor, cap) = match settings.profile() {
        Profile::Prototype => ("prototype", ReviewSeverity::Error, 1),
        Profile::Quiet => ("quiet", ReviewSeverity::Warning, 3),
        Profile::Standard => (
            "standard",
            env_floor,
            ReviewSettings::DEFAULT_MAX_INLINE_COMMENTS,
        ),
        Profile::Thorough => ("thorough", ReviewSeverity::Note, 20),
    };
    NoisePolicy {
        floor: settings.severity_floor().unwrap_or(floor),
        max_inline_comments: settings.max_inline_comments().unwrap_or(cap),
        profile,
    }
}

/// Remove only candidates excluded by the same policy shown to the model.
#[expect(
    clippy::pub_with_shorthand,
    reason = "rustfmt normalizes restricted visibility"
)]
pub(crate) fn apply_category_filter(
    output: &mut ReviewOutput,
    settings: &ReviewSettings,
    suppressed: &mut Suppressed,
) {
    output.findings.retain(|finding| {
        if !settings.suppresses(finding.category) {
            return true;
        }
        let count = suppressed
            .counts
            .entry(finding.category.as_str())
            .or_default();
        *count = count.saturating_add(1);
        false
    });
}

/// Only closed taxonomy labels enter trusted prompt text.
#[expect(
    clippy::pub_with_shorthand,
    reason = "rustfmt normalizes restricted visibility"
)]
pub(crate) fn append_instructions(prompt: &mut String, settings: &ReviewSettings) {
    if settings.profile() == Profile::Prototype {
        prompt.push_str("\n\n");
        prompt.push_str(PROTOTYPE);
    }
    let names = FindingCategory::ALL
        .into_iter()
        .filter(|category| settings.suppresses(*category))
        .map(FindingCategory::as_str)
        .collect::<Vec<_>>();
    if !names.is_empty() {
        prompt.push_str("\n\nSkip findings in these suppressed categories: ");
        prompt.push_str(&names.join(", "));
        prompt.push('.');
    }
}

/// Prefer actionable fixes within a severity and category, preserving other ties.
#[expect(
    clippy::pub_with_shorthand,
    reason = "rustfmt normalizes restricted visibility"
)]
pub(crate) fn rank_and_cap(
    mut findings: Vec<&ReviewFinding>,
    cap: usize,
    postable: impl Fn(&ReviewFinding) -> bool,
) -> (Vec<&ReviewFinding>, Vec<&ReviewFinding>) {
    findings.sort_by_cached_key(|finding| {
        let severity: u8 = match finding.severity {
            ReviewSeverity::Error => 0,
            ReviewSeverity::Warning => 1,
            ReviewSeverity::Note => 2,
        };
        let category: u8 = match finding.category {
            FindingCategory::Security => 0,
            FindingCategory::Correctness => 1,
            FindingCategory::Reliability => 2,
            FindingCategory::Compatibility => 3,
            FindingCategory::Performance => 4,
            FindingCategory::CiCoverage => 5,
            FindingCategory::Tests => 6,
            FindingCategory::Documentation => 7,
            FindingCategory::Refactor => 8,
            FindingCategory::Naming => 9,
            FindingCategory::Style => 10,
        };
        (severity, category, !postable(finding))
    });
    let overflow = findings.split_off(cap.min(findings.len()));
    (findings, overflow)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    #[expect(
        clippy::expect_used,
        reason = "table entries are valid review settings"
    )]
    fn profile_defaults_and_explicit_overrides() {
        use ReviewSeverity::{Error, Note, Warning};
        for (yaml, env, floor, cap) in [
            ("{}", Error, Error, 6),
            ("{profile: standard}", Note, Note, 6),
            ("{profile: prototype}", Note, Error, 1),
            ("{profile: quiet}", Note, Warning, 3),
            ("{profile: thorough}", Error, Note, 20),
            ("{severity_floor: note}", Error, Note, 6),
            ("{profile: quiet, severity_floor: error}", Note, Error, 3),
            (
                "{profile: thorough, severity_floor: warning, max_inline_comments: 0}",
                Error,
                Warning,
                0,
            ),
        ] {
            let settings = serde_yaml::from_str(yaml).expect("valid review settings");
            let mut instructions = String::new();
            append_instructions(&mut instructions, &settings);
            assert_eq!(instructions.contains(PROTOTYPE), yaml.contains("prototype"));
            let policy = effective_policy(&settings, env);
            assert_eq!(
                (policy.floor, policy.max_inline_comments),
                (floor, cap),
                "{yaml}"
            );
        }
    }

    #[test]
    fn ranking_is_stable_and_severity_takes_priority() {
        use ar_prompts::FindingSide;
        let candidate = |line_start, severity, category| ReviewFinding {
            agent: None,
            original_message: None,
            evidence: Vec::new(),
            suggestion: None,
            path: "src/lib.rs".into(),
            line_start,
            line_end: None,
            side: FindingSide::New,
            message: "problem".into(),
            severity,
            category,
            title: String::new(),
        };
        let note = candidate(1, ReviewSeverity::Note, FindingCategory::Security);
        let warning = candidate(2, ReviewSeverity::Warning, FindingCategory::Style);
        let first = candidate(3, ReviewSeverity::Error, FindingCategory::Performance);
        let second = candidate(4, ReviewSeverity::Error, FindingCategory::Performance);
        let higher = candidate(5, ReviewSeverity::Error, FindingCategory::Compatibility);
        let (posted, overflow) =
            rank_and_cap(vec![&note, &first, &second, &warning, &higher], 2, |_| {
                false
            });
        assert_eq!(posted, [&higher, &first]);
        assert_eq!(overflow, [&second, &warning, &note]);
    }

    #[test]
    fn summary_reports_only_nonzero_counts() {
        let mut body = String::new();
        Suppressed::default().append_summary(&mut body);
        assert_eq!(body, "");
        Suppressed {
            counts: BTreeMap::from([("style", 3), ("naming", 1)]),
        }
        .append_summary(&mut body);
        assert_eq!(
            body.trim(),
            "4 findings suppressed by category (style 3, naming 1)."
        );
    }
}
