//! Category policy shared by prompt generation and deterministic filtering.

use crate::config::ReviewSettings;
use alloc::collections::BTreeMap;
use ar_prompts::{FindingCategory, ReviewOutput};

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

    /// Number of candidates removed across both passes.
    #[inline]
    #[must_use = "returns the count without side effects"]
    pub fn total(&self) -> usize {
        self.counts.values().sum()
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

#[cfg(test)]
mod tests {
    use super::*;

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
