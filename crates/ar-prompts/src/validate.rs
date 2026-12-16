use crate::types::ReviewOutput;
use core::mem::replace;

#[derive(Debug, thiserror::Error)]
pub enum ValidationError {
    #[error("output is not valid JSON: {0}")]
    NotJson(String),
    #[error("output does not match schema: {0}")]
    SchemaMismatch(String),
}

/// Parse and validate a candidate review JSON string against the
/// [`ReviewOutput`] schema.
///
/// Used by the self-heal loop in `ar-review`: if validation fails, the
/// returned error is fed back into the LLM with instructions to repair.
///
/// `deny_unknown_fields` on `ReviewOutput`/`ReviewFinding` and the strict
/// enum on `ReviewSeverity` mean serde performs schema-level validation
/// natively — anything that can't deserialize is reported as a
/// `SchemaMismatch`.
///
/// # Errors
///
/// Returns [`ValidationError::NotJson`] when `json` does not parse as JSON,
/// and [`ValidationError::SchemaMismatch`] when it parses but does not
/// deserialize into [`ReviewOutput`].
#[inline]
#[expect(
    clippy::module_name_repetitions,
    reason = "public name imported by ar-review (heal) as ar_prompts::validate_review_output; \
              renaming it changes the crate API"
)]
pub fn validate_review_output(json: &str) -> Result<ReviewOutput, ValidationError> {
    with_truncation_count(json).map(|(output, _)| output)
}

/// Validate and count findings shortened in either or both fields.
///
/// # Errors
///
/// Returns the same parse and schema errors as [`validate_review_output`].
#[inline]
pub fn with_truncation_count(json: &str) -> Result<(ReviewOutput, usize), ValidationError> {
    let value: serde_json::Value =
        serde_json::from_str(json).map_err(|err| ValidationError::NotJson(err.to_string()))?;
    let mut output = serde_json::from_value::<ReviewOutput>(value)
        .map_err(|err| ValidationError::SchemaMismatch(err.to_string()))?;
    let mut count: usize = 0;
    for finding in &mut output.findings {
        let title = shorten_title(&mut finding.title);
        let mut display = finding.message.clone();
        let message = shorten_message(&mut display);
        if message {
            finding.original_message = Some(replace(&mut finding.message, display));
        }
        if title || message {
            count = count.saturating_add(1);
        }
    }
    Ok((output, count))
}

/// Shorten an oversized title in place and report whether it changed.
#[inline]
pub fn shorten_title(text: &mut String) -> bool {
    shorten(text, 100)
}

/// Shorten an oversized message in place and report whether it changed.
#[inline]
pub fn shorten_message(text: &mut String) -> bool {
    shorten(text, 600)
}

/// Cap Unicode scalar values at a whitespace boundary, including the ellipsis.
fn shorten(text: &mut String, limit: usize) -> bool {
    // Reserve the final character for the ellipsis only on overflow.
    let mut chars = text.char_indices();
    let Some((end, next)) = chars.nth(limit.saturating_sub(1)) else {
        return false;
    };
    if chars.next().is_none() {
        return false;
    }
    text.truncate(end);
    // Keep a complete last word when the first omitted character is
    // whitespace. Fall back to a character cut for a single long token.
    let prefix = if next.is_whitespace() {
        text.as_str()
    } else {
        text.rsplit_once(char::is_whitespace)
            .map_or(text.as_str(), |(words, _)| words)
    };
    let words = prefix.trim_end();
    if !words.is_empty() {
        text.truncate(words.len());
    }
    text.push('\u{2026}');
    true
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::types::FindingCategory;

    #[test]
    #[expect(clippy::expect_used, reason = "valid planning fields must parse")]
    fn preserves_review_effort_and_reason() {
        let json = r#"{
            "summary": "ok",
            "review_effort": 4,
            "review_effort_reason": "Multiple migrations",
            "findings": []
        }"#;
        let out = validate_review_output(json).expect("valid review");
        assert_eq!(out.review_effort, Some(4));
        assert_eq!(
            out.review_effort_reason.as_deref(),
            Some("Multiple migrations")
        );
    }

    #[test]
    #[expect(
        clippy::expect_used,
        reason = "expect_err is the assertion that non-JSON input is rejected"
    )]
    fn rejects_non_json() {
        let err = validate_review_output("not json").expect_err("should err");
        assert!(matches!(err, ValidationError::NotJson(_)));
    }

    #[test]
    #[expect(
        clippy::expect_used,
        reason = "well-formed input must validate; a rejection aborts this test"
    )]
    #[expect(
        clippy::assert_is_empty,
        reason = "is_empty() states the expected empty findings directly; this lint-only change \
                  leaves the assertion unedited"
    )]
    fn accepts_minimal_well_formed_output() {
        let json = r#"{"summary":"ok","findings":[]}"#;
        let out = validate_review_output(json).expect("ok");
        assert_eq!(out.summary, "ok");
        assert!(out.findings.is_empty());
    }

    #[test]
    #[expect(
        clippy::expect_used,
        reason = "well-formed input must validate; a rejection aborts this test"
    )]
    #[expect(
        clippy::indexing_slicing,
        reason = "the preceding assertion pins two findings, so index 1 is in bounds"
    )]
    fn accepts_output_with_findings() {
        let json = r#"{
            "summary": "two issues",
            "findings": [
                {"path":"a.rs","line_start":1,"severity":"warning","message":"m"},
                {"path":"b.rs","line_start":3,"line_end":5,"severity":"error","message":"n"}
            ]
        }"#;
        let out = validate_review_output(json).expect("ok");
        assert_eq!(out.findings.len(), 2);
        assert_eq!(out.findings[1].line_end, Some(5));
    }

    #[test]
    #[expect(
        clippy::expect_used,
        reason = "validation, serialization and re-validation must all succeed; a failure aborts this test"
    )]
    #[expect(
        clippy::indexing_slicing,
        reason = "the fixture JSON holds exactly one finding, so index 0 is in bounds"
    )]
    fn finding_with_title_and_category_round_trips() {
        let json = r#"{"summary":"ok","findings":[
            {"path":"a.rs","line_start":1,"severity":"note","message":"m","title":"Nit","category":"style"}
        ]}"#;
        let out = validate_review_output(json).expect("ok");
        assert_eq!(out.findings[0].category, FindingCategory::Style);
        assert_eq!(out.findings[0].title, "Nit");
        let reserialized = serde_json::to_string(&out).expect("serialize");
        let again = validate_review_output(&reserialized).expect("round-trip");
        assert_eq!(again, out);
    }

    #[test]
    #[expect(
        clippy::expect_used,
        reason = "well-formed input must validate; a rejection aborts this test"
    )]
    #[expect(
        clippy::indexing_slicing,
        reason = "the fixture JSON holds exactly one finding, so index 0 is in bounds"
    )]
    fn finding_without_title_or_category_defaults_to_empty_title_and_correctness() {
        let json = r#"{"summary":"x","findings":[
            {"path":"a.rs","line_start":1,"severity":"warning","message":"m"}
        ]}"#;
        let out = validate_review_output(json).expect("ok");
        assert_eq!(out.findings[0].title, "");
        assert_eq!(out.findings[0].category, FindingCategory::Correctness);
    }

    #[test]
    #[expect(
        clippy::expect_used,
        reason = "expect_err is the assertion that each bad category is rejected"
    )]
    fn rejects_out_of_enum_wrong_case_and_non_string_categories() {
        for category in [r#""nitpick""#, r#""Style""#, "7"] {
            let json = format!(
                r#"{{"summary":"x","findings":[
                    {{"path":"a","line_start":1,"severity":"note","message":"m","category":{category}}}
                ]}}"#
            );
            let err = validate_review_output(&json).expect_err("should err");
            assert!(
                matches!(err, ValidationError::SchemaMismatch(_)),
                "category {category} gave {err:?}"
            );
        }
    }

    #[test]
    #[expect(
        clippy::expect_used,
        reason = "expect_err is the assertion that a missing summary is rejected"
    )]
    fn rejects_missing_required_field() {
        let json = r#"{"findings":[]}"#;
        let err = validate_review_output(json).expect_err("should err");
        assert!(matches!(err, ValidationError::SchemaMismatch(_)));
    }

    #[test]
    #[expect(
        clippy::expect_used,
        reason = "expect_err is the assertion that an unknown severity is rejected"
    )]
    fn rejects_unknown_severity() {
        let json = r#"{"summary":"x","findings":[
            {"path":"a","line_start":1,"severity":"catastrophic","message":"m"}
        ]}"#;
        let err = validate_review_output(json).expect_err("should err");
        assert!(matches!(err, ValidationError::SchemaMismatch(_)));
    }

    #[test]
    #[expect(
        clippy::expect_used,
        reason = "expect_err is the assertion that an unknown top-level field is rejected"
    )]
    fn rejects_unknown_top_level_field() {
        let json = r#"{"summary":"x","findings":[],"extra":1}"#;
        let err = validate_review_output(json).expect_err("should err");
        assert!(matches!(err, ValidationError::SchemaMismatch(_)));
    }

    #[test]
    #[expect(
        clippy::expect_used,
        reason = "the surrounding finding must remain valid"
    )]
    #[expect(
        clippy::default_numeric_fallback,
        reason = "JSON fixture integers have no Rust type contract"
    )]
    fn malformed_citations_do_not_consume_evidence_slots() {
        let note = "\u{e9}".repeat(120);
        let json = serde_json::json!({"summary":"ok","findings":[{
            "path":"a.rs","line_start":1,"severity":"warning","message":"m",
            "evidence":[
                {"path":"b.rs","line":0,"note":"zero"},
                {"path":"","line":1,"note":"empty"},
                {"path":"b.rs","line":2,"note":format!("{note}x")},
                {"path":"b.rs","line":3,"note":note},
                {"path":"b.rs","line":4,"note":"four"},
                {"path":"b.rs","line":5,"note":"five"},
                {"path":"b.rs","line":6,"note":"six"}
            ]
        }]});
        let output = validate_review_output(&json.to_string()).expect("review");
        let evidence = &output.findings.first().expect("finding").evidence;
        assert_eq!(
            evidence.iter().map(|item| item.line).collect::<Vec<_>>(),
            [3, 4, 5]
        );
        assert_eq!(evidence.first().expect("citation").note, note);
    }

    #[test]
    #[expect(clippy::expect_used, reason = "valid findings must parse")]
    #[expect(
        clippy::default_numeric_fallback,
        reason = "JSON fixture integers have no Rust type contract"
    )]
    fn shortening_counts_each_affected_finding_once_and_preserves_original_messages() {
        let title = "\u{e9}".repeat(100);
        let message = "z".repeat(600);
        let long_title = format!("word {title}");
        let long_message = format!("more {message}");
        for (headline, detail, count) in [
            (&title, &message, 0),
            (&long_title, &message, 1),
            (&title, &long_message, 1),
            (&long_title, &long_message, 1),
        ] {
            let json = serde_json::json!({"summary":"ok","findings":[{
                "path":"a.rs","line_start":1,"severity":"warning","title":headline,"message":detail
            }]});
            let (output, affected) = with_truncation_count(&json.to_string()).expect("review");
            let finding = output.findings.first().expect("finding");
            assert_eq!(affected, count);
            assert_eq!(
                finding.title,
                if headline == &title {
                    title.as_str()
                } else {
                    "word\u{2026}"
                }
            );
            assert_eq!(
                finding.message,
                if detail == &message {
                    message.as_str()
                } else {
                    "more\u{2026}"
                }
            );
            assert_eq!(
                finding.original_message.as_ref(),
                (detail == &long_message).then_some(&long_message)
            );
        }
    }
}
