use ar_forgejo::ReviewEvent;
use ar_prompts::{FindingSide, ReviewFinding, ReviewOutput, ReviewSeverity};
use ar_review::{
    fingerprint::{finding_id, fp_anchor, fp_text},
    output_to_review_request, Posting,
};

#[test]
#[expect(
    clippy::assert_is_empty,
    reason = "the emptiness assertion stays as written; this lint-only change leaves assertions unedited"
)]
#[expect(
    clippy::tests_outside_test_module,
    reason = "files under tests/ are separate integration-test crates built only by cargo test; a #[cfg(test)] module wrapper would add nothing"
)]
fn clean_review_output_defaults_to_comment() {
    let output = ReviewOutput {
        summary: "lgtm".into(),
        walkthrough: String::new(),
        mermaid: String::new(),
        review_effort: None,
        review_effort_reason: None,
        findings: Vec::new(),
    };

    let patch = "diff --git a/src/first.rs b/src/first.rs\n@@ -11,0 +12 @@\n+call()\n@@ -32,0 +34 @@\n+call()\n";
    let request = output_to_review_request(
        &output,
        &Posting::new("github", "org/repo", 7, "deadbeef", patch),
    );

    assert_eq!(request.event, ReviewEvent::Comment);
    assert_eq!(request.commit_id, "deadbeef");
    assert!(request.comments.is_empty());
}

#[test]
#[expect(clippy::tests_outside_test_module, reason = "public mapping contract")]
fn only_repeated_fingerprint_pairs_receive_occurrence_ids() {
    let repeated = "same actionable feedback";
    let cases = [
        (12, "call()", repeated),
        (34, "call()", repeated),
        (35, "call()", "different feedback"),
        (36, "other()", repeated),
        (37, "call()", repeated),
    ];
    let output = ReviewOutput {
        summary: "duplicate findings".into(),
        walkthrough: String::new(),
        mermaid: String::new(),
        review_effort: None,
        review_effort_reason: None,
        findings: cases
            .map(|(line_start, _, message)| ReviewFinding {
                agent: None,
                original_message: None,
                evidence: Vec::new(),
                suggestion: None,
                path: "src/first.rs".into(),
                line_start,
                side: FindingSide::New,
                line_end: None,
                severity: ReviewSeverity::Error,
                message: message.into(),
                title: String::new(),
                category: ar_prompts::FindingCategory::Correctness,
            })
            .into(),
    };
    let patch = "diff --git a/src/first.rs b/src/first.rs\n@@ -11,0 +12 @@\n+call()\n@@ -32,0 +34,4 @@\n+call()\n+call()\n+other()\n+call()\n";
    let request = output_to_review_request(
        &output,
        &Posting::new("github", "org/repo", 7, "deadbeef", patch),
    );

    assert_eq!(request.event, ReviewEvent::RequestChanges);
    assert_eq!(request.comments.len(), cases.len());
    for (comment, (line, code, message)) in request.comments.iter().zip(cases) {
        assert_eq!(comment.new_position, Some(line));
        let anchor = fp_anchor("src/first.rs", "correctness", code);
        let text = fp_text("src/first.rs", message);
        // Known v1 vectors for the second and third occurrences of the pair at line 12.
        let id = match line {
            34 => "2efc1a846932a00637531a33d76c0a38".into(),
            37 => "e52d45b6fe1a13615b317fc16e050d3b".into(),
            _ => finding_id("github", "org/repo", 7, "deadbeef", &anchor, &text),
        };
        assert!(
            comment
                .body
                .contains(&format!("id={id} a={anchor} t={text} -->")),
            "line {line}"
        );
    }
}

#[test]
#[expect(clippy::tests_outside_test_module, reason = "public mapping contract")]
#[expect(
    clippy::indexing_slicing,
    reason = "the assertion checks the comment count first"
)]
fn native_range_requires_one_right_side_hunk() {
    let finding = |start, end, message: &str| ReviewFinding {
        agent: None,
        original_message: None,
        evidence: Vec::new(),
        suggestion: None,
        path: "a.rs".into(),
        line_start: start,
        side: FindingSide::New,
        line_end: Some(end),
        severity: ReviewSeverity::Error,
        message: message.into(),
        title: String::new(),
        category: ar_prompts::FindingCategory::Correctness,
    };
    let output = ReviewOutput {
        summary: String::new(),
        walkthrough: String::new(),
        mermaid: String::new(),
        review_effort: None,
        review_effort_reason: None,
        findings: vec![finding(1, 9, "crosses gap"), finding(9, 10, "valid range")],
    };
    let patch =
        "diff --git a/a.rs b/a.rs\n@@ -0,0 +1 @@\n+first\n@@ -7,2 +8,3 @@\n\n+added\n\n@@ -20 +21 @@\n+later\n";
    let request = output_to_review_request(
        &output,
        &Posting::new("github", "org/repo", 7, "deadbeef", patch),
    );
    assert_eq!(request.comments.len(), 1);
    assert!(request.body.contains("crosses gap"));
    assert_eq!(request.comments[0].new_position, Some(9));
    assert!(request.comments[0].body.contains("**Lines 9\u{2013}10:**"));
    assert_eq!(request.comments[0].new_line_end, Some(10));
}

#[test]
#[expect(clippy::tests_outside_test_module, reason = "public mapping contract")]
fn combined_prompt_reserves_room_for_file_blockers() {
    let patch = "diff --git a/a.rs b/a.rs\n@@ -0,0 +1,6 @@\n+1\n+2\n+3\n+4\n+5\n+6\n";
    let output = ReviewOutput {
        summary: String::new(),
        walkthrough: String::new(),
        mermaid: String::new(),
        review_effort: None,
        review_effort_reason: None,
        findings: (1..=52)
            .map(|index| ReviewFinding {
                agent: None,
                original_message: None,
                evidence: Vec::new(),
                suggestion: None,
                path: "a.rs".into(),
                line_start: if index <= 6 { index } else { 0 },
                side: FindingSide::New,
                line_end: None,
                severity: ReviewSeverity::Error,
                message: format!("{} blocker {index}", "x".repeat(580)),
                title: String::new(),
                category: ar_prompts::FindingCategory::Correctness,
            })
            .collect(),
    };
    let request = output_to_review_request(
        &output,
        &Posting::new("github", "org/repo", 7, "deadbeef", patch),
    );
    assert!(request.body.contains("Prompt for all findings"));
    assert!(request.body.contains("blocker 52"));
    assert!(!request.body.contains("[review body truncated]"));
}
