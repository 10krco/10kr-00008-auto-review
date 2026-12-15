# ADR-0034: Publish verified findings when a review exhausts its budget

## Status

Accepted. Supersedes the publication rule in [ADR-0033](./ADR-0033-review-budgets.md).

## Date

2026-12-14

## Context

A review can reach its cost or token limit after the verifier has already
confirmed a defect. Withholding the whole review loses that evidence.
Publishing every draft finding would also expose unverified claims.

## Decision

Keep the limits, accounting and pending commit status from ADR-0033. Post
one review with the budget notice, the count of unverified findings and
only findings with a positive verification verdict. Without valid review
JSON, post the notice alone. Request changes only for a published Error.
Otherwise comment. Always recommend human review and never approve.

## Consequences

Both hosts can show a partial result even on a quiet rerun. The notice
and verified findings stay together in the review. A partial result cannot
clear a previous change request or serve as evidence for automatic approval.
