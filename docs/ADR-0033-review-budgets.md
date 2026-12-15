# ADR-0033: Per-review LLM budgets

## Status

Accepted. Publication rule superseded by [ADR-0034](./ADR-0034-partial-reviews.md).

## Date

2026-12-14

## Context

The diff size alone cannot bound the cost of a review. Verification,
context retrieval and retries can each require additional model calls.
The usage footer arrives too late to control that spend.

## Decision

Start a fresh budget for each semantic review. The trusted base branch
can override the operator's dollar and token defaults independently.
Both limits are optional. Count reported usage across completion and
embedding calls through the same router, including its clones.

At 60% of either limit by default, ask the agentic verifier for a verdict
using its current evidence and stop calling tools. At either hard limit,
refuse further model calls, withhold the review and leave its commit
status pending. Count exhausted reviews separately so operators can tell
when the allowance is too small.

## Consequences

A pending status signals that the review is incomplete. Repository admins
choose whether that status blocks a merge. A retry gets a new allowance.
Reported usage is only available after a call, so requests already in flight
can exceed a limit. Prompt-cache discounts are excluded. Unpriced calls
count toward the token limit and trigger one warning per budgeted review.
