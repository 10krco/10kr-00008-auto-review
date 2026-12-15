# ADR-0037: Repository-configured pre-merge checks

## Status

Accepted

## Date

2026-12-15

## Context

Maintainers need to ask questions such as whether a migration explains
how to roll back. A general review guideline can influence findings but
cannot reliably tell authors whether a specific question was answered.
A PR must also be unable to remove a requirement from its own review.

## Decision

Read up to ten named checks from the base branch's `pre_merge_checks.custom`.
Each enabled check gets a separate Cheap-tier call after verification.
Fence the criterion, PR title and body, changed paths and capped patch.
Use a closed schema for status, explanation and evidence. The reviewer
takes the name and enforcement mode only from the base policy.

Report every enabled result alongside the metadata check when it runs.
Default to a warning. An explicit failure in error mode requests changes.
An inconclusive error-mode check requires human review and cannot clear
a blocking verdict. Treat unavailable, late or malformed answers as
inconclusive. Reserve automatic approval for a Ready recommendation.

## Consequences

Each enabled rule adds cost within the review budget. Run at most four
calls concurrently and allow each a minute. Partial reviews remain pending.
Limit metrics to fixed mode and result labels. A metadata edit can change
the answer to a custom check, so repositories with active checks require
a review with the patch to reassess the verdict.
