# ADR-0035: Let review generation inspect the workspace

## Status

Accepted

## Date

2026-12-14

## Context

A diff can omit callers and definitions needed to confirm a defect. The
verifier can reject a weak claim but cannot recover a missed finding.
The model providers we support already accept structured JSON responses.

## Decision

Use JSON actions on the Reasoning tier so providers need no native tool
calling support. With a workspace and a positive `AR_AGENTIC_GENERATION_TURNS`,
allow up to four read-only calls per turn and 48 KiB of fenced results per
investigation. End on finish, a failed action, the soft spending threshold
or exhaustion of either exploration limit. Request the existing Review JSON
on the same conversation and retain its normal repair path.

Keep verification independent. Pass findings through the existing checks
without sharing the investigation transcript. Keep the default at zero
until benchmarks show the quality gain warrants the extra cost and latency.

## Consequences

Each turn resends the review context and prior results. The hard review
budget still applies to generation and verification, so exploration can
leave less room for verification. Operators can track tool use and turn
exhaustion separately from hard budget exhaustion.
