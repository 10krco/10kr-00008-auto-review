# ADR-0036: Calibrate feedback suppression before enforcement

## Status

Accepted

## Date

2026-12-15

## Context

Reviewers can dismiss a finding as incorrect or decline a fix. A single PR
can repeat a mistake many times. Treating every unresolved finding as a
dismissal would also penalize genuine problems that remain unfixed.
The same cosine similarity can mean different things across embedding
models. Operators need evidence before deciding which matches to trust.

## Decision

After category filtering and the first severity floor, embed the surviving
candidates once. Compare them with recent outcomes for the same provider,
repository and embedding model before verification. Reuse vectors for posted
findings by their embedding input, even when verification changes the order.

Never suppress an Error, a security finding or a correctness finding.
Require explicit Won't fix or Incorrect outcomes from at least two PRs.
The operator sets the minimum count, age window and similarity threshold.
An equal minimum count of addressed matches vetoes suppression. A repository
can opt out of these decisions and still record vectors for posted findings.

Start in shadow mode. Log each qualifying candidate and count matches
without changing verification or publication. Reserve enforcement for a
separate change after operators can evaluate their model's threshold.

## Consequences

The embedding tier sees candidate categories and messages even if those
findings never reach a review. This adds latency and can increase usage.
Skip calibration if the review has already exhausted its budget. Account for
the optional batch separately from verdict calls so moving it earlier cannot
change the review or its usage footer. Include its cost in stored review spend.
An unavailable tier, failed embedding or failed history lookup leaves the
review intact.
