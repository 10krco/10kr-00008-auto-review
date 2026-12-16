# ADR-0038: Use the gateway on AWS

## Status

Accepted

## Date

2026-12-15

## Context

The gateway now handles both GitHub App and Forgejo events, including
automatic review with repository-defined CI prerequisites. Operators can
run the same container on ECS. Maintaining a second runtime also requires
an invocation protocol, separate deployment assets and a second durable
store for review state. Each new feedback feature adds work to keep those
paths consistent.

## Decision

Use the gateway for hosted review on both forges. Keep the provider-neutral
review pipeline, signed webhook intake, Forgejo CI callback and SQLite
persistence. Remove the AgentCore runtime and all DynamoDB adapters.

This supersedes the runtime and DynamoDB portions of ADR-0020, the DynamoDB
learnings decision in ADR-0025 and the planned AgentCore findings storage
in ADR-0031. The host abstraction, repository scopes and feedback semantics
remain in force. The references to continued AgentCore operation in ADR-0022
and ADR-0028 are historical.

## Consequences

Former CI invocation users need a continuously running gateway, webhook
ingress and persistent storage. The old invocation keys cannot deduplicate
forge deliveries. Operators own the cutover and retention of their tables.
There is no automatic data transfer or cloud cleanup. See the
[migration guide](./DEPLOYMENT.md#migrating-from-agentcore-to-the-gateway).
