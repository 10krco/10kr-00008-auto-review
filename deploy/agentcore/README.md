# AgentCore Deployment Assets

This directory contains operator-owned examples for running `auto_review`
through AWS Bedrock AgentCore without a dedicated gateway host.

The runtime image runs:

```sh
auto-review agentcore serve
```

It listens on port 9000, responds to `/ping`, and accepts provider-neutral
review, chat and outcome evaluation payloads at `/invocations`. CI jobs invoke the
AgentCore runtime after deterministic repository tests pass. Each invocation
runs inline and returns a structured JSON outcome. Chat-command invocations
include `comment_body` and reuse the gateway's `@auto-review` command parser.

Configure one provider per runtime instance. Forgejo uses `FORGEJO_BASE_URL` and
`AR_FORGEJO_TOKEN`. GitHub uses `GITHUB_APP_ID`, `GITHUB_APP_PRIVATE_KEY`, and
optional `GITHUB_API_URL`; each GitHub invocation payload, including
chat-command payloads, must include `installation_id` so the runtime can mint a
repository-scoped installation token.

AgentCore runtime state can use DynamoDB:

- `AGENTCORE_IDEMPOTENCY_DYNAMODB_TABLE` for duplicate CI invocation claims.
- `AGENTCORE_HISTORY_DYNAMODB_TABLE` for last-reviewed SHA history.
- `AGENTCORE_LEARNINGS_DYNAMODB_TABLE` for remembered guidance.
- `AGENTCORE_FINDINGS_DYNAMODB_TABLE` (or `--findings-dynamodb-table`) for
  review runs, findings, feedback and outcomes.

For durable measurement, provision a dedicated findings table with string
partition key `pk` and string sort key `sk`. Leave TTL disabled. Without this
setting the runtime keeps its existing local store (in memory by default).
The table takes precedence over `AR_FINDINGS_DB`.

Before enabling summary-only runs, drain in-flight invocations and upgrade
all workers sharing the findings table together. A summary-only run stores
a null review ID. Older binaries require a numeric ID and can fail to read
the affected PR or complete retention across the table. Once the table
contains these runs, roll back only to a build that accepts null review IDs.

For close events, copy the commented workflow into a separate file. Use
a trusted repository and runner with jq and a recent [AWS CLI](https://docs.aws.amazon.com/cli/latest/reference/bedrock-agentcore/invoke-agent-runtime.html).
For GitHub, replace the credentials action placeholder with a reviewed commit SHA.
[Forgejo Actions](https://forgejo.org/docs/latest/user/actions/reference/#onpull_request)
also sends `closed` on merge. Use gateway webhooks where close workflows
cannot access the credentials they require, including restricted fork events.

Send `{"kind":"outcome_evaluation","provider":"forgejo","owner":"o","repo":"r","pr_number":7}`
or use `"provider":"github"` and include the numeric `installation_id`.
Without a findings table the handler returns `not_configured`. Otherwise it
fetches the current head and merge status from the host, returns HTTP 409
with `pull_request_open` for an open PR, and returns `completed` after
deterministic evaluation. Touched findings remain pending for a judge.
Close invocations bypass review deduplication so retries and subsequent
closes read the host again.

Repository items use `REPO#{provider}#{owner}/{repo}` and a sort key starting
with `PR#{pr:010}#` (decimal, zero padded to ten digits). The suffix is
`RUN#{review_id}`, `FINDING#{finding_id}`, `FEEDBACK#{finding_id}#{actor}#{verb}`,
or `STATE` for concurrency control. Repeated markers keep distinct postings
and replies by review ID. The same table holds a
`RUNS` lookup partition for retention. No secondary index or
table scan is needed. Large uploads publish only after the final batch.
Each marker including all its reruns must fit within DynamoDB’s 400 KiB
item limit.

Look for `failed to record review findings` with the provider and review
ID if a posted review is missing from measurement. An interrupted upload
stays hidden. Only a caller retaining the exact original run and findings
can resume it through the store API. Replaying the AgentCore invocation
cannot restore the original upload. A forced review creates a new run.

Forgejo gateway deployment remains supported separately. This path is for
semantic review from CI when no dedicated gateway should be kept online.

Files:

- `Containerfile`: minimal operator-owned runtime image shape.
- `runtime-config.json`: runtime contract sketch for port, health, invocation,
  and required environment names.
- `iam-policy.md`: minimum DynamoDB state-table actions and TTL note.
- `github-actions-oidc.yml`: GitHub Actions OIDC invocation example.
- `forgejo-actions.yml`: Forgejo Actions invocation example.
