# CLI reference

`auto-review` is the single public command operators install. It includes the
long-running gateway entrypoint and grouped
subcommands for bootstrap, operations, one-shot debugging, benchmarks, and
maintenance.

## Top-level groups

| Command | Purpose |
|---|---|
| `gateway` | Starts the long-running gateway service. |
| `auth` | Bot user authentication and token bootstrap. |
| `webhook` | Forgejo webhook registration, auditing, deletion, and smoke tests. |
| `config` | Repository `.auto_review.yaml` validation. |
| `review` | One-off review execution. |
| `outcomes` | Evaluate findings on a closed or merged pull request. |
| `stats` | Summarize recorded findings, outcomes and costs from SQLite. |
| `bench` | Fixture benchmark commands. |
| `ops` | Operational diagnostics and status. |
| `history` | Review-history maintenance. |
| `learnings` | Audit, assign and delete learnings. |

## Bootstrap commands

| Command | Purpose |
|---|---|
| `auth init` | Mints the bot user's PAT via Basic auth and prints the one-time secret. |
| `webhook register` | Registers one Forgejo webhook for `pull_request`, `issue_comment`, `pull_request_comment` and `pull_request_review`. |
| `webhook list` | Lists webhooks installed on one repo. |
| `webhook unregister` | Deletes a webhook by id or URL substring. |

## Deployment validation

| Command | Purpose |
|---|---|
| `ops doctor` | Probes Forgejo PAT validity, LLM reachability/model availability, git availability (warning when git is older than 2.42, which the local pull request diff needs), secret strength, and runtime isolation posture. |
| `webhook test` | Sends an HMAC-signed test event to a running gateway. |
| `ops status` | Reads `/version`, `/info`, and `/metrics` for a one-screen live snapshot. |

For Forgejo, run these checks after deployment. For GitHub, follow the [App verification steps](GITHUB.md).

```sh
auto-review ops doctor
auto-review webhook test --gateway-url https://reviewer.example.com --webhook-secret "$WEBHOOK_SECRET"
auto-review ops status --gateway-url https://reviewer.example.com
```

## Operations and maintenance

| Command | Purpose |
|---|---|
| `config validate` | Parses `.auto_review.yaml`; add `--strict` to reject unknown top-level keys. |
| `learnings list` | Lists every persistent learning with its repository and origin PR, optionally as JSON. |
| `learnings assign` | Assigns one learning or every unscoped learning to a repository. |
| `learnings forget` | Deletes one learning by id, in any repository. |
| `history reset-pr` | Clears the last-reviewed SHA for one PR so the next review is fresh. |
| `history purge` | Deletes history and review runs older than N days, including their findings and feedback. Set `--history-db` or `AR_HISTORY_DB`. Use `--findings-db` or `AR_FINDINGS_DB` to override `findings.db` beside history. Use `:memory:` to skip the findings file. Flags take literal paths and override the corresponding environment settings, which trim surrounding whitespace. |

### Review statistics

```sh
auto-review stats --repo owner/repo --provider github --since 30d
auto-review stats --findings-db /srv/auto-review/findings.db --json
```

By default, `stats` reads all retained reviews from the gateway's SQLite
findings file. Use `--provider forgejo` or `--provider github`, a case-insensitive
`--repo owner/repo`, and a positive number of days such as `--since 30d`.
Filters combine. The time window includes reviews posted at or after the
cutoff, with their current outcomes, feedback and reactions.

`--json` emits one object with the same values as the text report.

| Field | Meaning |
|---|---|
| `reviews`, `findings_posted` | Number of review runs and total posted findings. |
| `findings_per_review` | Mean and median across all runs, including those with zero findings. |
| `addressed_rate` | Fraction addressed on merged PRs, excluding pending and unknown outcomes. Includes `overall`, `by_severity` and `by_category`. |
| `outcomes`, `feedback`, `reactions` | Counts by outcome, feedback verb and reaction polarity across the entire selection. |
| `cost_usd` | Total, mean and nearest-rank p95 review cost. `per_addressed_finding` divides total cost by addressed findings in the merged group. |

Outcome counts reflect the stored verdicts. After a PR reopens and merges
at a different commit, the addressed rates and cost per addressed finding
exclude older automated verdicts until reevaluation. Human feedback remains
applicable across commits.

Empty groups produce empty maps. Numeric totals, averages and rates with
no data are zero. See [storage and retention](./OPERATIONS.md#review-statistics).

### Learnings

Learnings are scoped to one repository, written as lowercased `owner/repo`.
`learnings list` prints each learning's repository and the PR it was taught
on. The table shows `repo=unscoped` for a missing or malformed scope and
`pr=-` for an unknown PR. With `--json`, each line is an object with `repo`
and `origin_pr` set to `null` when unknown. Choose at most one filter.

| Flag | Lists |
|---|---|
| `--repo OWNER/REPO` | Only learnings of that repository. The value is matched case-insensitively. |
| `--unscoped` | Only legacy learnings with no repository. Reviews never retrieve these, and the gateway logs their count once at startup. |

Select the SQLite store with `--learnings-db PATH` or `AR_LEARNINGS_DB`.

```bash
auto-review learnings assign --id 12 --repo owner/repo
auto-review learnings assign --all-unscoped --repo owner/repo
```

Assignment changes only the repository. Use `--force` with `--id` to reassign
a scoped learning. Bulk assignment skips scoped learnings and rejects
`--force`. [Audit the store before migration](./OPERATIONS.md#assign-legacy-learnings).

`learnings forget --id N` is the SQLite operator path and removes any learning,
including unscoped ones. The chat `forget` command only removes learnings of
the repository it is posted in.

## Backfill finding outcomes

Run the command where the gateway's persistent findings database is accessible.
Use the base repository's owner and name with the same capitalization as
the recorded reviews.

```sh
auto-review outcomes evaluate --provider forgejo --repo o/r --pr 42
auto-review outcomes evaluate --provider github --repo o/r --pr 42
```

Set `FORGEJO_BASE_URL` and `AR_FORGEJO_TOKEN` for Forgejo. For GitHub, set
`GITHUB_APP_ID` and `GITHUB_APP_PRIVATE_KEY`, plus `GITHUB_API_URL` for a
custom endpoint. Set `AR_FINDINGS_DB` or use the gateway default of
`findings.db` beside the history database (`AR_HISTORY_DB` or the default
state directory). An in-memory store cannot be backfilled.

The command reads the closed PR's final head, updates findings and prints
one count per outcome, including human dismissals. It uses the gateway's
optional `LLM_CHEAP_MODEL` settings and `AR_OUTCOME_MAX_JUDGED` budget
(default 50 per PR, 0 skips model calls). With no Cheap model, touched findings
remain unknown and eligible for backfill after a model is configured.
Set `AR_OUTCOME_EVALUATION=0`
to disable automatic evaluation on close. Manual backfills remain available.

## Debugging and benchmarks

| Command | Purpose |
|---|---|
| `review once` | Runs a one-shot reasoning-path review against one PR without the gateway. It does not wire every gateway runtime store or optional LLM tier. `--dry-run` prints the base rendered LLM prompt and exits without clone/RAG/repo-config loading/posting. The PR title and body appear inside `<<<UNTRUSTED_DATA ...>>>` fences whose `nonce` is drawn at random on every invocation, so two dry runs of the same PR differ in the nonce. |
| `bench run` | Replays PR fixtures through the LLM review path. `--baseline FILE` compares against an earlier JSON run; `--fail-on-regression` exits non-zero on configured precision/recall/latency regressions. |

`review once` and `bench run` accept
`--llm-omit-temperature[=BOOL]` (env `LLM_OMIT_TEMPERATURE`, default `false`;
true/false, yes/no, on/off, 1/0; the bare flag means `true`; attach a value with `=`). When true, every
LLM tier the command builds omits `temperature` from chat requests. Set it for
OpenAI reasoning models (`gpt-5.x`, `gpt-6.x`, `o`-series), which reject a
non-default temperature; leave it unset for Ollama and `gpt-4.x` to keep the
deterministic `temperature: 0.0`. Any other value fails argument parsing with
exit code 2 and an error naming the flag and variable. The `gateway` command
reads `LLM_OMIT_TEMPERATURE` from its environment with the same rules.

Benchmark fixture details live in [Benchmarks](./BENCHMARKS.md).

## Gateway isolation flags

`auto-review gateway` uses the packaged embedded OCI launcher by default on
supported direct-binary Linux installs. Use `--bare` or `AR_GATEWAY_BARE=true`
only when you intentionally run without that launcher, for example under an
operator-owned container, VM, or direct systemd boundary. Operator-owned images
can set `AR_GATEWAY_EXTERNAL_ISOLATION=container` to surface that external
runtime posture.
