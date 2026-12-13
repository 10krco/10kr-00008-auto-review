# Benchmarks

`auto-review bench run` replays one or more PR fixtures through the production review
core, including prompt rendering, generation, self-heal, verification and
path filtering.

Use it to compare models, prompt revisions, or code changes against a stable
fixture set.

## Running

```sh
auto-review bench run bench/fixtures \
  --llm-base-url http://localhost:11434 \
  --llm-model qwen2.5-coder:32b
```

With the optional cheap-tier verifier:

```sh
auto-review bench run bench/fixtures \
  --llm-base-url http://localhost:11434 \
  --llm-model qwen2.5-coder:32b \
  --llm-cheap-model qwen2.5-coder:7b \
  --verify-mode agentic
```

Choose `--verify-mode simple` (the default) for diff-only verification.
With `--verify-mode agentic`, the verifier can inspect a fixture's workspace.
Fixtures without a workspace fall back to simple verification. Both modes
skip verification when no cheap model is configured.

`--json` emits one line with aggregate fields and a `results` array. Each
result records the selected `verify_mode_used` after fallback, or `null`
when the cheap model is disabled or the fixture fails to load. Per-fixture
and aggregate `estimated_cost_usd` sum token costs from the built-in price
table, including verifier and judge calls. A failed fixture, missing usage or
unpriced model makes that fixture's cost and the run total `null`.

## Import the Martian offline benchmark

Use a dedicated cache directory for the 50 PRs and 173 golden comments.

```sh
auto-review bench import-martian --cache-dir "$HOME/.cache/martian" --github-token-env GITHUB_TOKEN
auto-review bench run "$HOME/.cache/martian" \
  --llm-base-url http://localhost:11434 --llm-model qwen2.5-coder:32b \
  --judge-model qwen2.5-coder:7b --json > baseline.json
```

Both import flags are optional. The default directory is
`${XDG_CACHE_HOME:-$HOME/.cache}/auto_review/bench/martian/e616e849755441da38f18bf3adba2c9583b03803/`.
A full import needs two GitHub API requests per PR. Set `GITHUB_TOKEN`
(or the variable named by `--github-token-env`) for higher rate limits.
Only the GitHub API receives the token.

The importer verifies the SHA-256 of all five golden files from
[Martian revision `e616e849755441da38f18bf3adba2c9583b03803`](https://github.com/withmartian/code-review-benchmark/tree/e616e849755441da38f18bf3adba2c9583b03803/offline/golden_comments)
on download and on reuse. Remove a mismatched file under `golden/` and retry.
PR titles, descriptions and diffs come from GitHub at import time and can
change independently of the pin. Keep the same cache for comparisons.
Rerunning retries skipped PRs. A complete cache needs no network access
for import. Each fixture includes `source` and `expected_issues`. These
semantic labels do not participate in path and line scoring.

Keep the cache out of version control. Third-party diffs carry their own
licenses, including FSL, AGPL and GPL, so this repository does not vendor
them. Treat imported diffs and PR text as **untrusted prompt data (T3)**.
Running the benchmark sends that content to the configured model provider.
Importing alone never calls a model.

## Score semantic issues

Fixtures with nonempty `expected_issues` require a judge before any review runs.
The judge defaults to the Cheap model at the review URL. Set `--judge-model`
to choose a judge independently of verification. Set `--judge-base-url` to
send golden comments and posted finding messages to a different API root.
Only the exact review URL receives `LLM_API_KEY`. Use a trusted endpoint.

Budget one temperature-zero call per golden issue per post-verification
finding in the same PR, even with `--llm-omit-temperature`. Judge latency
is excluded from review latency. Invalid judge verdicts abort the run.
The [Martian prompt](https://github.com/withmartian/code-review-benchmark/blob/e616e849755441da38f18bf3adba2c9583b03803/offline/code_review_benchmark/step3_judge_comments.py#L28-L43)
is reproduced under the [MIT license](../crates/ar-cli/src/bench_judge.rs).

| Martian | auto_review | Included in |
| --- | --- | --- |
| bug | correctness | Strict, Core, All |
| security | security | Strict, Core, All |
| concurrency | reliability | Strict, Core, All |
| data | correctness | Strict, Core, All |
| api | compatibility | Strict, Core, All |
| perf | performance | Core, All |
| test_gap | tests | Core, All |
| doc_defect | documentation | Core, All |
| style | style | All |
| speculative | none | All |

In `--json`, `issue_score` reports `judge_model`, `findings_per_pr` over
issue-labelled fixtures and the `strict`, `core` and `all` profiles.
Each golden keeps its highest-confidence positive match. A finding can
win several issues. Winners outside a profile are neutral. Findings that
win no issue count as false positives. Failed reviews contribute misses.
Fixtures that fail to load are omitted. Check fixture errors before comparing runs.
Each profile computes precision (the addressed proxy) from distinct winning
posts divided by winning plus false-positive posts. Recall counts matched
golden issues divided by all included issues. Pool counts over PRs before
computing these rates and their weighted harmonic means F1 and F2. Empty ratios are zero.
Read precision alongside volume. Diff-only scores are a lower bound and
cannot be compared to leaderboard tools reviewing full repositories.

Reuse the same fixtures and judge with `--baseline baseline.json --martian-gate`
to fail on a Core F1 drop of **more than five percentage points**. The gate
requires semantic scores on both sides. Older baselines remain usable with
`--fail-on-regression`, which still uses the local metrics below.

### Adjudicate findings missing from the golden set

Add `--dump-unmatched unmatched.json` to a Martian run to create a new JSON
file outside the fixture directory. The array contains every post that won
no golden issue, including previously adjudicated posts. Each entry includes
`fixture`, `path`, `line`, `severity`, `message`, `fp_anchor` (code and category)
and `fp_text` (description). Treat the dump as private review content.

Inspect each post and record decisions in
[`bench/martian-adjudications.json`](../bench/martian-adjudications.json),
which starts as `{}`. Directory scans skip files named `martian-adjudications.json`
and the file supplied with `--adjudications`. The schema maps each `fp_text`
string to one of two verdicts.

```json
{
  "17a03bcd4529": "valid_unlisted",
  "81b08211d7fc": "invalid"
}
```

Run again with `--adjudications bench/martian-adjudications.json`. Each
decision covers all unmatched posts with the same path and normalized title
(or message if untitled), even across fixtures. Line drift preserves the key.
Rewording the fingerprinted text requires re-adjudication. Case, punctuation
and whitespace are normalized.

Each `issue_score` profile reports `precision_without_adjudications` alongside
`precision`. A `valid_unlisted` post increments `adjudicated_valid` and drops
out of `false_positive` and the precision denominator. An `invalid` or unknown
post still counts as a false positive. Golden matches, recall, volume and
location scores stay unchanged. F1 and F2 use adjusted precision, so use
the same overlay for both sides of a gate comparison.

## Baseline comparison

```sh
auto-review bench run bench/fixtures \
  --llm-base-url http://localhost:11434 \
  --llm-model qwen2.5-coder:32b \
  --json > baseline.json

auto-review bench run bench/fixtures \
  --llm-base-url http://localhost:11434 \
  --llm-model qwen2.5-coder:32b \
  --baseline baseline.json
```

`--fail-on-regression` requires `--baseline` and exits non-zero when success
rate, precision, or recall drops by more than 5 percentage points, or p99
latency rises by more than 5 seconds. Use `--latency-budget-ms 1500`
to allow an increase of up to 1.5 seconds instead.

The reported cost delta is the current estimate minus the baseline estimate.
In JSON, `comparison.estimated_cost_usd_delta` is `null` when either estimate
is unavailable, including when reading a baseline saved before cost reporting.
Cost changes do not trigger the regression gate.

## Fixture format

One JSON file per PR fixture. Required fields:

| Field | Type | Notes |
|---|---|---|
| `name` | string | Name shown in output. |
| `pr_title` | string | PR title. |
| `diff` | string | Unified diff, matching Forgejo's `/pulls/{n}.diff` shape. |

Optional fields:

| Field | Type | Default | Notes |
|---|---|---|---|
| `repo_full_name` | string | `""` | `{owner}/{repo}` prompt context. |
| `pr_number` | u64 | `0` | PR number prompt context. |
| `pr_body` | string | `""` | PR body prompt context. |
| `changed_files` | string[] | `[]` | Changed paths surfaced to the prompt. |
| `guidelines` | string | `""` | Repo guidance as if loaded from `.auto_review.yaml`. |
| `repo_context` | string | `""` | Pre-rendered RAG context. |
| `expected` | ExpectedFinding[] | `[]` | Ground-truth findings, each `{path, line, note?}`. |
| `also_valid` | ExpectedFinding[] | `[]` | Other valid locations, each `{path, line}`. They add neither matches nor false positives and create no recall obligation. Expected matches take priority. |
| `workspace` | string | omitted | Path relative to the fixture file, naming a directory beneath its parent. |

The [cross-file example](../bench/fixtures/cross-file-null-return/fixture.json)
uses `"workspace": "workspace"` to point to a sibling directory of plain
files. No Git checkout is needed. When scanning a directory, bench skips
JSON files inside declared workspaces. Use synthetic snapshots suitable
for sharing with your model provider, since tool results enter its prompt.

## Labelled fixtures

Use an `expected` array describing findings a good reviewer
should surface:

```json
"expected": [
  {
    "path": "src/users.py",
    "line": 14,
    "note": "SQL injection — email is user-controlled and concatenated"
  }
]
```

A fixture with only `also_valid` locations contributes no expected findings.
Findings outside those locations still count as spurious. Leave both lists
empty to exclude a fixture from precision and recall.

Matching is by `(path, line)` because wording varies across models. The shipped
labelled fixtures cover SQL injection, command injection, hardcoded secrets, path
traversal, and XSS. Grow the corpus by adding more `labelled-<class>.json`
fixtures with sensitive content removed.

## Comparing verifiers with fixed findings

Run the full corpus from a source checkout. The Nix build source omits
non-Rust language files from the Python, Go and TypeScript snapshots.
The five additional cases cover a delay unit change, a case-insensitive
directory, a required trait method, a renamed worker setting and reversed
ledger locks. Each needs evidence from an unchanged file.

Set `LLM_BASE_URL`, `LLM_REASONING_MODEL` and `LLM_CHEAP_MODEL` for the
chosen provider. Record once per trial, then replay that trial twice.

```sh
for trial in 1 2 3; do
  archive="findings-$trial.json"
  auto-review bench run bench/fixtures --json --record-findings "$archive" \
    > "generation-$trial.json" || exit 1
  for mode in simple agentic; do
    auto-review bench run bench/fixtures --json --replay-findings "$archive" \
      --verify-mode "$mode" > "$mode-$trial.json" || exit 1
  done
done
```

Recording runs the normal pipeline and saves the ordered findings after
category filtering and the first severity floor, before any verifier drops.
Replay preserves the recorded candidates even if today’s category defaults
would exclude some. Record again to evaluate a new category policy. Use a fresh output
path outside the fixture tree. The JSON object maps unique fixture names
to `diff_sha256` and `findings`. Treat it like review data and replay only
trusted recordings. Replay requires a cheap model, checks the name and
diff digest, skips generation and charges only verifier calls. Keep the
workspace, labels and provider settings fixed across each pair. A missing
workspace still selects simple verification. Replay stops if any candidate
lacks a verdict, even after a successful tool call. Retry that trial with the
same recording once the verifier is available.

## Decision protocol

Use at least 12 fixtures including at least five cross-file cases. Run each
configuration three times and publish all three runs and aggregate results.
Check for fixture failures, unintended fallbacks and unknown costs before
drawing conclusions. Pool labelled counts across runs for precision and
recall. Compare kept matches and spurious findings on paired fixtures to
measure differences in drops. Calculate percentiles from individual results.
The [decision rules](research/auto-review-feature-designs-2026.md) are
separate from the CLI baseline regression check.

| Rule | Required result |
|---|---|
| G1, agentic verifier | On paired replays drop at least two more false positives and no additional true positives. Added cost at most $0.10 per review and p99 latency at most 30 seconds. |
| G2, agentic generation | Run fresh generation for each configuration. Recall improves by at least 0.05 with at least two additional cross-file true positives. Precision falls by at most 0.05, mean cost is at most $0.50 per review and p99 latency is at most 60 seconds. |
| G3, fan-out posting | Compare full runs. Recall improves by at least 0.05, post-verifier precision falls by at most 0.03 and p95 cost stays within the deep-effort cap. |
