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
table, including verifier calls. A failed fixture, missing usage or
unpriced model makes that fixture's cost and the run total `null`.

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
| `workspace` | string | omitted | Path relative to the fixture file, naming a directory beneath its parent. |

The [cross-file example](../bench/fixtures/cross-file-null-return/fixture.json)
uses `"workspace": "workspace"` to point to a sibling directory of plain
files. No Git checkout is needed. When scanning a directory, bench skips
JSON files inside declared workspaces. Use synthetic snapshots suitable
for sharing with your model provider, since tool results enter its prompt.

## Labelled fixtures

Labelled fixtures carry an `expected` array describing findings a good reviewer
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

Matching is by `(path, line)` because wording varies across models. The shipped
labelled fixtures cover SQL injection, command injection, hardcoded secrets, path
traversal, and XSS. Grow the corpus by adding more `labelled-<class>.json`
fixtures with sensitive content removed.
