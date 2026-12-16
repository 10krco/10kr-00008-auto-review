# Contributing

Thanks for considering a contribution to AutoReview. See
[Engineering standards](docs/engineering.md) for what changes must satisfy,
what we prefer, and what evidence to bring to review.

## Development setup

### Prerequisites

- A Rust toolchain plus the project tools on `PATH`: `just`,
  `cargo-deny`, `cargo-nextest`, `git`, `pkg-config`, `openssl`, SQLite
  development headers (`libsqlite3-dev`), and the rest of the normal
  build prerequisites.
- Optional: **[Nix](https://nixos.org/download.html) with flakes
  enabled.** This is the supported provisioning path: it pins the
  Rust toolchain (nightly, resolved by `flake.lock`'s rust-overlay
  revision) and supplies the project tools used by CI.
- Optional: [direnv](https://direnv.net/) for automatic shell
  setup — `direnv allow` from this directory loads the flake's
  dev shell on every `cd`.

When using `nix develop`, the dev shell does NOT use any system rustup,
cargo, or rust binaries. Project-local `CARGO_HOME` / `RUSTUP_HOME`
directories under `.dependencies/` keep that shell reproducible.

### First build

```sh
# Optional: enter the dev shell (or `direnv allow` once).
nix develop

# Run every routine CI check locally.
just ci

# Run individual checks:
just fmt
just clippy
just test
just deny
just build
just shellcheck
just actionlint
just promtool          # promtool check and unit tests of the Prometheus rules
just conflict-markers  # no unresolved merge conflict markers in tracked files

# Checks that `just ci` leaves out:
just advisories   # needs network for the RustSec advisory database
just flake-check  # nix flake check; builds the packages
```

`just ci` runs rustfmt, clippy (with `-D warnings`), the full
nextest application test suite, cargo-deny (licenses + bans + sources),
a workspace build, shellcheck on `scripts/release`, actionlint on
`.github/workflows/`, `promtool check rules` plus the promtool unit tests in
`deploy/prometheus/auto_review.rules.test.yaml` (which catch an alert
expression that can never match), and a conflict-marker scan of tracked
files. Clippy, tests, builds, and dependency checks (including advisories)
use `--locked` locally and in CI. If a manifest change requires a lockfile
update, update and commit `Cargo.lock` with it; checks will not rewrite it.

`just test` runs the suite with `GIT_DIR`, `GIT_WORK_TREE`, `GIT_INDEX_FILE`,
`GIT_COMMON_DIR`, `GIT_OBJECT_DIRECTORY`, `GIT_ALTERNATE_OBJECT_DIRECTORIES`
and `GIT_PREFIX` unset: git exports them to its hooks, and a test fixture that
ran `git init` under the pre-push gate once set `core.bare = true` on this
repository.
Advisory checks require network access, so `just advisories` stays out
of `just ci`; run it when bumping a dep. Land no commit that fails any
required check.

Use `bacon`, `bacon clippy`, or `bacon test` for focused Rust check loops.

### Required checks and repository settings

Every pull request to `main` must pass these GitHub Actions checks before
it can merge:

| Check | What it runs |
|---|---|
| Format check, Clippy, Test, Dependency policy, Build | `just fmt`, `just clippy`, `just test`, `just deny`, `just build` |
| Dependency advisories | `just advisories`; `.github/workflows/advisories.yml` also runs it daily against `main` so new advisories surface without a code change |
| Shellcheck | `just shellcheck` on `scripts/release` |
| Actionlint | `just actionlint` on `.github/workflows/` |
| Promtool | `just promtool`: `promtool check rules` and the promtool unit tests (`deploy/prometheus/auto_review.rules.test.yaml`) of the Prometheus rules in `deploy/prometheus/auto_review.rules.yaml` |
| Conflict markers | `just conflict-markers`, which fails on unresolved merge conflict markers in tracked files |
| Nix flake check | `just flake-check`, which runs the Nix packaging, NixOS module and OCI image contract checks |
| mutants (0) | Mutation testing of changed Rust lines in the PR. Empty Rust diffs pass. |
| Analyze (rust), Analyze (actions) | CodeQL analysis of the Rust code and the workflows (`.github/workflows/codeql.yml`) |

The `require-pr` ruleset that enforces this lives in
`.github/rulesets/require-pr.json`. Each check name in that file must match
a job `name:` in `.github/workflows/`; a required check that no job reports
blocks every pull request. GitHub does not read the file, so after a change
to it merges, a repository admin applies it:

```sh
gh api --method PUT repos/10krco/10kr-00008-auto-review/rulesets/18404081 \
  --input .github/rulesets/require-pr.json
```

The factory's approval-to-merge loop (`factory/loop.md`) uses a
`factory:approved` label, which the maintainer adds to a `needs-review`
factory pull request outside the `factory` class to approve it. The factory's
reconcile step creates the label when it is missing; to create it by hand:

```sh
gh label create factory:approved \
  --description 'maintainer approval for the factory to merge' --color 0E8A16
```

### Review and merge

The installed GitHub App reviews eligible pull requests. It reads the
[review rubric](.auto_review.yaml) from the base branch. Validate changes
with `auto-review config validate --strict .auto_review.yaml`. They take
effect after merge. See [GitHub setup](docs/GITHUB.md) for webhook events
and optional check prerequisites.

Keep your branch current with `main`. Resolve review conversations and
obtain approval from an eligible reviewer other than the last pusher.
A skipped automated review (for example, a lockfile-only change) may
require a separate reviewer. Squash approved changes into `main`.
The maintainer merges changes to the [factory](factory/policy.md)
and controls releases.

Wait for the changed-line mutation job to pass on the latest PR head.
Mutation testing runs in GitHub Actions separately from `just ci`.

The nightly workspace sweep must pass all 24 shards. A failed or incomplete
sweep takes priority over routine backlog work. Check the **Mutation testing**
workflow for the failing shards, reproduce the affected behavior with focused
tests and repair any runner failures. Keep the incident open until a complete
scheduled sweep passes on a revision containing the fixes. Test-only repairs
can pass the PR check without exercising the original production lines.

Workflows pin every action to a full commit SHA with the release tag in a
trailing `# vX.Y.Z` comment; Dependabot (`.github/dependabot.yml`) opens
pull requests that update both the pinned SHA and the trailing comment. Pin
any new action the same way.

Secret scanning and push protection are repository settings, not checks:
a repository admin turns them on in Settings -> Code security.

### Bumping the toolchain or a dep

```sh
# Bump the resolved nightly:
nix flake update rust-overlay

# Bump every flake input (nixpkgs, crane, rust-overlay):
nix flake update

# Bump a Rust dep (use cargo as usual):
cargo update -p some-crate
```

Commit `flake.lock` and `Cargo.lock` after any update so
everyone (and CI) picks up the same versions.

## Workflow

1. Open an issue first for anything beyond a trivial fix. Architectural
   choices benefit from discussion in the open.
2. Write tests first. The repo follows TDD discipline (red → green →
   refactor) and the `outside-in-tdd` / `outside-in-rgr-microcycle`
   workflow is the preferred approach for new features and bugfixes.
3. Keep commits small and focused. Each commit should leave the tree
   green (tests pass, clippy clean, fmt clean).
4. Use Conventional Commits (`feat(scope):`, `fix(scope):`, `docs:`,
   `chore:`, `refactor:`, or `test:`) and explain why in the commit body.
   Use a conventional title for the whole PR and cover all its changes
   under **Why**, **What**, and **Validation**. Release notes come from
   merged conventional commits through the release PR.

Use `gh` for this GitHub repository. For test and deployment Forgejo
instances, use Forgejo MCP when available, or `tea` otherwise.
`FORGEJO_TOKEN` belongs in the environment, never in code or commits.

## Testing approach

Confirm one focused RED fails for the intended reason before the smallest
production edit, then rerun to GREEN. Split multiple failures into separate
cycles. User-visible changes need a regression through the affected public
interface. Don't assert prose wording for docs-only content; justify any
docs-reading contract test next to the test. Update the corresponding
red-team test when a change affects a documented threat in
[`docs/THREAT-MODEL.md`](docs/THREAT-MODEL.md).

- **Unit tests** for pure functions live alongside the code in
  `#[cfg(test)] mod tests` blocks. Prefer `#[test]` for sync code and
  `#[tokio::test]` for async.
- **HTTP integration tests** mock Forgejo via `wiremock`. See
  `crates/ar-forgejo/src/client.rs` for the canonical pattern.
- **LLM integration tests** use a `CannedProvider` (or
  `ScriptedProvider`) that implements `LlmProvider` with a vec of
  pre-recorded responses. See `crates/ar-review/src/heal.rs` and
  `crates/ar-review/src/pipeline.rs` for examples.
- **End-to-end behaviour** that depends on real `git`, real Forgejo,
  or real LLMs is exercised via `auto-review review once` and is
  not currently covered by automated tests.

## Rust and operations conventions

- Use `read_non_empty_env(name)` and `parse_env::<T>(name)` rather than raw
  env parsing in `crates/ar-gateway/src/startup.rs`.
- Cap provider error bodies with `ar_llm::cap_for_error` or an equivalent helper.
- No `unwrap()` or `expect()` outside `#[cfg(test)]`.
- Update `deploy/prometheus/auto_review.rules.yaml` and
  `deploy/grafana/auto_review.dashboard.json` by hand for metrics changes;
  no automated test cross-checks them against `/metrics`.
- Read [`docs/CRATES.md`](docs/CRATES.md) before changing public behavior.
  For operator-facing changes see [`docs/CLI.md`](docs/CLI.md),
  [`docs/OPERATIONS.md`](docs/OPERATIONS.md), and
  [`docs/DEPLOYMENT.md`](docs/DEPLOYMENT.md).

## Architecture overview

See `docs/ARCHITECTURE.md` for the current architecture projection,
`docs/ADR-0001-hybrid-review-pipeline.md` for the initial high-level decision,
`docs/ADR-0016-adr-event-stream-architecture-projection.md` for the ADR process,
and `docs/CRATES.md` for the crate map.

ADR files are managed as an append-only event stream. Record an architecture
change as a new `docs/ADR-NNNN-<slug>.md` file. Once accepted or rejected, an ADR
body is immutable; a changed decision needs a new ADR that supersedes the old
one, and the older record may only gain brief supersession metadata. Update
`docs/ARCHITECTURE.md` in the same change as the current projection rather than
rewriting historical ADR rationale. No tool enforces this; the
`.claude/rules/adr-event-stream.md` rule and code review do (ADR-0023).

Crate-level navigation is centralized in `docs/CRATES.md`. The summary table:

| Crate | Responsibility |
|---|---|
| `ar-gateway` | HTTP server, HMAC verification, webhook intake, chat poller |
| `ar-orchestrator` | JobDispatcher trait + production SpawningDispatcher |
| `ar-forge` | Provider-neutral repository-host DTOs + `ReviewHost` trait shared by the Forgejo and GitHub adapters |
| `ar-forgejo` | REST client + InitClient for HTTP-Basic bootstrap |
| `ar-github` | GitHub App REST client (JWT minting, installation tokens, `ReviewHost` wrapper) |
| `ar-agentcore` | AWS Bedrock AgentCore-compatible runtime HTTP surface |
| `ar-llm` | Provider trait + tier-based Router |
| `ar-prompts` | Prompt templates + JSON schemas + validation |
| `ar-review` | Pipeline activities (review, verify, self-heal, RAG context, repo config) |
| `ar-cli` | Operator CLI (`auto-review`; see `docs/CLI.md`) |
| `ar-chat` | PR chat commands and freeform questions on both hosts |
| `ar-index` | Tree-sitter symbols, embeddings, learnings store |

## Adding a new CLI subcommand

The bot's operator CLI lives in `crates/ar-cli/`. Each subcommand
follows a five-step shape; the existing subcommands are
templates.

1. **Define the args struct** in `crates/ar-cli/src/cli.rs`:
   ```rust
   #[derive(clap::Args, Debug)]
   pub struct FrobnicateArgs {
       #[arg(long, env = "AR_SOMETHING")]
       pub something: String,
       #[arg(long)]
       pub json: bool,
   }
   ```
   Use `env = "AR_*"` for any field that has a sensible env
   default — the existing pattern is to share env vars with the
   gateway so operators on the gateway host can run without
   flags.

2. **Add the variant** to the `Command` enum in the same file:
   ```rust
   Frobnicate(FrobnicateArgs),
   ```
   Include a doc-comment one-liner; clap surfaces it as the
   subcommand's `--help` text.

3. **Implement the handler** in `crates/ar-cli/src/commands.rs`:
   ```rust
   pub async fn frobnicate(args: FrobnicateArgs) -> Result<()> {
       // ...
   }
   ```
   Use `anyhow::Context` to wrap errors with operator-meaningful
   strings ("open history db at <path>", not raw sqlx errors).

4. **Wire the dispatch** in `crates/ar-cli/src/main.rs`:
   ```rust
   Command::Frobnicate(args) => commands::frobnicate(args).await,
   ```

5. **Add tests** in both files:
   - `cli.rs` — clap parse tests covering required args and any
     mutually-exclusive flags (`#[arg(conflicts_with = "...")]`)
   - `commands.rs` — behavioural tests using `wiremock` for HTTP
     paths, `tempfile::tempdir()` for filesystem paths, in-memory
     DB stores for storage paths.

Document the new subcommand in `docs/CLI.md`, and in `docs/OPERATIONS.md` if it
changes operator workflows. Nothing checks this automatically; code review
enforces it.
The deploy metrics contract test
(`crates/ar-gateway/tests/deploy_metrics_contract.rs`) fails when the
Prometheus rules or Grafana dashboard reference a metric not exposed by
`Metrics::render()`, or a recording rule not defined in the rules file.

For docs-only changes, do not add deterministic tests that assert exact wording
or required phrases. Use human/operator review for prose. Keep tests for
executable behavior, generated docs, public CLI/contracts, schemas, deployment
artifacts, and security red-team boundaries, and explain any docs-reading
contract at the test site.

## Adding a new chat command

Start in `crates/ar-chat/src/`. Follow the existing `Remember` command for
an example that accepts an argument.

1. Write parser tests in `command.rs` for a valid mention, missing arguments
   and a similar word that should fall through to freeform chat.
2. Add a `ChatCommand` variant and extend `classify`. Exercise the public
   `parse_chat_command` entry point with a custom bot name.
3. In `handler.rs`, update `resolve_route` and `handle_resolved_observed`.
   Use `self.post` for replies and the shared `ReviewHost` interface for
   repository operations. Test the handler through `ChatHandler::handle`.
4. Add the command to `HELP_TEXT` and the exhaustive
   `help_text_documents_every_user_facing_command` test. Run
   `cargo nextest run -p ar-chat`.
5. Update the command table in the [User Guide](docs/USER-GUIDE.md) and
   the [crate map](docs/CRATES.md) if the public API changes.

## Commit messages

The history follows `feat(scope): summary` / `fix(scope): summary` /
`docs: summary` / `chore: summary` shape. Keep summaries imperative
(`add X`, `fix Y`) and include a body that explains **why** (problem,
risk, or user need), not just what changed.

PR titles should be one concise conventional-commit-style summary of the
entire PR, and PR bodies should enumerate all changes introduced by the
branch, including docs/process follow-ups and non-code enforcement updates.

Use this preferred body shape:

```text
Why:
- <reason / problem / risk addressed>

If this PR resolves an issue, `See issue #<issue-number>` is acceptable in the Why section.

What:
- <specific change made>

Validation:
- <focused checks run>
```

Sign-off trailers and `Co-Authored-By:` lines are welcome.

## License & CLA

The project is published under AGPL-3.0-or-later (see
[LICENSE](./LICENSE)). Every contribution is also subject to the
[Contributor License Agreement](./CLA.md), which grants the
copyright holder broader-rights so future relicensing remains
possible. Read CLA.md once; afterwards a `Signed-off-by:` trailer
on every commit (set automatically with `git commit -s`) carries
both the DCO certification and CLA acceptance.
