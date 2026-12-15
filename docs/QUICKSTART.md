# Quickstart

Install AutoReview once and configure the gateway for GitHub, Forgejo or both.

- **GitHub** — complete step 1, then use [GitHub setup](GITHUB.md) to create
  and install the App, configure the gateway and verify automatic review.
  Use step 4 below to start the gateway with your GitHub environment.
- **Forgejo** — follow all seven steps. Choose a CI callback (the default)
  or opt into automatic webhook review in step 6.

## Prerequisites

You need a local or hosted OpenAI-compatible model endpoint and permission
to install the GitHub App or add a Forgejo bot and webhook to a test repository.
Building from source requires Nix with flakes enabled.

## 1. Install or build `auto-review`

Use a release asset when possible:

1. Download the latest Linux `x86_64` `auto-review` archive from [GitHub Releases](https://github.com/10krco/10kr-00008-auto-review/releases/latest).
2. Verify `SHA256SUMS` and its signature using the commands in the release notes.
3. Extract the whole archive to a stable directory (for example
   `/opt/auto-review`), keeping the `auto-review` launcher next to its sibling
   `bin/` and `nix/` directories. Add that directory to `PATH`, or invoke the
   `auto-review` launcher by absolute path. The launcher resolves its embedded
   OCI runtime relative to its own location, so do not copy the `auto-review`
   file out on its own. Set `export AUTO_REVIEW=/opt/auto-review/auto-review`
   if you used the example directory.

Or build from source with the pinned Nix toolchain:

```sh
git clone https://github.com/10krco/10kr-00008-auto-review
cd 10kr-00008-auto-review
nix build .
export AUTO_REVIEW="$PWD/result/bin/auto-review"
```

The default flake package is `ar-cli`, so `nix build .` and `nix build .#ar-cli`
build the same derivation.

## 2. Create the bot PAT

Create a normal Forgejo user for the bot, add it to the repos it should review,
and mint its personal access token:

```sh
$AUTO_REVIEW auth init \
  --forgejo-url https://forgejo.example.com \
  --username auto-review
```

Save the printed one-time token as `AR_FORGEJO_TOKEN`. The gateway needs
`write:repository`, `write:issue`, and `read:user` scopes.

## 3. Configure the gateway

Create a secret env file for the gateway host or container:

```sh
FORGEJO_BASE_URL=https://forgejo.example.com
AR_FORGEJO_TOKEN=<bot PAT>
WEBHOOK_SECRET=<generate with: openssl rand -hex 32>

# Local Ollama/vLLM example
LLM_BASE_URL=http://localhost:11434
LLM_REASONING_MODEL=qwen2.5-coder:32b

# Cloud example
# LLM_BASE_URL=https://api.openai.com
# LLM_API_KEY=<provider key>
# LLM_REASONING_MODEL=gpt-4o-mini
# For OpenAI reasoning models (gpt-5.x, gpt-6.x, o-series) also set:
# LLM_OMIT_TEMPERATURE=true
```

Webhook mode does not need `AR_CI_REVIEW_TOKEN`. Configure it only if you use
[the CI callback](#6-enable-automatic-review).

## 4. Run the gateway

On supported Linux hosts, the packaged `auto-review` binary starts the gateway
through the embedded OCI launcher by default:

```sh
set -a
. ./auto-review.env
set +a
$AUTO_REVIEW gateway
```

Use `auto-review gateway --bare` only for local evaluation or custom host
boundaries where you intentionally opt out of embedded OCI isolation. Bare mode
keeps application-level controls only and is not container-equivalent isolation.

See [Deployment](./DEPLOYMENT.md) for binary, NixOS, systemd, custom
container/Kubernetes/Helm, and observability install details.

## 5. Register the webhook

```sh
$AUTO_REVIEW webhook register \
  --forgejo-url "$FORGEJO_BASE_URL" \
  --token "$AR_FORGEJO_TOKEN" \
  --owner alice --repo widgets \
  --gateway-url https://reviewer.example.com \
  --webhook-secret "$WEBHOOK_SECRET"
```

This subscribes the bot to `pull_request`, `issue_comment`, `pull_request_comment` and `pull_request_review` events.

## 6. Enable automatic review

For a new repository, put this in `.auto_review.yaml` on the default branch:

```yaml
automatic_review:
  forgejo_trigger: webhook
```

Open a non-draft PR to verify it. The gateway starts a review without waiting
for CI unless you configure named gates. See [Forgejo automatic review](./DEPLOYMENT.md#forgejo-automatic-review)
for draft reviews, named gates, and migration steps.

### Alternative: keep CI-triggered review

Omit `forgejo_trigger` or set it to `ci`. Set `AR_CI_REVIEW_TOKEN` on the
gateway and store the same value as the Forgejo Actions secret of that name.
After your normal deterministic checks pass, call the gateway action:

```yaml
name: auto_review
on:
  pull_request:
    types: [opened, synchronize, reopened]

jobs:
  fmt:
    runs-on: docker
    steps:
      - uses: https://code.forgejo.org/actions/checkout@v7
        with:
          persist-credentials: false
      - run: just fmt

  clippy:
    runs-on: docker
    steps:
      - uses: https://code.forgejo.org/actions/checkout@v7
        with:
          persist-credentials: false
      - run: just clippy

  test:
    runs-on: docker
    steps:
      - uses: https://code.forgejo.org/actions/checkout@v7
        with:
          persist-credentials: false
      - run: just test

  deny:
    runs-on: docker
    steps:
      - uses: https://code.forgejo.org/actions/checkout@v7
        with:
          persist-credentials: false
      - run: just deny

  build:
    runs-on: docker
    steps:
      - uses: https://code.forgejo.org/actions/checkout@v7
        with:
          persist-credentials: false
      - run: just build

  semantic-review:
    runs-on: docker
    needs: [fmt, clippy, test, deny, build]
    if: ${{ github.event_name == 'pull_request' }}
    steps:
      - uses: https://github.com/10krco/10kr-00008-auto-review/deploy/forgejo-action@main
        with:
          gateway-url: https://reviewer.example.com
          action-token: ${{ secrets.AR_CI_REVIEW_TOKEN }}
          owner: ${{ github.repository_owner }}
          repo: ${{ github.event.repository.name }}
          pr-number: ${{ github.event.pull_request.number }}
          head-sha: ${{ github.event.pull_request.head.sha }}
```

`actions/checkout@v7` runs on Node 24, so the runner's job image for these
steps must provide Node 24 or newer; on older images, pin the checkout
version that matches the image's Node runtime.

Do not switch to a privileged target-style workflow that checks out or executes
untrusted fork code with secrets.

## 7. Verify

Run the diagnostic triad:

```sh
$AUTO_REVIEW ops doctor
$AUTO_REVIEW webhook test \
  --gateway-url https://reviewer.example.com \
  --webhook-secret "$WEBHOOK_SECRET"
$AUTO_REVIEW ops status --gateway-url https://reviewer.example.com
```

For a synchronous smoke test against one PR without webhooks:

```sh
$AUTO_REVIEW review once \
  --forgejo-url "$FORGEJO_BASE_URL" \
  --token "$AR_FORGEJO_TOKEN" \
  --owner alice --repo widgets --pr 42 \
  --llm-base-url "$LLM_BASE_URL" \
  --llm-model "$LLM_REASONING_MODEL"
```

## Configuration reference

For GitHub, use the [App environment variables](GITHUB.md#2-configure-the-gateway).
For dual-host operation, configure both sets on the same gateway.

### Required for Forgejo startup

| Env var | Notes |
|---|---|
| `FORGEJO_BASE_URL` | Forgejo base URL, e.g. `https://forgejo.example.com` |
| `AR_FORGEJO_TOKEN` | Bot user's PAT |
| `WEBHOOK_SECRET` | HMAC secret shared with Forgejo webhooks |
| `LLM_BASE_URL` | OpenAI-compatible endpoint root |

### Required for Forgejo CI callbacks

| Env var | Notes |
|---|---|
| `AR_CI_REVIEW_TOKEN` | Bearer token accepted by `POST /reviews/ci`; if unset, that endpoint is disabled |

### Optional gateway settings

Use the documentation for your installed tag when running a release archive.
The review budget controls below require a build newer than v1.9.0.

| Env var | Default | Notes |
|---|---|---|
| `LLM_API_KEY` | — | Omit for local Ollama/vLLM when not required |
| `LLM_REASONING_MODEL` | `qwen2.5-coder:32b` | Review-generation model |
| `LLM_CHEAP_MODEL` | — | Verifier and chat-assist tier (`autofix`, `tests`, free-form Q&A) |
| `LLM_CHEAP_BASE_URL` / `LLM_CHEAP_API_KEY` | `=LLM_BASE_URL` / `=LLM_API_KEY` | Optional cheap-tier endpoint override |
| `LLM_EMBEDDING_MODEL` | — | Enables RAG context retrieval |
| `LLM_EMBEDDING_BASE_URL` / `LLM_EMBEDDING_API_KEY` | `=LLM_BASE_URL` / `=LLM_API_KEY` | Optional embedding endpoint override |
| `LLM_OMIT_TEMPERATURE` | `false` | Set `true` for OpenAI reasoning models (`gpt-5.x`, `gpt-6.x`, `o`-series), which reject a non-default temperature; leave unset for Ollama and `gpt-4.x` to keep deterministic `temperature: 0.0` |
| `AR_GATEWAY_BIND` | `0.0.0.0:8080` | Listen address |
| `AR_BOT_LOGIN` | `auto-review` | Forgejo username for self-loop detection |
| `AR_BOT_NAME` | `=AR_BOT_LOGIN` | Mention handle |
| `AR_LEARNINGS_DB` | XDG state path | SQLite learnings path; use `:memory:` for volatile local evaluation |
| `AR_HISTORY_DB` | XDG state path | SQLite review-history path; use `:memory:` for volatile local evaluation |
| `AR_VECTOR_DB` | XDG state path | SQLite vector/RAG snippet store path; use `:memory:` to avoid persistence |
| `AR_DEDUP_DB` | XDG state path | SQLite webhook delivery dedup store path; use `:memory:` for volatile dedup |
| `AR_DEDUP_CAPACITY` | implementation default | Max delivery ids retained by the dedup store |
| `AR_EMBED_INPUT_CAP_BYTES` / `AR_EMBED_BATCH_SIZE` / `AR_EMBED_NUM_CTX` | implementation defaults | Embedding request shaping and local-model context controls |
| `AR_PRICE_TABLE_PATH` | — | JSON price override file loaded at startup for LLM cost estimates |
| `AR_REVIEW_COST_CAP_USD` | unset | Dollar limit per review, overridden by `review.cost_cap_usd` |
| `AR_AGENTIC_GENERATION_TURNS` | 0 | Read-only exploration turns before review when a workspace exists. At 2 turns expect about 3× the initial prompt tokens plus repeated results if both turns run. |
| `AR_REVIEW_TOKEN_CAP` | unset | Token limit per review including unpriced models, overridden by `review.token_cap` |
| `AR_REVIEW_COST_SOFT_FRACTION` | `0.6` | Fraction of either limit at which verification stops exploring. A hard limit leaves the review pending. |
| `AR_REVIEW_COST_FOOTER` | `true` | Set `false` to persist cost without posting usage footer |
| `AR_POLL_INTERVAL_SECS` | `60` | Inline-thread mention poll cadence; `0` disables |
| `AR_SEVERITY_FLOOR` | `warning` | `note`, `warning`, or `error` |
| `AR_ISSUE_SHARING` | empty | Comma-separated operator approvals such as `forgejo:team/source@123>alice/widgets@456`. Forgejo also requires a local pair for same-repository issues. For other repositories the destination must enable `linked_issues.allow_cross_repo`. |
| `AR_REVIEW_CONCURRENCY` | — | Cap concurrent reviews |
| `AR_LLM_MAX_INFLIGHT` | — | Cap simultaneous LLM calls per process |
| `AR_GATEWAY_BARE` | `false` | Skip the embedded OCI launcher when intentionally using a different isolation boundary |
| `AR_GATEWAY_EXTERNAL_ISOLATION` | — | Set to `container` for operator-owned container deployments |
| `AR_WEBHOOK_RATE_PER_SEC` / `AR_WEBHOOK_BURST` | — | Optional webhook rate limiter |
| `AR_READINESS_TTL_SECS` | `10` | `/readyz` cache TTL for all enabled hosts |
| `RUST_LOG` | `info,ar_gateway=debug` | Logging filter |

Full env-file examples and deployment-specific notes are in
[Deployment](./DEPLOYMENT.md).
