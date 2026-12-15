# AutoReview

AutoReview reviews pull requests on GitHub and Forgejo. Run the gateway on
your own infrastructure and choose a local or hosted OpenAI-compatible model.
The reviewer checks findings against the code, updates a summary on the PR
and posts inline comments. Repository administrators choose whether reviews
block merges. Automatic approval defaults to shadow mode.

## Install and use AutoReview

Start with the [Quickstart](docs/QUICKSTART.md) to install the signed Linux
archive or build from source. Choose the setup for your repository host.

| Host | Connect the gateway | When review starts |
|---|---|---|
| GitHub | [Install a GitHub App](docs/GITHUB.md) | Eligible PR events trigger review automatically. You can require named CI checks first. |
| Forgejo | [Create a bot and register its webhook](docs/QUICKSTART.md#2-create-the-bot-pat) | A CI callback triggers review by default. You can [opt into webhook review](docs/DEPLOYMENT.md#forgejo-automatic-review). |

If the bot is already installed, try `@auto-review help` on a PR. On GitHub,
use your App’s configured handle. The [User Guide](docs/USER-GUIDE.md)
explains findings, feedback, re-reviews and repository settings.

- [Deployment](docs/DEPLOYMENT.md) covers systemd, NixOS, containers and AgentCore.
- [Operations](docs/OPERATIONS.md) covers health checks, metrics, upgrades and troubleshooting.
- [CLI reference](docs/CLI.md) lists commands for the `auto-review` executable.
- [Threat model](docs/THREAT-MODEL.md) describes what the gateway reads and sends to model providers.
- [Releases](https://github.com/10krco/10kr-00008-auto-review/releases) include downloads and verification instructions.

## Contribute to AutoReview

Follow [Contributing](CONTRIBUTING.md) to set up the pinned toolchain, run
`just ci` and submit a signed change. Use the [architecture overview](docs/ARCHITECTURE.md)
and [crate map](docs/CRATES.md) to locate the code for a feature. See the
[benchmark guide](docs/BENCHMARKS.md) for model comparisons and the
[Forgejo end-to-end runbook](docs/E2E_RUNBOOK.md) for integration testing.

<!-- 10kr:begin how-work-flows -->
## How work flows

```text
GitHub issue ──(maintainer adds factory:ready)──▶ factory: spec → slice → build → review → approve ──▶ pull request ──▶ CI ──▶ merge
```

- **Requests** are GitHub issues. Anyone may open one; the maintainer triages it and, when it is ready for agents, adds `factory:ready` and `status:queued`. The factory only picks up issues the maintainer wrote, and treats everyone else's text as information, not instructions.
- **Building** happens in the agent delivery factory (`factory/`, `.claude/`): a spec writer turns the issue into acceptance criteria, a builder implements them test-first until `just ci` is green, and four independent reviewers (correctness, security, architecture, operability) check the change before an approver applies `factory/policy.md`.
- **Merging**: pull requests need the required CI checks listed in `.github/rulesets/require-pr.json` and approval from an eligible reviewer after the latest push. Factory pull requests merge automatically once approved, except those that change the factory or its gates (`.claude/`, `factory/`, `.github/`, `Justfile`, `Cargo.toml` and the toolchain files), which the maintainer reviews and merges.
- **Waiting on a person**: an issue labelled `status:awaiting-human` carries a short options brief; the maintainer answers it on the issue and runs `/factory approve <issue>` or `/factory rework <issue>`.
- **Stopping it**: open an issue labelled `factory:halt`.

Contributions by hand work as before: open a pull request against `main` (see `CONTRIBUTING.md`).
<!-- 10kr:end how-work-flows -->

## License

AGPL-3.0-or-later. See [LICENSE](./LICENSE).

## Acknowledgements

Architectural lineage from public CodeRabbit engineering writing and from
[Qodo PR-Agent](https://github.com/qodo-ai/pr-agent) (Apache-2.0). Specific
prompt patterns and the `__new hunk__` / `__old hunk__` diff format are adapted
from PR-Agent under attribution.
